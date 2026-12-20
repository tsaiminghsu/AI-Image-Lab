"""Mosaic-region helpers for local inpainting (mask snapping, smooth pre-fill, and context cropping).

When repairing a pixelated/mosaic region by hand-painting a mask, three things make the output sensitive to where
and how the user brushed:
1. Any mosaic pixels left just outside the brush stroke anchor the diffusion model into continuing the grid.
2. Mosaic pixels left inside the encoded source image leak blocky structure into the latent (and into post-blend
   colour matching).
3. A small mosaic on a large image occupies only a handful of 8x-downsampled SDXL latent cells, making fine detail
   unstable.

This module handles all three offline (PIL + OpenCV when available, pure-PIL fallback when not; no Gradio):
- detect_and_snap_mask: finds the periodic B x B mosaic grid overlapping the user's stroke, expands the mask to
  cover the entire connected mosaic region plus a clean non-mosaic margin, and leaves non-mosaic areas alone.
- prefill_masked: smoothly replaces every masked pixel from the clean surroundings (OpenCV Telea + soft interior
  blur) so zero mosaic pixels ever reach the VAE or KSampler.
- crop_for_inpaint / paste_crop: extracts a context-padded crop around small masks (upscaled to SDXL-friendly
  resolution) and stitches the result back into the full image.
"""

from PIL import Image, ImageChops, ImageFilter, ImageStat

MIN_BLOCK = 4
MAX_BLOCK = 48
EDGE_MIN_DIFF = 4.0
EDGE_RATIO_MIN = 2.2
SEARCH_PAD = 96
CROP_CONTEXT_SCALE = 3.0
CROP_MIN_SIDE = 512
CROP_TARGET_SIDE = 768
CROP_MAX_AREA_SHARE = 0.65

MOSAIC_DEFAULT_PROMPT = "natural seamless texture, realistic details, sharp focus, consistent lighting"
MOSAIC_EXTRA_NEGATIVE = "mosaic, pixelated, censorship, blocky, pixel grid, blur, jpeg artifacts"


def _binary(mask):
    return mask.convert("L").point(lambda v: 255 if v > 127 else 0)


def _dilate(mask, pixels):
    pixels = int(pixels)
    if pixels <= 0:
        return mask
    out = mask
    while pixels > 0:
        step = min(pixels, 6)
        out = out.filter(ImageFilter.MaxFilter(2 * step + 1))
        pixels -= step
    return out


def _best_axis_period(profile, counts, min_samples=4):
    """Return {block_size: (ratio, edge_mean, interior_mean, phase)} for periodic step peaks in a 1D diff profile.

    profile[i] is the mean pixel difference between index i and i + 1; counts[i] is how many masked pixels
    contributed to index i. A block of size B starting at `phase` has boundaries at (i + 1 - phase) % B == 0.
    """
    import numpy as np

    valid = counts >= min_samples
    length = len(profile)
    if int(valid.sum()) < MIN_BLOCK * 2:
        return {}
    idx = np.arange(length)
    results = {}
    for block in range(MIN_BLOCK, min(MAX_BLOCK, length // 2) + 1):
        mod = idx % block
        means = np.zeros(block, dtype=np.float32)
        populated = np.zeros(block, dtype=bool)
        for r in range(block):
            sel = valid & (mod == r)
            if int(sel.sum()) >= 2:
                means[r] = float(profile[sel].mean())
                populated[r] = True
        if int(populated.sum()) < max(3, block // 2):
            continue
        best_r = int(np.argmax(np.where(populated, means, -1.0)))
        edge = float(means[best_r])
        others = populated.copy()
        others[best_r] = False
        interior = float(means[others].mean()) if others.any() else 0.0
        ratio = edge / (interior + 1.5)
        phase = (best_r + 1) % block
        results[block] = (ratio, edge, interior, phase)
    return results


def detect_block_size(rgb, mask_bool):
    """Estimate (block_size, phase_x, phase_y) of a square mosaic grid inside `mask_bool`, or None if none found."""
    import numpy as np

    ys, xs = np.nonzero(mask_bool)
    if len(xs) < MIN_BLOCK * MIN_BLOCK * 4:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if (x1 - x0) < MIN_BLOCK * 2 or (y1 - y0) < MIN_BLOCK * 2:
        return None

    patch = rgb[y0:y1, x0:x1].astype(np.float32)
    sub_mask = mask_bool[y0:y1, x0:x1]

    dx = np.max(np.abs(patch[:, 1:] - patch[:, :-1]), axis=2)
    dy = np.max(np.abs(patch[1:, :] - patch[:-1, :]), axis=2)
    mx = sub_mask[:, 1:] & sub_mask[:, :-1]
    my = sub_mask[1:, :] & sub_mask[:-1, :]

    col_counts = mx.sum(axis=0)
    col_profile = np.divide((dx * mx).sum(axis=0), np.maximum(col_counts, 1))
    row_counts = my.sum(axis=1)
    row_profile = np.divide((dy * my).sum(axis=1), np.maximum(row_counts, 1))

    rx = _best_axis_period(col_profile, col_counts)
    ry = _best_axis_period(row_profile, row_counts)

    best = None
    best_score = 0.0
    for block in sorted(set(rx) & set(ry)):
        ratio_x, edge_x, _, local_px = rx[block]
        ratio_y, edge_y, _, local_py = ry[block]
        if edge_x < EDGE_MIN_DIFF or edge_y < EDGE_MIN_DIFF:
            continue
        if ratio_x < EDGE_RATIO_MIN or ratio_y < EDGE_RATIO_MIN:
            continue
        score = min(ratio_x, ratio_y)
        if score > best_score:
            best_score = score
            best = (block, (x0 + local_px) % block, (y0 + local_py) % block)
    return best


def detect_and_snap_mask(image, mask, search_pad=SEARCH_PAD, clean_margin=None):
    """Return (snapped_mask, info) where snapped_mask is an 'L' binary mask covering the full connected mosaic region
    touching the user's painted mask plus a clean non-mosaic margin.

    If no periodic mosaic grid is detected (e.g. a Gaussian-blurred censor or plain region), returns the painted mask
    dilated by a small margin so the boundary still sits cleanly outside the stroke.
    """
    image = image.convert("RGB")
    painted = _binary(mask.resize(image.size, Image.NEAREST))
    box = painted.getbbox()
    info = {"detected": False, "block_size": None, "margin": 0, "snapped_pixels": 0}
    if box is None:
        return painted, info

    try:
        import cv2
        import numpy as np
    except ImportError:
        margin = 4 if clean_margin is None else int(clean_margin)
        info["margin"] = margin
        return _dilate(painted, margin), info

    rgb = np.array(image)
    painted_bool = np.array(painted) > 127
    grid = detect_block_size(rgb, painted_bool)
    if grid is None:
        margin = 4 if clean_margin is None else int(clean_margin)
        info["margin"] = margin
        return _dilate(painted, margin), info

    block, phase_x, phase_y = grid
    height, width = rgb.shape[:2]
    pad = max(int(search_pad), 4 * block)
    rx0 = max(0, box[0] - pad)
    ry0 = max(0, box[1] - pad)
    rx1 = min(width, box[2] + pad)
    ry1 = min(height, box[3] + pad)

    # Align cell grid to the detected (phase_x, phase_y) within the ROI.
    gx0 = rx0 + ((phase_x - rx0) % block)
    gy0 = ry0 + ((phase_y - ry0) % block)
    cols = max(0, (rx1 - gx0) // block)
    rows = max(0, (ry1 - gy0) // block)
    if cols < 2 or rows < 2:
        margin = max(4, min(12, block // 2)) if clean_margin is None else int(clean_margin)
        info["margin"] = margin
        return _dilate(painted, margin), info

    roi_rgb = rgb.astype(np.float32)
    dx_full = np.max(np.abs(roi_rgb[:, 1:] - roi_rgb[:, :-1]), axis=2)
    dy_full = np.max(np.abs(roi_rgb[1:, :] - roi_rgb[:-1, :]), axis=2)

    is_mosaic = np.zeros((rows, cols), dtype=np.uint8)
    touches_paint = np.zeros((rows, cols), dtype=bool)
    for r in range(rows):
        cy0 = gy0 + r * block
        cy1 = cy0 + block
        for c in range(cols):
            cx0 = gx0 + c * block
            cx1 = cx0 + block
            if painted_bool[cy0:cy1, cx0:cx1].any():
                touches_paint[r, c] = True
            # Interior differences strictly inside the B x B cell.
            int_x = dx_full[cy0:cy1, cx0 : cx1 - 1]
            int_y = dy_full[cy0 : cy1 - 1, cx0:cx1]
            interior = 0.5 * (float(int_x.mean()) + float(int_y.mean()))
            # Border differences on the 4 edges of the cell.
            borders = []
            if cx0 > 0:
                borders.append(float(dx_full[cy0:cy1, cx0 - 1].mean()))
            if cx1 < width:
                borders.append(float(dx_full[cy0:cy1, cx1 - 1].mean()))
            if cy0 > 0:
                borders.append(float(dy_full[cy0 - 1, cx0:cx1].mean()))
            if cy1 < height:
                borders.append(float(dy_full[cy1 - 1, cx0:cx1].mean()))
            border = float(max(borders)) if borders else 0.0
            if interior <= 14.0 and border >= EDGE_MIN_DIFF and border >= max(interior * 1.8, interior + 3.0):
                is_mosaic[r, c] = 1

    # Close 1-cell gaps (e.g. a uniform mosaic block surrounded by same-colour mosaic blocks).
    closed = cv2.morphologyEx(is_mosaic, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num_labels, labels = cv2.connectedComponents(closed, connectivity=8)

    # Keep only connected mosaic components that overlap or are 8-adjacent to the painted mask.
    near_paint = cv2.dilate(touches_paint.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    kept_labels = set(np.unique(labels[near_paint])) - {0}

    detected_px = np.zeros((height, width), dtype=np.uint8)
    for label_id in kept_labels:
        ys_c, xs_c = np.nonzero(labels == label_id)
        for r, c in zip(ys_c, xs_c, strict=True):
            cy0 = gy0 + int(r) * block
            cx0 = gx0 + int(c) * block
            detected_px[cy0 : cy0 + block, cx0 : cx0 + block] = 255

    margin = max(4, min(12, block // 2)) if clean_margin is None else int(clean_margin)
    if detected_px.any():
        detected_img = Image.fromarray(detected_px, mode="L")
        snapped = _dilate(ImageChops.lighter(painted, detected_img), margin)
        info.update({
            "detected": True,
            "block_size": int(block),
            "margin": int(margin),
            "snapped_pixels": int((detected_px > 0).sum()),
        })
        return snapped, info

    info["margin"] = int(margin)
    return _dilate(painted, margin), info


def prefill_masked(image, mask):
    """Smoothly fill the white region of `mask` from clean surrounding pixels so zero mosaic pixels enter the model.

    Pixels outside the mask remain byte-identical to `image`.
    """
    image = image.convert("RGB")
    painted = _binary(mask.resize(image.size, Image.NEAREST))
    box = painted.getbbox()
    if box is None:
        return image.copy()

    try:
        import cv2
        import numpy as np
    except ImportError:
        ring = ImageChops.subtract(_dilate(painted, 12), painted)
        fill_color = tuple(int(round(v)) for v in ImageStat.Stat(image, ring if ring.getbbox() else None).median)
        filled = Image.composite(Image.new("RGB", image.size, fill_color), image, painted)
        blurred = filled.filter(ImageFilter.GaussianBlur(4.0))
        return Image.composite(blurred, image, painted)

    side = ((box[2] - box[0]) * (box[3] - box[1])) ** 0.5
    radius = max(5, min(25, int(round(side * 0.08))))
    bgr = np.array(image)[:, :, ::-1].copy()
    mask_u8 = np.array(painted)
    inpainted = cv2.inpaint(bgr, mask_u8, radius, cv2.INPAINT_TELEA)
    sigma = max(2.0, min(10.0, radius * 0.35))
    smoothed = cv2.GaussianBlur(inpainted, (0, 0), sigma)
    out = np.where(mask_u8[..., None] > 127, smoothed, bgr)
    return Image.fromarray(np.ascontiguousarray(out[:, :, ::-1]))


def _round8(value):
    return max(8, int(round(value / 8.0)) * 8)


def crop_for_inpaint(image, mask, context_scale=CROP_CONTEXT_SCALE, min_side=CROP_MIN_SIDE,
                     target_side=CROP_TARGET_SIDE, max_area_share=CROP_MAX_AREA_SHARE):
    """If the mask is small relative to `image`, return (crop_image, crop_mask, meta) with generous context and
    optional upscaling to `target_side` for sharper SDXL latent detail. Otherwise return (None, None, None)."""
    image = image.convert("RGB")
    mask_l = _binary(mask.resize(image.size, Image.NEAREST))
    box = mask_l.getbbox()
    if box is None:
        return None, None, None
    width, height = image.size
    if width <= min_side and height <= min_side:
        return None, None, None

    mw, mh = box[2] - box[0], box[3] - box[1]
    crop_w = min(width, max(min_side, _round8(mw * context_scale)))
    crop_h = min(height, max(min_side, _round8(mh * context_scale)))
    if (crop_w * crop_h) >= max_area_share * (width * height):
        return None, None, None

    cx = (box[0] + box[2]) // 2
    cy = (box[1] + box[3]) // 2
    x0 = max(0, min(width - crop_w, cx - crop_w // 2))
    y0 = max(0, min(height - crop_h, cy - crop_h // 2))
    crop_box = (x0, y0, x0 + crop_w, y0 + crop_h)

    crop_img = image.crop(crop_box)
    crop_mask = mask_l.crop(crop_box)
    long_side = max(crop_w, crop_h)
    if long_side < target_side:
        scale = target_side / long_side
        scaled_size = (_round8(crop_w * scale), _round8(crop_h * scale))
        crop_img = crop_img.resize(scaled_size, Image.LANCZOS)
        crop_mask = crop_mask.resize(scaled_size, Image.NEAREST)
    else:
        scale = 1.0
        scaled_size = (crop_w, crop_h)

    meta = {"crop_box": crop_box, "orig_crop_size": (crop_w, crop_h), "scaled_size": scaled_size, "scale": scale}
    return crop_img, crop_mask, meta


def paste_crop(original, crop_result, meta):
    """Resize `crop_result` back to the crop box size and paste it onto a copy of `original`."""
    out = original.convert("RGB").copy()
    patch = crop_result.convert("RGB")
    if patch.size != meta["orig_crop_size"]:
        patch = patch.resize(meta["orig_crop_size"], Image.LANCZOS)
    out.paste(patch, meta["crop_box"][:2])
    return out
