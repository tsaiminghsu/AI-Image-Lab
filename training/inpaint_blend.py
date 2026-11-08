"""Make an inpainted patch match the picture around it (PIL only).

A freshly rendered patch usually carries more fine detail than the picture it is pasted into (an upscaled or
soft original, a film-like look), and a fixed blur is wrong for both a soft and a crisp picture. So the amount
is measured per picture: compare the high-frequency energy of the patch with the ring of ORIGINAL pixels
around the mask, blur the patch just enough to match (never sharpen), and feather the paste edge in
proportion to the size of the mask.

The inpaint workflow already pastes the patch onto the original with a hard mask, so outside the (grown) mask
the result equals the original; this module re-pastes with the soft mask and the matched patch.
"""

from PIL import Image, ImageChops, ImageFilter, ImageStat

MAX_SIGMA = 2.5
SIGMA_STEP = 0.25
# Below this ratio the patch is not noticeably crisper than its surroundings: leave it alone.
SHARPER_BY = 1.12
FEATHER_MIN, FEATHER_MAX = 3, 24
# Skin-tone matching (tone_shift): skin pixels must be at least TONE_MIN_SHARE of the painted area on both sides;
# shifts under TONE_MIN_SHIFT on every channel are not worth applying.
TONE_MIN_SHARE = 0.15
TONE_MIN_PIXELS = 64
TONE_MIN_SHIFT = 3
MAX_TONE_SHIFT = 40


def detail(image, mask=None):
    """Mean absolute high-frequency energy (image minus a 1 px blur), over `mask` if given (0-255 'L')."""
    gray = image.convert("L")
    high = ImageChops.difference(gray, gray.filter(ImageFilter.GaussianBlur(1.0)))
    return ImageStat.Stat(high, mask).mean[0]


def _binary(mask):
    return mask.convert("L").point(lambda v: 255 if v > 127 else 0)


def _grow(mask, pixels):
    pixels = int(pixels)
    if pixels <= 0:
        return mask
    # MaxFilter is square and slow for big kernels: grow in a few small steps instead.
    out = mask
    while pixels > 0:
        step = min(pixels, 6)
        out = out.filter(ImageFilter.MaxFilter(2 * step + 1))
        pixels -= step
    return out


def feather_for(mask):
    """Seam width from the painted size: a small hand needs a tight seam, a whole leg a wide one."""
    box = mask.getbbox()
    if box is None:
        return FEATHER_MIN
    side = ((box[2] - box[0]) * (box[3] - box[1])) ** 0.5
    return int(min(max(round(side * 0.05), FEATHER_MIN), FEATHER_MAX))


def _skin(image):
    """'L' mask of skin-like pixels (a simple RGB rule: red > green >= blue, not dark). It only has to tell a hand or
    an arm from a cup, a sleeve or the background well enough to compare tones; wood is not excluded, so the
    reference below never looks outside the painted area."""
    r, g, b = image.split()
    red_over_green = ImageChops.subtract(r, g).point(lambda v: 255 if v > 8 else 0)
    green_not_under_blue = ImageChops.subtract(g, b, 1, 128).point(lambda v: 255 if v >= 128 else 0)
    bright = r.point(lambda v: 255 if v > 80 else 0)
    return ImageChops.darker(ImageChops.darker(red_over_green, green_not_under_blue), bright)


def tone_shift(original, result, painted, ring=None):
    """(dr, dg, db) to add to the patch so its skin tone matches the skin that was there before, or None.

    Both sides are measured on skin-like pixels inside the painted area only: the original under the mask is the
    same body part in the same light, so it holds the right tone, while the ring around a hand is mostly table,
    sleeve or background (an earlier version took its reference from the ring and darkened a pale hand toward the
    wood). The shift is capped at MAX_TONE_SHIFT per channel; too few skin pixels on either side = no shift."""
    area = ImageStat.Stat(painted).sum[0] / 255
    old = ImageChops.darker(_skin(original), painted)
    new = ImageChops.darker(_skin(result), painted)
    for skin in (old, new):
        pixels = ImageStat.Stat(skin).sum[0] / 255
        if pixels < TONE_MIN_PIXELS or pixels < TONE_MIN_SHARE * area:
            return None
    ref, now = ImageStat.Stat(original, old).median, ImageStat.Stat(result, new).median
    shift = tuple(max(-MAX_TONE_SHIFT, min(MAX_TONE_SHIFT, round(ref[i] - now[i]))) for i in range(3))
    return shift if any(abs(v) >= TONE_MIN_SHIFT for v in shift) else None


def _apply_shift(image, shift):
    bands = [band.point(lambda v, d=d: max(0, min(255, v + d))) for band, d in zip(image.split(), shift, strict=True)]
    return Image.merge("RGB", bands)


def _shrink(mask, pixels):
    pixels = int(pixels)
    out = mask
    while pixels > 0:
        step = min(pixels, 6)
        out = out.filter(ImageFilter.MinFilter(2 * step + 1))
        pixels -= step
    return out


def seamless(patch, original, mask):
    """patch cloned into original over `mask` with Poisson (gradient-domain) blending: the patch keeps its own
    texture but its colour and light are solved from the original at the mask edge, so the tone changes smoothly
    from the surroundings inward instead of jumping. None when OpenCV is not installed (ComfyUI venv has it)."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    box = mask.getbbox()
    if box is None:
        return None
    pad = 32  # seamlessClone misbehaves when the mask touches the picture border
    src = cv2.copyMakeBorder(np.array(patch.convert("RGB"))[:, :, ::-1], pad, pad, pad, pad, cv2.BORDER_REFLECT)
    dst = cv2.copyMakeBorder(np.array(original.convert("RGB"))[:, :, ::-1], pad, pad, pad, pad, cv2.BORDER_REFLECT)
    cut = cv2.copyMakeBorder(np.array(mask.convert("L")), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    center = ((box[0] + box[2]) // 2 + pad, (box[1] + box[3]) // 2 + pad)
    out = cv2.seamlessClone(src, dst, cut, center, cv2.NORMAL_CLONE)
    return Image.fromarray(np.ascontiguousarray(out[pad:-pad, pad:-pad, ::-1]))


def adapt(original, result, mask, grow=12, use_seamless=True, match_detail=True):
    """Return (image, info). original = the picture that was inpainted, result = the workflow output
    (original outside the grown mask), mask = the painted mask (white = repainted).

    With use_seamless (and OpenCV) the repainted area is Poisson-blended into the original; its edge is pulled in by
    the seam width first, so the step the workflow's own hard paste leaves at the grown mask's edge is not part of
    the area (that step is a strong gradient that would be copied along). info["tone"] is "seamless" then.
    Without OpenCV the patch only gets the skin-tone shift of tone_shift.

    match_detail=False keeps the patch's own fine detail: the face realism pass exists to ADD skin texture, so blurring
    the patch down to the (smooth) picture around it would undo it."""
    original = original.convert("RGB")
    result = result.convert("RGB")
    if result.size != original.size:
        result = result.resize(original.size)
    painted = _binary(mask.resize(original.size))
    region = _grow(painted, grow + 2)  # everything the workflow may have changed
    ring = ImageChops.subtract(_grow(region, max(8, feather_for(painted))), region)
    info = {"sigma": 0.0, "feather": feather_for(painted), "patch_detail": None, "ring_detail": None, "tone": None}
    if ring.getbbox() is None or region.getbbox() is None:
        return result, info
    ring_detail, patch_detail = detail(original, ring), detail(result, painted)
    info["ring_detail"], info["patch_detail"] = round(ring_detail, 2), round(patch_detail, 2)

    patch = result
    if match_detail and ring_detail > 0 and patch_detail > ring_detail * SHARPER_BY:
        best, best_gap, sigma = result, abs(patch_detail - ring_detail), SIGMA_STEP
        while sigma <= MAX_SIGMA + 1e-9:
            candidate = result.filter(ImageFilter.GaussianBlur(sigma))
            gap = abs(detail(candidate, painted) - ring_detail)
            if gap < best_gap:
                best, best_gap, info["sigma"] = candidate, gap, sigma
            sigma += SIGMA_STEP
        patch = best

    if use_seamless:
        inner = _shrink(_grow(painted, grow), max(6, info["feather"]))
        cloned = seamless(patch, original, inner)
        if cloned is not None:
            info["tone"] = "seamless"
            return Image.composite(cloned, original, inner.filter(ImageFilter.GaussianBlur(info["feather"] / 2))), info

    shift = tone_shift(original, result, painted, ring)
    if shift is not None:
        patch = _apply_shift(patch, shift)
        info["tone"] = shift

    soft = region.filter(ImageFilter.GaussianBlur(info["feather"] / 2))
    return Image.composite(patch, original, soft), info
