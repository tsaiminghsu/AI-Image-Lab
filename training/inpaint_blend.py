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
# seamless: an edge pixel counts as "the same thing, lit a little differently" up to DRIFT_FULL levels of difference
# between the original and the repaint, and as "something else now" from DRIFT_NONE (largest of R, G, B, both blurred).
DRIFT_FULL, DRIFT_NONE = 30.0, 55.0
# Where both show skin, a much larger difference is still a tone that drifted, not a change of content.
SKIN_DRIFT_FULL, SKIN_DRIFT_NONE = 75.0, 100.0
# match_skin (Lab units as OpenCV stores them): the largest correction per channel (L, a, b), and the share of the
# repainted area the original skin must cover before the ring around it is needed as a reference as well.
SKIN_CAP = (45.0, 25.0, 25.0)
SKIN_REF_SHARE = 0.1
# With a face in the picture, "skin" means a chroma close to that person's own cheeks and nose, whatever the tone:
# within SKIN_NEAR spreads (SKIN_NEAR_REPAINT for the repainted pixels, which may have drifted). The spread is never
# taken below SKIN_SPREAD_FLOOR (Cr / Cb units) so an evenly lit cheek does not exclude the hands.
SKIN_NEAR = 3.0
SKIN_NEAR_REPAINT = 4.0
SKIN_SPREAD_FLOOR = 4.0
SKIN_MIN_CR = 129  # grey and blue are not skin even when a very dark complexion sits close to neutral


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


def tone_shift(original, result, painted, ring=None, ignore_original_inside=False):
    """(dr, dg, db) to add to the patch so its skin tone matches the skin that was there before, or None.

    Normally both sides are measured on skin-like pixels inside the painted area only: the original under the mask is
    the same body part in the same light, so it holds the right tone, while the ring around a hand is mostly table,
    sleeve or background. When ignore_original_inside=True (e.g. repairing a mosaic where the original pixels inside
    the mask are corrupted), the reference is taken from `ring` outside the mask instead."""
    ref_mask = ring if (ignore_original_inside and ring is not None) else painted
    ref_area = ImageStat.Stat(ref_mask).sum[0] / 255
    new_area = ImageStat.Stat(painted).sum[0] / 255
    old = ImageChops.darker(_skin(original), ref_mask)
    new = ImageChops.darker(_skin(result), painted)
    for skin, area in ((old, ref_area), (new, new_area)):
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
    from the surroundings inward instead of jumping. None when OpenCV is not installed (ComfyUI venv has it).

    Only edge pixels where patch and original still show the same thing take part: elsewhere the difference is the
    change that was asked for (a new colour, a removed person), and solving it from the old picture would paint the
    old colour back over the whole patch."""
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
    soft = [cv2.GaussianBlur(a.astype(np.float32), (0, 0), 3.0) for a in (src, dst)]
    drift = np.abs(soft[1] - soft[0]).max(axis=2)
    was, now = (cv2.copyMakeBorder(np.array(_skin(picture.convert("RGB"))), pad, pad, pad, pad, cv2.BORDER_REFLECT) > 127
                for picture in (original, patch))
    full = np.where(was & now, SKIN_DRIFT_FULL, DRIFT_FULL)
    none = np.where(was & now, SKIN_DRIFT_NONE, DRIFT_NONE)
    trust = np.clip((none - drift) / (none - full), 0.0, 1.0)
    trust[was & ~now] = 0.0  # skin that became something else: a wall, cloth, hair
    trust = trust[..., None]
    dst = np.clip(src + trust * (dst.astype(np.float32) - src), 0, 255).round().astype(np.uint8)
    center = ((box[0] + box[2]) // 2 + pad, (box[1] + box[3]) // 2 + pad)
    out = cv2.seamlessClone(src, dst, cut, center, cv2.NORMAL_CLONE)
    return Image.fromarray(np.ascontiguousarray(out[pad:-pad, pad:-pad, ::-1]))


def _complexions(ycc, faces):
    """[(median Cr/Cb, spread Cr/Cb)] sampled from the cheeks-and-nose band of each face box (away from hair, eyes and
    background). ycc is the original picture in YCrCb."""
    import numpy as np

    height, width = ycc.shape[:2]
    found = []
    for x1, y1, x2, y2 in faces:
        w, h = x2 - x1, y2 - y1
        left, right = max(0, int(x1 + 0.2 * w)), min(width, int(x2 - 0.2 * w))
        top, bottom = max(0, int(y1 + 0.45 * h)), min(height, int(y1 + 0.75 * h))
        sample = ycc[top:bottom, left:right].reshape(-1, 3).astype(np.float32)
        sample = sample[sample[:, 0] > 15]
        if len(sample) < TONE_MIN_PIXELS:
            continue
        middle = np.median(sample[:, 1:], axis=0)
        spread = np.maximum(1.4826 * np.median(np.abs(sample[:, 1:] - middle), axis=0), SKIN_SPREAD_FLOOR)
        found.append((middle, spread))
    return found


def _replaced(was, now):
    """Per pixel (N x 3 Lab): what was skin is now far lighter or darker than the correction may move, or closer in
    colour to neutral grey than to the skin it replaced (a wall of much the same lightness as the face)."""
    import numpy as np

    lighter = np.abs(now[:, 0] - was[:, 0]) > SKIN_CAP[0]
    greyer = np.linalg.norm(now[:, 1:] - was[:, 1:], axis=1) > np.linalg.norm(now[:, 1:] - 128.0, axis=1)
    return lighter | greyer


def _face_gone(old, new, area, faces):
    """True when a face whose middle was repainted no longer shows skin on its cheeks: that person was removed or
    covered. Judged on the face alone, because a loose mask also holds neighbours' unchanged skin, which outvotes it."""
    import numpy as np

    height, width = area.shape
    for x1, y1, x2, y2 in faces:
        x, y = int((x1 + x2) / 2), int((y1 + y2) / 2)
        if not (0 <= x < width and 0 <= y < height and area[y, x]):
            continue
        w, h = x2 - x1, y2 - y1
        rows = slice(max(0, int(y1 + 0.45 * h)), min(height, int(y1 + 0.75 * h)))
        cols = slice(max(0, int(x1 + 0.2 * w)), min(width, int(x2 - 0.2 * w)))
        was, now = (np.median(a[rows, cols].reshape(-1, 3), axis=0)[None] for a in (old, new))
        if _replaced(was, now)[0]:
            return True
    return False


def match_skin(original, image, region, ring, faces=(), fade=None, ignore_original_inside=False):
    """(image, shift) with the skin inside `region` brought to the colour of the skin that was there before, or
    (image, None) when there is not enough skin to compare or OpenCV is missing.

    faces = [(x1, y1, x2, y2)] in the original: skin is then recognised by those people's own complexion, which
    follows any skin tone. Without a face, or when the complexion finds too little to compare, a fixed colour range
    is used.

    fade = the 'L' mask the repaint was pasted with: the correction fades out with it. Without it the correction would
    reach pixels that are still the original and stop in a hard edge at the border of `region`.

    Only skin-coloured pixels of `image` move, so clothes and background stay as repainted. The correction follows
    the light: it is the difference between the blurred skin colour of the original and of the repaint around each
    pixel, falling back to the difference of the two medians where one side has no skin nearby. The reference is the
    original under the repainted area (the same body part in the same light); the ring around it joins only when that
    area held little skin, because the ring is often a table or a sleeve. shift is the median (L, a, b) difference."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return image, None

    complexions = []
    if faces:
        complexions = _complexions(cv2.cvtColor(np.array(original.convert("RGB")), cv2.COLOR_RGB2YCrCb), faces)

    def lab_and_skin(picture, loose=False):
        bgr = np.array(picture.convert("RGB"))[:, :, ::-1].copy()
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
        if complexions:
            near = SKIN_NEAR_REPAINT if loose else SKIN_NEAR
            skin = np.zeros(y.shape, dtype=bool)
            for middle, spread in complexions:
                distance = ((cr - middle[0]) / spread[0]) ** 2 + ((cb - middle[1]) / spread[1]) ** 2
                skin |= distance <= near**2
            skin &= (y > 15) & (cr >= SKIN_MIN_CR)
        else:
            skin = (y > 40) & (cr >= 134) & (cr <= 180) & (cb >= 80) & (cb <= 133)
            if loose:  # a repaint that came out too dark or grey falls outside the strict range, yet must be corrected
                skin = (y > 20) & (cr >= 130) & (cr <= 185) & (cb >= 72) & (cb <= 142)
        skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32), skin

    _, old, old_skin = lab_and_skin(original)
    bgr, new, new_skin = lab_and_skin(image)
    if not ignore_original_inside:
        new_skin = new_skin | (old_skin & lab_and_skin(image, loose=True)[2])
    area = np.array(region) > 127
    ring_bool = np.array(ring) > 127
    if ignore_original_inside:
        ref = old_skin & ring_bool
    else:
        ref = old_skin & area
        if ref.sum() < max(TONE_MIN_PIXELS, SKIN_REF_SHARE * area.sum()):
            ref = old_skin & (area | ring_bool)
    now = new_skin & area
    before = old_skin & area
    if not ignore_original_inside:
        # Was the skin that was here redrawn, or replaced (a removed person, the wall behind)? Tinting a replacement
        # would draw the old shape back.
        if faces and _face_gone(old, new, area, faces):
            return image, None
        if before.sum() >= TONE_MIN_PIXELS:
            was, now_ = (
                np.dstack([cv2.GaussianBlur(a[..., i], (0, 0), 3.0) for i in range(3)])[before] for a in (old, new)
            )
            if _replaced(was, now_).mean() > 0.5:
                return image, None
    if ref.sum() < TONE_MIN_PIXELS or now.sum() < TONE_MIN_PIXELS:
        if complexions:
            return match_skin(
                original, image, region, ring, fade=fade, ignore_original_inside=ignore_original_inside
            )
        return image, None
    cap = np.array(SKIN_CAP, dtype=np.float32)
    overall = np.median(old[ref], axis=0) - np.median(new[now], axis=0)
    sigma = max(6.0, float(area.sum()) ** 0.5 * 0.15)

    small = max(1, int(sigma // 4))  # a blur this wide loses nothing at a lower resolution and is far faster

    def nearby(values, weight):
        height, width = weight.shape
        size = (max(1, width // small), max(1, height // small))

        def blur(a):
            a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
            a = cv2.GaussianBlur(a, (0, 0), sigma / small)
            return cv2.resize(a, (width, height), interpolation=cv2.INTER_LINEAR)

        weight = weight.astype(np.float32)
        share = blur(weight)
        return blur(values * weight[..., None]) / np.maximum(share, 1e-6)[..., None], share

    old_low, old_share = nearby(old, ref)
    new_low, new_share = nearby(new, now)
    trust = np.clip(np.minimum(old_share, new_share) / 0.2, 0.0, 1.0)[..., None]
    shift = np.clip(trust * (old_low - new_low) + (1.0 - trust) * overall, -cap, cap)
    # soft inside the skin, nothing outside the repainted area
    weight = cv2.GaussianBlur(now.astype(np.float32), (0, 0), 2.0)
    weight = np.where(area, np.clip(weight * 1.5, 0.0, 1.0), 0.0).astype(np.float32)
    if fade is not None:
        weight *= np.array(fade.convert("L"), dtype=np.float32) / 255.0
    moved = np.clip(new + shift * weight[..., None], 0, 255).round().astype(np.uint8)
    fixed = cv2.cvtColor(moved, cv2.COLOR_LAB2BGR)
    out = np.where(weight[..., None] > 0.004, fixed, bgr)  # untouched pixels skip the colour round trip
    median = tuple(int(round(float(v))) for v in np.clip(overall, -cap, cap))
    return Image.fromarray(np.ascontiguousarray(out[:, :, ::-1])), median


def adapt(original, result, mask, grow=12, use_seamless=True, match_detail=True, faces=(),
          ignore_original_inside=False):
    """Return (image, info). original = the picture that was inpainted, result = the workflow output
    (original outside the grown mask), mask = the painted mask (white = repainted).

    With use_seamless (and OpenCV) the repainted area is Poisson-blended into the original; its edge is pulled in by
    the seam width first, so the step the workflow's own hard paste leaves at the grown mask's edge is not part of
    the area (that step is a strong gradient that would be copied along). info["tone"] is "seamless" then.
    Without OpenCV the patch only gets the skin-tone shift of tone_shift.

    faces = face boxes found in the original, passed to match_skin.

    match_detail=False keeps the patch's own fine detail: the face realism pass exists to ADD skin texture, so blurring
    the patch down to the (smooth) picture around it would undo it.

    ignore_original_inside=True is for repairing damaged/mosaic regions: the paste mask never shrinks inside `painted`
    (so zero original mosaic pixels leak back around the border), and skin/tone matching samples only from `ring`
    outside the mask."""
    original = original.convert("RGB")
    result = result.convert("RGB")
    if result.size != original.size:
        result = result.resize(original.size)
    painted = _binary(mask.resize(original.size))
    region = _grow(painted, grow + 2)  # everything the workflow may have changed
    ring = ImageChops.subtract(_grow(region, max(8, feather_for(painted))), region)
    info = {
        "sigma": 0.0,
        "feather": feather_for(painted),
        "patch_detail": None,
        "ring_detail": None,
        "tone": None,
        "skin": None,
    }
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
        if ignore_original_inside:
            inner = ImageChops.lighter(painted, inner)
        cloned = seamless(patch, original, inner)
        if cloned is not None:
            info["tone"] = "seamless"
            paste = inner.filter(ImageFilter.GaussianBlur(info["feather"] / 2))
            if ignore_original_inside:
                paste = ImageChops.lighter(painted, paste)
            blended = Image.composite(cloned, original, paste)
            # Poisson blending takes its colour from the mask edge, which can be anything: set the skin afterwards
            blended, info["skin"] = match_skin(original, blended, region, ring, faces, paste, ignore_original_inside)
            return blended, info

    soft = region.filter(ImageFilter.GaussianBlur(info["feather"] / 2))
    if ignore_original_inside:
        soft = ImageChops.lighter(painted, soft)
    blended, info["skin"] = match_skin(
        original, Image.composite(patch, original, soft), region, ring, faces, soft, ignore_original_inside
    )
    if info["skin"] is not None:
        return blended, info

    shift = tone_shift(original, result, painted, ring, ignore_original_inside=ignore_original_inside)
    if shift is not None:
        patch = _apply_shift(patch, shift)
        info["tone"] = shift

    return Image.composite(patch, original, soft), info
