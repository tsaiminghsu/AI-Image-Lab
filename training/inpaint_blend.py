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


def adapt(original, result, mask, grow=12):
    """Return (image, info). original = the picture that was inpainted, result = the workflow output
    (original outside the grown mask), mask = the painted mask (white = repainted)."""
    original = original.convert("RGB")
    result = result.convert("RGB")
    if result.size != original.size:
        result = result.resize(original.size)
    painted = _binary(mask.resize(original.size))
    region = _grow(painted, grow + 2)  # everything the workflow may have changed
    ring = ImageChops.subtract(_grow(region, max(8, feather_for(painted))), region)
    info = {"sigma": 0.0, "feather": feather_for(painted), "patch_detail": None, "ring_detail": None}
    if ring.getbbox() is None or region.getbbox() is None:
        return result, info
    ring_detail, patch_detail = detail(original, ring), detail(result, painted)
    info["ring_detail"], info["patch_detail"] = round(ring_detail, 2), round(patch_detail, 2)

    patch = result
    if ring_detail > 0 and patch_detail > ring_detail * SHARPER_BY:
        best, best_gap, sigma = result, abs(patch_detail - ring_detail), SIGMA_STEP
        while sigma <= MAX_SIGMA + 1e-9:
            candidate = result.filter(ImageFilter.GaussianBlur(sigma))
            gap = abs(detail(candidate, painted) - ring_detail)
            if gap < best_gap:
                best, best_gap, info["sigma"] = candidate, gap, sigma
            sigma += SIGMA_STEP
        patch = best

    soft = region.filter(ImageFilter.GaussianBlur(info["feather"] / 2))
    return Image.composite(patch, original, soft), info
