"""Find scratches and dust on a scanned or old picture and fill them from their surroundings (OpenCV only, CPU).

A defect is something thin that stands out sharply from what is around it, and is either long and straight-ish (a
scratch) or a tiny isolated speck (dust). That description also fits some real things - a wire, a single bright hair, a
glint - so the step is off unless asked for, the mask can be looked at, and a picture where it would cover more than
MAX_SHARE is left alone. A mask painted by hand (white = repair) is more reliable than the automatic one.

numpy / cv2 are imported inside the functions that need them. No gradio.
"""

import generate_character as gc
import opencv_enhance as cv

# level -> how far (grey levels) a pixel has to stand out from the median of its neighbourhood
LEVELS = {"light": 55, "normal": 40, "strong": 28}
# Damage is close to paper white or to black, and without colour; a bright flower or a red wire is not a scratch.
BRIGHT_FROM, DARK_UP_TO, MAX_COLOUR = 190, 65, 45
MAX_SHARE = 0.04  # more than this of the picture marked = the picture's own texture, not damage
MIN_LINE_SHARE = 0.07  # a scratch is at least this share of the long side long
MIN_LINE_PX = 20
MAX_LINE_WIDTH = 6.0  # px, mean width of the component
DUST_EXTRA = 20  # dust has to stand out this much more than a scratch: it has no shape to vouch for it
DUST_RING = 12.0  # ... and sit on a plain patch: grey-level spread of the pixels around it


def detect(image, level="normal"):
    """'255 = damaged' mask (uint8, picture size) of the scratches and dust in a BGR picture."""
    cv2, np = cv._libs()
    if level not in LEVELS:
        raise gc.UsageError(f"刮痕偵測強度要是 {', '.join(LEVELS)} 之一，現在是 {level!r}")
    threshold = LEVELS[level]
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = grey.shape
    side = max(height, width)
    window = max(7, int(side / 70) | 1)  # well over twice the width of a scratch, odd
    near = cv2.medianBlur(grey, window)
    off = grey.astype(np.int16) - near
    mask = np.zeros(grey.shape, np.uint8)
    speck = max(20, int((side / 250) ** 2))  # largest dust area in pixels
    long_enough = max(MIN_LINE_PX, MIN_LINE_SHARE * side)
    colour = image.max(axis=2).astype(np.int16) - image.min(axis=2)
    for sign, extreme in ((1, grey >= BRIGHT_FROM), (-1, grey <= DARK_UP_TO)):  # lighter than around, then darker
        hit = ((off * sign > threshold) & extreme & (colour <= MAX_COLOUR)).astype(np.uint8)
        hit = cv2.morphologyEx(hit, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # join a scratch broken by noise
        count, labels, stats, _ = cv2.connectedComponentsWithStats(hit, 8)
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            piece = labels[y : y + h, x : x + w] == i
            if max(w, h) >= long_enough:
                ys, xs = np.nonzero(piece)
                _, (a, b), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
                length = max(a, b, 1.0)
                if area / length <= MAX_LINE_WIDTH and length / (min(a, b) + 1.0) >= 4:
                    mask[y : y + h, x : x + w][piece] = 255
            elif 2 <= area <= speck and max(w, h) <= 3 * min(w, h):
                if np.mean(off[y : y + h, x : x + w][piece] * sign) < threshold + DUST_EXTRA:
                    continue
                pad = 5
                y0, x0 = max(0, y - pad), max(0, x - pad)
                around = near[y0 : y + h + pad, x0 : x + w + pad]
                if float(around.std()) <= DUST_RING:
                    mask[y : y + h, x : x + w][piece] = 255
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def fill(image, mask):
    """The picture with the white pixels of mask filled in from around them."""
    cv2, _ = cv._libs()
    return cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)


def remove(image, level="normal", mask=None):
    """(picture, mask used, note in Chinese). mask given = repair exactly that (level ignored)."""
    cv2, np = cv._libs()
    painted = mask is not None
    if painted:
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    else:
        mask = detect(image, level)
    share = float((mask > 0).mean())
    if share == 0:
        return image, mask, "刮痕去除：沒有找到刮痕或灰塵" if not painted else "刮痕去除：遮罩是空的"
    if share > MAX_SHARE:
        why = "遮罩太大" if painted else "多半是畫面本身的紋理，不是破損"
        return image, mask, f"刮痕去除：標到 {share:.1%} 的畫面（上限 {MAX_SHARE:.0%}），{why}，沒有修"
    kind = "手動遮罩" if painted else "自動偵測"
    return fill(image, mask), mask, f"刮痕去除（{kind}）：修補了 {share:.2%} 的畫面"
