"""Repairs applied to a picture after the face was swapped (see face_swap.swap).

inswapper swaps the face at 128 pixels and pastes it back, which leaves three kinds of damage (seen on the project's own
pictures, 2026-10-25):

- the skin of the new face has another colour than the neck and shoulders (a yellow-orange patch) -> match the colour of the
  swapped face to the original face's skin (LAB mean / spread, inside the face outline);
- an open mouth is bent: the new features are forced into the target's wide-open mouth, and teeth, tongue and anything in
  the mouth turn into a dark hole -> put the INSIDE of the original mouth back (feathered) and keep the swapped lips;
- closed or squinting eyes come out half open, so the expression no longer matches the picture -> put the ORIGINAL eyes back.

Anything put back is not swapped, so the identity gets weaker. Measured with one source on three open-mouth, closed-eye
pictures (similarity to the source, 0.79 without any repair): colour match costs nothing (0.79-0.80); the inside of the mouth
costs 0.02-0.05; the eyes at the size used here 0.05-0.07; the whole mouth 0.13-0.2 and a big eye area 0.11-0.2, which is why
those are not the defaults. "auto" decides from the target face: the mouth inside is put back when the mouth opening is
>= MOUTH_OPEN_AUTO (the same 0.12 as the advice: open mouths measure 0.125-0.185, the project's character anchors 0.017), the
eyes when their openness is <= EYES_CLOSED_AUTO (closed eyes measured 0.21-0.25, open-eyed source faces 0.38-0.43, the median
of the project's pictures 0.29). The user can also force each one: keep the whole mouth, keep the eyes always, or do nothing.

The decisions are plain Python; the pixel work needs cv2 and numpy (ComfyUI's venv has them), imported when it runs.
"""

import math

AUTO, KEEP, SWAP = "auto", "keep", "swap"
MODES = (AUTO, KEEP, SWAP)
MOUTH_NONE, MOUTH_INSIDE, MOUTH_WHOLE = "none", "inside", "whole"
INSIDE_GROW, INSIDE_FEATHER = 0.10, 0.06  # around the inner lips (landmarks 60-67)
WHOLE_GROW, WHOLE_FEATHER = 0.12, 0.07  # around the outer lips (48-59)
EYE_GROW, EYE_FEATHER = 0.15, 0.10
MOUTH_OPEN_AUTO = 0.12
EYES_CLOSED_AUTO = 0.26
DEFAULT_OPTIONS = {"color": True, "mouth": AUTO, "eyes": AUTO}

# 68-point layout: jaw + brows 0-26, right eye 36-41, left eye 42-47, outer lips 48-59
FACE_POINTS = range(0, 27)
EYE_STARTS = (36, 42)
MOUTH_POINTS = range(48, 60)
INNER_MOUTH_POINTS = range(60, 68)


def eye_openness(landmarks_68, landmarks_106):
    """How open the eyes are: the vertical spread of the 106-point landmarks that sit on each eye (found by the 68-point eye
    corners), divided by the eye's width, averaged over both eyes; None when the eyes could not be located. The 68-point 3D
    landmarks cannot be used for this alone: their eyelids are too coarse to tell open from closed."""
    values = []
    for start in EYE_STARTS:
        eye = [(float(landmarks_68[start + i][0]), float(landmarks_68[start + i][1])) for i in range(6)]
        cx, cy = sum(p[0] for p in eye) / 6, sum(p[1] for p in eye) / 6
        width = math.hypot(eye[0][0] - eye[3][0], eye[0][1] - eye[3][1])
        if width <= 0:
            continue
        near = [
            float(p[1])
            for p in landmarks_106
            if math.hypot(float(p[0]) - cx, float(p[1]) - cy) < 0.42 * width and abs(float(p[1]) - cy) < 0.45 * width
        ]
        if len(near) >= 4:
            values.append((max(near) - min(near)) / width)
    return round(sum(values) / len(values), 3) if values else None


def decide(mode, measure, auto_when):
    """True when the original part is to be kept. KEEP / SWAP are the user's word; AUTO asks `auto_when(measure)` (and keeps
    nothing when the measure is unknown)."""
    if mode == KEEP:
        return True
    if mode == SWAP or measure is None:
        return False
    if mode != AUTO:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return bool(auto_when(measure))


def plan(options, mouth_open, eye_open):
    """What to do for one face: {"color": bool, "mouth": "none" | "inside" | "whole", "eyes": bool, "notes": [text]} from the
    user's options and the face's measures. `notes` say, in Chinese, what is applied and why (they go to the log and the
    result note). Mouth: KEEP puts the whole original mouth back, AUTO only its inside and only when it is open."""
    options = {**DEFAULT_OPTIONS, **(options or {})}
    if options["mouth"] == KEEP:
        mouth = MOUTH_WHOLE
    else:
        mouth = MOUTH_INSIDE if decide(options["mouth"], mouth_open, lambda v: v >= MOUTH_OPEN_AUTO) else MOUTH_NONE
    keep_eyes = decide(options["eyes"], eye_open, lambda v: v <= EYES_CLOSED_AUTO)
    notes = []
    if options["color"]:
        notes.append("膚色校正")
    if mouth == MOUTH_INSIDE:
        notes.append(f"嘴裡面換回原圖（嘴張開度 {mouth_open}）")
    elif mouth == MOUTH_WHOLE:
        notes.append("整個嘴換回原圖（你指定）")
    if keep_eyes:
        why = f"眼睛張開度 {eye_open}" if options["eyes"] == AUTO else "你指定"
        notes.append(f"眼睛換回原圖（{why}）")
    return {"color": bool(options["color"]), "mouth": mouth, "eyes": keep_eyes, "notes": notes}


# --- the pixel work (cv2 + numpy) ---------------------------------------------------------------------------------------


def _odd(n):
    n = max(3, int(n))
    return n if n % 2 else n + 1


def _hull_mask(shape, points, grow=0.0, feather=0.0):
    """A soft 0..1 mask of the convex hull of `points` (grown or shrunk by `grow` x the points' width, blurred by
    `feather` x that width)."""
    import cv2
    import numpy as np

    pts = np.asarray(points, dtype=np.float32)[:, :2]
    mask = np.zeros(shape[:2], np.float32)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts.astype(np.int32)), 1.0)
    width = max(1.0, float(pts[:, 0].max() - pts[:, 0].min()))
    if grow:
        size = _odd(width * abs(grow) * 2)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.dilate(mask, kernel) if grow > 0 else cv2.erode(mask, kernel)
    if feather:
        mask = cv2.GaussianBlur(mask, (0, 0), width * feather)
    return np.clip(mask, 0.0, 1.0)


def match_skin_color(original, swapped, landmarks, strength=0.85):
    """`swapped` with the colour of its face skin moved toward the original face's skin (mean and spread per LAB channel,
    measured on the face outline without the eyes and mouth), blended in inside a feathered face outline."""
    import cv2
    import numpy as np

    face = _hull_mask(original.shape, [landmarks[i] for i in FACE_POINTS], grow=-0.02)
    skip = np.maximum(
        _hull_mask(original.shape, [landmarks[i] for i in MOUTH_POINTS], grow=0.25),
        _hull_mask(original.shape, [landmarks[i] for i in range(36, 48)], grow=0.35),
    )
    skin = (face > 0.9) & (skip < 0.1)
    if skin.sum() < 200:  # too little skin to measure: leave the picture alone
        return swapped
    before = cv2.cvtColor(original, cv2.COLOR_BGR2LAB).astype(np.float32)
    after = cv2.cvtColor(swapped, cv2.COLOR_BGR2LAB).astype(np.float32)
    fixed = after.copy()
    for c in range(3):
        mean_o, spread_o = before[..., c][skin].mean(), before[..., c][skin].std() + 1e-6
        mean_s, spread_s = after[..., c][skin].mean(), after[..., c][skin].std() + 1e-6
        fixed[..., c] = after[..., c] * (1 - strength) + ((after[..., c] - mean_s) / spread_s * spread_o + mean_o) * strength
    fixed = cv2.cvtColor(np.clip(fixed, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    mask = _hull_mask(original.shape, [landmarks[i] for i in FACE_POINTS], feather=0.05)[..., None]
    return (swapped.astype(np.float32) * (1 - mask) + fixed * mask).astype(np.uint8)


def restore_region(original, swapped, points, grow, feather):
    """`swapped` with the area around `points` taken back from `original`, with a soft edge."""
    import numpy as np

    mask = _hull_mask(original.shape, points, grow=grow, feather=feather)[..., None]
    return (swapped.astype(np.float32) * (1 - mask) + original.astype(np.float32) * mask).astype(np.uint8)


def apply(original, swapped, landmarks, the_plan):
    """Run `the_plan` (from plan()) for one face of `original` whose 68-point landmarks are `landmarks`."""
    result = swapped
    if the_plan["color"]:
        result = match_skin_color(original, result, landmarks)
    if the_plan["mouth"] == MOUTH_INSIDE:
        result = restore_region(original, result, [landmarks[i] for i in INNER_MOUTH_POINTS], INSIDE_GROW, INSIDE_FEATHER)
    elif the_plan["mouth"] == MOUTH_WHOLE:
        result = restore_region(original, result, [landmarks[i] for i in MOUTH_POINTS], WHOLE_GROW, WHOLE_FEATHER)
    if the_plan["eyes"]:
        for start in EYE_STARTS:
            result = restore_region(original, result, [landmarks[start + i] for i in range(6)], EYE_GROW, EYE_FEATHER)
    return result
