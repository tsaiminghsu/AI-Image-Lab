"""Restore an old or poor quality picture: remove scratches and dust (restore_scratch.py, only when asked), brighten
an underexposed one, bring back faded colour, upscale it, and sharpen the faces. A black and white picture stays black and white, and a face too small in the original is left alone.

The order is scratches -> exposure -> colour -> upscale (EDSR x4, in tiles, CPU) -> face restorer (face_restore.py: GFPGAN or
CodeFormer). The
original is never written over. Measured 2026-11-28 with restore_bench --old: a picture that is merely small is best
left to EDSR alone (a face restorer moved the face away from the original), an old damaged one looks clearly better
with a face restorer at a small cost in likeness. Restored detail is the model's guess, not what was there.

    ComfyUI\\.venv\\Scripts\\python.exe training\\restore_photo.py photo.jpg --scale 2 --color auto --face gfpgan
    ComfyUI\\.venv\\Scripts\\python.exe training\\restore_photo.py C:\\old_photos --face none

numpy / cv2 are imported inside the functions that need them. No gradio.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import face_restore  # noqa: E402
import generate_character as gc  # noqa: E402
import opencv_enhance as cv  # noqa: E402
import restore_scratch  # noqa: E402

OUT_ROOT = os.path.join(cv.REPO_ROOT, "outputs", "restored")
EDSR = os.path.join(cv.REPO_ROOT, "models", "superres", "EDSR_x4.pb")
COLOR = {"off": 0.0, "auto": 0.7, "strong": 1.0}  # how much of the full level correction is applied
SCALES = (1, 2, 4)
CLIP_PERCENT = 0.5  # this share of the darkest and of the brightest pixels may clip
MAX_GAIN = 1.8  # a channel's range is never stretched more than this
FADED_BLACK = 20  # "auto" acts only when even the darkest pixels are lighter than this: a faded picture has lost black
# Black and white: even the most colourful 1 % of pixels stay under this Lab chroma (a grey JPEG reaches about 6).
# Not the mean: a grey scene with one red umbrella is a colour picture.
MONO_CHROMA = 8.0
# Underexposed: nothing in the picture is brighter than DARK_WHITE (99.5th percentile of the grey levels). Checked
# 2026-11-28 on 261 of our own pictures: none of them is that dim, all of them are after multiplying by 0.35.
DARK_WHITE = 120
BRIGHT_TARGET = 235.0
MAX_EXPOSURE_GAIN = 3.0
EXPOSURES = ("off", "auto")
SCRATCHES = ("off", *restore_scratch.LEVELS)
# A face narrower than this in the picture as it arrived is not restored. Measured on the hard cases (restore bench,
# 2026-11-28): under 48 px the restorer cost 0.06-0.09 of the likeness to the original person, above it 0.01-0.03.
MIN_FACE_PX = 48
MAX_UPSCALE_SIDE = 1280  # EDSR on a bigger picture takes many minutes on the CPU, and it is not short of pixels
TILE, TILE_PAD = 192, 16
EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def is_mono(image):
    """True for a black and white picture (a sepia print has colour and is not one)."""
    cv2, np = cv._libs()
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.percentile(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), 99)) < MONO_CHROMA


def to_gray(image):
    cv2, _ = cv._libs()
    return cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def brighten(image):
    """(picture, gain): an underexposed picture scaled up (exposure is a multiplication, so this undoes it; noise is
    scaled with it). A picture with any real highlight comes back unchanged with gain 1."""
    cv2, np = cv._libs()
    white = float(np.percentile(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 100 - CLIP_PERCENT))
    if white >= DARK_WHITE:
        return image, 1.0
    gain = min(BRIGHT_TARGET / max(white, 1.0), MAX_EXPOSURE_GAIN)
    return np.clip(image.astype(np.float32) * gain, 0, 255).round().astype(np.uint8), gain


def _levels(channel, np):
    low, high = np.percentile(channel, (CLIP_PERCENT, 100 - CLIP_PERCENT))
    if high - low < 32:  # a nearly flat channel carries no black and white point
        return channel
    gain = min(255.0 / (high - low), MAX_GAIN)
    span = (high - low) * gain
    start = min(max((low + high - span) / 2, 0.0), 255.0 - span)  # stay around the old brightness
    return (channel - low) * gain + start


def correct_color(image, strength):
    """BGR uint8 -> BGR uint8. Each colour channel gets its own black and white point back, which removes the cast and
    the flatness of a faded print; a black and white picture only has its lightness stretched, so it stays neutral.
    strength 0..1 blends with the input. A warm scene (a sunset) is also pulled toward neutral: lower the strength."""
    cv2, np = cv._libs()
    if strength <= 0:
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    source = image.astype(np.float32)
    if is_mono(image):
        light = np.clip(_levels(lab[..., 0], np), 0, 255)
        fixed = cv2.cvtColor(np.dstack([light, lab[..., 1], lab[..., 2]]).round().astype(np.uint8), cv2.COLOR_LAB2BGR)
        fixed = fixed.astype(np.float32)
    else:
        fixed = np.dstack([_levels(source[..., i], np) for i in range(3)])
    return np.clip(source + (fixed - source) * min(float(strength), 1.0), 0, 255).round().astype(np.uint8)


def is_faded(image):
    """True when the picture has no real black left. Correcting a healthy picture moves its colours away from what
    they were (measured 2026-11-28: colour error 4.4 -> 7.7 on undamaged ones), so "auto" leaves those alone."""
    cv2, np = cv._libs()
    return float(np.percentile(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), CLIP_PERCENT)) > FADED_BLACK


def edsr_x4():
    """image -> image four times the size, or None when the model file is missing."""
    cv2, np = cv._libs()
    if not os.path.isfile(EDSR):
        return None
    net = cv2.dnn_superres.DnnSuperResImpl_create()
    net.readModel(EDSR)
    net.setModel("edsr", 4)
    return net.upsample


def tiled(up, image, factor=4, log=lambda m: None):
    """Run `up` over overlapping tiles so a large picture does not exhaust memory."""
    _, np = cv._libs()
    height, width = image.shape[:2]
    out = np.zeros((height * factor, width * factor, 3), np.uint8)
    tops, lefts = range(0, height, TILE), range(0, width, TILE)
    for n, top in enumerate(tops, 1):
        for left in lefts:
            y0, x0 = max(0, top - TILE_PAD), max(0, left - TILE_PAD)
            piece = up(image[y0 : min(height, top + TILE + TILE_PAD), x0 : min(width, left + TILE + TILE_PAD)])
            h, w = min(TILE, height - top) * factor, min(TILE, width - left) * factor
            oy, ox = (top - y0) * factor, (left - x0) * factor
            out[top * factor : top * factor + h, left * factor : left * factor + w] = piece[oy : oy + h, ox : ox + w]
        log(f"放大中：{n}/{len(tops)} 列")
    return out


def _detect(image):
    import face_similarity as fs

    return [f for f in fs._get_app().get(image) if f.det_score >= 0.5]


def restore(
    image,
    *,
    scale=2,
    color="auto",
    face="gfpgan",
    face_strength=0.7,
    exposure="auto",
    min_face=MIN_FACE_PX,
    scratches="off",
    scratch_mask=None,
    upscaler=None,
    detect=None,
    log=print,
):
    """BGR uint8 picture -> (restored picture, [notes in Chinese]).

    scratches: "off" or a detection level; scratch_mask (white = repair, same picture) replaces the detection."""
    cv2, _ = cv._libs()
    if scale not in SCALES:
        raise gc.UsageError(f"放大倍率要是 {SCALES} 之一，現在是 {scale!r}")
    if color not in COLOR:
        raise gc.UsageError(f"色彩修正要是 {', '.join(COLOR)} 之一，現在是 {color!r}")
    if face != "none" and face not in face_restore.MODELS:
        raise gc.UsageError(f"臉部修復要是 none、{'、'.join(face_restore.MODELS)} 之一，現在是 {face!r}")
    if exposure not in EXPOSURES:
        raise gc.UsageError(f"亮度修正要是 {'、'.join(EXPOSURES)} 之一，現在是 {exposure!r}")
    if scratches not in SCRATCHES:
        raise gc.UsageError(f"刮痕去除要是 {'、'.join(SCRATCHES)} 之一，現在是 {scratches!r}")
    notes = []
    out = image
    if scratch_mask is not None or scratches != "off":  # first: later steps would enlarge and brighten the damage
        level = "normal" if scratches == "off" else scratches
        out, _, note = restore_scratch.remove(out, level, mask=scratch_mask)
        notes.append(note)
    mono = is_mono(brighten(out)[0])  # judged in good light: a very dark colour picture has next to no chroma
    if exposure == "auto":
        out, gain = brighten(out)
        if gain > 1:
            notes.append(f"亮度修正：偵測到曝光不足，提亮 {gain:.1f} 倍（雜訊也會一起變亮）")
    if color == "auto" and not is_faded(out):
        notes.append("色彩修正：這張看起來沒有褪色，沒有改顏色（要硬改請選「強」）")
    elif COLOR[color]:
        out = correct_color(out, COLOR[color])
        notes.append(f"色彩修正：{'強' if color == 'strong' else '自動（偵測到褪色）'}")
    if scale > 1:
        height, width = out.shape[:2]
        up = None if max(height, width) > MAX_UPSCALE_SIDE else upscaler or edsr_x4()
        if up is None:
            why = f"長邊超過 {MAX_UPSCALE_SIDE} 像素" if max(height, width) > MAX_UPSCALE_SIDE else "找不到 EDSR 模型"
            notes.append(f"沒有放大：{why}")
        else:
            big = tiled(up, out, log=log)
            size = (width * scale, height * scale)
            out = big if scale == 4 else cv2.resize(big, size, interpolation=cv2.INTER_AREA)
            notes.append(f"放大 {scale} 倍：{width}×{height} → {size[0]}×{size[1]}")
    if face != "none":
        found = (detect or _detect)(out)
        grown = out.shape[1] / image.shape[1]  # how much bigger a face is now than in the picture as it arrived
        faces = [f for f in found if (f.bbox[2] - f.bbox[0]) / grown >= min_face]
        if len(faces) < len(found):
            notes.append(
                f"{len(found) - len(faces)} 張臉在原圖裡寬度不到 {min_face} 像素，沒有做臉部修復（修了反而容易變成別人）"
            )
        if not found:
            notes.append("沒有偵測到臉，臉部修復略過")
        elif faces:
            out = face_restore.restore_faces(out, faces, face, face_strength)
            notes.append(f"臉部修復：{face_restore.MODELS[face]['label']}，{len(faces)} 張臉，強度 {face_strength:g}")
    if mono:
        out = to_gray(out)  # the face restorers tint lips and eyes
        notes.append("黑白照片：結果維持黑白")
    return out, notes


def mask_path_for(target):
    return os.path.splitext(target)[0] + "_mask.png"


def restore_file(path, out_dir, *, scratch_mask_path=None, **options):
    """Restore one picture into out_dir (a new file, never the input). Returns (saved path, notes). When scratches are
    removed, the mask of what was repaired is saved next to it as <name>_mask.png."""
    if not os.path.isfile(path):
        raise gc.UsageError(f"找不到圖片：{path}")
    try:
        image = cv.read(path)
    except ValueError as exc:
        raise gc.UsageError(f"讀不到這張圖：{os.path.basename(path)}") from exc
    mask = None
    if scratch_mask_path:
        try:
            mask = cv.read(scratch_mask_path)
        except (OSError, ValueError) as exc:
            raise gc.UsageError(f"讀不到修補遮罩：{os.path.basename(scratch_mask_path)}") from exc
    elif options.get("scratches", "off") in restore_scratch.LEVELS:
        mask_used = restore_scratch.detect(image, options["scratches"])
    result, notes = restore(image, scratch_mask=mask, **options)
    stem = os.path.splitext(os.path.basename(path))[0]
    target, n = os.path.join(out_dir, f"{stem}_restored.png"), 1
    while os.path.exists(target):
        n += 1
        target = os.path.join(out_dir, f"{stem}_restored_{n}.png")
    cv.write(target, result)
    if mask is not None or options.get("scratches", "off") != "off":
        cv.write(mask_path_for(target), mask if mask is not None else mask_used)
    return target, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", help="a picture, or a folder of pictures")
    ap.add_argument("--scale", type=int, choices=SCALES, default=2)
    ap.add_argument("--color", choices=list(COLOR), default="auto")
    ap.add_argument("--face", choices=["none", *face_restore.MODELS], default="gfpgan")
    ap.add_argument("--face-strength", type=float, default=0.7)
    ap.add_argument("--exposure", choices=list(EXPOSURES), default="auto")
    ap.add_argument("--min-face", type=int, default=MIN_FACE_PX, help="0 restores every face, however small")
    ap.add_argument("--scratches", choices=list(SCRATCHES), default="off", help="find and fill scratches and dust")
    ap.add_argument("--scratch-mask", default=None, help="repair exactly the white area of this picture instead")
    ap.add_argument("--out", default=None, help="output folder (default: a new one under outputs/restored)")
    args = ap.parse_args(argv)
    if os.path.isdir(args.input):
        paths = sorted(os.path.join(args.input, f) for f in os.listdir(args.input) if f.lower().endswith(EXTS))
    else:
        paths = [args.input]
    if not paths:
        raise gc.UsageError(f"資料夾裡沒有圖片：{args.input}")
    out_dir = args.out or os.path.join(OUT_ROOT, time.strftime("%Y%m%d_%H%M%S"))
    for i, path in enumerate(paths, 1):
        target, notes = restore_file(
            path,
            out_dir,
            scale=args.scale,
            color=args.color,
            face=args.face,
            face_strength=args.face_strength,
            exposure=args.exposure,
            min_face=args.min_face,
            scratches=args.scratches,
            scratch_mask_path=args.scratch_mask,
        )
        print(f"[{i}/{len(paths)}] {target}\n  " + "\n  ".join(notes), flush=True)


if __name__ == "__main__":
    try:
        main()
    except gc.UsageError as exc:
        raise SystemExit(str(exc)) from exc
