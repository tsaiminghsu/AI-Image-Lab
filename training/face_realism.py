"""Give an over-smooth AI face real skin: each detected face is cut out with some room around it, re-rendered by
Z-Image Turbo at a low denoise (it renders pores, uneven tone and fine detail far better than the SDXL / Pony
pictures it is usually fixing), and pasted back through a soft face-shaped mask. Everything outside the faces stays
byte for byte.

It makes the same fictional person look photographed; it does not turn a face into a particular real person.
Identity is guarded: the new face has to score SAME_PERSON against the old one (InsightFace, the same model as
FaceID), otherwise the pass is repeated with a lower denoise, and a face that never gets there is left as it was.
The prompt goes through generate_character._build_prompt_and_negative like every other path, so the age-safety
negatives and the cfg floor apply here too.

No gradio and no ComfyUI import: the GUI hands in `detect`, `refine` and `similarity` (see run).
"""

import os

import generate_character as gc

STRENGTHS = {  # label -> first denoise tried. Measured 2026-10-21 (comfyui_client.ZIMAGE_REFINE_DENOISE): same-face
    "light": 0.25,  # similarity 0.75 at 0.2, 0.62-0.65 at 0.3 on whole pictures
    "medium": 0.35,
    "strong": 0.45,
}
DENOISE_STEP = 0.1
MIN_DENOISE = 0.15
SAME_PERSON = 0.5  # prompt_tune.SAME_PERSON: the same person usually scores 0.5 or more
MAX_FACES = 4
MIN_FACE_SIDE = 48  # px; a smaller face has too few pixels to get texture from
CROP_FACTOR = 2.2  # crop side = longest face side x this
TARGET_SIDE = 1024  # the crop is rendered at this size (multiples of 16), then scaled back
MAX_COLOR_SHIFT = 24  # per channel, 0-255; see match_color
ELLIPSE = (0.62, 0.70)  # half width / half height of the paste mask, as shares of the face box
POSITIVE = (
    "a natural close-up photograph of a person's face, real skin with visible pores, fine skin texture, subtle "
    "unevenness and tiny imperfections, natural highlights, sharp eyes, soft natural light"
)
NEGATIVE = (
    "airbrushed, plastic skin, waxy, porcelain, smooth skin, perfect skin, retouched, doll-like, cgi, 3d render, "
    "illustration, blurry, deformed face, extra eyes"
)


class FaceRealismError(gc.UsageError):
    pass


def crop_box(face_box, image_size):
    """(left, top, right, bottom) of a square around the face, kept inside the picture (shifted before it is
    shrunk); a picture smaller than the square gives the largest square that fits."""
    width, height = image_size
    x1, y1, x2, y2 = face_box
    side = int(max(x2 - x1, y2 - y1) * CROP_FACTOR)
    side = max(16, min(side, width, height))
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    left = min(max(cx - side // 2, 0), width - side)
    top = min(max(cy - side // 2, 0), height - side)
    return left, top, left + side, top + side


def render_size(side):
    """The side the crop is rendered at: TARGET_SIDE for a smaller crop (more pixels = more detail), the crop's own
    size for a bigger one, always a multiple of 16."""
    return max(16, round((TARGET_SIDE if side < TARGET_SIDE else side) / 16) * 16)


def face_mask(face_box, image_size):
    """'L' mask, white in a soft-edged ellipse a little bigger than the detected face box."""
    from PIL import Image, ImageDraw

    x1, y1, x2, y2 = face_box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rx, ry = (x2 - x1) * ELLIPSE[0], (y2 - y1) * ELLIPSE[1]
    mask = Image.new("L", image_size, 0)
    ImageDraw.Draw(mask).ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=255)
    return mask


def match_color(original, result, mask):
    """result with the face's average colour moved back to the original's, inside `mask`, through a soft edge.

    Measured on the 209-picture batch of 2026-11-01: the re-rendered faces came out 2.5 L darker and slightly more
    yellow than the originals (redness unchanged), which reads as "no colour in the face". Texture is untouched:
    only the per-channel mean moves, capped at MAX_COLOR_SHIFT."""
    from PIL import Image, ImageChops, ImageFilter, ImageStat

    binary = mask.point(lambda v: 255 if v > 127 else 0)
    if binary.getbbox() is None:
        return result
    old, new = ImageStat.Stat(original, binary).mean, ImageStat.Stat(result, binary).mean
    shift = [max(-MAX_COLOR_SHIFT, min(MAX_COLOR_SHIFT, round(o - n))) for o, n in zip(old, new, strict=True)]
    if not any(shift):
        return result
    bands = [b.point(lambda v, d=d: max(0, min(255, v + d))) for b, d in zip(result.split(), shift, strict=True)]
    soft = binary.filter(ImageFilter.GaussianBlur(max(2, (binary.getbbox()[2] - binary.getbbox()[0]) // 12)))
    return Image.composite(Image.merge("RGB", bands), result, ImageChops.darker(soft, mask.point(lambda v: 255)))


def pick_faces(faces, image_size):
    """The faces worth touching, largest first: at least MIN_FACE_SIDE px and at most MAX_FACES of them."""
    width, height = image_size
    boxes = []
    for face in faces:
        x1, y1, x2, y2 = (int(round(v)) for v in face["bbox"])
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if min(x2 - x1, y2 - y1) >= MIN_FACE_SIDE:
            boxes.append((x1, y1, x2, y2))
    boxes.sort(key=lambda b: -((b[2] - b[0]) * (b[3] - b[1])))
    return boxes[:MAX_FACES]


def prompts(tier="safe", extra_negative="", style_positive=None, style_negative=None):
    """(positive, negative) for the Z-Image pass, built by the shared assembler (safety words and style included)."""
    return gc._build_prompt_and_negative(
        POSITIVE,
        f"{NEGATIVE}, {extra_negative}".strip(", "),
        tier,
        None,
        style_positive,
        style_negative,
        "z_image_turbo",
    )


def run(
    image_path,
    out_path,
    work_dir,
    strength,
    *,
    detect,
    refine,
    similarity,
    quality=None,
    log=print,
    should_stop=lambda: False,
):
    """Fix every usable face in image_path and save the result to out_path. Returns {"path", "faces": [...]} with, per
    face, {"box", "applied", "denoise", "similarity", "note"}.

    detect(path) -> [{"bbox": (x1, y1, x2, y2)}]. refine(crop_path, stem, denoise) -> path of the re-rendered crop.
    similarity(path_a, path_b) -> face similarity, or None when no face is found in one of them.
    quality(before_path, after_path) -> None when the new face is as good as the old one, else a short reason (the
    pass is then repeated with a lower denoise like for a changed face)."""
    from PIL import Image

    import inpaint_blend

    if strength not in STRENGTHS:
        raise FaceRealismError(f"強度要是 {', '.join(STRENGTHS)} 之一，現在是 {strength!r}")
    if not os.path.isfile(image_path):
        raise FaceRealismError(f"找不到圖片：{image_path}")
    os.makedirs(work_dir, exist_ok=True)
    with Image.open(image_path) as src:
        current = src.convert("RGB")
    boxes = pick_faces(detect(image_path), current.size)
    if not boxes:
        raise FaceRealismError(f"沒有偵測到夠大的臉（至少 {MIN_FACE_SIDE} 像素）；臉太小、側臉或被遮住時抓不到")
    results = []
    for index, box in enumerate(boxes, 1):
        if should_stop():
            log("已停止")
            break
        results.append({"box": box, "applied": False, "denoise": None, "similarity": None, "note": ""})
        left, top, right, bottom = crop_box(box, current.size)
        side = render_size(right - left)
        crop_path = os.path.join(work_dir, f"face{index}_crop.png")
        current.crop((left, top, right, bottom)).resize((side, side), Image.LANCZOS).save(crop_path)
        before = os.path.join(work_dir, f"face{index}_before.png")
        current.save(before)
        denoise, best = STRENGTHS[strength], None
        while denoise >= MIN_DENOISE - 1e-9:
            log(f"臉 {index}/{len(boxes)}：denoise {denoise:.2f} 重畫中…")
            new_crop = refine(crop_path, f"face{index}_d{round(denoise * 100):02d}", denoise)
            patched = current.copy()
            with Image.open(new_crop) as refined:
                patched.paste(refined.convert("RGB").resize((right - left, bottom - top), Image.LANCZOS), (left, top))
            candidate_path = os.path.join(work_dir, f"face{index}_d{round(denoise * 100):02d}.png")
            mask = face_mask(box, current.size)
            blended, info = inpaint_blend.adapt(current, patched, mask, grow=2, match_detail=False, faces=[box])
            if info["skin"] is None:  # skin already matched: a whole-ellipse average would move it away again
                blended = match_color(current, blended, mask)
            blended.save(candidate_path)
            score = similarity(before, candidate_path)
            results[-1]["similarity"] = None if score is None else round(float(score), 3)
            log(f"  像不像原本的臉：{results[-1]['similarity']}")
            worse = quality(before, candidate_path) if quality is not None and score is not None else None
            if worse:
                log(f"  臉變差了：{worse}")
                results[-1]["note"] = worse
            if score is not None and score >= SAME_PERSON and not worse:
                results[-1]["note"] = ""
                best = (blended, denoise)
                break
            denoise = round(denoise - DENOISE_STEP, 2)
        if best is None:
            why = results[-1]["note"] or f"換臉了（像度低於 {SAME_PERSON}）"
            results[-1]["note"] = f"{why}，這張臉維持原樣"
            log(f"  臉 {index} {results[-1]['note']}")
            continue
        current, results[-1]["denoise"], results[-1]["applied"] = best[0], best[1], True
    current.save(out_path)
    return {"path": out_path, "faces": results}
