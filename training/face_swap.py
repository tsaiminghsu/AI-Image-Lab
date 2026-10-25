"""Swap the face in a picture for the face of a fictional character (inswapper_128 through InsightFace).

For the Pony pictures this tool makes: a picture comes out with the wrong face, or the user wants one character's face on
another picture. Both images must be pictures of fictional adult characters; there is no real-person use here.

What the program can and cannot know. It cannot tell a real photo from a drawn or generated one. So each of the two images
must either come from this tool (it lives under the project's own output folders: reference_candidates, outputs), or the
user ticks one declaration: the images are fictional / AI-generated adult characters, not photos of real people (the same
rule the first frame of the video flow has). Every swap writes a record next to the picture with both file names, a short
hash of each, whether they were trusted or declared, and the model, so it can be traced afterwards.

The model file (inswapper_128.onnx, ~529 MiB) is not downloaded by the program: its licence is research / non-commercial
only (like the Pony checkpoints here), so the user fetches it once (see MODEL_URL). Everything else - InsightFace
buffalo_l for finding faces, onnxruntime - is already in ComfyUI's venv, so run this with that interpreter. CPU only: a
128-pixel swap takes about a second, and the card is usually busy with a render.

No gradio here.
"""

import hashlib
import json
import os
import time

import generate_character as gc

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFYUI_DIR = os.path.join(REPO_ROOT, "ComfyUI")
INSIGHTFACE_ROOT = os.path.join(COMFYUI_DIR, "models", "insightface")
MODEL_NAME = "inswapper_128.onnx"
MODEL_PATH = os.path.join(INSIGHTFACE_ROOT, MODEL_NAME)
MODEL_URL = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
MODEL_BYTES = 554_253_681  # what the server reports for MODEL_URL; a file far smaller than this is a broken download
OUT_DIR = os.path.join(REPO_ROOT, "outputs", "face_swap")
TRUSTED_ROOTS = (
    os.path.join(REPO_ROOT, "training", "reference_candidates"),  # character anchors and every batch / single picture
    os.path.join(REPO_ROOT, "outputs"),  # stills, clips, earlier swaps
)
WHICH_CHOICES = ("largest", "all")  # or a 1-based number: the Nth face from the left
DECLARATION = "這兩張圖都是虛構／AI 生成的成人角色，不是真人照片"


def is_trusted(path):
    """True when `path` is inside one of the project's own output folders (made by this tool, not uploaded)."""
    full = os.path.normcase(os.path.abspath(path))
    return any(full.startswith(os.path.normcase(os.path.abspath(root)) + os.sep) for root in TRUSTED_ROOTS)


def check_sources(target, source, declared):
    """Raise a UsageError (Chinese, says which picture) unless each picture is the tool's own or the user declared both."""
    for label, path in (("要換臉的圖", target), ("臉的來源圖", source)):
        if not path or not os.path.isfile(path):
            raise gc.UsageError(f"找不到{label}")
    untrusted = [label for label, path in (("要換臉的圖", target), ("臉的來源圖", source)) if not is_trusted(path)]
    if untrusted and not declared:
        raise gc.UsageError(
            f"{'、'.join(untrusted)}是上傳的，不是本工具生成的：請勾選聲明「{DECLARATION}」。"
            "真人照片不能使用；程式分辨不出真人，所以這個聲明是你的責任。"
        )


def same_file(a, b):
    """True when two paths hold the same bytes (size first, then a hash)."""
    try:
        return os.path.getsize(a) == os.path.getsize(b) and _sha(a) == _sha(b)
    except OSError:
        return False


def original_if_same(shown, origin):
    """Gradio copies a picture to a cache folder before the handler sees it, so a picture the tool made would look like an
    upload. `origin` is where the GUI took it from; it is used instead of `shown` only when the bytes are really identical
    (so a picture swapped in by the user afterwards, or a path someone typed, is never trusted)."""
    if shown and origin and os.path.isfile(origin) and same_file(shown, origin):
        return origin
    return shown


def model_status(path=MODEL_PATH):
    """(ok, message): whether the swap model is there and looks complete; the message says how to get it when it is not."""
    if not os.path.isfile(path):
        return False, (
            f"還沒有換臉模型 {MODEL_NAME}（約 529 MiB）。授權只限非商用研究，所以程式不會自己下載；"
            f"請自己下載到 {path}：\n{MODEL_URL}"
        )
    if os.path.getsize(path) < MODEL_BYTES * 0.98:
        return False, f"{MODEL_NAME} 只有 {os.path.getsize(path):,} bytes，應該約 {MODEL_BYTES:,}：下載沒完成，請重新下載。"
    return True, "換臉模型就緒"


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _read_bgr(path):
    import cv2
    import numpy as np

    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)  # imread cannot open non-ASCII paths
    if img is None:
        raise gc.UsageError(f"讀不了這張圖：{os.path.basename(path)}")
    return img


def _write_png(path, img):
    import cv2

    ok, data = cv2.imencode(".png", img)
    if not ok:
        raise gc.UsageError("存不了結果圖")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data.tofile(path)


_analyser = None
_swapper = None


def _default_analyser():
    global _analyser
    if _analyser is None:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(name="buffalo_l", root=INSIGHTFACE_ROOT, providers=["CPUExecutionProvider"],
                           allowed_modules=["detection", "recognition"])  # fmt: skip
        app.prepare(ctx_id=-1, det_size=(640, 640))
        _analyser = app
    return _analyser


def _default_swapper():
    global _swapper
    if _swapper is None:
        from insightface.model_zoo import get_model

        _swapper = get_model(MODEL_PATH, providers=["CPUExecutionProvider"])
    return _swapper


def _faces(analyser, img):
    """The faces in `img`. When none is found at the normal detection size, look once more at a larger one: a face that is
    a small part of a full-body picture is missed otherwise."""
    faces = analyser.get(img)
    if not faces and hasattr(analyser, "prepare"):
        analyser.prepare(ctx_id=-1, det_size=(1280, 1280))
        try:
            faces = analyser.get(img)
        finally:
            analyser.prepare(ctx_id=-1, det_size=(640, 640))
    return faces


def _area(face):
    x1, y1, x2, y2 = face.bbox
    return (x2 - x1) * (y2 - y1)


def pick_faces(faces, which="largest"):
    """The faces of the target to swap: the largest, all of them, or the Nth from the left (1-based)."""
    if not faces:
        return []
    if which == "all":
        return sorted(faces, key=lambda f: f.bbox[0])
    if which == "largest":
        return [max(faces, key=_area)]
    try:
        index = int(which)
    except (TypeError, ValueError):
        raise gc.UsageError(f"換哪張臉要是 largest、all 或一個數字，不是 {which!r}") from None
    left_to_right = sorted(faces, key=lambda f: f.bbox[0])
    if not 1 <= index <= len(left_to_right):
        raise gc.UsageError(f"圖裡只有 {len(left_to_right)} 張臉，沒有第 {index} 張（由左到右數）")
    return [left_to_right[index - 1]]


def _similarity(a, b):
    """Cosine similarity of two embeddings (plain Python: 512 numbers, and no numpy needed to test it)."""
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    norm = (sum(float(x) ** 2 for x in a) * sum(float(y) ** 2 for y in b)) ** 0.5
    return dot / norm


def similarity_between(picture, source, *, analyser=None, read=_read_bgr):
    """Cosine similarity between the largest face of `picture` and the largest face of `source` (None when either has
    no face). Used after a repaint, which changes the face a little: the number must describe the picture that is shown."""
    analyser = analyser or _default_analyser()
    a, b = _faces(analyser, read(picture)), _faces(analyser, read(source))
    if not a or not b:
        return None
    return round(_similarity(max(a, key=_area).normed_embedding, max(b, key=_area).normed_embedding), 3)


def swap(
    target,
    source,
    out_path=None,
    *,
    which="largest",
    declared=False,
    analyser=None,
    swapper=None,
    read=_read_bgr,
    write=_write_png,
    model_ok=None,
    now=None,
):
    """Put the face of `source` on the chosen face(s) of `target` and save the picture. Returns {"output", "record",
    "faces_swapped", "similarity", "faces_in_target"}. `similarity` is the cosine between the source face and the swapped
    face found again in the result (the same measure face_similarity.py uses: same person usually >= 0.5)."""
    check_sources(target, source, declared)
    ok, message = model_status() if model_ok is None else model_ok
    if not ok:
        raise gc.UsageError(message)
    analyser = analyser or _default_analyser()
    source_img, target_img = read(source), read(target)
    source_faces = _faces(analyser, source_img)
    if not source_faces:
        raise gc.UsageError("臉的來源圖裡找不到臉：換一張臉清楚、正面的圖")
    source_face = max(source_faces, key=_area)
    target_faces = _faces(analyser, target_img)
    chosen = pick_faces(target_faces, which)
    if not chosen:
        raise gc.UsageError("要換臉的圖裡找不到臉")
    swapper = swapper or _default_swapper()
    result = target_img.copy()
    for face in chosen:
        result = swapper.get(result, face, source_face, paste_back=True)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    out_path = out_path or os.path.join(OUT_DIR, f"swap_{stamp}_{_sha(target)[:6]}_{_sha(source)[:6]}.png")
    write(out_path, result)
    again = _faces(analyser, result)
    similarity = None
    if again:
        # the swapped face is the one found again nearest to where a chosen face was
        cx, cy = ((chosen[0].bbox[0] + chosen[0].bbox[2]) / 2, (chosen[0].bbox[1] + chosen[0].bbox[3]) / 2)
        near = min(again, key=lambda f: (((f.bbox[0] + f.bbox[2]) / 2 - cx) ** 2 + ((f.bbox[1] + f.bbox[3]) / 2 - cy) ** 2))
        similarity = round(_similarity(near.normed_embedding, source_face.normed_embedding), 3)
    record = os.path.splitext(out_path)[0] + ".json"
    info = {
        "output": out_path,
        "target": os.path.abspath(target),
        "source": os.path.abspath(source),
        "target_sha256_16": _sha(target),
        "source_sha256_16": _sha(source),
        "target_trusted": is_trusted(target),
        "source_trusted": is_trusted(source),
        "declared_fictional_adults": bool(declared),
        "faces_in_target": len(target_faces),
        "faces_swapped": len(chosen),
        "which": which,
        "similarity": similarity,
        "model": MODEL_NAME,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now)),
    }
    os.makedirs(os.path.dirname(record), exist_ok=True)
    with open(record, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    return {"output": out_path, "record": record, "faces_swapped": len(chosen), "similarity": similarity,
            "faces_in_target": len(target_faces)}  # fmt: skip
