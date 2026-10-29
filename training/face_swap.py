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
import shutil
import tempfile
import time

import face_enact
import face_restore
import face_swap_fix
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


def choose_source(mode, anchor, upload):
    """(path, "anchor" | "upload") of the face to use, or (None, None). `mode` says which one the user means, but a picture
    that was really put in is never ignored: with the mode still on "anchor" and nothing chosen there, an uploaded picture is
    used (and the other way round). Uploading a picture and forgetting to flip the option used to end in a message about
    choosing a character."""
    order = (("anchor", anchor), ("upload", upload)) if mode == "anchor" else (("upload", upload), ("anchor", anchor))
    for name, path in order:
        if path:
            return path, name
    return None, None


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
    if not faces and hasattr(img, "shape"):
        faces = _faces_padded(analyser, img)
    return faces


def _faces_padded(analyser, img):
    """An extreme close-up (the face fills the frame) is missed by the detector, which expects some margin: look again on a copy
    with half the picture added on every side, and move the faces back into the coordinates of `img`."""
    import cv2
    import numpy as np

    pad = max(img.shape[:2]) // 2
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    found = analyser.get(big)
    for face in found:
        for name in ("bbox", "kps", "landmark_2d_106", "landmark_3d_68"):
            value = getattr(face, name, None)
            if value is not None:
                shifted = np.array(value, dtype=np.float32)
                shifted[..., 0] -= pad
                shifted[..., 1] -= pad
                setattr(face, name, shifted)
    return found


def _nearest_face(faces, face):
    """The face of `faces` whose box centre is closest to the centre of `face` (the same face found by another analyser)."""
    if not faces:
        return None
    cx, cy = (face.bbox[0] + face.bbox[2]) / 2, (face.bbox[1] + face.bbox[3]) / 2
    return min(faces, key=lambda f: ((f.bbox[0] + f.bbox[2]) / 2 - cx) ** 2 + ((f.bbox[1] + f.bbox[3]) / 2 - cy) ** 2)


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
    log=None,
    fix=None,
    pose_analyser=None,
    fixer=face_swap_fix,
    enact=False,
    enactor=None,
    restore=None,
    restorer=face_restore,
):
    """Put the face of `source` on the chosen face(s) of `target` and save the picture. Returns {"output", "record",
    "faces_swapped", "similarity", "faces_in_target"}. `similarity` is the cosine between the source face and the swapped
    face found again in the result (the same measure face_similarity.py uses: same person usually >= 0.5)."""
    say = log or (lambda text: None)
    check_sources(target, source, declared)
    say(
        "來源檢查通過：要換臉的圖"
        + ("是本工具生成的" if is_trusted(target) else "是上傳的（已聲明）")
        + "，臉的來源圖"
        + ("是本工具生成的" if is_trusted(source) else "是上傳的（已聲明）")
    )
    ok, message = model_status() if model_ok is None else model_ok
    if not ok:
        raise gc.UsageError(message)
    if enact and enactor is None:
        ok, message = face_enact.status()
        if not ok:
            raise gc.UsageError(message)
    if restore and restorer is face_restore:
        ok, message = face_restore.status(restore["model"])
        if not ok:
            raise gc.UsageError(message)
    if analyser is None:
        say("載入臉部偵測模型 buffalo_l（第一次要幾秒）…")
    analyser = analyser or _default_analyser()
    source_img, target_img = read(source), read(target)
    source_faces = _faces(analyser, source_img)
    if not source_faces:
        raise gc.UsageError("臉的來源圖裡找不到臉：換一張臉清楚、正面的圖")
    source_face = max(source_faces, key=_area)
    say(f"臉的來源圖：找到 {len(source_faces)} 張臉，用最大的那張（約 {int(_area(source_face) ** 0.5)} 像素）")
    target_faces = _faces(analyser, target_img)
    chosen = pick_faces(target_faces, which)
    if not chosen:
        raise gc.UsageError("要換臉的圖裡找不到臉")
    say(f"要換臉的圖：找到 {len(target_faces)} 張臉，要換其中 {len(chosen)} 張（{which}）")
    if swapper is None:
        say(f"載入換臉模型 {MODEL_NAME}（約 529 MiB，第一次要幾秒）…")
    swapper = swapper or _default_swapper()
    started = time.time()
    swap_on = target_img
    work = None
    if enact:
        # Face enactment: the swap model bends a side-on or open-mouthed face, so give it a face with the source's (frontal,
        # closed-mouth) angle and expression, swap, then enact the swapped picture back to the target's angle and expression.
        enactor = enactor or face_enact
        work = tempfile.mkdtemp(prefix="faceswap_enact_")
        try:
            say("角度／表情校正 1/2：把要換臉的圖調成來源臉的角度與表情（LivePortrait，第一次要載入模型）…")
            framed = enactor.reenact(target, source, os.path.join(work, "frontal.png"))
            swap_on = read(framed)
            framed_faces = _faces(analyser, swap_on)
            chosen_framed = [_nearest_face(framed_faces, f) for f in chosen]
            if not framed_faces or None in chosen_framed:
                raise gc.UsageError("角度／表情校正後找不到臉，這張圖不適合校正：請關掉校正再試")
            chosen_on = chosen_framed
        except Exception:
            shutil.rmtree(work, ignore_errors=True)
            raise
    else:
        chosen_on = chosen
    result = swap_on.copy()
    for number, face in enumerate(chosen_on, 1):
        say(f"換第 {number}/{len(chosen)} 張臉…")
        result = swapper.get(result, face, source_face, paste_back=True)
    say(f"換臉完成，用了 {time.time() - started:.1f} 秒（CPU）")
    if enact:
        try:
            say("角度／表情校正 2/2：把換好的臉調回原圖的角度與表情…")
            swapped_path = os.path.join(work, "swapped.png")
            write(swapped_path, result)
            result = read(enactor.reenact(swapped_path, target, os.path.join(work, "restored.png")))
        finally:
            shutil.rmtree(work, ignore_errors=True)
        if getattr(result, "shape", None) != getattr(target_img, "shape", None):
            import cv2

            result = cv2.resize(result, (target_img.shape[1], target_img.shape[0]))
    fixes = []
    if fix is not None:  # colour match / keep the original mouth / keep the original eyes (face_swap_fix)
        if pose_analyser is None:
            say("修正變形：載入臉部關鍵點（第一次要幾秒）…")
        pose_analyser = pose_analyser or _default_pose_analyser()
        located = _faces(pose_analyser, target_img)
        for number, face in enumerate(chosen, 1):
            match = _nearest_face(located, face)
            if match is None:
                say(f"第 {number} 張臉找不到關鍵點，略過修正")
                continue
            mouth_open = describe(match)["mouth_open"]
            eye_open = fixer.eye_openness(match.landmark_3d_68, match.landmark_2d_106)
            the_plan = fixer.plan(fix, mouth_open, eye_open)
            result = fixer.apply(target_img, result, match.landmark_3d_68, the_plan)
            fixes += [n for n in the_plan["notes"] if n not in fixes]
            say(f"修正第 {number} 張臉：{'、'.join(the_plan['notes']) or '不需要修正'}"
                f"｜嘴張開度 {mouth_open}｜眼睛張開度 {eye_open}")  # fmt: skip
    restored_with = None
    if restore:  # GFPGAN / CodeFormer on the swapped face(s): the swap model only works at 128 px
        say(f"臉部修復（{restore['model']}，強度 {restore['strength']:g}）…")
        located = _faces(analyser, result)
        targets = [m for m in (_nearest_face(located, f) for f in chosen) if m is not None]
        if not targets:
            say("臉部修復：換完的圖裡找不到臉，略過")
        else:
            result = restorer.restore_faces(result, targets, restore["model"], restore["strength"])
            restored_with = restore["model"]
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    out_path = out_path or os.path.join(OUT_DIR, f"swap_{stamp}_{_sha(target)[:6]}_{_sha(source)[:6]}.png")
    write(out_path, result)
    say(f"已存檔：{out_path}")
    say("重新偵測結果圖，量它和來源臉的相似度…")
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
        "faces_in_source": len(source_faces),
        "fixes": fixes,
        "enacted": bool(enact),
        "restored_with": restored_with,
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
    return {"output": out_path, "record": record, "faces_swapped": len(chosen), "similarity": similarity, "fixes": fixes,
            "enacted": bool(enact), "restored_with": restored_with, "faces_in_target": len(target_faces)}  # fmt: skip


# --- is this a good face to swap onto? ----------------------------------------------------------------------------------
# Measured on the project's own pictures (2026-10-25, same source face on six targets): similarity 0.81 at a head turn of
# 3 degrees, 0.79 at 19-24, 0.75 at 41, 0.69 at 54, and the shape of the face goes wrong with it; a wide-open mouth bends the
# face even when it is frontal (the source face has a closed mouth: its mouth-open measure is 0.017, open mouths measure
# 0.125-0.185); a face of ~128 px or less comes out soft because the swap model works at 128 px. These are the limits that
# follow. The advice never blocks a swap: it says what to expect.
YAW_CAUTION, YAW_POOR = 25, 40
PITCH_CAUTION, PITCH_POOR = 20, 30
ROLL_CAUTION, ROLL_POOR = 25, 40
MOUTH_CAUTION = 0.12
SMALL_CAUTION, SMALL_POOR = 160, 100
SUITABILITY_CACHE = os.path.join(OUT_DIR, "suitability.json")
LEVEL_ICON = {"good": "✅", "caution": "⚠️", "poor": "⛔"}

_pose_analyser = None


def _default_pose_analyser():
    """buffalo_l with the 68-point 3D landmarks: they give the head angle (pitch, yaw, roll) and the opening of the mouth."""
    global _pose_analyser
    if _pose_analyser is None:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(name="buffalo_l", root=INSIGHTFACE_ROOT, providers=["CPUExecutionProvider"],
                           allowed_modules=["detection", "landmark_3d_68", "landmark_2d_106"])  # fmt: skip
        app.prepare(ctx_id=-1, det_size=(640, 640))
        _pose_analyser = app
    return _pose_analyser


def describe(face):
    """What matters for a swap about one analysed face: size in px, detection score, head angle in degrees, mouth opening
    (inner lips, as a fraction of the face height)."""
    landmarks = face.landmark_3d_68
    height = max(float(face.bbox[3]) - float(face.bbox[1]), 1e-6)  # plain floats: numpy scalars cannot be saved as JSON
    pitch, yaw, roll = (float(v) for v in face.pose)
    return {
        "size": int(_area(face) ** 0.5),
        "score": round(float(face.det_score), 2),
        "pitch": round(pitch),
        "yaw": round(yaw),
        "roll": round(roll),
        "mouth_open": round(float(abs(float(landmarks[66][1]) - float(landmarks[62][1])) / height), 3),
    }


def assess(m):
    """(level, reasons) for a describe() dict: "good", "caution" (some distortion likely) or "poor" (very likely)."""
    level, reasons = "good", []

    def note(value, caution, poor, text):
        nonlocal level
        if value >= poor:
            level = "poor"
        elif value >= caution and level != "poor":
            level = "caution"
        if value >= caution:
            reasons.append(text)

    note(abs(m["yaw"]), YAW_CAUTION, YAW_POOR, f"頭轉了 {abs(m['yaw'])}°（超過 {YAW_CAUTION}° 開始變形，{YAW_POOR}° 以上很明顯）")
    note(abs(m["pitch"]), PITCH_CAUTION, PITCH_POOR, f"頭低或仰了 {abs(m['pitch'])}°（超過 {PITCH_CAUTION}° 容易變形）")
    note(abs(m["roll"]), ROLL_CAUTION, ROLL_POOR, f"頭歪了 {abs(m['roll'])}°")
    if m["mouth_open"] >= MOUTH_CAUTION:
        reasons.append("嘴張得很開（來源臉通常是閉嘴，嘴型會被硬撐開；預設會自動保留原圖的嘴來修正）")
        level = "caution" if level == "good" else level
    # a small face is the one value where less is worse
    if m["size"] <= SMALL_POOR:
        level = "poor"
        reasons.append(f"臉只有約 {m['size']} 像素，換完會很糊")
    elif m["size"] <= SMALL_CAUTION:
        level = "caution" if level == "good" else level
        reasons.append(f"臉只有約 {m['size']} 像素，換完會偏糊")
    return level, reasons


def penalty(m):
    """A number to sort pictures by (smaller = a better face to swap onto): each of the things assess() looks at, in units of
    its own caution limit."""
    small = max(0.0, (SMALL_CAUTION - m["size"]) / SMALL_CAUTION)
    return round(abs(m["yaw"]) / YAW_CAUTION + abs(m["pitch"]) / PITCH_CAUTION + abs(m["roll"]) / ROLL_CAUTION
                 + m["mouth_open"] / MOUTH_CAUTION + 2 * small, 3)  # fmt: skip


def faces_for_swap(path, which="largest", *, analyser=None, read=_read_bgr):
    """describe() of the face(s) a swap with `which` would change in the picture at `path` (the same choice swap() makes)."""
    analyser = analyser or _default_pose_analyser()
    return [describe(f) for f in pick_faces(_faces(analyser, read(path)), which)]


def advice(path, which="largest", *, analyser=None, read=_read_bgr):
    """{"level", "reasons", "faces"} for the face(s) that would be swapped, the worst of them deciding; None when the picture
    has no face."""
    faces = faces_for_swap(path, which, analyser=analyser, read=read)
    if not faces:
        return None
    rank = {"good": 0, "caution": 1, "poor": 2}
    verdicts = [assess(m) for m in faces]
    level = max((v[0] for v in verdicts), key=rank.get)
    reasons = list(dict.fromkeys(r for _, rs in verdicts for r in rs))
    return {"level": level, "reasons": reasons, "faces": faces}


def advice_text(a):
    """One line (Chinese, Markdown) for the page; "" when there is nothing to say."""
    if a is None:
        return "⚠️ 這張圖裡找不到臉，沒辦法換臉"
    m = a["faces"][0]
    angle = f"頭轉 {abs(m['yaw'])}°、低頭／仰 {abs(m['pitch'])}°、歪 {abs(m['roll'])}°，臉約 {m['size']} 像素"
    if a["level"] == "good":
        return f"{LEVEL_ICON['good']} 這張臉適合換（{angle}）"
    head = "可能會有點變形" if a["level"] == "caution" else "很容易變形，建議換一張"
    return f"{LEVEL_ICON[a['level']]} {head}：" + "；".join(a["reasons"]) + f"（{angle}）"


def suitability(paths, *, cache_path=SUITABILITY_CACHE, measure=None, progress=None):
    """[(path, describe-dict, level, penalty)] for the pictures that have a face, best first. The result for a picture is
    kept in `cache_path` keyed by its size and modification time, so scanning a gallery again only looks at new pictures.
    progress(done, total) is called after every picture."""
    measure = measure or (lambda p: faces_for_swap(p, "largest"))
    try:
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
    except (OSError, ValueError):
        cache = {}
    found, dirty = [], False
    for done, path in enumerate(paths, 1):
        try:
            key = [os.path.getmtime(path), os.path.getsize(path)]
        except OSError:
            continue
        entry = cache.get(path)
        if not entry or entry.get("key") != key:
            try:
                faces = measure(path)
            except (gc.UsageError, OSError, ValueError):
                faces = []
            entry = cache[path] = {"key": key, "m": faces[0] if faces else None}
            dirty = True
        if entry["m"] is not None:
            found.append((path, entry["m"], assess(entry["m"])[0], penalty(entry["m"])))
        if progress:
            progress(done, len(paths))
    if dirty:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp = cache_path + ".tmp"  # written whole, then swapped in: a failure never leaves a half-written cache
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
        os.replace(tmp, cache_path)
    return sorted(found, key=lambda r: r[3])


# --- is this a good picture to take the face FROM? ----------------------------------------------------------------------
# Measured (2026-10-25): inswapper only takes an identity vector from the source face, so what the source looked like barely
# matters. Swapping 42 different source faces onto one frontal target gave a similarity to the source of 0.84-0.93 whatever
# their head angle (0-90 degrees), mouth opening or size; shrinking a source face from 200 to 60 px (or blowing it back up
# blurred) left its vector at 0.96-1.00 of the original. A wide-open mouth in the source did not show in the result. What does
# matter is a different list from the target's: which face is used when there are several, a face that is covered or hard to
# detect, a nearly side-on face (only half the features are there, and a number cannot say whether it looks like the person),
# and a face too small to be found reliably.
SRC_YAW_CAUTION, SRC_YAW_POOR = 50, 70
SRC_PITCH_CAUTION = 40
SRC_SCORE_CAUTION, SRC_SCORE_POOR = 0.6, 0.45
SRC_SMALL_CAUTION, SRC_SMALL_POOR = 100, 60


def assess_source(m, n_faces=1):
    """(level, reasons) of a source face (a describe() dict) and how many faces its picture has."""
    level, reasons = "good", []

    def raise_to(new):
        nonlocal level
        if {"good": 0, "caution": 1, "poor": 2}[new] > {"good": 0, "caution": 1, "poor": 2}[level]:
            level = new

    if n_faces > 1:
        raise_to("caution")
        reasons.append(f"圖裡有 {n_faces} 張臉，只會用最大的那張（約 {m['size']} 像素）；要用別張請先裁切")
    yaw = abs(m["yaw"])
    if yaw >= SRC_YAW_CAUTION:
        raise_to("poor" if yaw >= SRC_YAW_POOR else "caution")
        reasons.append(f"幾乎是側臉（頭轉 {yaw}°）：只看得到半邊臉，身分特徵不完整，換出來可能不像本人")
    if abs(m["pitch"]) >= SRC_PITCH_CAUTION:
        raise_to("caution")
        reasons.append(f"頭低或仰得很多（{abs(m['pitch'])}°），臉的特徵不完整")
    if m["score"] < SRC_SCORE_CAUTION:
        raise_to("poor" if m["score"] < SRC_SCORE_POOR else "caution")
        reasons.append(f"臉偵測的信心只有 {m['score']}：可能被遮住（手、口罩、頭髮、物體）或太糊")
    if m["size"] <= SRC_SMALL_POOR:
        raise_to("poor")
        reasons.append(f"臉只有約 {m['size']} 像素，太小了")
    elif m["size"] <= SRC_SMALL_CAUTION:
        raise_to("caution")
        reasons.append(f"臉只有約 {m['size']} 像素，細節很少，換出來會比較「大眾臉」")
    return level, reasons


def source_advice(path, *, analyser=None, read=_read_bgr):
    """{"level", "reasons", "faces", "count"} for the face that would be taken from the picture at `path` (the largest one);
    None when the picture has no face."""
    analyser = analyser or _default_pose_analyser()
    faces = _faces(analyser, read(path))
    if not faces:
        return None
    m = describe(max(faces, key=_area))
    level, reasons = assess_source(m, len(faces))
    return {"level": level, "reasons": reasons, "faces": [m], "count": len(faces)}


def source_advice_text(a):
    """One line (Chinese, Markdown) for the page."""
    if a is None:
        return "⚠️ 這張圖裡找不到臉，不能當臉的來源"
    m = a["faces"][0]
    where = f"頭轉 {abs(m['yaw'])}°，臉約 {m['size']} 像素"
    if a["level"] == "good":
        return f"{LEVEL_ICON['good']} 這張臉可以當來源（{where}）"
    head = "可以用，但要注意" if a["level"] == "caution" else "不建議當來源"
    return f"{LEVEL_ICON[a['level']]} {head}：" + "；".join(a["reasons"]) + f"（{where}）"
