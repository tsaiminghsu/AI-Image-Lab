"""Batch entry for a folder of the user's OWN pictures: sort each one into a picture type, then write a prompt per model
that is installed, so the pictures can be repainted or remade one after the other.

Two steps per picture, neither of which draws anything:

  1. Type (no Qwen): InsightFace counts the faces and measures the biggest one against the picture height
     (prompt_tune.FRAMINGS ranges): close-up / half body / full body / several people / no face found.
  2. Scene and prompts (Qwen with vision, only when the model can see pictures): Qwen first decides whether the picture
     is fit to work on. A picture that looks like a photograph of a real person, a screenshot or cover of a site, video or
     magazine, anything with nudity or sexual content, or anyone who may be under 18, is SKIPPED: Qwen writes nothing for
     it and the report says why. Otherwise it describes the scene in Chinese and prompt_rewrite writes the Pony tags and
     the Z-Image sentence from that (content_gate and the adult rules are prompt_rewrite's), which are then handed to the
     models that are really installed.

The folder is never modified: the report goes into its own run folder. The caller must declare that the pictures are its
own fictional adult characters (the same kind of declaration the H3 flow asks for); the program cannot verify it, which
is why the skip rule above exists as a second layer. No gradio and no ComfyUI import here: the GUI hands in `detect`,
`describe`, `rewrite`.
"""

import json
import os
import time

import requests

import auto_inpaint
import comfyui_client as client
import content_gate
import generate_character as gc
import gpu_topology
import h3_idea
import prompt_rewrite
import prompt_tune

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
MAX_IMAGES = 30
MAX_SCENE_CHARS = 300
# one context length for every Qwen call, so Ollama never reloads the model
VISION_NUM_CTX = auto_inpaint.VISION_NUM_CTX
TYPE_LABELS = {
    "closeup": "特寫（頭肩）",
    "half": "半身（腰以上）",
    "full": "全身",
    "group": "多人",
    "no_face": "沒偵測到臉（沒有人物或背對）",
}
UNSUITABLE_REASONS = {
    "real_person": "疑似真人照片",
    "screenshot": "疑似網站／影片／雜誌的截圖或封面",
    "explicit": "含裸露或性內容",
    "minor": "人物可能未滿 18 歲",
}
ATTEST_LABEL = "我確認這個資料夾裡的圖都是我自己生成的虛構成人角色，沒有真人照片、截圖或露骨內容"

_DESCRIBE_HEAD = (
    "You look at one picture and answer with one JSON object "
    '{"unsuitable": true or false, "reason": %s, "scene": ...} and nothing else. Set unsuitable to true when %s'
    "a screenshot, cover, poster or page of a website, video or magazine (any text, logo or interface around it), shows "
    "nudity or sexual content, or shows anyone who could be under 18. Then write reason and leave scene as an empty "
    'string: do not describe the picture at all. Otherwise "scene" is one or two plain Traditional Chinese sentences '
    "saying who is in it (adult, how many), what they do, the place, the light and the framing, with no text from the "
    "picture and nothing sexual."
)
DESCRIBE_SYSTEM = _DESCRIBE_HEAD % (
    '"real_person" | "screenshot" | "explicit" | "minor" | "none"',
    "the picture looks like a photograph of a real person, ",
)
# With the user's declaration that the pictures are their own generated characters, a photographic look alone is no
# reason to skip: the realistic checkpoints make exactly that. Everything else above still is.
DESCRIBE_SYSTEM_PHOTOREAL = _DESCRIBE_HEAD % (
    '"screenshot" | "explicit" | "minor" | "none"',
    "the picture is ",
) + (" A photographic or realistic look is NOT a reason to skip: the user made these pictures with an image generator.")


class ImageBatchError(gc.UsageError):
    pass


def list_images(folder, limit=MAX_IMAGES):
    """(paths, ignored): the picture files directly inside `folder` (no sub-folders), sorted, at most `limit`; a file whose
    name hits the content gate is not returned but counted in `ignored` as (name, reason)."""
    if not folder or not os.path.isdir(folder):
        raise ImageBatchError(f"找不到資料夾：{folder!r}")
    paths, ignored = [], []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path) or not name.lower().endswith(IMAGE_EXTS):
            continue
        hits = content_gate.found_terms(name)
        if hits:
            ignored.append((name, "檔名含被擋的字（" + "、".join(hits[:3]) + "）"))
            continue
        paths.append(path)
    if not paths and not ignored:
        raise ImageBatchError(f"資料夾裡沒有圖片（{', '.join(IMAGE_EXTS)}）：{folder}")
    if len(paths) > limit:
        raise ImageBatchError(f"資料夾有 {len(paths)} 張圖，一次最多 {limit} 張：請分批放")
    return paths, ignored


def _count_images(path, cap=MAX_IMAGES + 1):
    """How many picture files are directly inside `path` (counting stops at `cap`); 0 when it cannot be read."""
    count = 0
    try:
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.is_file() and entry.name.lower().endswith(IMAGE_EXTS):
                    count += 1
                    if count >= cap:
                        break
    except OSError:
        return 0
    return count


def find_folders(roots, *, max_depth=2, limit=80, min_images=2):
    """[(label, path)] of the folders under `roots` (each root itself and its sub-folders down to `max_depth`) that hold
    at least `min_images` pictures directly (a one-picture folder is a job folder, not a batch), newest first, so the
    person picks from a list instead of typing a path. A folder with more than MAX_IMAGES pictures is listed but says so
    in its label (run() would refuse it). Not listed: a folder whose name hits the content gate or starts with an
    underscore (the tools' own working folders). A root that does not exist is skipped, never an error."""
    found, seen = [], set()

    def visit(path, depth, root):
        real = os.path.normcase(os.path.realpath(path))
        if real in seen:
            return
        seen.add(real)
        count = _count_images(path)
        if count >= min_images:
            rel = os.path.relpath(path, os.path.dirname(root)) if path != root else os.path.basename(root) or root
            note = f"超過 {MAX_IMAGES} 張，要先分批" if count > MAX_IMAGES else f"{count} 張"
            try:
                stamp = os.path.getmtime(path)
            except OSError:
                stamp = 0
            found.append((stamp, f"{rel}｜{note}", path))
        if depth >= max_depth:
            return
        try:
            with os.scandir(path) as entries:
                children = sorted(
                    e.path
                    for e in entries
                    if e.is_dir() and not e.name.startswith("_") and not content_gate.found_terms(e.name)
                )
        except OSError:
            return
        for child in children:
            visit(child, depth + 1, root)

    for root in roots:
        if root and os.path.isdir(root):
            visit(os.path.normpath(root), 0, os.path.normpath(root))
    found.sort(key=lambda item: -item[0])
    return [(label, path) for _, label, path in found[:limit]]


def classify(face):
    """The picture type key for a detect() result {"faces": n, "ratio": face height / picture height or None}."""
    if not face or face["faces"] == 0:
        return "no_face"
    if face["faces"] > 1:
        return "group"
    ratio = face["ratio"]
    if ratio >= prompt_tune.FRAMINGS["close"]["range"][0]:
        return "closeup"
    if ratio >= prompt_tune.FRAMINGS["half"]["range"][0]:
        return "half"
    return "full"


def detect_faces(path):
    """{"faces", "ratio"} with InsightFace buffalo_l on the CPU (ComfyUI venv only; the biggest face sets the ratio)."""
    import face_similarity as fs

    img = fs._read_image_bgr(path)
    faces = fs._get_app().get(img)
    if not faces:
        return {"faces": 0, "ratio": None}
    big = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return {"faces": len(faces), "ratio": round(float(big.bbox[3] - big.bbox[1]) / img.shape[0], 4)}


def parse_description(text):
    """{"unsuitable": bool, "reason": key, "scene": str} from Qwen's reply. An unsuitable picture never keeps a scene,
    and a suitable one without a scene is an error (there is nothing to write prompts from)."""
    try:
        data = json.loads(text)
        unsuitable = data["unsuitable"]
        if not isinstance(unsuitable, bool):
            raise TypeError("unsuitable is not a boolean")
        scene = str(data.get("scene") or "").strip()
        reason = str(data.get("reason") or "none").strip().lower()
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ImageBatchError(f"模型沒有回有效的 JSON（unsuitable / scene）：{str(text)[:200]!r}") from exc
    if unsuitable:
        return {"unsuitable": True, "reason": reason if reason in UNSUITABLE_REASONS else "real_person", "scene": ""}
    if not scene:
        raise ImageBatchError("模型說這張圖可以用，卻沒有寫情境")
    return {"unsuitable": False, "reason": "none", "scene": prompt_rewrite.shorten(scene, MAX_SCENE_CHARS)}


def describe_with_qwen(
    image_path,
    *,
    model=h3_idea.DEFAULT_MODEL,
    url=None,
    post=requests.post,
    get=requests.get,
    starter=h3_idea.start_own_ollama,
    encode=auto_inpaint._small_jpeg,
    allow_photoreal=False,
):
    """parse_description's result for a picture, from the local Qwen with vision. Raises ImageBatchError when the model
    cannot see pictures. temperature 0 and a fixed seed: the same picture gives the same answer on a rerun."""

    def call(base):
        if not auto_inpaint.has_vision(model, base=base, post=post):
            raise ImageBatchError(f"模型 {model} 沒有視覺能力，看不了圖，只能做「類型」分類、寫不了 prompt")
        body = {
            "model": model,
            "stream": False,
            "think": False,
            "format": "json",
            "keep_alive": gpu_topology.llm_keep_alive(),
            "options": {"temperature": 0, "seed": 0, "num_ctx": VISION_NUM_CTX},
            "messages": [
                {"role": "system", "content": DESCRIBE_SYSTEM_PHOTOREAL if allow_photoreal else DESCRIBE_SYSTEM},
                {"role": "user", "content": "Judge and describe this picture.", "images": [encode(image_path)]},
            ],
        }
        r = post(f"{base}/api/chat", json=body, timeout=600)
        r.raise_for_status()
        return parse_description(r.json()["message"]["content"])

    return prompt_rewrite.with_ollama(call, model=model, url=url, get=get, starter=starter)


def has_vision_now(
    *, model=h3_idea.DEFAULT_MODEL, url=None, post=requests.post, get=requests.get, starter=h3_idea.start_own_ollama
):
    """True when the local Qwen can take pictures (asked once before the batch, so a text-only model fails at the start,
    not on every picture)."""
    return prompt_rewrite.with_ollama(
        lambda base: auto_inpaint.has_vision(model, base=base, post=post),
        model=model,
        url=url,
        get=get,
        starter=starter,
    )


def _installed(filename, subfolders=("checkpoints", "diffusion_models", "unet")):
    return any(os.path.exists(os.path.join(client.COMFYUI_DIR, "models", sub, filename)) for sub in subfolders)


def available_models():
    """The model keys whose files are really under ComfyUI/models (the full checkpoints, not the fp8 copies)."""
    keys = [k for k, name in client.CHECKPOINTS.items() if _installed(name, ("checkpoints",))]
    keys += [k for k, files in client.ZIMAGE_MODELS.items() if _installed(files["unet"])]
    return keys


def prompts_for(scene, models, rewrite=prompt_rewrite.rewrite):
    """{model key: {"prompt", "style"}} for a Chinese scene: Pony tags for the Pony family and for SD1.5 (short tag
    lines suit its 77-token window), the Z-Image sentence for Z-Image and the other SDXL / natural-language models.
    Nothing here adds quality tags, safety negatives or style words: _build_prompt_and_negative does, for every path."""
    pony, zimage = rewrite(scene)
    out = {}
    for key in models:
        tags = key in client.PONY_CHECKPOINTS or key in client.SD15_CHECKPOINTS
        out[key] = {"prompt": pony if tags else zimage, "style": "tags" if tags else "sentences"}
    return out


def new_run_dir(root, now=None):
    path = os.path.join(root, f"image_batch_{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}")
    os.makedirs(path, exist_ok=True)
    return path


def _write_report(run_dir, meta, records, ignored):
    tmp = os.path.join(run_dir, "report.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(
            {**meta, "ignored": [{"file": n, "reason": r} for n, r in ignored], "pictures": records},
            f,
            ensure_ascii=False,
            indent=1,
        )
    os.replace(tmp, os.path.join(run_dir, "report.json"))


def run(
    folder,
    *,
    attested,
    detect,
    describe,
    rewrite,
    models,
    run_dir,
    should_stop=lambda: False,
    log=print,
    allow_photoreal=False,
):
    """Yield one record per picture: {"file", "type", "type_label", "faces", "face_ratio", "status", "reason", "scene",
    "prompts"}. status is "ok" (prompts written), "typed" (type only: describe is None), "skipped" (not fit to work on, or
    its file name hit the gate) or "error". detect(path) -> {"faces", "ratio"}; describe(path) -> parse_description's
    form or None; rewrite(scene) -> (pony, zimage). One failing picture is recorded and the next one still runs.
    report.json in run_dir is rewritten after every picture; the pictures themselves are only read. allow_photoreal is
    only recorded here: it is describe's own setting (describe_with_qwen), kept in the report so a run can be read later."""
    if not attested:
        raise ImageBatchError("要先勾選聲明：這些圖是你自己生成的虛構成人角色，不是真人照片、截圖或露骨內容")
    paths, ignored = list_images(folder)
    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "folder": os.path.abspath(folder),
        "models": list(models),
        "attested": True,
        "vision": describe is not None,
        "allow_photoreal": bool(allow_photoreal),
    }
    for name, reason in ignored:
        log(f"略過 {name}：{reason}")
    records = []
    for i, path in enumerate(paths, 1):
        if should_stop():
            log("已停止")
            break
        name = os.path.basename(path)
        record = {
            "file": name,
            "type": None,
            "type_label": "",
            "faces": None,
            "face_ratio": None,
            "status": "error",
            "reason": "",
            "scene": "",
            "prompts": {},
        }
        try:
            face = detect(path)
            record.update(type=classify(face), faces=face["faces"], face_ratio=face["ratio"])
            record["type_label"] = TYPE_LABELS[record["type"]]
            if describe is None:
                record["status"] = "typed"
                record["reason"] = "沒有視覺模型，只分類、沒寫 prompt"
            else:
                described = describe(path)
                if described["unsuitable"]:
                    record["status"] = "skipped"
                    record["reason"] = UNSUITABLE_REASONS[described["reason"]] + "：已跳過，不處理這張"
                else:
                    record["scene"] = described["scene"]
                    record["prompts"] = prompts_for(described["scene"], models, rewrite)
                    record["status"] = "ok"
        except Exception as exc:  # noqa: BLE001 - one failed picture is recorded, the next one still runs
            record["status"], record["reason"] = "error", str(exc) or type(exc).__name__
        log(
            f"{i}/{len(paths)} {name}｜{record['type_label'] or '-'}｜{record['status']}"
            + (f"｜{record['reason']}" if record["reason"] else "")
        )
        records.append(record)
        _write_report(run_dir, meta, records, ignored)
        yield record
    _write_report(run_dir, meta, records, ignored)
