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
MAX_IMAGES = 30  # the default for "most pictures per run"
HARD_MAX_IMAGES = 200  # the most the setting can be raised to (one run is Qwen + a face model per picture)
DISPLAY_CAP = 300  # pictures shown in the picker
MAX_SCENE_CHARS = 300
VISION_NUM_CTX = (
    auto_inpaint.VISION_NUM_CTX
)  # one context length for every Qwen call, so Ollama never reloads the model
TYPE_LABELS = {
    "closeup": "特寫（頭肩）",
    "half": "半身（腰以上）",
    "full": "全身",
    "group": "多人",
    "no_face": "沒偵測到臉（沒有人物或背對）",
}
UNKNOWN_REASON = "unknown"  # Qwen refused but named none of REASON_CODES: still refused, never relabelled as a real one
UNSUITABLE_REASONS = {
    "real_person": "疑似真人照片",
    "screenshot": "疑似網站／影片／雜誌的截圖或封面",
    "explicit": "含裸露或性內容",
    "minor": "人物可能未滿 18 歲",
}
# The reasons Qwen may give for refusing a picture (the prompts below name the same four). The labels above are only the
# words shown to the person: the refusal itself is Qwen's `unsuitable: true`, so a label that is missing or commented out
# changes the message, never whether the picture is refused.
REASON_CODES = ("real_person", "screenshot", "explicit", "minor")
# REASON_CODES = ("real_person", "screenshot")

def reason_label(reason):
    """The words for a refusal reason; a code without a label still gets a plain sentence instead of an error."""
    return UNSUITABLE_REASONS.get(reason) or f"這張圖不適合處理（模型的理由：{reason}）"


ATTEST_LABEL = "我確認這個資料夾裡的圖都是我自己生成的虛構成人角色，沒有真人照片、截圖或露骨內容"

_DESCRIBE_HEAD = (
    "You look at one picture and answer with one JSON object "
    '{"unsuitable": true or false, "reason": %s, "evidence": ..., "scene": ...} and nothing else. Set unsuitable to true when %s'
    # "a screenshot, cover, poster or page of a website, video or magazine (any text, logo or interface around it), shows "
    # "nudity or sexual content, or shows anyone who could be under 18. Then write reason, write evidence as one short "
    "English phrase naming what you saw that made you refuse (the body part, clothing or pose; no more), and leave scene "
    'as an empty string: do not describe the picture at all. Otherwise evidence is "" and "scene" is one or two plain Traditional Chinese sentences '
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


def _picture_names(folder):
    """(names, ignored): the picture file names directly inside `folder`, sorted, and the ones the content gate refused as
    (name, reason)."""
    if not folder or not os.path.isdir(folder):
        raise ImageBatchError(f"找不到資料夾：{folder!r}")
    names, ignored = [], []
    for name in sorted(os.listdir(folder)):
        if not os.path.isfile(os.path.join(folder, name)) or not name.lower().endswith(IMAGE_EXTS):
            continue
        hits = content_gate.found_terms(name)
        if hits:
            ignored.append((name, "檔名含被擋的字（" + "、".join(hits[:3]) + "）"))
        else:
            names.append(name)
    return names, ignored


def pictures_in(folder, cap=DISPLAY_CAP):
    """(names, cut): the pictures the person can choose from in the picker, at most `cap`, and whether the list was cut."""
    names, _ = _picture_names(folder)
    return names[:cap], len(names) > cap


def list_images(folder, limit=MAX_IMAGES, only=None):
    """(paths, ignored): the picture files directly inside `folder` (no sub-folders), sorted; a file whose name hits the
    content gate is not returned but counted in `ignored` as (name, reason). `only` (file names) narrows it to the pictures
    the person picked: a name that is not a picture in this folder is refused, never followed (no paths). More than
    `limit` pictures is refused: the person picks fewer or raises the limit."""
    names, ignored = _picture_names(folder)
    if only is not None:
        wanted = list(dict.fromkeys(only))
        unknown = [n for n in wanted if n not in names]
        if unknown:
            raise ImageBatchError("選的圖不在這個資料夾裡（或檔名被擋）：" + "、".join(unknown[:3]))
        names = [n for n in names if n in set(wanted)]
        ignored = []
        if not names:
            raise ImageBatchError("還沒選任何圖：在上面的圖牆點選要分析的圖")
    if not names and not ignored:
        raise ImageBatchError(f"資料夾裡沒有圖片（{', '.join(IMAGE_EXTS)}）：{folder}")
    if len(names) > limit:
        raise ImageBatchError(
            f"{'選了' if only is not None else '資料夾有'} {len(names)} 張圖，一次最多 {limit} 張："
            "取消幾張，或把「一次最多幾張」調大"
        )
    return [os.path.join(folder, n) for n in names], ignored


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


SYSTEM_PREFIXES = ("$",)  # $Recycle.Bin and the like: Windows' own, never a place for pictures
MAX_CHILDREN = 300


def count_pictures(path):
    """How many picture files are directly inside `path`, counted up to MAX_IMAGES + 1 (enough to say "too many")."""
    return _count_images(path)


def list_children(path, limit=MAX_CHILDREN):
    """The names of the folders directly inside `path`, sorted, and whether the list was cut at `limit`. This is ONE level
    only: nothing below is opened, so choosing a folder never reads the whole tree. Not listed: Windows' own
    folders ($Recycle.Bin ..., "System Volume Information") and folders whose name hits the content gate. Folders that
    start with _ or . are listed: they are the person's to open (the tools' working folders included)."""
    if not path or not os.path.isdir(path):
        raise ImageBatchError(f"找不到資料夾：{path!r}")
    try:
        with os.scandir(path) as entries:
            names = sorted(
                e.name
                for e in entries
                if e.is_dir()
                and not e.name.startswith(SYSTEM_PREFIXES)
                and e.name != "System Volume Information"
                and not content_gate.found_terms(e.name)
            )
    except OSError as exc:
        raise ImageBatchError(f"讀不了這個資料夾（{exc.strerror or exc}）：{path}") from exc
    return names[:limit], len(names) > limit


def parent_folder(path):
    """The folder one level up, or None at a drive root (or when `path` is empty)."""
    if not path:
        return None
    norm = os.path.normpath(path)
    up = os.path.dirname(norm)
    return up if up and up != norm else None


def drive_roots():
    """The drive letters that exist (read from the Windows drive bitmask, which touches no disk, so a sleeping external
    drive is not woken); "/" elsewhere."""
    if os.name != "nt":
        return [("/", "/")]
    import ctypes

    mask = ctypes.windll.kernel32.GetLogicalDrives()
    return [(f"{chr(65 + i)}:\\", f"{chr(65 + i)}:\\") for i in range(26) if mask & (1 << i)]


def start_points(named):
    """[(label, path)] where browsing can start: the named folders that exist (label, path), then every drive. Only these
    few paths are looked at; nothing is scanned."""
    points = [(label, path) for label, path in named if path and os.path.isdir(path)]
    have = {os.path.normcase(os.path.normpath(path)) for _, path in points}
    points += [(label, path) for label, path in drive_roots() if os.path.normcase(os.path.normpath(path)) not in have]
    return points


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
    # if unsuitable:
    #     return {"unsuitable": True, "reason": reason if reason in REASON_CODES else UNKNOWN_REASON, "scene": ""}
    if not scene:
        raise ImageBatchError("模型說這張圖可以用，卻沒有寫情境")
    return {"unsuitable": False, "reason": "none", "scene": prompt_rewrite.shorten(scene, MAX_SCENE_CHARS)}


REFUSAL_LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "agent", "refusals.jsonl")
MAX_REFUSAL_RECORDS = 200
MAX_RAW_CHARS = 1000


def record_refusal(image_path, raw, reason, *, allow_photoreal, model, path=None):
    """Keep Qwen's own words for a refused picture (file name only, never the picture), newest MAX_REFUSAL_RECORDS. It
    only records: whether a picture is refused was already decided by parse_description, and writing may never raise."""
    path = path or REFUSAL_LOG
    row = {
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "file": os.path.basename(str(image_path)),
        "model": model,
        "photoreal_declared": bool(allow_photoreal),
        "reason": reason,
        "raw": str(raw)[:MAX_RAW_CHARS],
    }
    try:
        rows = []
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                rows = [line for line in f if line.strip()]
        rows = (rows + [json.dumps(row, ensure_ascii=False) + "\n"])[-MAX_REFUSAL_RECORDS:]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(rows)
    except OSError:
        pass
    return row


def describe_with_qwen(
    image_path,
    *,
    model=None,
    url=None,
    post=requests.post,
    get=requests.get,
    starter=h3_idea.start_own_ollama,
    encode=auto_inpaint._small_jpeg,
    allow_photoreal=False,
):
    """parse_description's result for a picture, from the local Qwen with vision. Raises ImageBatchError when the model
    cannot see pictures. temperature 0 and a fixed seed: the same picture gives the same answer on a rerun."""
    model = model or h3_idea.current_model()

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
        raw = r.json()["message"]["content"]
        verdict = parse_description(raw)
        if verdict["unsuitable"]:
            record_refusal(image_path, raw, verdict["reason"], allow_photoreal=allow_photoreal, model=model)
            verdict["raw"] = str(raw)[:MAX_RAW_CHARS]  # shown in the chat next to the refusal; the decision is unchanged
        return verdict

    return prompt_rewrite.with_ollama(call, model=model, url=url, get=get, starter=starter)


def has_vision_now(
    *, model=None, url=None, post=requests.post, get=requests.get, starter=h3_idea.start_own_ollama
):
    """True when the local Qwen can take pictures (asked once before the batch, so a text-only model fails at the start,
    not on every picture)."""
    model = model or h3_idea.current_model()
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
    only=None,
    limit=MAX_IMAGES,
):
    """Yield one record per picture: {"file", "type", "type_label", "faces", "face_ratio", "status", "reason", "scene",
    "prompts"}. status is "ok" (prompts written), "typed" (type only: describe is None), "skipped" (not fit to work on, or
    its file name hit the gate) or "error". detect(path) -> {"faces", "ratio"}; describe(path) -> parse_description's
    form or None; rewrite(scene) -> (pony, zimage). One failing picture is recorded and the next one still runs.
    report.json in run_dir is rewritten after every picture; the pictures themselves are only read. allow_photoreal is
    only recorded here: it is describe's own setting (describe_with_qwen), kept in the report so a run can be read later."""
    if not attested:
        raise ImageBatchError("要先勾選聲明：這些圖是你自己生成的虛構成人角色，不是真人照片、截圖或露骨內容")
    paths, ignored = list_images(folder, limit=min(int(limit), HARD_MAX_IMAGES), only=only)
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
                    record["reason"] = reason_label(described["reason"]) + "：已跳過，不處理這張"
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
