"""Qwen looks at a finished picture, names the parts that came out wrong (hands, arms, legs, feet...) with a box and
a short English description of what each should become, and the picture is then repainted part by part in several
variants, so the person only has to pick the variants that are usable.

What Qwen may decide is where the boxes are and what the repainted parts should look like, nothing else. The
repaint itself is generate_character.gen_inpaint (so the age-safety negatives, the content tier and the cfg floor are
added like on every other path); every part prompt is gated before it is used and a refused part is dropped, never
drawn. The rest of the picture is kept pixel for pixel by the inpaint blend.

A variant is one full pass over all parts with its own seed: part 1 is repainted on the original, part 2 on that
result and so on. Variant v uses seed + v * SEED_STEP + part_index, so a rerun of the same settings draws the same
pictures. Qwen has to be a model with vision; has_vision() tells before anything is sent.

This module has no gradio and no ComfyUI import: the GUI hands in `propose` and `repaint` (see run).
"""

import base64
import io
import json
import os
import re
import time

import requests

import content_gate
import generate_character as gc
import gpu_topology
import h3_idea
import prompt_rewrite

MAX_REGIONS = 4
MAX_VARIANTS = 6
MAX_TOTAL = 12  # variants x regions repaints per run: 12 at about a minute each on the card
SEED_STEP = 1000
BOX_SCALE = 1000  # Qwen answers in 0..1000 of the width and height, whatever the picture size
MIN_BOX = 0.04  # a box narrower or lower than 4% of the picture is noise, not a hand
PAD = 0.12  # each side grows by this share of the box, so the mask covers the whole part and a bit of the skin around
PROMPT_LONGEST_SIDE = 1024  # the picture Qwen sees; its boxes are scaled back to the real size
MAX_PROMPT_CHARS = 200
# The same context length as the chat and the rewrite (4096): Ollama reloads the model when a request asks for another one,
# and an 8192 request for the picture cost the chat about 17 s twice (measured 2026-10-31: 21 s while the picture was read,
# 17 s for the first chat after it). The reply says how many tokens the picture took (prompt_eval_count); see ask_qwen.

SYSTEM = (
    "You are a strict anatomy inspector checking one finished picture of a person ONLY for obvious, unmistakable "
    "drawing defects: extra or missing fingers (6+ or <5 clearly visible), fused or melted fingers, twisted or "
    "backwards wrists/hands, floating/severed hands, extra or impossibly bent arms/legs, or deformed feet/toes. "
    "Most well-generated pictures have NO defects — returning {\"regions\": []} is the preferred, normal answer "
    "whenever the visible hands, arms, legs, and feet look reasonably natural. NEVER flag a normal hand or limb "
    "just because it is visible, partially occluded, holding an object, resting in a shadow, or slightly soft. "
    'Answer with one JSON object {"regions": [{"part": ..., "defect": ..., "box": [x1, y1, x2, y2], "fix": ...}]} '
    'and nothing else. "part": hand, arm, leg or foot. "defect": short description of the exact anatomical error '
    'you see (e.g. six fused fingers, twisted floating claw hand). "box": tight around that one broken part as '
    'integers from 0 to 1000 of width and height (x1,y1 top left, x2,y2 bottom right). "fix": one short English '
    "phrase describing the corrected part while STRICTLY preserving its current pose, orientation, and any object "
    "it is holding or touching (for example: right hand with five natural fingers holding the white ceramic coffee "
    "cup, or left hand with five natural fingers resting downward on the knee) — never write a generic phrase that "
    f"erases a held object. Rules: list at most {MAX_REGIONS} truly broken parts, worst first; when in doubt, leave "
    "the part out; never the face; no clothing, nudity or sexual wording; no Chinese characters, no quotation marks, "
    "no text in the picture."
)


class AutoInpaintError(gc.UsageError):
    pass


def check_limits(variants):
    variants = int(variants)
    if not 1 <= variants <= MAX_VARIANTS:
        raise AutoInpaintError(f"版本數要在 1～{MAX_VARIANTS}，現在是 {variants}")
    return variants


def has_vision(model, *, base, post=requests.post):
    """True when Ollama says the model can take pictures (capabilities from /api/show)."""
    r = post(f"{base}/api/show", json={"model": model}, timeout=30)
    r.raise_for_status()
    return "vision" in (r.json().get("capabilities") or [])


def parse_regions(text):
    """The usable regions of a reply as [{"part", "box": (x1, y1, x2, y2) as 0..1 fractions, "fix"}], worst first.
    A region that is malformed, too small, non-English, quoted or refused by the content gate is dropped on its own;
    only a reply that is not JSON at all raises."""
    try:
        data = json.loads(text)
        items = data["regions"]
        if not isinstance(items, list):
            raise TypeError("regions is not a list")
    except (ValueError, KeyError, TypeError) as exc:
        raise AutoInpaintError(f"模型沒有回有效的 JSON（regions）：{str(text)[:200]!r}") from exc
    found = []
    for item in items:
        try:
            part = str(item["part"]).strip().lower()
            x1, y1, x2, y2 = (float(v) / BOX_SCALE for v in item["box"])
            fix = prompt_rewrite.shorten(str(item["fix"]).strip(), MAX_PROMPT_CHARS)
        except (KeyError, TypeError, ValueError):
            continue
        x1, x2 = sorted((min(max(x1, 0.0), 1.0), min(max(x2, 0.0), 1.0)))
        y1, y2 = sorted((min(max(y1, 0.0), 1.0), min(max(y2, 0.0), 1.0)))
        if x2 - x1 < MIN_BOX or y2 - y1 < MIN_BOX or not fix:
            continue
        if prompt_rewrite.CJK.search(fix) or re.search(r"[\"“”]", fix) or content_gate.found_terms(f"{part} {fix}"):
            continue
        found.append({"part": part[:20] or "part", "box": (x1, y1, x2, y2), "fix": fix})
        if len(found) == MAX_REGIONS:
            break
    return found


def _small_jpeg(path):
    from PIL import Image

    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((PROMPT_LONGEST_SIDE, PROMPT_LONGEST_SIDE))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def ask_qwen(
    image_path,
    *,
    model=None,
    url=None,
    post=requests.post,
    get=requests.get,
    starter=h3_idea.start_own_ollama,
    encode=_small_jpeg,
):
    """The regions Qwen found in the picture (see parse_regions). Raises AutoInpaintError when the model cannot see
    pictures. temperature 0 and a fixed seed: the same picture gives the same boxes on a rerun."""
    model = model or h3_idea.current_model()

    def call(base):
        if not has_vision(model, base=base, post=post):
            raise AutoInpaintError(
                f"模型 {model} 沒有視覺能力，看不了圖。換一個支援圖片的 Ollama 模型（例如 qwen3-vl 系列，要先自己 ollama pull）"
            )
        body = {
            "model": model,
            "stream": False,
            "think": False,
            "format": "json",
            "keep_alive": gpu_topology.llm_keep_alive(),
            "options": {"temperature": 0, "seed": 0, "num_ctx": gpu_topology.llm_num_ctx()},
            "messages": [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": (
                        "Inspect the visible hands, arms, legs, and feet in this picture. "
                        'Return {"regions": []} if they look anatomically acceptable; only list parts with clear, '
                        "obvious anatomical defects, keeping any held object and pose in the fix description."
                    ),
                    "images": [encode(image_path)],
                },
            ],
        }
        r = post(f"{base}/api/chat", json=body, timeout=600)
        r.raise_for_status()
        return parse_regions(r.json()["message"]["content"])

    return prompt_rewrite.with_ollama(call, model=model, url=url, get=get, starter=starter)


def pixel_box(box, size, pad=PAD):
    """box (0..1 fractions) -> (left, top, right, bottom) pixels in a picture of `size`, grown by `pad` of its own
    width and height on each side and kept inside the picture."""
    width, height = size
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    return (
        max(0, round((x1 - dx) * width)),
        max(0, round((y1 - dy) * height)),
        min(width, round((x2 + dx) * width)),
        min(height, round((y2 + dy) * height)),
    )


def write_mask(path, size, box):
    """A white rounded box on black, RGB, in the form gen_inpaint reads. Rounded: square corners of a hand's box
    reach into clothes and background, and the repaint there shows as a visible patch."""
    from PIL import Image, ImageDraw

    mask = Image.new("L", size, 0)
    left, top, right, bottom = pixel_box(box, size)
    radius = round(min(right - left, bottom - top) * 0.3)
    ImageDraw.Draw(mask).rounded_rectangle((left, top, right, bottom), radius=radius, fill=255)
    mask.convert("RGB").save(path)
    return path


def new_run_dir(root, now=None):
    path = os.path.join(root, f"auto_inpaint_{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}")
    os.makedirs(path, exist_ok=True)
    return path


def _write_manifest(run_dir, meta, regions, records):
    tmp = os.path.join(run_dir, "manifest.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({**meta, "regions": regions, "variants": records}, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(run_dir, "manifest.json"))


def run(
    image_path,
    variants,
    seed,
    *,
    propose,
    repaint,
    guard,
    start_temp_c,
    should_stop,
    run_dir,
    meta=None,
    log=print,
    image_size=None,
):
    """Yield one record per finished variant: {"variant", "seed", "path", "error", "seconds"}.

    propose(image_path) -> regions (parse_regions' form; may raise). repaint(image_path, mask_path, fix, seed, stem)
    -> the repainted picture's path. image_size is (width, height), read from the file when not given.
    The GPU rules are the batch's: one guard.before_batch, then before every repaint a wait for the card to cool.
    A variant that fails is recorded and the next one still runs. manifest.json in run_dir is rewritten after every
    variant. Nothing is yielded when Qwen finds no wrong part (the log says so)."""
    if not os.path.isfile(image_path):
        raise AutoInpaintError(f"找不到圖片：{image_path}")
    variants = check_limits(variants)
    meta = {**(meta or {}), "source": image_path, "seed": int(seed)}
    guard.before_batch(max_start_temp_c=start_temp_c)
    log("Qwen 看圖找出壞掉的部位…")
    regions = propose(image_path)
    if not regions:
        log("Qwen 沒有找到需要重畫的部位，不重畫")
        _write_manifest(run_dir, meta, [], [])
        return
    if variants * len(regions) > MAX_TOTAL:
        variants = max(1, MAX_TOTAL // len(regions))
        log(f"部位 {len(regions)} 個，版本數降到 {variants}（一次最多重畫 {MAX_TOTAL} 次）")
    if image_size is None:
        from PIL import Image

        with Image.open(image_path) as img:
            image_size = img.size
    for i, region in enumerate(regions, 1):
        log(f"  部位 {i}：{region['part']}｜{region['fix']}")
    shown = [{**r, "box": list(r["box"])} for r in regions]
    records = []
    for v in range(variants):
        if should_stop():
            log("已停止")
            return
        record = {"variant": v + 1, "seed": int(seed) + v * SEED_STEP, "path": None, "error": None, "seconds": None}
        started = time.time()
        current = image_path
        try:
            for i, region in enumerate(regions):
                if should_stop():
                    raise AutoInpaintError("已停止")
                guard.before_image()
                guard.wait_until_cool()
                mask = write_mask(os.path.join(run_dir, f"mask_{i + 1}.png"), image_size, region["box"])
                part_seed = int(seed) + v * SEED_STEP + i
                current = repaint(current, mask, region["fix"], part_seed, f"v{v + 1:02d}_p{i + 1}")
                log(f"  版本 {v + 1}/{variants} 部位 {i + 1}/{len(regions)} 完成")
            record["path"] = current
        except Exception as exc:  # noqa: BLE001 - one failed variant is recorded, the next one still runs
            record["error"] = str(exc) or type(exc).__name__
            log(f"  版本 {v + 1} 失敗：{record['error']}")
        record["seconds"] = round(time.time() - started)
        records.append(record)
        _write_manifest(run_dir, meta, shown, records)
        yield record
