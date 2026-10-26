"""Templates made from picked pictures of the 🧬 人物產生器 (or any Pony x Z-Image batch): a name, the prompt that made the
picture, its seed and a copy of the picture as the thumbnail. Choosing a template later puts that prompt (and seed) back into
a prompt box, so a look that came out well is one click away instead of a copy-paste from a manifest.

A picture is found again from the seed in its wall caption ("#2 · prompt 2 · seed 163692658"): every batch writes a
manifest.json with the English prompt of each job, and the seeds of a batch are unique random 31-bit numbers. Nothing here
imports gradio or a model, so it is tested offline. Templates live in outputs/persona_templates/ (one json + one picture
each, outputs/ is not tracked).
"""

import glob
import json
import os
import re
import shutil
import time

import generate_character as gc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE_DIR = os.path.join(ROOT, "outputs", "persona_templates")
BATCH_ROOT = os.path.join(ROOT, "training", "reference_candidates")
MAX_NAME = 40
ID_PATTERN = re.compile(r"^\d{8}_\d{6}_\d{1,10}$")  # the only shape an id has: it becomes a file name, so nothing else is accepted


def seed_from_caption(caption):
    """The seed written in a result-wall caption, or None."""
    found = re.search(r"seed\s*(\d+)", str(caption or ""))
    return int(found.group(1)) if found else None


def find_job(seed, batch_root=None):
    """The finished job with this seed from the newest batch manifest that has it, or None:
    {"prompt": English prompt, "zimage_prompt", "seed", "image": path of the picture (the Z-Image one when there is
    one), "base": path of the Pony base picture or None, "batch": folder}."""
    batch_root = batch_root or BATCH_ROOT
    for manifest in sorted(glob.glob(os.path.join(batch_root, "ponyz_batch_*", "manifest.json")), reverse=True):
        try:
            with open(manifest, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        for job in data.get("jobs", []):
            if job.get("seed") == seed and job.get("status") == "ok":
                english = job.get("english") or {}
                image = job.get("final") or job.get("base")
                if english.get("pony") and image and os.path.isfile(image):
                    return {
                        "prompt": english["pony"],
                        "zimage_prompt": english.get("zimage"),
                        "seed": seed,
                        "image": image,
                        "base": job["base"] if job.get("base") and os.path.isfile(job["base"]) else None,
                        "batch": os.path.dirname(manifest),
                    }
    return None


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def save(name, job, template_dir=None, now=None):
    """Store `job` (from find_job) as a template called `name` and return the template dict."""
    template_dir = template_dir or TEMPLATE_DIR
    name = (name or "").strip()
    if not name:
        raise gc.UsageError("請幫模板取個名字")
    if len(name) > MAX_NAME:
        raise gc.UsageError(f"模板名字最多 {MAX_NAME} 個字，現在 {len(name)} 個")
    if not job:
        raise gc.UsageError("請先在結果牆點一張圖")
    os.makedirs(template_dir, exist_ok=True)
    template_id = f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}_{job['seed']}"
    image_name = template_id + os.path.splitext(job["image"])[1].lower()
    shutil.copyfile(job["image"], os.path.join(template_dir, image_name))
    template = {
        "id": template_id,
        "name": name,
        "prompt": job["prompt"],
        "zimage_prompt": job.get("zimage_prompt"),
        "seed": job["seed"],
        "image": image_name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
    }
    _write_json(os.path.join(template_dir, template_id + ".json"), template)
    return template


def list_templates(template_dir=None):
    """Every readable template, newest first (an unreadable or half-written file is skipped, never an error)."""
    template_dir = template_dir or TEMPLATE_DIR
    found = []
    for path in glob.glob(os.path.join(template_dir, "*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if ID_PATTERN.match(str(data["id"])) and data["name"] and data["prompt"] and isinstance(data["seed"], int):
                data["path"] = os.path.join(template_dir, str(data["image"]))
                found.append(data)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(found, key=lambda t: t["id"], reverse=True)


def gallery_items(template_dir=None):
    """(picture path, name) pairs for a gallery, newest first; a template whose picture went missing is left out."""
    return [(t["path"], t["name"]) for t in list_templates(template_dir) if os.path.isfile(t["path"])]


def get(template_id, template_dir=None):
    for template in list_templates(template_dir):
        if template["id"] == template_id:
            return template
    raise gc.UsageError("找不到這個模板（可能已經刪掉了）")


def delete(template_id, template_dir=None):
    template_dir = template_dir or TEMPLATE_DIR
    template = get(template_id, template_dir)  # also proves the id has the safe shape before it touches a path
    for path in (os.path.join(template_dir, template["id"] + ".json"), template["path"]):
        if os.path.isfile(path):
            os.remove(path)


def add_to_lines(lines_text, prompt, limit):
    """`prompt` as a new last line of a one-prompt-per-line box; refuses past `limit` lines or when it is already there."""
    lines = [line for line in (lines_text or "").splitlines() if line.strip()]
    if prompt in lines:
        raise gc.UsageError("清單裡已經有這一行了")
    if len(lines) >= limit:
        raise gc.UsageError(f"清單最多 {limit} 行，請先刪掉幾行")
    return "\n".join([*lines, prompt])


def describe(template):
    """The text shown under the template gallery."""
    return f"**{template['name']}**　seed {template['seed']}　{template['created']}\n\n`{template['prompt']}`"
