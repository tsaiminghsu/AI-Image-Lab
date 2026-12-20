"""Old vs new Qwen chat rules (chat_target) on the same scenes, for CyberRealistic Pony, Z-Image Turbo and Qwen-Image.

Each step is its own command, so the GPU parts each need their own go:
  list     print the scenes (prompt_compare_scenes.json) and what to look for
  prompts  ask the local Qwen (the chat card) once per scene x model x rules; the Ollama seed is fixed per scene and
           model, so old and new differ only by the rules
  render   draw every prompt on the picture card with the same image seed for old and new (--dry-run spends nothing)
  sheet    index.html: per scene the request, what to look for, and old | new side by side for each model, with checks
The old rules are the wording chat_target had on 2026-11-26 before the change, and clean() without the solo / framing
steps (old_rules()). Pictures go through generate_character._build_prompt_and_negative like every other path, so the
safety negatives and the cfg floor are the same.
"""

import argparse
import contextlib
import dataclasses
import datetime
import html
import json
import os
import re
import shutil
import time

import chat_target as ct
import comfyui_client as client
import generate_character as gc
import prompt_chat as pc
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
SCENES_JSON = os.path.join(HERE, "prompt_compare_scenes.json")
RUNS_DIR = os.path.join(REPO_ROOT, "outputs", "reports", "prompt_compare")
THERMAL_DIR = os.path.join(REPO_ROOT, "outputs", "thermal")

MODELS = {  # seconds: a rough time per picture on the 5060 Ti (CHANGELOG 2026-11-26), only for the dry-run estimate
    "pony": {"target": "pony", "checkpoint": "cyberrealistic_pony", "label": "CyberRealistic Pony", "seconds": 25},
    "zimage": {"target": "zimage", "checkpoint": "z_image_turbo", "label": "Z-Image Turbo", "seconds": 30},
    "qwen_image": {"target": "qwen_image", "checkpoint": "qwen_image_2_1", "label": "Qwen-Image 2.1", "seconds": 135},
}
ARMS = ("old", "new")
ARM_NAMES = {"old": "舊規則", "new": "新規則"}
WIDTH, HEIGHT = 832, 1216
SEED_BASE = 7_000_000  # companion_scenes 5_000_000, ad_keyvisuals 4_000_000, asset_library 3_000_000
QWEN_PAUSE_SECONDS = 2.0  # between chat calls: the 2070 reached 82°C on 70 calls in a row (CHANGELOG 2026-11-05)

# chat_target's wording before the 2026-11-26 change, kept here only to compare against
OLD_WORDING = {
    "zimage": (
        "two or three plain sentences for a natural-language image model: the first says who or what and what happens, the "
        "second the place, the light and the framing; no tag lists"
    ),
    "pony": (
        "one line of comma-separated booru-style tags for an SDXL Pony model (subject, clothing, pose, expression, place, "
        "light, camera), at most 35 words; begin with 1woman or 1man, or with no humans, scenery when nobody is in it; no "
        "sentences, and no score_, source_, rating_ or style tags"
    ),
    "qwen_image": (
        "two to four plain sentences for a natural-language image model that follows detail well: the first says who or "
        "what, the clothing and what happens, the next ones the place, where things are in it, the light and the framing; "
        "no tag lists"
    ),
}  # fmt: skip
OLD_LABELS = {"pony": "Pony（booru 標籤）"}
NEW_STEPS = ("_solo", "_frame_tags", "_frame_sentence")  # clean() calls these by name; the old rules had none of them


@contextlib.contextmanager
def old_rules():
    """chat_target as it was before the change, for the length of the with block; everything is put back after."""
    targets = dict(ct.TARGETS)
    steps = {name: getattr(ct, name) for name in NEW_STEPS}
    try:
        for key, wording in OLD_WORDING.items():
            ct.TARGETS[key] = dataclasses.replace(ct.TARGETS[key], wording=wording,
                                                  label=OLD_LABELS.get(key, ct.TARGETS[key].label))  # fmt: skip
        ct._solo = lambda entries, asked: entries
        ct._frame_tags = lambda entries, asked: entries
        ct._frame_sentence = lambda body, asked: body
        yield
    finally:
        ct.TARGETS.clear()
        ct.TARGETS.update(targets)
        for name, fn in steps.items():
            setattr(ct, name, fn)


def rules(arm):
    if arm not in ARMS:
        raise gc.UsageError(f"規則只有 {', '.join(ARMS)}，不是 {arm!r}")
    return old_rules() if arm == "old" else contextlib.nullcontext()


def load_scenes(path=SCENES_JSON):
    with open(path, encoding="utf-8") as f:
        scenes = json.load(f)["scenes"]
    ids = [s["id"] for s in scenes]
    if len(set(ids)) != len(ids):
        raise gc.UsageError(f"{path} 有重複的 id")
    for s in scenes:
        missing = {"id", "ask", "people", "text", "focus", "look"} - set(s)
        if missing or s["people"] not in (0, 1, 2):
            raise gc.UsageError(f"場景 {s.get('id')} 格式不對（缺 {sorted(missing)} 或 people 不是 0／1／2）")
    return scenes


def pick(scenes, ids=None, models=None):
    """The scenes and model keys asked for (all when None); an unknown name is an error, not silently nothing."""
    unknown = sorted(set(ids or ()) - {s["id"] for s in scenes}) + sorted(set(models or ()) - set(MODELS))
    if unknown:
        raise gc.UsageError(f"沒有這些場景或模型：{unknown}（模型：{', '.join(MODELS)}）")
    chosen = [s for s in scenes if not ids or s["id"] in ids]
    return chosen, [m for m in MODELS if not models or m in models]


def seed_for(scenes, ident):
    """One image seed per scene: the same for every model and both rule sets."""
    return SEED_BASE + 10 * [s["id"] for s in scenes].index(ident)


def qwen_seed(scenes, ident, model):
    return seed_for(scenes, ident) + list(MODELS).index(model)


def jobs(scenes, models):
    """(scene, model, arm), grouped by model so the picture card loads each model once."""
    return [(s, m, arm) for m in models for s in scenes for arm in ARMS]


def key(scene, model, arm):
    return f"{scene['id']}|{model}|{arm}"


def run_dir(run):
    if not re.fullmatch(r"[\w.-]+", run or ""):
        raise gc.UsageError(f"--run 只能用英數字、底線、點、減號：{run!r}")
    return os.path.join(RUNS_DIR, run)


def _read(path, default):
    if not os.path.isfile(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def seeded_post(seed, post=requests.post):
    """requests.post with a fixed Ollama seed added to the options prompt_chat sends (temperature stays as it is)."""

    def send(url, json=None, timeout=None, **kw):
        body = dict(json or {})
        body["options"] = dict(body.get("options") or {}, seed=seed)
        return post(url, json=body, timeout=timeout, **kw)

    return send


def ask_qwen(scene, model, arm, seed, *, chat=pc.chat, post=requests.post):
    """Qwen's block for one scene, model and rule set: {"prompt", "reply"} or {"error"}."""
    with rules(arm):
        try:
            reply = chat([], scene["ask"], target=MODELS[model]["target"], post=seeded_post(seed, post))
        except pc.ChatError as exc:
            return {"error": str(exc)}
    block = pc.extract_block(reply)
    return {"prompt": block, "reply": reply} if block else {"error": "回覆裡沒有 prompt 區塊", "reply": reply}


_QUOTED = '["“「『]'


def checks(scene, model, prompt):
    """What the text of a prompt can say about the rules, before any picture: name -> True / False."""
    out = {}
    tags = model == "pony"
    entries = [e.strip().lower() for e in prompt.split(",")] if tags else []
    framing = ct.asked_framing(scene["ask"])
    if framing and scene["people"]:
        out["構圖"] = framing in entries if tags else bool(ct.FRAMINGS[framing][1].search(prompt))
    if tags and scene["people"] == 1:
        out["solo"] = "solo" in entries
    if tags and scene["people"] == 2:
        out["沒有 solo"] = "solo" not in entries
    if scene["people"] == 0:
        out["沒有人物字"] = not ct._PERSON.search(prompt.replace("no humans", ""))
    if scene["text"]:
        out["字"] = bool(re.search(_QUOTED + re.escape(scene["text"]), prompt)) if not tags else scene["text"] in prompt
    return out


def make_prompts(scenes, models, folder, *, force=False, chat=pc.chat, post=requests.post, sleep=time.sleep,
                 pause=QWEN_PAUSE_SECONDS, log=print):
    """Ask Qwen for what is missing in folder/prompts.json; saved after every answer, so a stop keeps the rest."""
    path = os.path.join(folder, "prompts.json")
    data = _read(path, {})
    every = load_scenes()  # seeds come from the whole list, so a subset run gets the same seeds
    asked = 0
    for scene, model, arm in jobs(scenes, models):
        k = key(scene, model, arm)
        if k in data and "prompt" in data[k] and not force:
            continue
        if asked and pause:
            sleep(pause)
        started = time.time()
        got = ask_qwen(scene, model, arm, qwen_seed(every, scene["id"], model), chat=chat, post=post)
        got.update(seconds=round(time.time() - started, 1), qwen_seed=qwen_seed(every, scene["id"], model),
                   asked=scene["ask"], checks=checks(scene, model, got.get("prompt") or ""), at=_now())
        data[k] = got
        _write(path, data)
        asked += 1
        log(f"{k}: {got.get('prompt') or got.get('error')}")
    return data


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def image_path(folder, scene, model, arm):
    return os.path.join(folder, "images", model, f"{scene['id']}_{arm}.png")


def build_request(scene, model, prompt, seed):
    """Positive, negative and size for one picture, through the shared assembly (score tags for Pony, safety
    negatives for all). A group or a sign turns off the solo / text quality negatives, the same for both rule sets."""
    positive, negative = gc._build_prompt_and_negative(
        prompt, "", "safe", None, None, None, MODELS[model]["checkpoint"],
        solo=scene["people"] <= 1, allow_text=bool(scene["text"]),
    )
    return {"prompt": positive, "negative_prompt": negative, "seed": seed, "width": WIDTH, "height": HEIGHT}


def submit(model, req, prefix):
    if model == "pony":
        return client.submit_txt2img_generation(
            req["prompt"], req["negative_prompt"], req["seed"], prefix, width=req["width"], height=req["height"],
            checkpoint=client.CHECKPOINTS["cyberrealistic_pony"], lora_strength=0.0)  # fmt: skip
    if model == "zimage":
        return client.submit_txt2img_generation_zimage(
            req["prompt"], req["negative_prompt"], req["seed"], prefix, width=req["width"], height=req["height"])
    return client.submit_txt2img_generation_qwen_image21(
        req["prompt"], req["negative_prompt"], req["seed"], prefix, width=req["width"], height=req["height"])


def pending(scenes, models, folder, prompts, *, force=False):
    """The pictures that have a prompt and no file yet."""
    return [(s, m, a) for s, m, a in jobs(scenes, models)
            if "prompt" in prompts.get(key(s, m, a), {}) and (force or not os.path.isfile(image_path(folder, s, m, a)))]  # fmt: skip


def estimate(todo):
    by_model = {}
    for _, m, _ in todo:
        by_model[m] = by_model.get(m, 0) + 1
    return by_model, sum(MODELS[m]["seconds"] * n for m, n in by_model.items())


def render(scenes, models, folder, *, force=False, send=submit, server_up=client.is_server_running, before_each=None,
           log=print):
    """Draw what is missing, one picture at a time; before_each(scene, model, arm) runs first (the cooling gate)."""
    prompts = _read(os.path.join(folder, "prompts.json"), {})
    todo = pending(scenes, models, folder, prompts, force=force)
    if todo and not server_up():
        raise gc.UsageError("ComfyUI 沒有在跑。先啟動它（或加 --start-comfyui），再 render")
    every = load_scenes()
    made = []
    for scene, model, arm in todo:
        before = before_each(scene, model, arm) if before_each else None
        req = build_request(scene, model, prompts[key(scene, model, arm)]["prompt"], seed_for(every, scene["id"]))
        dest = image_path(folder, scene, model, arm)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        started = time.time()
        raw = send(model, req, f"prompt_compare_{model}_{scene['id']}_{arm}")
        seconds = round(time.time() - started, 1)
        shutil.move(raw, dest)
        _write(dest[:-4] + ".json", dict(req, scene=scene["id"], model=model, arm=arm, seconds=seconds,
                                         start_temp_c=(before or {}).get("temp_c"), at=_now()))  # fmt: skip
        log(f"{model} {scene['id']} {arm}: seed {req['seed']} {seconds}s")
        made.append(seconds)
    return made


def sheet_html(scenes, models, folder):
    """One page: per scene the request and what to look for, and per model old | new with the prompt and checks."""
    prompts = _read(os.path.join(folder, "prompts.json"), {})
    esc = html.escape
    parts = [
        "<!doctype html><meta charset='utf-8'><title>提示詞新舊對照</title><style>"
        "body{font-family:system-ui,'Microsoft JhengHei',sans-serif;margin:16px;background:#fafafa;color:#222}"
        "section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:0 0 20px}"
        "h2{margin:0 0 4px;font-size:18px}.look{color:#a33;margin:0 0 10px}"
        ".row{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin:8px 0 14px}"
        ".row h3{grid-column:1/-1;margin:0;font-size:15px}figure{margin:0}img{width:100%;border-radius:4px}"
        ".none{aspect-ratio:832/1216;background:#eee;display:grid;place-items:center;color:#888}"
        "figcaption{font-size:12px;line-height:1.45;word-break:break-word}.ok{color:#17702f}.no{color:#b3261e}"
        ".arm{font-weight:600}</style>",
        "<h1>提示詞新舊對照</h1><p>同一個場景、同一個 seed：左邊是舊規則，右邊是新規則。紅字是看圖要看的地方；"
        "✓／✗ 是只看提示詞文字的檢查，不是看圖的結果。</p>",
    ]
    for scene in scenes:
        parts.append(f"<section><h2>{esc(scene['ask'])}</h2><p class='look'>看：{esc(scene['look'])}</p>")
        for model in models:
            parts.append(f"<div class='row'><h3>{esc(MODELS[model]['label'])}</h3>")
            for arm in ARMS:
                item = prompts.get(key(scene, model, arm), {})
                img = image_path(folder, scene, model, arm)
                rel = os.path.relpath(img, folder).replace(os.sep, "/")
                pic = f"<img src='{esc(rel)}' loading='lazy'>" if os.path.isfile(img) else "<div class='none'>未生成</div>"
                marks = " ".join(f"<span class='{'ok' if v else 'no'}'>{'✓' if v else '✗'} {esc(n)}</span>"
                                 for n, v in item.get("checks", {}).items())  # fmt: skip
                text = esc(item.get("prompt") or item.get("error") or "（還沒問 Qwen）")
                parts.append(f"<figure>{pic}<figcaption><span class='arm'>{ARM_NAMES[arm]}</span> {marks}<br>{text}"
                             "</figcaption></figure>")
            parts.append("</div>")
        parts.append("</section>")
    return "".join(parts)


def summary(scenes, models, folder):
    """Per model and rule set: how many text checks passed, of how many."""
    prompts = _read(os.path.join(folder, "prompts.json"), {})
    out = {}
    for scene, model, arm in jobs(scenes, models):
        got = prompts.get(key(scene, model, arm), {}).get("checks", {})
        cell = out.setdefault(model, {}).setdefault(arm, [0, 0])
        cell[0] += sum(got.values())
        cell[1] += len(got)
    return out


def _cooling_gate(thermal, start_temp):
    import gpu_guard

    def gate(scene, model, arm):
        gpu_guard.before_image()
        cooled = gpu_guard.wait_until_cool(start_temp)
        thermal.mark(f"start {model} {scene['id']} {arm}")
        return cooled

    return gate


def main(argv=None):
    p = argparse.ArgumentParser(description="old vs new Qwen chat rules on fixed scenes (Pony / Z-Image / Qwen-Image)")
    p.add_argument("--run", default=None, help="folder name under outputs/reports/prompt_compare (default: today)")
    p.add_argument("--ids", help="comma-separated scene ids (default: all)")
    p.add_argument("--models", help=f"comma-separated: {', '.join(MODELS)} (default: all)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="print the scenes")
    q = sub.add_parser("prompts", help="ask the local Qwen (uses the chat card)")
    q.add_argument("--force", action="store_true", help="ask again even when a prompt is saved")
    r = sub.add_parser("render", help="draw the pictures (uses the picture card)")
    r.add_argument("--force", action="store_true")
    r.add_argument("--dry-run", action="store_true", help="list what would be drawn and the time, spend nothing")
    r.add_argument("--start-comfyui", action="store_true")
    r.add_argument("--start-temp", type=float, default=None, help="start each picture at or below this °C")
    sub.add_parser("sheet", help="write index.html")
    args = p.parse_args(argv)

    scenes, models = pick(load_scenes(), args.ids and args.ids.split(","), args.models and args.models.split(","))
    folder = run_dir(args.run or f"{datetime.date.today():%Y%m%d}")
    if args.cmd == "list":
        for s in scenes:
            framing = ct.asked_framing(s["ask"]) or "-"
            print(f"{s['id']:<20} 人數 {s['people']}  構圖 {framing:<12} {s['ask']}\n{'':<22}看：{s['look']}")
        print(f"{len(scenes)} 個場景 × {len(models)} 個模型 × 新舊 2 組 = {len(scenes) * len(models) * 2} 張")
    elif args.cmd == "prompts":
        started = time.time()
        make_prompts(scenes, models, folder, force=args.force)
        print(json.dumps({"seconds": round(time.time() - started), "checks": summary(scenes, models, folder)},
                         ensure_ascii=False))  # fmt: skip
    elif args.cmd == "render":
        prompts = _read(os.path.join(folder, "prompts.json"), {})
        todo = pending(scenes, models, folder, prompts, force=args.force)
        if args.dry_run:
            by_model, seconds = estimate(todo)
            no_prompt = len(jobs(scenes, models)) - len([1 for s, m, a in jobs(scenes, models) if "prompt" in
                                                         prompts.get(key(s, m, a), {})])  # fmt: skip
            print(f"[dry-run] 待生成 {len(todo)} 張 {by_model}，約 {seconds // 60} 分鐘（不含降溫等待）；"
                  f"{no_prompt} 組還沒有提示詞（先跑 prompts）。未動用 GPU")
            return
        import gpu_guard

        if args.start_comfyui and not client.is_server_running():
            print("啟動 ComfyUI ...", flush=True)
            client.start_server(startup_timeout=300, extra_args=["--disable-smart-memory"])
        os.makedirs(THERMAL_DIR, exist_ok=True)
        thermal = gpu_guard.ThermalLog(os.path.join(
            THERMAL_DIR, f"prompt_compare_{datetime.datetime.now():%Y%m%d-%H%M%S}.csv")).start()
        started, made = time.time(), []
        try:
            made = render(scenes, models, folder, force=args.force, before_each=_cooling_gate(thermal, args.start_temp))
        except gpu_guard.GpuBusy as exc:
            raise gc.UsageError(str(exc)) from None
        finally:
            print(json.dumps({"made": len(made), "wall_seconds": round(time.time() - started),
                              "thermal": thermal.stop()}, ensure_ascii=False), flush=True)  # fmt: skip
    if args.cmd in ("render", "sheet"):
        path = os.path.join(folder, "index.html")
        os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(sheet_html(scenes, models, folder))
        print(path)


if __name__ == "__main__":
    try:
        main()
    except gc.UsageError as exc:
        raise SystemExit(str(exc)) from None
