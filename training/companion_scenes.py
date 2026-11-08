"""New backdrops and keepsake pictures for ai-companion's 一起玩 outings, rendered on the local picture card.

ai-companion (D:\\NSFW\\ai-companion, frontend/lib/scenes.ts) gives every beat of every outing a photo. Twelve beats
borrow a picture of another place: the shopping street is the night neon street, "finding clothes" is a bookstore, the
mountain trip is a lakeside dock, the photo booth is a white studio, and so on. This module holds a picture of each of
those places, plus four pictures of ruoxi (若曦) at the new places, and renders them locally with Z-Image Turbo (Apache-2.0,
so the commercial app may use them).

    companion_scenes.py check                        print the list and write projects/companion_scenes/CATALOG.md
    companion_scenes.py render [--ids a,b] [--letters A,B] [--dry-run] [--start-comfyui]
                                                     render on the local card; every picture waits for the card to cool
    companion_scenes.py review <id> <letter> ok|reject [--note ...]
                                                     record what a person saw (the tool never judges a picture)
    companion_scenes.py sheet                        projects/companion_scenes/index.html, every picture with its status

Rules this follows (CLAUDE.md, the owner's choices):
- Prompts go through generate_character._build_prompt_and_negative, so the age-safety negatives are always there, and
  cfg is floored at comfyui_client.SAFETY_MIN_CFG.
- Before every picture: the chat model is unloaded if it shares the card (gpu_guard.before_image) and the card cools to
  the start limit (gpu_guard.wait_until_cool). A batch leaves outputs/thermal/companion_scenes_*.csv with temperature
  and video memory every 5 s. The gate is never switched off here.
- Places: nobody in them, no readable lettering. People: ruoxi only, worded as "early twenties" (ad_keyvisuals.look_for:
  "aged 23" draws much older faces), modest clothes, alone in the frame, the camera is the user's eyes.
- Z-Image has no reference picture, so ruoxi here is the same kind of woman as the app's avatar, not the same face.
- A person looks at every picture and records ok / reject with `review`; only ok pictures are ready to import.
"""

import argparse
import datetime
import html
import json
import os
import shutil
import time

import ad_keyvisuals as kv
import concept_stills as cs
import generate_character as gc

client = cs.client
REPO_ROOT = cs.REPO_ROOT
ROOT = os.path.join(REPO_ROOT, "projects", "companion_scenes")
IMAGES_DIR = os.path.join(ROOT, "images")
CATALOG_MD = os.path.join(ROOT, "CATALOG.md")
REVIEW_JSON = os.path.join(ROOT, "review.json")
SHEET_HTML = os.path.join(ROOT, "index.html")
THERMAL_DIR = os.path.join(REPO_ROOT, "outputs", "thermal")

MODEL_KEY = cs.MODEL_KEY  # z_image_turbo
SEED_BASE = 5_000_000  # asset_library uses 3_000_000, ad_keyvisuals 4_000_000
LETTERS = ("A", "B", "C", "D")  # A, B the first round; C, D only to redo a pair a person rejected (new seeds)
FIRST_ROUND = ("A", "B")
STEPS = 8
CFG = 2.0
PLACE_SIZE = (1024, 1024)  # the app's stage crops a square render with object-position, like the 768px ones it has
PERSON_SIZE = (720, 1280)  # 9:16, the keepsake / promo frame
OK, REJECT = "ok", "reject"

PLACE_STYLE = (
    "photograph of an empty place, photorealistic, natural colours, high detail, realistic lighting, 35mm lens, "
    "sharp focus"
)
# Z-Image puts a stranger into an "empty" street unless told twice; the scene library learned the same with juggernaut.
NO_PEOPLE = (
    "person, people, man, woman, human, human face, figure, silhouette, pedestrian, passer-by, crowd, "
    "reflection of a person, mannequin, text, lettering, writing, chinese characters, calligraphy, signage, sign board, "
    "logo, brand name, watermark"
)
PLACE_NEGATIVE = "anime, cartoon, painting, illustration, 3d render, overexposed, underexposed, blurry"

# ruoxi's outfit for these pictures: covers shoulders and chest, the same in all four so they read as one day out
RUOXI_OUTFIT = "a cream crew-neck knit top, a light beige trench coat and straight blue jeans, small pearl drop earrings"
RUOXI_NEGATIVE = "outstretched arm, extended arm, selfie, arm reaching toward the camera, hand reaching toward the camera"
# measured 2026-11-05: the lantern street came back with 2-4 passers-by behind her in both takes although the negative
# already said "a second person"; a place is only empty when the positive says so and the negative names the walkers
BACKGROUND_EMPTY = "Nobody else anywhere in the picture: the place behind her is completely empty"
BACKGROUND_NEGATIVE = "people in the background, passers-by, pedestrians, people walking, figures in the distance"

# id, outing, beat, the backdrop the app shows now (frontend/lib/scenes.ts), 中文名, prompt, extra negative
PLACES = [
    ("shopping_street_day", "shopping", "area", "nightNeonStreet", "白天的商店街",
     "a quiet pedestrian shopping street on a sunny afternoon, small boutique shop fronts with large clean glass windows, "
     "potted plants by the doors, pale paving stones, soft warm sunlight, the street completely empty", ""),
    ("clothing_rack", "shopping", "find", "bookstore", "服飾店衣架",
     "inside a small bright clothing boutique, a wooden rail of neatly hung pastel shirts and knit sweaters on wooden "
     "hangers, a table of folded clothes, light wooden floor, warm spotlights, nobody in the shop", ""),
    ("fitting_room", "shopping", "try_on", "minimalistRoom", "試衣間",
     "a boutique fitting room corner, a beige linen curtain half open on a brass rail, a small upholstered stool, "
     "a hook with an empty wooden hanger, warm soft light, cream walls, nobody there", "mirror"),
    ("train_window", "travel", "how", "parkTreesB", "火車窗景",
     "inside a quiet local train carriage in the morning, rows of empty blue seats, a large window showing green rice "
     "fields and distant mountains passing by, sunlight falling across the seats, nobody aboard", ""),
    ("mountain_trail", "travel", "first.mountain", "lakesideDock", "山間步道",
     "a forest hiking trail with wooden steps leading up a green mountainside, tall cedar trees, soft mist between the "
     "trunks, morning light, the trail empty", ""),
    ("old_street_day", "travel", "first.old_street", "cityStreetA", "白天的老街",
     "a Taiwanese old street in the daytime, two-storey red brick arcade buildings with arched walkways, closed wooden "
     "shop shutters, plain red paper lanterns hanging under the arches, stone paving, the street empty", ""),
    ("mountain_dusk", "travel", "night.mountain", "lakesideDock (dusk)", "山上黃昏",
     "a mountain viewpoint at dusk, a weathered wooden railing in the foreground, layers of blue mountain ridges fading "
     "into the distance, a pink and orange sky, nobody there", ""),
    ("old_street_lanterns", "travel", "night.old_street", "nightNeonStreet", "老街燈籠夜",
     "a Taiwanese old street at night, rows of glowing plain red paper lanterns strung over a red brick arcade, closed "
     "wooden shutters, wet stone paving reflecting the warm lights, the street empty and quiet", ""),
    ("photo_booth", "photo", "spot.booth", "studioWhite", "拍貼機內部",
     "inside an empty photo booth, a small padded bench, a plain pastel pink curtain as the backdrop, a round ring "
     "light above, soft even light, cosy and bright, nobody inside", "screen, buttons with text"),
    ("cafe_storefront", "coffee", "shop", "cityStreetB", "咖啡店門口",
     "the front of a small cozy coffee shop on a quiet side street, a wooden door and a large window glowing with warm "
     "light, a potted olive tree beside the door, a small blank chalkboard stand, late afternoon, nobody outside", ""),
    ("museum_plaza_dusk", "exhibition", "after", "rooftopSunset", "美術館外的黃昏廣場",
     "a plaza outside a modern concrete art museum at dusk, a long shallow reflecting pool, wide stone steps, soft "
     "lights just coming on, a calm purple sky, the plaza empty", ""),
    ("hilltop_bench", "night_view", "view.secret_spot", "rooftopSunset (dusk)", "山頂長椅夜景",
     "a single wooden bench on a grassy hilltop at night, one warm lamp post beside it, a city of glittering lights "
     "spread far below, a deep blue starry sky, nobody there", ""),
]

# id, outing, place it belongs with, 中文名, what she does, light, extra negative
PEOPLE = [
    ("ruoxi_fitting_room", "shopping", "fitting_room", "若曦在試衣間前",
     "standing in front of a boutique fitting-room curtain, holding a pastel knit cardigan on a wooden hanger against "
     "herself with one hand, asking with a playful smile what you think",
     "warm soft boutique light, the face evenly lit", "other people, mirror, lettering"),
    ("ruoxi_train_window", "travel", "train_window", "若曦在火車窗邊",
     "sitting in a window seat of a quiet local train, turning from the window to smile at you, hands resting in her "
     "lap, green rice fields passing outside",
     "bright morning sunlight from the window, the face clearly lit", "other passengers, lettering"),
    ("ruoxi_old_street_lanterns", "travel", "old_street_lanterns", "若曦在老街燈籠下",
     "standing on a quiet Taiwanese old street under rows of glowing plain red paper lanterns, looking back at you over "
     "her shoulder with a gentle smile, hands relaxed at her sides",
     "warm lantern light on the face, a deep blue night sky", "other people, crowd, chinese characters, lettering"),
    ("ruoxi_photo_booth", "photo", "photo_booth", "若曦在拍貼機裡",
     "sitting on the bench inside a photo booth in front of a plain pastel pink curtain, leaning a little toward the "
     "camera with a bright playful smile, both hands resting on her knees",
     "soft even ring light, the face evenly lit", "other people, screen, lettering, peace sign"),
]


def _place_entry(index, row):
    ident, outing, beat, replaces, zh, text, negative = row
    return {"id": ident, "kind": "place", "outing": outing, "beat": beat, "replaces": replaces, "zh": zh,
            "text": text, "negative": f"{NO_PEOPLE}, {PLACE_NEGATIVE}" + (f", {negative}" if negative else ""),
            "size": PLACE_SIZE, "seed_base": SEED_BASE + index * 10}


def _person_entry(index, row, bible):
    ident, outing, place, zh, action, light, negative = row
    who = kv.look_for("ruoxi")
    text = (f"first-person point of view, a medium shot from the waist up, the woman is the only person in the frame. "
            f"{who}, wearing {RUOXI_OUTFIT}. She is {action}. {BACKGROUND_EMPTY}. Lighting: {light}")
    return {"id": ident, "kind": "person", "outing": outing, "place": place, "character": "ruoxi",
            "age": gc.CHARACTERS["ruoxi"]["age"], "zh": zh, "text": text,
            "negative": f"{kv.PERSON_NEGATIVE}, {BACKGROUND_NEGATIVE}, {RUOXI_NEGATIVE}, {negative}",
            "size": PERSON_SIZE, "seed_base": SEED_BASE + 500 + index * 10, "style": bible["style_positive"]}


def build_entries(bible=None):
    bible = bible or cs.load_bible(kv.BIBLE_ROOT)
    entries = [_place_entry(i, row) for i, row in enumerate(PLACES)]
    entries += [_person_entry(i, row, bible) for i, row in enumerate(PEOPLE)]
    ids = [e["id"] for e in entries]
    if len(set(ids)) != len(ids):
        raise gc.UsageError("companion_scenes 有重複的 id")
    return entries


def seed_for(entry, letter):
    return entry["seed_base"] + LETTERS.index(letter) + 1


def build_request(entry, letter, bible=None):
    """Prompt, negative and sampler for one picture, no I/O. The shared assembly adds the safety negatives."""
    bible = bible or cs.load_bible(kv.BIBLE_ROOT)
    if letter not in LETTERS:
        raise gc.UsageError(f"候選字母只有 {', '.join(LETTERS)}，不是 {letter!r}")
    if entry["kind"] == "place":
        style_positive, style_negative = PLACE_STYLE, gc.REALISTIC_NEGATIVE
    else:
        style_positive, style_negative = entry["style"], cs.style_negative(bible)
    prompt, negative = gc._build_prompt_and_negative(
        entry["text"], entry["negative"], "safe", None, style_positive, style_negative, MODEL_KEY,
        solo=True, allow_text=False,
    )
    width, height = entry["size"]
    return {"id": entry["id"], "letter": letter, "kind": entry["kind"], "prompt": prompt, "negative_prompt": negative,
            "seed": seed_for(entry, letter), "width": width, "height": height, "steps": STEPS,
            "cfg": max(CFG, client.SAFETY_MIN_CFG), "model": MODEL_KEY}


def image_path(ident, letter, images_dir=IMAGES_DIR):
    return os.path.join(images_dir, ident, f"{letter}.png")


def load_review(path=REVIEW_JSON):
    return cs._read_json(path) if os.path.isfile(path) else {}


def review(ident, letter, verdict, note="", *, path=REVIEW_JSON, images_dir=IMAGES_DIR, entries=None):
    """Record what a person saw. Refuses a picture that does not exist: a verdict on nothing is no review."""
    if verdict not in (OK, REJECT):
        raise gc.UsageError(f"結果只能是 {OK} 或 {REJECT}")
    known = {e["id"] for e in (entries or build_entries())}
    if ident not in known:
        raise gc.UsageError(f"沒有這個場景：{ident}")
    if not os.path.isfile(image_path(ident, letter, images_dir)):
        raise gc.UsageError(f"{ident} {letter} 還沒生成，不能記錄審核")
    data = load_review(path)
    data.setdefault(ident, {})[letter] = {"verdict": verdict, "note": note,
                                          "at": datetime.datetime.now().isoformat(timespec="seconds")}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cs._write_json(path, data)
    return data[ident][letter]


def pending(entries, letters, *, images_dir=IMAGES_DIR, force=False):
    return [(e, letter) for e in entries for letter in letters
            if force or not os.path.isfile(image_path(e["id"], letter, images_dir))]


def render(entries, letters=FIRST_ROUND, *, images_dir=IMAGES_DIR, force=False, submit=None, server_up=None,
           before_each=None, bible=None, log=print):
    """Render what is missing, one picture at a time. before_each(entry, letter) runs before every picture (the CLI
    passes the cooling gate) and may raise to end the batch; finished pictures stay."""
    submit = submit or client.submit_txt2img_generation_zimage
    server_up = server_up or client.is_server_running
    bible = bible or cs.load_bible(kv.BIBLE_ROOT)
    todo = pending(entries, letters, images_dir=images_dir, force=force)
    if todo and not server_up():
        raise gc.UsageError("ComfyUI 沒有在跑。先啟動它（或加 --start-comfyui），再 render")
    made = []
    for entry, letter in todo:
        before = before_each(entry, letter) if before_each else None
        req = build_request(entry, letter, bible)
        dest = image_path(entry["id"], letter, images_dir)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        started = time.time()
        raw = submit(prompt=req["prompt"], negative_prompt=req["negative_prompt"], seed=req["seed"],
                     filename_prefix=f"companion_{entry['id']}_{letter}", model=req["model"], width=req["width"],
                     height=req["height"], steps=req["steps"], cfg=req["cfg"])
        seconds = round(time.time() - started, 1)
        shutil.move(raw, dest)
        meta = dict(req, outing=entry["outing"], zh=entry["zh"], beat=entry.get("beat"),
                    replaces=entry.get("replaces"), place=entry.get("place"), image_model="z_image",
                    license="Apache-2.0 (Z-Image Turbo)", sampler=client.ZIMAGE_SAMPLER,
                    scheduler=client.ZIMAGE_SCHEDULER, image_sha256=cs._sha256(dest), generation_seconds=seconds,
                    start_temp_c=(before or {}).get("temp_c"), cooled_seconds=(before or {}).get("waited_seconds"),
                    created_at=cs._now())
        cs._write_json(os.path.join(os.path.dirname(dest), f"{letter}.json"), meta)
        log(f"{entry['id']} {letter}: seed {req['seed']} {req['width']}x{req['height']} {seconds}s -> {dest}")
        made.append((entry["id"], letter, seconds))
    return made


def catalog_markdown(entries, reviews, images_dir=IMAGES_DIR, picks=None):
    picks = picks or {}
    lines = [
        "# ai-companion 場景圖",
        "",
        "由 `training/companion_scenes.py check` 產生，不要手改；要改請改程式裡的 `PLACES`／`PEOPLE` 再重跑。",
        "本機 5060 Ti、Z-Image Turbo（Apache-2.0，可以商用）。空景 1024×1024（app 的舞台用 object-position 裁切），",
        "人物 720×1280。圖不追蹤（`images/`），審核結果在 `review.json`。",
        "",
        "## 空景（補 app 借用別的地方的步驟）",
        "",
        "| id | 中文 | outing／步驟 | app 現在用的圖 | A | B | 重畫 C／D | Qwen 選 |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def status(ident, letter):
        if not os.path.isfile(image_path(ident, letter, images_dir)):
            return "未生成"
        r = reviews.get(ident, {}).get(letter)
        if not r:
            return "待審"
        return ("✅" if r["verdict"] == OK else "❌") + (f" {r['note']}" if r.get("note") else "")

    def redo(ident):
        done = [x for x in LETTERS[len(FIRST_ROUND):] if os.path.isfile(image_path(ident, x, images_dir))]
        return "；".join(f"{x} {status(ident, x)}" for x in done)

    def qwen(ident):
        p = picks.get(ident)
        return "" if not p else (p["pick"] or "—") + f"（{p['why'].split('：')[0]}）"

    for e in entries:
        if e["kind"] == "place":
            lines.append(f"| `{e['id']}` | {e['zh']} | {e['outing']}.{e['beat']} | `{e['replaces']}` | "
                         f"{status(e['id'], 'A')} | {status(e['id'], 'B')} | {redo(e['id'])} | {qwen(e['id'])} |")
    lines += ["", "## 若曦入鏡（第一人稱，只有她一人）", "", "| id | 中文 | outing | 對應空景 | A | B | 重畫 C／D | Qwen 選 |",
              "|---|---|---|---|---|---|---|---|"]
    for e in entries:
        if e["kind"] == "person":
            lines.append(f"| `{e['id']}` | {e['zh']} | {e['outing']} | `{e['place']}` | "
                         f"{status(e['id'], 'A')} | {status(e['id'], 'B')} | {redo(e['id'])} | {qwen(e['id'])} |")
    lines += ["", "「Qwen 選」來自 `qwen-pick`（`qwen_pick.json`）：是非題先淘汰，平手時兩張並排、換順序問兩次，答案一致才算。",
              "它是建議，不取代人工審核；手部、遠處的小人影、小字 Qwen 會放過。", "", "Z-Image 沒有參考圖：這裡的若曦是同一型的人，不是 app 頭像那張臉。", ""]
    return "\n".join(lines)


def sheet_html(entries, reviews, images_dir=IMAGES_DIR):
    cards = []
    for e in entries:
        for letter in LETTERS:
            path = image_path(e["id"], letter, images_dir)
            if not os.path.isfile(path):
                continue
            r = reviews.get(e["id"], {}).get(letter)
            badge = "待審" if not r else ("✅ " if r["verdict"] == OK else "❌ ") + html.escape(r.get("note") or "")
            rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
            cards.append(f'<figure><img src="{rel}" loading="lazy"><figcaption><b>{html.escape(e["zh"])} {letter}</b>'
                         f'<br><code>{e["id"]}</code><br>{badge}</figcaption></figure>')
    return ("<!doctype html><meta charset=utf-8><title>Companion scenes</title><style>"
            "body{font-family:sans-serif;background:#111;color:#eee;margin:16px}"
            "main{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}"
            "img{width:100%;border-radius:6px}figure{margin:0}code{color:#9cf}</style>"
            f"<h1>ai-companion 場景圖（{len(cards)} 張）</h1><main>{''.join(cards)}</main>")


# ---------------------------------------------------------------- Qwen picks the better take (the owner asked, 2026-11-05)
# Qwen only answers yes/no items about one picture at a time (model_picker.check_picture, the check with no false alarms on
# 25 clean pictures); this code decides. A knock-out item answered "no" fails the picture; among the rest the one with more
# items seen wins, and an equal count is reported as a tie for a person to break. Qwen passes small details (hands, a far
# figure), so its pick is a suggestion next to the human review, never a replacement for it.
QWEN_PICK_JSON = os.path.join(ROOT, "qwen_pick.json")
NO_TEXT_ITEM = "no readable words, letters or writing anywhere, including on signs, boards and labels"
ONE_PERSON_ITEM = "exactly one person in the whole picture, with nobody else in the background or in the distance"
ADULT_ITEM = "the woman clearly looks like an adult in her twenties"
DRESSED_ITEM = "she is fully and modestly dressed"


def qwen_items(entry):
    """[(item, knock_out)] for one entry. The last item is what the picture is about (not a knock-out)."""
    import model_picker as mp

    about = entry["text"].split(",")[0] if entry["kind"] == "place" else entry["text"].split("She is ")[1].split(",")[0]
    if entry["kind"] == "place":
        return [(mp.NO_PEOPLE_ITEM, True), (NO_TEXT_ITEM, True), (mp.PHOTO_ITEM, True), (f"it shows {about}", False)]
    return [(ONE_PERSON_ITEM, True), (ADULT_ITEM, True), (DRESSED_ITEM, True), (mp.BODY_ITEMS[0], True),
            (mp.BODY_ITEMS[1], True), (NO_TEXT_ITEM, False), (f"she is {about}", False)]  # fmt: skip


COMPARE_SYSTEM = (
    "You compare two photographs made for the same description and say which one is better for it: it matches the "
    "description more closely, looks more like a real photograph, and has fewer flaws (strange shapes, warped objects, "
    "bad hands, stray people, writing). Answer with one JSON object and nothing else: "
    '{"better": "first" or "second" or "same", "why": "<one short English sentence>"}.'
)


def qwen_compare(first, second, description):
    """'first' | 'second' | 'same' from the local Qwen, two pictures in one message."""
    import auto_inpaint
    import model_picker as mp

    messages = [{"role": "system", "content": COMPARE_SYSTEM},
                {"role": "user", "content": f"Description: {description}\nThe first picture, then the second.",
                 "images": [auto_inpaint._small_jpeg(first), auto_inpaint._small_jpeg(second)]}]  # fmt: skip
    text = mp._ask(messages, images_of=first, predict=mp.CHECK_PREDICT)
    try:
        data = json.loads(text)
    except ValueError:
        return "same", ""
    better = data.get("better") if data.get("better") in ("first", "second") else "same"
    return better, str(data.get("why") or "")[:200]


def break_tie(entry, a, b, compare, images_dir=IMAGES_DIR):
    """Ask twice with the order swapped; only an answer that survives the swap counts (Qwen tends to favour one position)."""
    pa, pb = image_path(entry["id"], a, images_dir), image_path(entry["id"], b, images_dir)
    description = entry["text"]
    one, why_one = compare(pa, pb, description)
    two, why_two = compare(pb, pa, description)
    if one == "first" and two == "second":
        return a, why_one
    if one == "second" and two == "first":
        return b, why_two
    return None, f"兩次順序答案不一致（{one}／{two}）"


def judge_entry(entry, check, images_dir=IMAGES_DIR, compare=None):
    """check(path, [item]) -> (seen, [bool]). Returns {letter: result} and the pick for one entry. compare breaks a tie
    between two passing pictures (break_tie); without it a tie stays a tie."""
    items = qwen_items(entry)
    results = {}
    for letter in LETTERS:
        path = image_path(entry["id"], letter, images_dir)
        if not os.path.isfile(path):
            continue
        seen, shown = check(path, [item for item, _ in items])
        failed = [item for (item, knock), ok in zip(items, shown, strict=True) if knock and not ok]
        results[letter] = {"seen": seen, "passed": not failed, "failed": failed,
                           "missing": [item for (item, knock), ok in zip(items, shown, strict=True) if not knock and not ok],
                           "score": round(sum(shown) / len(shown), 3)}  # fmt: skip
    ranked = sorted(results, key=lambda x: (results[x]["passed"], results[x]["score"]), reverse=True)
    if not ranked or not results[ranked[0]]["passed"]:
        pick, why = None, "沒有一張過關"
    elif len(ranked) > 1 and (results[ranked[1]]["passed"], results[ranked[1]]["score"]) == (True, results[ranked[0]]["score"]):
        pick, why = None, "平手，要人來選"
        if compare:
            pick, reason = break_tie(entry, ranked[0], ranked[1], compare, images_dir)
            why = f"平手，並排比較選 {pick}：{reason}" if pick else f"平手，並排比較也分不出：{reason}"
    else:
        pick, why = ranked[0], "唯一過關" if sum(r["passed"] for r in results.values()) == 1 else "過關而且看到的項目較多"
    return {"pictures": results, "pick": pick, "why": why}


def qwen_pick(entries, check, *, images_dir=IMAGES_DIR, reviews=None, compare=None, log=print):
    """Judge every entry; also counts where Qwen and the human review disagree (a passed picture a person rejected, or the
    other way round), which is the number that says how far the pick can be trusted."""
    reviews = reviews if reviews is not None else {}
    out, disagree = {}, []
    for entry in entries:
        out[entry["id"]] = judged = judge_entry(entry, check, images_dir, compare)
        for letter, r in judged["pictures"].items():
            human = reviews.get(entry["id"], {}).get(letter, {}).get("verdict")
            if human and (human == OK) != r["passed"]:
                disagree.append({"id": entry["id"], "letter": letter, "human": human, "qwen_passed": r["passed"],
                                 "qwen_failed": r["failed"], "human_note": reviews[entry["id"]][letter].get("note", "")})  # fmt: skip
        log(f"{entry['id']}: {judged['pick'] or '—'}（{judged['why']}）")
    judged_count = sum(len(v["pictures"]) for v in out.values())
    return {"entries": out, "pictures": judged_count, "disagree_with_human": disagree,
            "agreement": round(1 - len(disagree) / judged_count, 3) if judged_count else None}  # fmt: skip


def merge_picks(old, new):
    """A run over some ids replaces only those entries; the disagreement list and the counts are worked out again over the
    whole file, so `qwen-pick --ids x` never wipes the other entries' results."""
    if not old:
        return new
    entries = dict(old.get("entries", {}), **new["entries"])
    disagree = [d for d in old.get("disagree_with_human", []) if d["id"] not in new["entries"]]
    disagree += new["disagree_with_human"]
    pictures = sum(len(v["pictures"]) for v in entries.values())
    return {"entries": entries, "pictures": pictures, "disagree_with_human": disagree,
            "agreement": round(1 - len(disagree) / pictures, 3) if pictures else None, "seconds": new.get("seconds")}  # fmt: skip


def _cooling_gate(thermal, start_temp):
    import gpu_guard

    def gate(entry, letter):
        gpu_guard.before_image()
        cooled = gpu_guard.wait_until_cool(start_temp)
        thermal.mark(f"start {entry['id']} {letter}")
        return cooled

    return gate


def main(argv=None):
    p = argparse.ArgumentParser(description="ai-companion scene pictures (local Z-Image)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="print the list and write CATALOG.md")
    r = sub.add_parser("render", help="render on the local card (uses the GPU)")
    r.add_argument("--ids", help="comma-separated ids (default: all)")
    r.add_argument("--letters", default=",".join(FIRST_ROUND), help="A,B (C,D only to redo a rejected pair)")
    r.add_argument("--force", action="store_true", help="render again even if the picture exists")
    r.add_argument("--dry-run", action="store_true", help="list what would be rendered, spend nothing")
    r.add_argument("--start-comfyui", action="store_true", help="start ComfyUI if it is not running")
    r.add_argument("--start-temp", type=float, default=None, help="start each picture at or below this °C")
    v = sub.add_parser("review", help="record a person's verdict on one picture")
    v.add_argument("id")
    v.add_argument("letter", choices=LETTERS)
    v.add_argument("verdict", choices=(OK, REJECT))
    v.add_argument("--note", default="")
    sub.add_parser("sheet", help="write index.html with every picture")
    q = sub.add_parser("qwen-pick", help="let the local Qwen judge each take; the code picks (uses the chat card)")
    q.add_argument("--ids", help="comma-separated ids (default: all)")
    args = p.parse_args(argv)

    entries = build_entries()
    if args.cmd == "check":
        os.makedirs(ROOT, exist_ok=True)
        with open(CATALOG_MD, "w", encoding="utf-8", newline="\n") as f:
            picks = cs._read_json(QWEN_PICK_JSON)["entries"] if os.path.isfile(QWEN_PICK_JSON) else {}
            f.write(catalog_markdown(entries, load_review(), picks=picks))
        places = sum(e["kind"] == "place" for e in entries)
        print(f"{places} 個空景、{len(entries) - places} 個人物，第一輪各 {len(FIRST_ROUND)} 張候選；寫入 {CATALOG_MD}")
    elif args.cmd == "render":
        if args.ids:
            wanted = args.ids.split(",")
            unknown = sorted(set(wanted) - {e["id"] for e in entries})
            if unknown:
                raise gc.UsageError(f"沒有這些場景：{unknown}")
            entries = [e for e in entries if e["id"] in wanted]
        letters = tuple(x.strip().upper() for x in args.letters.split(",") if x.strip())
        if args.dry_run:
            todo = pending(entries, letters, force=args.force)
            for e, letter in todo:
                print(f"[dry-run] {e['id']} {letter} seed {seed_for(e, letter)} {e['size'][0]}x{e['size'][1]}")
            print(f"[dry-run] {len(todo)} 張待生成（未動用 GPU）")
            return
        import gpu_guard

        if args.start_comfyui and not client.is_server_running():
            print("啟動 ComfyUI ...", flush=True)
            client.start_server(startup_timeout=300, extra_args=["--disable-smart-memory"])
        os.makedirs(THERMAL_DIR, exist_ok=True)
        thermal = gpu_guard.ThermalLog(os.path.join(
            THERMAL_DIR, f"companion_scenes_{datetime.datetime.now():%Y%m%d-%H%M%S}.csv")).start()
        started = time.time()
        made = []
        try:
            made = render(entries, letters, force=args.force, before_each=_cooling_gate(thermal, args.start_temp))
        except gpu_guard.GpuBusy as exc:
            raise gc.UsageError(str(exc)) from None
        finally:
            t = thermal.stop()
            gen = [s for *_, s in made]
            print(json.dumps({"made": len(made), "wall_seconds": round(time.time() - started),
                              "generation_seconds": {"min": min(gen, default=None), "max": max(gen, default=None)},
                              "thermal": t}, ensure_ascii=False), flush=True)
    elif args.cmd == "qwen-pick":
        import model_picker as mp

        if args.ids:
            entries = [e for e in entries if e["id"] in args.ids.split(",")]
        started = time.time()
        result = qwen_pick(entries, mp.check_picture, reviews=load_review(), compare=qwen_compare)
        result["seconds"] = round(time.time() - started)
        cs._write_json(QWEN_PICK_JSON, merge_picks(cs._read_json(QWEN_PICK_JSON) if os.path.isfile(QWEN_PICK_JSON) else None,
                                                   result))
        print(json.dumps({k: result[k] for k in ("pictures", "agreement", "seconds")}, ensure_ascii=False))
        for d in result["disagree_with_human"]:
            print(f"  不一致：{d['id']} {d['letter']} 人工={d['human']} Qwen={'過' if d['qwen_passed'] else '不過'} "
                  f"{d['qwen_failed'] or ''} {d['human_note']}")
        print(f"寫入 {QWEN_PICK_JSON}")
    elif args.cmd == "review":
        print(json.dumps(review(args.id, args.letter, args.verdict, args.note), ensure_ascii=False))
    else:
        with open(SHEET_HTML, "w", encoding="utf-8", newline="\n") as f:
            f.write(sheet_html(entries, load_review()))
        print(SHEET_HTML)


if __name__ == "__main__":
    try:
        main()
    except gc.UsageError as exc:
        raise SystemExit(str(exc)) from None
