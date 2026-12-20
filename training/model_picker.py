"""Fewer draws for one picture: decide which local model suits the request, check every picture against the request, and
stop as soon as one passes.

A person re-rolls for three reasons, and each has its own answer here:

    the model is wrong for the picture   rank() orders the routes by what the picture needs and by what they scored before;
                                         when the first choice is not good enough, a fast draft of the next one is compared
    nobody can say what was wrong        check_picture() has Qwen tick off what the request names, verdict() adds the
                                         framing, the reference face and wrongly drawn parts
    the next try changes nothing         a miss goes back into the prompt, a wrongly drawn hand is repainted instead of
                                         drawing the whole picture again, and a route that stops improving is left

How the check was calibrated (2026-11-01, 24 pictures of projects/asset_library with their own table as the truth, each asked
about its own outfit or place and about another picture's): 24/24 of the right items seen, 1/24 of the wrong ones claimed,
about 1.8 s a picture. Those are large, whole-picture items; small ones (a hand gesture, a count) were not measured there.

Whether a body is drawn wrongly is asked the same way, with BODY_ITEMS. auto_inpaint.ask_qwen cannot decide that: it listed
parts on 15 of 15 clean pictures, so it finds hands, it does not judge them. BODY_ITEMS raised no false alarm on 25 clean
pictures and caught 6 of 10 with their hands wrecked on purpose: it misses some, and it leaves a good picture alone. So it
decides whether to repaint, and ask_qwen only says where.

The rules of every other path hold: the goal, each prompt and each checklist item go through qwen_agent's word list, and
agent_tools looks at every picture, drafts too, before Qwen sees it (fail closed). This module only decides. It has no gradio
and no ComfyUI import: run() gets `write`, `draw`, `judge` and `repair` handed in, so it runs offline in the tests.

Left out of ROUTES on purpose: Qwen-Image 2.1 (non-commercial licence, internal tests only) and the SD1.5 checkpoints (no FaceID,
no ControlNet, half the resolution, and nothing they do better than the five below).
"""

import json
import os
import re
import time
from dataclasses import dataclass

import requests

import auto_inpaint
import generate_character as gc
import gpu_topology
import h3_idea
import prompt_rewrite
import prompt_tune
import qwen_agent as qa

RECORD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "agent", "model_record.jsonl")
MAX_RECORDS = 2000
MAX_ITEMS = 5
MAX_ITEM_CHARS = 80
MAX_TEXT_CHARS = 40
TRIAL_ROUTES = 2  # how many routes are drafted when the first one is not good enough
MIN_FIT = 0.15  # below this a route is never tried by itself: no draft of a model that cannot write for a sign
PRIOR_RUNS = 2  # a table value counts like this many measured runs, so evidence takes over after a few pictures
SURE_RUNS = 3
SURE_GAP = 0.1  # with this many runs and this lead the first route needs no draft
SWITCH_AFTER = 2  # finished pictures in a row without improvement before the next route is tried
MIN_GAIN = 0.02
SEED_STEP = 1000
PROPOSE_TRIES = 3
BRIEF_PREDICT = 300
CHECK_PREDICT = 200

KINDS = ("person", "people", "scene", "object", "illustration", "text")
SUBJECTS = ("person", "people", "scene", "object")
STYLES = ("photo", "illustration")
PHOTO_ITEM = "a real photograph, not a drawing or a 3D render"
DRAWN_ITEM = "a drawing, not a photograph"
# "empty" alone passed a street with a man standing in the middle of it (live, 2026-11-02): the check has to name what is not there.
NO_PEOPLE_ITEM = "no people anywhere in the picture"
BODY_ITEMS = ("every visible hand looks normal, with no extra, missing or melted fingers",
              "the arms and legs are attached and shaped like a real body")  # fmt: skip
# The words of REALISTIC_STYLE that make sense without a person in the picture.
PLACE_STYLE = "shot on DSLR, film photo, slight film grain"
COMMERCIAL = re.compile("商用|商業|營利|廣告|客戶|commercial", re.I)
# Qwen calls one chef or one swordswoman "people" about half the time, which would widen the canvas and drop the solo negatives.
SEVERAL_PEOPLE = re.compile("[兩二三四五六七八九十幾多]個人|[兩二三四五六七八九十幾]位|[兩二三四五六七八九十幾]個成[年人]|一群|一對|情侶|夫妻|朋友們|人群|們"
                            r"|\b(?:two|three|four|five|couple|group|crowd|friends|people)\b", re.I)
# The names a person uses for a model; the first that is found wins, so the longer names come first.
NAMES = (
    ("cyberrealistic", "cyberrealistic_pony"), ("pony realism", "pony_realism"), ("pony_realism", "pony_realism"), ("ponyrealism", "pony_realism"),
    ("juggernaut", "juggernaut"), ("z-image", "z_image_turbo"), ("z_image", "z_image_turbo"), ("zimage", "z_image_turbo"), ("pony", "pony"),
)  # fmt: skip


@dataclass(frozen=True)
class Route:
    key: str
    label: str
    tags: bool  # reads booru tags, not sentences
    refine: bool  # the finished picture is this model's picture repainted by Z-Image
    one_stage: bool  # a draft would be the finished picture, so it never draws one
    locks_face: bool  # FaceID and ControlNet work
    commercial: bool  # licence allows paid use (the memory photo-pipeline-commercial-licensing has the research)
    fits: dict  # kind -> how well it suits it before anything was measured


def _fits(person, people, scene, thing, drawn, text):
    return dict(zip(KINDS, (person, people, scene, thing, drawn, text), strict=True))


# Starting guesses, not measurements. What is behind them: Z-Image was more realistic with better hands than juggernaut, always
# drew the asked gender and is the only one that writes legible text (CHANGELOG, Z-Image Turbo); Pony is trained on illustration
# and has a solo-character bias; juggernaut is a general photo model. rank() lets measured runs outweigh them.
ROUTES = {
    "z_image_turbo": Route("z_image_turbo", "Z-Image Turbo", False, False, True, False, True, _fits(0.65, 0.65, 0.75, 0.75, 0.4, 0.9)),
    "cyberrealistic_pony": Route("cyberrealistic_pony", "CyberRealistic Pony＋Z-Image", True, True, False, True, False, _fits(0.6, 0.4, 0.3, 0.3, 0.3, 0.1)),
    "pony_realism": Route("pony_realism", "Pony Realism＋Z-Image", True, True, False, True, False, _fits(0.55, 0.4, 0.3, 0.3, 0.3, 0.1)),
    "juggernaut": Route("juggernaut", "Juggernaut XL", False, False, False, True, False, _fits(0.5, 0.5, 0.6, 0.6, 0.2, 0.1)),
    "pony": Route("pony", "Pony Diffusion", True, False, False, True, False, _fits(0.2, 0.2, 0.1, 0.1, 0.7, 0.05)),
}  # fmt: skip

BRIEF_SYSTEM = (
    "You read one picture request and list what it needs. Answer with one JSON object and nothing else: "
    '{"subject": "person" | "people" | "scene" | "object", "style": "photo" | "illustration", '
    '"framing": "close" | "half" | "full" | "any", "text": "", "must_have": ["..."]}. '
    "subject: person = exactly one person, whatever their job, people = two or more persons, scene = a place without people, "
    "object = a thing, a product or an animal. "
    "style: illustration only when the request asks for anime, a drawing or a painting. "
    "framing: only when the request says it (close = head and shoulders, half = waist up, full = head to feet). "
    "text: the exact words the request wants written in the picture, else empty. "
    f"must_have: two to {MAX_ITEMS} short English phrases, each one thing someone can check by looking at the picture, only "
    "things the request really names and that show in a picture, so no relationships or feelings. Do not invent anything "
    "and do not list the framing or the words here."
)
CHECK_SYSTEM = (
    "You compare a finished picture with a list of things it should show. Look only at the picture, not at what you expect. "
    'Answer with one JSON object and nothing else: {"seen": "<one short English sentence: what the picture really shows>", '
    '"items": [true or false for each thing, in order]}. true only when the thing is clearly there; false when it is missing, '
    "different, or you are not sure."
)


class PickError(gc.UsageError):
    pass


def _ask(messages, *, images_of=None, temperature=0.0, seed=0, predict=None, model=None, url=None,
         post=requests.post, get=requests.get, starter=h3_idea.start_own_ollama):  # fmt: skip
    """The text of one JSON answer from the local Qwen, at the context length of every other Qwen call."""
    model = model or h3_idea.current_model()

    def call(base):
        if images_of is not None and not auto_inpaint.has_vision(model, base=base, post=post):
            raise PickError(f"模型 {model} 沒有視覺能力，看不了圖")
        options = {"temperature": temperature, "seed": int(seed), "num_ctx": gpu_topology.llm_num_ctx()}
        if predict:
            options["num_predict"] = predict
        body = {"model": model, "stream": False, "think": False, "format": "json",
                "keep_alive": gpu_topology.llm_keep_alive(), "options": options, "messages": messages}  # fmt: skip
        r = post(f"{base}/api/chat", json=body, timeout=600)
        r.raise_for_status()
        return r.json()["message"]["content"]

    return prompt_rewrite.with_ollama(call, model=model, url=url, get=get, starter=starter)


def plain_brief():
    """What is assumed when Qwen's brief cannot be used: a photo of one person and nothing to tick off but that."""
    return {"subject": "person", "style": "photo", "framing": "any", "text": "", "must_have": []}


def named_route(text):
    """The route a person named in `text`, or None. Only their words count: told it may pass a model, Qwen passed the first one
    of pick_model's list, which turned off the comparison and the fallback."""
    lowered = (text or "").lower()
    return next((key for name, key in NAMES if name in lowered), None)


def parse_brief(text, goal=""):
    """The validated brief of a reply. Only a reply that is not a JSON object raises; a bad field falls back on its own, and
    an item that holds a refused word is dropped (it would otherwise be sent to the model and into the prompt)."""
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise TypeError("not an object")
    except (TypeError, ValueError) as exc:
        raise PickError(f"模型沒有回有效的 JSON：{str(text)[:200]!r}") from exc
    brief = plain_brief()
    if data.get("subject") in SUBJECTS:
        brief["subject"] = data["subject"]
    if data.get("style") in STYLES:
        brief["style"] = data["style"]
    if brief["subject"] == "people" and not SEVERAL_PEOPLE.search(goal):
        brief["subject"] = "person"
    if data.get("framing") in prompt_tune.FRAMINGS and wants_people(brief):  # "full" for a street became "a full-body shot of it"
        brief["framing"] = data["framing"]
    words = str(data.get("text") or "").strip()[:MAX_TEXT_CHARS]
    brief["text"] = "" if qa.blocked_terms(words) else words
    items = data.get("must_have") if isinstance(data.get("must_have"), list) else []
    cleaned = (str(item).strip()[:MAX_ITEM_CHARS] for item in items)
    brief["must_have"] = [item for item in cleaned if item and not qa.blocked_terms(item)][:MAX_ITEMS]
    return brief


def ask_brief(goal, *, log=print, **call):
    """The brief of a request. Never fails: without a usable answer the plain one is used, which only means less is checked."""
    for seed in range(2):
        try:
            reply = _ask([{"role": "system", "content": BRIEF_SYSTEM}, {"role": "user", "content": goal}], seed=seed, predict=BRIEF_PREDICT, **call)
            return parse_brief(reply, goal)
        except (requests.RequestException, KeyError, ValueError, gc.UsageError) as exc:
            log(f"題材判斷失敗（{exc}），重問")
    return plain_brief()


def kind_of(brief):
    """The row of ROUTES' tables: written words and a drawn style decide the model more than what is in the picture."""
    if brief["text"]:
        return "text"
    return "illustration" if brief["style"] == "illustration" else brief["subject"]


def items_of(brief):
    """What a picture is checked against."""
    items = list(brief["must_have"])
    if brief["text"]:
        items.append(f"the words {brief['text']} written legibly")
    items.append(PHOTO_ITEM if brief["style"] == "photo" else DRAWN_ITEM)
    if not wants_people(brief):
        items.append(NO_PEOPLE_ITEM)
    return items


def wants_people(brief):
    return brief["subject"] in ("person", "people")


def canvas(brief):
    """(width, height) for a page left on automatic: a square crops a standing person, the framing ranges were measured on
    this portrait (so a framing that was asked for needs it, whoever is in the picture), and a group or a place has more
    room sideways."""
    wide, tall = gc.FULL_BODY_RESOLUTION
    if brief["subject"] == "person" or brief["framing"] in prompt_tune.FRAMINGS:
        return wide, tall
    return (tall, wide) if brief["subject"] in ("people", "scene") else (1024, 1024)


def style_of(brief):
    """gen_custom's style and quality arguments for this brief; the safety half of the negatives does not depend on them."""
    extra = {"solo": brief["subject"] != "people", "allow_text": bool(brief["text"])}
    if brief["style"] == "illustration":
        extra.update(style_positive="", style_negative="")
    elif not wants_people(brief):
        extra["style_positive"] = PLACE_STYLE
    return extra


def rank(brief, *, goal="", needs_lock=False, only=None, installed=None, record=()):
    """The routes that can do this, best first, as [{"route", "score", "runs", "why"}]: what each is known to be good at,
    with the runs measured on this kind of picture counted on top. Raises PickError when none is left."""
    kind = kind_of(brief)
    commercial = bool(COMMERCIAL.search(goal or ""))
    rows, refused = [], []
    for route in ROUTES.values():
        if only and route.key != only:
            continue
        if not only and route.fits[kind] < MIN_FIT:
            continue
        if needs_lock and not route.locks_face:
            refused.append(f"{route.label}（不能鎖臉或吃骨架）")
        elif commercial and not route.commercial:
            refused.append(f"{route.label}（授權不能商用）")
        elif installed is not None and route.key not in installed:
            refused.append(f"{route.label}（模型檔不在）")
        else:
            runs = [r["score"] for r in record if r.get("kind") == kind and r.get("route") == route.key]
            score = (route.fits[kind] * PRIOR_RUNS + sum(runs)) / (PRIOR_RUNS + len(runs))
            why = f"這類圖量過 {len(runs)} 張" if runs else "還沒有這類圖的實測，用預設判斷"
            rows.append({"route": route, "score": round(score, 3), "runs": len(runs), "why": why})
    if not rows:
        raise PickError("沒有模型做得到這個要求：" + "、".join(refused or [str(only)]))
    return sorted(rows, key=lambda row: -row["score"])


def is_sure(order):
    """No draft is needed: only one route can do it, or it has clearly beaten the next one on enough pictures."""
    if len(order) < 2:
        return True
    return order[0]["runs"] >= SURE_RUNS and order[0]["score"] - order[1]["score"] >= SURE_GAP


def load_record(path=RECORD):
    try:
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f.read().splitlines() if line.strip()][-MAX_RECORDS:]
    except (OSError, ValueError):
        return []


def remember(kind, route, score, passed, draft, *, path=RECORD, now=time.time):
    """One measured picture. No prompt and no path: the record only says how a model did on a kind of picture. A record that
    cannot be written costs the next run a draft, not this one its picture."""
    row = {"at": round(now()), "kind": kind, "route": route, "score": score, "passed": bool(passed), "draft": bool(draft)}
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except OSError:
        pass


def parse_check(text, count):
    """(what the picture shows, [bool] * count). Anything but a clear true counts as not seen: a wrong "yes" stops the search
    with a bad picture, a wrong "no" costs one more."""
    try:
        data = json.loads(text)
        answers = data["items"]
        if not isinstance(answers, list):
            raise TypeError("items is not a list")
    except (ValueError, KeyError, TypeError) as exc:
        raise PickError(f"模型沒有回有效的 JSON（items）：{str(text)[:200]!r}") from exc
    answers = (answers + [False] * count)[:count]
    return str(data.get("seen") or "").strip()[:200], [answer is True for answer in answers]


def check_picture(path, items, *, encode=auto_inpaint._small_jpeg, **call):
    """(what it shows, which items it shows). Same temperature and seed as the other picture checks, so a rerun answers alike."""
    if not items:
        return "", []
    listing = "\n".join(f"{n}. {item}" for n, item in enumerate(items, 1))
    messages = [{"role": "system", "content": CHECK_SYSTEM},
                {"role": "user", "content": f"Things it should show:\n{listing}", "images": [encode(path)]}]  # fmt: skip
    return parse_check(_ask(messages, images_of=path, predict=CHECK_PREDICT, **call), len(items))


def verdict(brief, items, seen, shown, *, face=None, measured=False, identity=None, parts=None):
    """How one picture did. measured: the face was looked for (face None then means none was found). parts: the BODY_ITEMS that
    failed, None on a draft (its hands are redrawn by the later stages anyway). Passed means nothing is left to fix."""
    scores, zh, en = [(sum(shown) / len(shown) if shown else 1.0, 0.6)], [], []
    for item, there in zip(items, shown, strict=True):
        if not there:
            zh.append(f"沒畫出：{item}")
            en.append(f"missing: {item}")
    if measured and wants_people(brief) and brief["framing"] in prompt_tune.FRAMINGS:
        framed = prompt_tune.judge(face, brief["framing"])
        scores.append((framed["score"], 0.25))
        if framed["score"] < 1:
            zh.append(framed["zh"])
            en.append(framed["en"])
    if identity is not None and identity < prompt_tune.SAME_PERSON:
        scores.append((max(identity, 0.0) / prompt_tune.SAME_PERSON, 0.25))
        zh.append(f"臉不像參考圖（{identity:.2f}）")
        en.append("the face no longer looks like the reference person")
    wrong = 0
    if parts is not None:
        wrong = len(parts)
        scores.append((1 / (1 + wrong), 0.15))
    total = sum(weight for _, weight in scores)
    return {"score": round(sum(s * weight for s, weight in scores) / total, 3), "passed": not zh and not wrong,
            "only_parts": not zh and bool(wrong), "seen": seen, "zh": zh + [f"畫壞的部位 {wrong} 處"] * bool(wrong),
            "en": en + [f"{wrong} body part(s) drawn wrongly"] * bool(wrong)}  # fmt: skip


def prompt_request(goal, brief, history):
    """What Qwen gets to write the prompts: the idea, the framing, and how the attempts so far missed it."""
    lines = [f"Idea (Chinese): {goal}"]
    if brief["framing"] in prompt_tune.FRAMINGS:
        lines.append(f"The picture must be {prompt_tune.FRAMINGS[brief['framing']]['en']}.")
    if not wants_people(brief):
        lines.append("There are no people in this picture.")
    if brief["text"]:
        lines.append("It shows written words, but leave their wording out: the program adds it. No quotation marks.")
    if history:
        lines.append("Earlier attempts:")
        # no Chinese: the asked-for words are in here, Qwen copied them, and an English field holding Chinese is refused
        lines += [prompt_rewrite.CJK.sub("", f"- score {h['score']:.2f} ({h['feedback']}) | pony: {h['pony']} | zimage: {h['zimage']}") for h in history[-3:]]
    return "\n".join(lines)


def ask_prompts(goal, brief, history, attempt, **call):
    """(tags, sentences) from Qwen, not yet checked. Temperature 0 the first time, like prompt_rewrite: the same idea gives the
    same prompts, so a seed means the same picture. Later attempts must differ, so they get prompt_tune's rules, and so does a
    second ask after a reply that could not be used: at 0 it comes back word for word."""
    system = prompt_rewrite.SYSTEM + (prompt_tune.TUNE_RULES if history else "")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt_request(goal, brief, history)}]
    return prompt_rewrite.parse_reply(_ask(messages, temperature=0.7 if history or attempt else 0.0, seed=attempt, **call))


def next_prompts(goal, brief, history, attempt, propose, log=print):
    """A (tags, sentences) pair that passed the word list. A refused pair is dropped and never shown to Qwen again."""
    for t in range(PROPOSE_TRIES):
        try:
            tags, sentence = propose(goal, brief, history, attempt * PROPOSE_TRIES + t)
        except prompt_rewrite.RewriteError as exc:
            log(f"Qwen 的提示詞不能用（{exc}），重問")
            continue
        if qa.blocked_terms(f"{tags}\n{sentence}"):
            log("候選提示詞被內容規則擋下，丟掉不畫，也不回饋給 Qwen")
            continue
        if brief["text"]:
            sentence = f'{sentence} The picture shows the text "{brief["text"]}", written large and clearly.'
        return tags, sentence
    raise PickError(f"Qwen 連續 {PROPOSE_TRIES} 次沒有給出可用的提示詞")


def run(goal, brief, order, *, write, draw, judge, repair, budget, should_stop, keep, note=print):
    """Make the picture with as few draws as it takes. write(history, attempt) -> (tags, sentence). draw(route, pair, stem, draft,
    shift) -> path, spends the budget. judge(path, draft) -> verdict's dict. repair(path) -> a repainted path or None.
    keep(kind, route key, score, passed, draft) records each picture. Returns {"best", "tried", "route", "passed", "why"}.

    The first route is drafted (or, when a draft would be the finished picture, simply drawn). Only when that misses is the next
    one compared, so most requests never pay for a comparison. A draft that passes goes straight to the finished picture."""
    kind = kind_of(brief)
    tried, history, best = [], [], None
    first = write([], 0)

    def attempt(route, pair, draft, shift=0):
        nonlocal best
        stem = f"{route.key}_{len(tried) + 1:02d}" + ("_draft" if draft else "")
        path = draw(route, pair, stem, draft, shift)
        result = judge(path, draft)
        keep(kind, route.key, result["score"], result["passed"], draft)
        row = {**result, "path": path, "route": route, "draft": draft, "pony": pair[0], "zimage": pair[1]}
        tried.append(row)
        if not draft and (best is None or row["score"] > best["score"]):
            best = row
        word = "通過" if row["passed"] else "；".join(row["zh"])[:80]
        note(f"{'草稿' if draft else '完成圖'} {route.label}：{row['score']:.2f}，{word}")
        return row

    def mended(row):
        """Repaint a picture whose only fault is its hands; the row to go on from."""
        nonlocal best
        fixed = repair(row["path"]) if budget.left > 0 else None
        if not fixed:
            return row
        again = judge(fixed, False)
        keep(kind, row["route"].key, again["score"], again["passed"], False)
        done = {**row, **again, "path": fixed}
        tried.append(done)
        if done["score"] > best["score"]:
            best = done
        note(f"修手腳後 {done['score']:.2f}，{'通過' if done['passed'] else '；'.join(done['zh'])[:80]}")
        return done

    def result(route, why):
        return {"best": best, "tried": tried, "route": route, "passed": bool(best and best["passed"]), "why": why}

    def learned(row):
        history.append({"score": row["score"], "feedback": "; ".join(row["en"]) or "good", "pony": row["pony"], "zimage": row["zimage"]})

    stale, shift, top = 0, 0, -1.0

    def revised(pair):
        """A better prompt, or the same one on another seed: a failed rewrite must not throw away the pictures already made."""
        nonlocal shift
        try:
            return write(history, len(tried) + 1)
        except PickError as exc:
            note(f"這次沒改到提示詞（{exc}），換 seed 再試")
            shift += 1
            return pair

    route, pair, chosen = order[0]["route"], first, order[0]["why"]
    waiting = [row["route"] for row in order[1:]]
    if not is_sure(order) and budget.left > 1:
        drafts = []
        for row in order[: TRIAL_ROUTES]:
            if should_stop() or budget.left < 1 or (drafts and budget.left < 2):
                break
            done = attempt(row["route"], first, not row["route"].one_stage)
            drafts.append(done)
            if done["passed"] or done["only_parts"]:  # the model did its job: hands are repainted, not a reason to switch
                break
        if not drafts:
            return result(route, chosen)
        winner = max(drafts, key=lambda row: row["score"])
        if winner["only_parts"]:
            winner = mended(winner)
        if winner["passed"] and not winner["draft"]:
            return result(winner["route"], chosen)
        route = winner["route"]
        waiting = [r for r in waiting if r != route] + ([order[0]["route"]] if route != order[0]["route"] else [])
        if len(drafts) > 1:
            chosen = "草稿比較 " + " / ".join(f"{d['route'].label} {d['score']:.2f}" for d in drafts)
        if not winner["passed"]:
            learned(winner)
            pair = revised(pair)

    while budget.left > 0 and not should_stop():
        row = attempt(route, pair, False, shift)
        if row["passed"]:
            break
        if row["only_parts"]:
            row = mended(row)
            if row["passed"]:
                break
        if row["score"] >= top + MIN_GAIN:
            top, stale = row["score"], 0
        else:
            stale, shift = stale + 1, shift + 1  # same seed, new words, no better: this seed may be what is holding it back
        if stale >= SWITCH_AFTER and waiting:
            route, stale, top = waiting.pop(0), 0, -1.0
            chosen = f"上一個模型連續 {SWITCH_AFTER} 張沒有進步，換 {route.label}"
            note(chosen)
        if budget.left > 0:
            learned(row)
            pair = revised(pair)
    return result(route, chosen)


def summary(outcome, used):
    """The result in Chinese, the same words for the person and for Qwen's final answer: what it chose, and what is not solved."""
    # The pictures are the rows of "tried" (a repainted picture is one row); used is the budget, which counts every repainted
    # part, so it is shown apart only when it differs.
    best, made = outcome["best"], len(outcome["tried"])
    spent = "" if used == made else f"，額度用了 {used}（修手腳每個部位算一次）"
    if best is None:
        return f"沒有完成任何一張（畫了 {made} 張草稿{spent}）。"
    label = best["route"].label
    drafts = sum(1 for row in outcome["tried"] if row["draft"])
    head = f"用 {label}，共 {made} 張（草稿 {drafts} 張{spent}）。選擇理由：{outcome['why']}。"
    if outcome["passed"]:
        return f"{head}\n✅ 達標：檢查的項目都通過，分數 {best['score']:.2f}。"
    return f"{head}\n⚠️ 額度內沒有達標，最好的一張 {best['score']:.2f}，還差：{'；'.join(best['zh'])}。"
