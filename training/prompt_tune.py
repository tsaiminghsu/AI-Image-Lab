"""Several rounds of "the local Qwen writes a prompt -> a Pony x Z-Image picture -> the framing is scored -> Qwen gets the
score back and writes a better prompt", so a framing goal (close-up / half body / full body) can be reached without
rewriting the prompt by hand.

What the loop may change is the positive description and nothing else. The negatives, the content tier, the cfg floor
and the age-safety words are added by generate_character._build_prompt_and_negative like on every other path. The goal
is gated before Qwen sees it, every candidate is gated before it is drawn, and a refused candidate is dropped: it is
neither drawn nor shown to Qwen again, so the loop never learns from what the gate refused.

The score only measures framing (how tall the face is against the picture, with InsightFace on the CPU) and, when a
FaceID anchor is used, whether it is still the same person. Every attempt uses the same seed, so the prompt is the only
thing that changes between pictures.

This module has no gradio and no ComfyUI import: the GUI hands in `propose`, `generate` and `score` (see run).
"""

import json
import math
import os
import time

import requests

import content_gate
import generate_character as gc
import gpu_topology
import h3_idea
import prompt_rewrite

MAX_ROUNDS = 5
MAX_PER_ROUND = 3
MAX_TOTAL = 15
GOOD_ENOUGH = 0.9  # the loop stops early once a picture scores this
PROPOSE_TRIES = 3  # asks per slot before the slot is given up (bad JSON or a refused candidate)
HISTORY_SHOWN = 6  # attempts Qwen is shown: the best ones and the latest ones

# face box height / picture height. Measured on 832x1216 Pony pictures: a head-to-feet shot puts the face at roughly
# 0.05-0.10, waist-up at 0.15-0.25, a head-and-shoulders close-up at 0.3 and more.
FRAMINGS = {
    "close": {"label": "特寫（頭肩）", "range": (0.28, 0.70), "en": "a head-and-shoulders close-up"},
    "half": {"label": "半身（腰以上）", "range": (0.13, 0.27), "en": "a waist-up medium shot"},
    "full": {"label": "全身（頭到腳）", "range": (0.04, 0.12), "en": "a full-body shot from head to feet"},
}
SAME_PERSON = 0.5  # face_similarity: the same person usually scores 0.5 or more

TUNE_RULES = (
    " You are now improving a prompt over several attempts. You get the idea, the framing the picture must have and "
    "earlier attempts with a score from 0 to 1 and what the picture showed. Write ONE new pair that fixes what was "
    "wrong: change the camera distance, the framing words and the pose first, keep the person, place and light of the "
    "idea. Never repeat an earlier attempt word for word."
)


class TuneError(gc.UsageError):
    pass


def check_limits(rounds, per_round):
    rounds, per_round = int(rounds), int(per_round)
    if not 1 <= rounds <= MAX_ROUNDS:
        raise TuneError(f"輪數要在 1～{MAX_ROUNDS}，現在是 {rounds}")
    if not 1 <= per_round <= MAX_PER_ROUND:
        raise TuneError(f"每輪張數要在 1～{MAX_PER_ROUND}，現在是 {per_round}")
    if rounds * per_round > MAX_TOTAL:
        raise TuneError(f"一次最多 {MAX_TOTAL} 張，現在是 {rounds} 輪 × {per_round} 張")
    return rounds, per_round


def framing_score(face_ratio, framing):
    """1.0 inside the framing's range, falling off with the log distance outside it (twice as far off -> about 0.25)."""
    if face_ratio is None:
        return 0.0
    low, high = FRAMINGS[framing]["range"]
    if low <= face_ratio <= high:
        return 1.0
    edge = low if face_ratio < low else high
    return round(math.exp(-2 * abs(math.log(face_ratio / edge))), 3)


def judge(face, framing, identity=None):
    """face: {"ratio": face height / picture height} or None. identity: cosine similarity to the anchor, or None when
    no anchor is used. Returns {"score", "zh", "en"}: the total and what to tell the person and Qwen."""
    target = FRAMINGS[framing]
    if face is None:
        return {"score": 0.0, "zh": "沒偵測到臉（可能太小、背對鏡頭或被裁掉）",
                "en": f"no face could be found in the picture; it must be {target['en']} with the face visible"}
    ratio = face["ratio"]
    score = framing_score(ratio, framing)
    low, high = target["range"]
    if ratio > high:
        zh, en = "鏡頭太近", f"the face fills {ratio:.0%} of the picture height, too close: pull the camera back"
    elif ratio < low:
        zh, en = "鏡頭太遠", f"the face is only {ratio:.0%} of the picture height, too far: move the camera closer"
    else:
        zh, en = "構圖符合", f"the framing is right ({ratio:.0%} face height)"
    zh = f"{zh}（臉高 {ratio:.0%}）"
    if identity is not None:
        same = min(max(identity, 0.0) / SAME_PERSON, 1.0)
        score = 0.7 * score + 0.3 * same
        zh += f"，像不像參考臉 {identity:.2f}"
        if identity < SAME_PERSON:
            en += "; the face no longer looks like the reference person"
    return {"score": round(score, 3), "zh": zh, "en": en}


def measure(path, anchor_path=None):
    """(face or None, identity or None) for a picture, with InsightFace buffalo_l on the CPU (ComfyUI venv only)."""
    import face_similarity as fs

    img = fs._read_image_bgr(path)
    face = fs._best_face(img)
    if face is None:
        return None, None
    x1, y1, x2, y2 = face.bbox
    found = {"ratio": round(float(y2 - y1) / img.shape[0], 4)}
    identity = None
    if anchor_path:
        ref = fs._best_face(fs._read_image_bgr(anchor_path))
        if ref is not None:
            identity = round(float((face.normed_embedding * ref.normed_embedding).sum()), 3)
    return found, identity


def user_message(goal, framing, history):
    """What Qwen gets each time: the idea, the framing and the attempts worth learning from (best and latest)."""
    lines = [f"Idea (Chinese): {goal}", f"The picture must be {FRAMINGS[framing]['en']}."]
    if history:
        best = sorted(history, key=lambda h: -h["score"])[: HISTORY_SHOWN // 2]
        latest = [h for h in history[-HISTORY_SHOWN:] if h not in best][-(HISTORY_SHOWN - len(best)) :]
        lines.append("Earlier attempts:")
        for h in best + latest:
            lines.append(f"- score {h['score']:.2f} ({h['feedback']}) | pony: {h['pony']} | zimage: {h['zimage']}")
    return "\n".join(lines)


def ask_qwen(goal, framing, history, attempt, *, model=None, url=None, post=requests.post,
             get=requests.get, starter=h3_idea.start_own_ollama):
    """One (pony, zimage) pair from the local Qwen, not yet gated. temperature 0.7 with the attempt number as the seed:
    the rounds must differ, but a rerun of the same loop asks the same questions."""
    model = model or h3_idea.current_model()

    def call(base):
        body = {
            "model": model,
            "stream": False,
            "think": False,
            "format": "json",
            "keep_alive": gpu_topology.llm_keep_alive(),
            "options": {"temperature": 0.7, "seed": int(attempt), "num_ctx": gpu_topology.llm_num_ctx()},
            "messages": [
                {"role": "system", "content": prompt_rewrite.SYSTEM + TUNE_RULES},
                {"role": "user", "content": user_message(goal, framing, history)},
            ],
        }
        r = post(f"{base}/api/chat", json=body, timeout=300)
        r.raise_for_status()
        return prompt_rewrite.parse_reply(r.json()["message"]["content"])

    return prompt_rewrite.with_ollama(call, model=model, url=url, get=get, starter=starter)


def next_candidate(goal, framing, history, attempt, propose, log=print):
    """A gated (pony, zimage) pair, or None after PROPOSE_TRIES failed asks. A refused pair is dropped and never added
    to `history`, so Qwen is not told what the gate refused."""
    for t in range(PROPOSE_TRIES):
        try:
            pony, zimage = propose(goal, framing, history, attempt * PROPOSE_TRIES + t)
        except prompt_rewrite.RewriteError as exc:
            log(f"  Qwen 這次的回覆不能用（{exc}），重問")
            continue
        hits = content_gate.found_terms(f"{pony}\n{zimage}")
        if hits:
            log(f"  候選被內容閘門擋下（{'、'.join(hits[:5])}），丟掉不畫，也不回饋給 Qwen")
            continue
        return pony, zimage
    return None


def new_run_dir(root, now=None):
    path = os.path.join(root, f"prompt_tune_{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}")
    os.makedirs(path, exist_ok=True)
    return path


def _write_manifest(run_dir, meta, records):
    tmp = os.path.join(run_dir, "manifest.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({**meta, "attempts": records}, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(run_dir, "manifest.json"))


def run(goal, framing, rounds, per_round, *, propose, generate, score, guard, start_temp_c, should_stop, run_dir,
        meta=None, log=print, clock=time.time):
    """Yield one record per attempt as it finishes.

    propose(goal, framing, history, attempt) -> (pony, zimage), may raise prompt_rewrite.RewriteError.
    generate(pony, zimage, stem) -> (base_path, final_path_or_None). score(path) -> judge()'s dict.
    The GPU rules are the batch's: one guard.before_batch, then before every picture an Ollama unload and a wait for
    the card to cool. Stops after `rounds`, when should_stop() is true, or once a picture scores GOOD_ENOUGH.
    manifest.json in run_dir is rewritten after every attempt."""
    goal = (goal or "").strip()
    if not goal:
        raise TuneError("請寫下想要的畫面")
    if framing not in FRAMINGS:
        raise TuneError(f"構圖要是 {', '.join(FRAMINGS)} 之一，現在是 {framing!r}")
    content_gate.check(goal)  # before Qwen is asked anything
    rounds, per_round = check_limits(rounds, per_round)
    meta = {**(meta or {}), "goal": goal, "framing": framing, "rounds": rounds, "per_round": per_round}
    history, records = [], []
    guard.before_batch(max_start_temp_c=start_temp_c)
    attempt = 0
    for round_no in range(1, rounds + 1):
        if should_stop():
            log("已停止")
            return
        log(f"第 {round_no}/{rounds} 輪")
        for _ in range(per_round):
            attempt += 1
            record = {"round": round_no, "attempt": attempt, "pony": None, "zimage": None, "base": None,
                      "final": None, "score": None, "feedback": None, "error": None, "seconds": None}
            pair = next_candidate(goal, framing, history, attempt, propose, log)
            if pair is None:
                record["error"] = f"Qwen 連續 {PROPOSE_TRIES} 次沒有給出可用的候選"
            else:
                record["pony"], record["zimage"] = pair
                log(f"  #{attempt} Pony：{record['pony']}")
                log(f"  #{attempt} Z-Image：{record['zimage']}")
                started = clock()
                try:
                    guard.before_image()
                    guard.wait_until_cool()
                    started = clock()
                    record["base"], record["final"] = generate(*pair, f"t{attempt:02d}")
                    verdict = score(record["final"] or record["base"])
                    record["score"], record["feedback"] = verdict["score"], verdict["zh"]
                    history.append({"pony": pair[0], "zimage": pair[1], "score": verdict["score"],
                                    "feedback": verdict["en"]})
                    log(f"  #{attempt} 分數 {verdict['score']:.2f}：{verdict['zh']}")
                except Exception as exc:  # noqa: BLE001 - one failed picture is recorded, the loop goes on
                    record["error"] = str(exc) or type(exc).__name__
                    log(f"  #{attempt} 失敗：{record['error']}")
                record["seconds"] = round(clock() - started)
            records.append(record)
            _write_manifest(run_dir, meta, records)
            yield record
            if record["score"] is not None and record["score"] >= GOOD_ENOUGH:
                log(f"#{attempt} 已達 {GOOD_ENOUGH}，提早結束")
                return


def best(records):
    """The highest-scoring finished attempt, or None."""
    done = [r for r in records if r["score"] is not None]
    return max(done, key=lambda r: r["score"]) if done else None
