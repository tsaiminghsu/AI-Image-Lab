"""Qwen's cut plan for the director desk: the order of the clips, the transition into each one and the two cards.

Qwen is told what each main-track entry is (its file name and length and, for an H3 clip, the line spoken in it and the
description it was made from, read from the clip's own .json record) and answers with one JSON object. Nothing it
returns is trusted: the order must use every clip exactly once, every transition must be one of director.TRANSITIONS,
card lines have a length limit, and every line that will be drawn into the video (and the reason shown to the user) is
screened with qwen_agent.check_text, the pinned full word list. An answer that breaks a rule is sent back with what was
wrong, at most REPAIRS times. The plan is only shown: the GUI's apply button changes the timeline through apply(),
which keeps each entry's own trim and length and changes nothing but the order and the transitions.

The desk's chat (desk_chat) only writes wording; this is the one place Qwen proposes an edit of the timeline itself.
No gradio here.
"""

import json
import os

import requests

import director
import generate_character as gc
import gpu_topology
import h3_idea
import prompt_rewrite
import qwen_agent

REPAIRS = 2
PREDICT = 700
MAX_CLIPS = 20  # a longer timeline is more than one plan should reorder at once
MAX_CARD_LINES = 2
MAX_CARD_CHARS = 18  # about what fits on one line of a 1080-wide card at the desk's card size
MAX_WHY_CHARS = 200
MAX_NOTE_CHARS = 160

SYSTEM = (
    "You plan the edit of a short vertical video (9:16) made of the clips listed by the user. Decide the order of the "
    "clips, the transition into each clip after the first, and the title card and ending card. Use every clip number "
    "exactly once. Transitions are one of: {labels}. A hard cut keeps the pace; a dissolve is for a change of place or "
    "time. Card lines are short Traditional Chinese, at most {chars} characters each, at most {lines} lines per card; "
    "an empty list means no card. Answer with ONE JSON object and nothing else:\n"
    '{{"order": [clip numbers in the new order], "transitions": [one label for each join, so one fewer than the '
    'clips], "title": ["line", ...], "ending": ["line", ...], "why": "one or two sentences in Traditional Chinese"}}'
)


class PlanError(ValueError):
    """Qwen's answer breaks a rule; the message (English) is sent back to it."""


# ---------------------------------------------------------------- what Qwen is told


def notes(item):
    """{"line": the spoken line(s), "shows": the description} of an H3 clip, from the .json beside it; {} otherwise."""
    path = item.get("path") or ""
    record = os.path.splitext(path)[0] + ".json"
    if not path or not os.path.isfile(record):
        return {}
    try:
        with open(record, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return {}
    text = str(meta.get("description_used") or meta.get("prompt") or "")
    line = " / ".join(m.strip() for m in director._LINE.findall(text))
    shows = " ".join(director._LINE.sub(" ", text).split())[:MAX_NOTE_CHARS]
    return {k: v for k, v in (("line", line), ("shows", shows)) if v}


def describe(timeline, clip_seconds=None):
    """The clips as numbered lines for Qwen, in their current order."""
    rows = []
    for n, item in enumerate(timeline, 1):
        parts = [f"{n}. {item.get('name', '')}", f"{director.item_seconds(item, clip_seconds):.1f} s", item.get("kind", "video")]
        note = notes(item)
        if note.get("line"):
            parts.append(f"spoken: {note['line']}")
        if note.get("shows"):
            parts.append(f"shows: {note['shows']}")
        rows.append(" | ".join(parts))
    return "\n".join(rows)


def messages_for(goal, timeline, clip_seconds=None):
    labels = ", ".join(f'"{label}"' for label in director.TRANSITIONS)
    system = SYSTEM.format(labels=labels, chars=MAX_CARD_CHARS, lines=MAX_CARD_LINES)
    user = f"Clips ({len(timeline)}):\n{describe(timeline, clip_seconds)}\n\nWhat the user wants: {goal or 'a clear, watchable cut'}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------------------------------------------------------------- Qwen's answer


def _lines(value, name):
    if value in (None, ""):
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise PlanError(f'"{name}" must be a list of strings')
    lines = [" ".join(v.split()) for v in value if v.strip()]
    if len(lines) > MAX_CARD_LINES:
        raise PlanError(f'"{name}" has {len(lines)} lines; at most {MAX_CARD_LINES}')
    for line in lines:
        if len(line) > MAX_CARD_CHARS:
            raise PlanError(f'the {name} line "{line}" has {len(line)} characters; at most {MAX_CARD_CHARS}')
    return lines


def parse(text, count):
    """The plan in Qwen's reply for `count` clips: order (0-based), transitions (one per join), title, ending, why."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        raise PlanError("the answer is not one JSON object") from None
    if not isinstance(data, dict):
        raise PlanError("the answer is not one JSON object")
    order = data.get("order")
    if not isinstance(order, list) or not all(isinstance(n, int) and not isinstance(n, bool) for n in order):
        raise PlanError('"order" must be a list of clip numbers')
    if sorted(order) != list(range(1, count + 1)):
        raise PlanError(f'"order" must use each clip number 1 to {count} exactly once, got {order}')
    transitions = data.get("transitions") or []
    if not isinstance(transitions, list) or len(transitions) != count - 1:
        raise PlanError(f'"transitions" must have {count - 1} labels, one for each join')
    for label in transitions:
        if label not in director.TRANSITIONS:
            raise PlanError(f'"{label}" is not a transition; use one of {", ".join(director.TRANSITIONS)}')
    why = data.get("why") or ""
    if not isinstance(why, str):
        raise PlanError('"why" must be a string')
    plan = {"order": [n - 1 for n in order], "transitions": list(transitions), "title": _lines(data.get("title"), "title"),
            "ending": _lines(data.get("ending"), "ending"), "why": " ".join(why.split())[:MAX_WHY_CHARS]}  # fmt: skip
    return plan


def _chat(messages, seed, *, model=None, post=requests.post, get=requests.get):
    model = model or h3_idea.current_model()

    def call(base):
        body = {"model": model, "stream": False, "think": False, "format": "json", "messages": messages,
                "keep_alive": gpu_topology.llm_keep_alive(),
                "options": {"temperature": 0, "seed": int(seed), "num_ctx": gpu_topology.llm_num_ctx(), "num_predict": PREDICT}}  # fmt: skip
        r = post(f"{base}/api/chat", json=body, timeout=300)
        r.raise_for_status()
        return r.json()["message"]["content"]

    return prompt_rewrite.with_ollama(call, model=model, get=get)


def ask(goal, timeline, clip_seconds=None, *, chat=_chat, log=print):
    """Qwen's plan for the timeline, checked; gc.UsageError when there is nothing to plan or no usable answer came."""
    timeline = list(timeline or [])
    if len(timeline) < 2:
        raise gc.UsageError("時間軸上至少要有 2 個片段，Qwen 才能排順序")
    if len(timeline) > MAX_CLIPS:
        raise gc.UsageError(f"一次最多排 {MAX_CLIPS} 個片段，目前有 {len(timeline)} 個")
    qwen_agent.check_text(goal)
    messages = messages_for(goal, timeline, clip_seconds)
    problem = ""
    for attempt in range(REPAIRS + 1):
        reply = chat(messages, attempt)
        try:
            plan = parse(reply, len(timeline))
            qwen_agent.check_text(*plan["title"], *plan["ending"], plan["why"])
        except PlanError as exc:
            problem = str(exc)
            log(f"Qwen 的排片建議不能用（{problem}），請它重寫")
            messages = [*messages, {"role": "assistant", "content": str(reply)},
                        {"role": "user", "content": f"That answer cannot be used: {problem}. Answer again with the whole JSON object."}]  # fmt: skip
            continue
        plan["keys"] = keys(timeline)
        return plan
    raise gc.UsageError(f"Qwen 重寫 {REPAIRS} 次還是不合規則（{problem}），時間軸沒有改；可以換個說法再請它排一次")


# ---------------------------------------------------------------- using the plan


def keys(timeline):
    """What a plan was made for: the entries in order, so a plan for a timeline that was edited since is not applied."""
    return [[item.get("path") or item.get("name", ""), item.get("trim_in"), item.get("trim_out"), item.get("seconds")]
            for item in timeline]  # fmt: skip


def fits(timeline, plan):
    return bool(plan) and plan.get("keys") == keys(list(timeline or []))


def apply(timeline, plan):
    """The timeline in the plan's order, each entry with its own trim and length; the first keeps its transition."""
    timeline = list(timeline or [])
    if not fits(timeline, plan):
        raise gc.UsageError("時間軸在 Qwen 排片之後又改過了，建議已經不適用：請再請它排一次")
    items = [dict(timeline[i]) for i in plan["order"]]
    for item, label in zip(items[1:], plan["transitions"]):
        item["transition"] = label
    return items


def summary(timeline, plan):
    """The plan in words for the page: the new order with each join, the two cards and Qwen's reason."""
    timeline = list(timeline or [])
    rows = []
    for n, i in enumerate(plan["order"]):
        join = "" if n == 0 else f"　← {plan['transitions'][n - 1]}"
        moved = "" if i == n else f"（原本第 {i + 1}）"
        rows.append(f"{n + 1}. {timeline[i].get('name', '')}{moved}{join}")
    cards = []
    for label, lines in (("片頭", plan["title"]), ("片尾", plan["ending"])):
        cards.append(f"**{label}**：{' / '.join(lines)}" if lines else f"**{label}**：不改")
    why = f"\n\n**理由**：{plan['why']}" if plan["why"] else ""
    return "**建議的順序**\n\n" + "\n".join(rows) + "\n\n" + "　".join(cards) + why
