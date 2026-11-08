"""Let the in-page Qwen chat PROPOSE an auto-tune run (the 🔁 box of the 🧩 tab) and wait for the user's yes.

When the user asks for it, Qwen describes in a sentence or two what it would run and asks "可以跑嗎？", and puts the plan in
ONE fenced block:

    ```tune
    {"goal": "穿居家服的女人站在客廳窗邊", "framing": "full", "rounds": 3, "per_round": 2}
    ```

Nothing runs from that. parse_tune only validates the plan (framing is one of prompt_tune.FRAMINGS, the numbers pass
prompt_tune.check_limits, the goal passes content_gate); the GUI shows it under the reply with a confirm button, and only
that click fills the 🔁 controls and starts prompt_tune - through the same handler, resource routing and thermal gate as the
"開始自動調整" button. The picture settings (checkpoint, seed, cfg, ...) are whatever the page has, never the model's.
No gradio here.
"""

import json
import re

import content_gate
import prompt_tune

BLOCK = re.compile(r"```tune[ \t]*\r?\n(.*?)```", re.S)
RAN_MARK = "```tune-ran"  # the GUI renames a block it has run, so a second click cannot start the same plan again
MAX_GOAL_CHARS = 200
KEYS = ("goal", "framing", "rounds", "per_round")
# Words that make a message a request to run the auto-tune; only then is the tune text sent to the model at all.
WANTS = re.compile("自動調|多輪|試畫|幫我跑|跑一次|跑跑看|跑調|auto-?tune", re.I)


def wants_tune(message):
    """True when the user's message asks for the auto-tune (see WANTS)."""
    return bool(WANTS.search(message or ""))


def parse_tune(text):
    """(proposal, notes): the validated plan of the LAST ```tune block in `text` ({goal, framing, rounds, per_round}), or
    None, plus a note (Chinese) for everything that was refused. No block gives (None, [])."""
    found = BLOCK.findall(text or "")
    if not found:
        return None, []
    try:
        raw = json.loads(found[-1])
    except ValueError:
        return None, ["自動調整的區塊不是正確的 JSON，沒有提議"]
    if not isinstance(raw, dict):
        return None, ["自動調整的區塊要是一個 JSON 物件，沒有提議"]
    return validate(raw)


def validate(raw):
    """(plan or None, notes) for a {goal, framing, rounds, per_round} dict, the same for a tune block and the agent."""
    goal = raw.get("goal")
    if not isinstance(goal, str) or not goal.strip():
        return None, ["自動調整的區塊缺少「想要的畫面」（goal），沒有提議"]
    goal = " ".join(goal.split())
    if len(goal) > MAX_GOAL_CHARS:
        return None, [f"想要的畫面最多 {MAX_GOAL_CHARS} 字，現在是 {len(goal)} 字，沒有提議"]
    framing = raw.get("framing")
    if framing not in prompt_tune.FRAMINGS:
        return None, [f"目標構圖要是 {' / '.join(prompt_tune.FRAMINGS)} 之一，沒有提議"]
    rounds, per_round = raw.get("rounds", 3), raw.get("per_round", 2)
    if any(isinstance(n, bool) or not isinstance(n, int) for n in (rounds, per_round)):
        return None, ["輪數與每輪張數要是整數，沒有提議"]
    try:
        prompt_tune.check_limits(rounds, per_round)
        content_gate.check(goal)
    except Exception as exc:  # noqa: BLE001 - TuneError or the gate's UsageError: both say why in Chinese
        return None, [f"{exc}，沒有提議"]
    return {"goal": goal, "framing": framing, "rounds": rounds, "per_round": per_round}, []


def summary(proposal, notes=()):
    """The line(s) shown under the reply: what Qwen would run and how to say yes, and what was refused."""
    lines = []
    if proposal:
        label = prompt_tune.FRAMINGS[proposal["framing"]]["label"]
        total = proposal["rounds"] * proposal["per_round"]
        lines.append(
            f"🔁 Qwen 想跑自動調整：「{proposal['goal']}」｜{label}｜最多 {proposal['rounds']} 輪 × {proposal['per_round']} 張"
            f"（最多 {total} 張，會用 🧩 分頁現在的設定生圖）。按下面的「✅ 確認跑自動調整」才會開始；不按就不會跑。"
        )
    lines += [f"⚠️ {n}" for n in notes]
    return "\n\n".join(lines)


def system_extra():
    """What Qwen is told about proposing a run, appended to the chat's system prompt (only for a tune request)."""
    framings = ", ".join(f"{k} = {v['label']}" for k, v in prompt_tune.FRAMINGS.items())
    return (
        "AUTO-TUNE (only because the user asked to run the auto-tune): the tool can run several rounds of test pictures "
        "with the same seed, score the framing and improve the prompt. You cannot start it yourself: you PROPOSE a run "
        "and the user confirms with a button. Answer in a few Traditional Chinese sentences (what you would run, why "
        "these numbers) and end by asking whether you may run it, then put the plan in ONE fenced block like\n"
        '```tune\n{"goal": "一位穿居家服的女人站在客廳窗邊，傍晚暖光", "framing": "full", "rounds": 3, '
        '"per_round": 2}\n```\n'
        f"goal: the wanted picture in Chinese, one or two sentences, adults only, at most {MAX_GOAL_CHARS} characters. "
        f"framing is one of: {framings}. rounds 1-{prompt_tune.MAX_ROUNDS}, per_round 1-{prompt_tune.MAX_PER_ROUND}, "
        f"rounds x per_round at most {prompt_tune.MAX_TOTAL}; each picture takes minutes on the card, so prefer the "
        "defaults (3 and 2) unless the user asks otherwise. Never say it has started or finished."
    )
