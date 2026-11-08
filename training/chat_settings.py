"""Let the in-page Qwen chat change the generator's settings.

Qwen is told (system_extra) which settings exist, their ranges and their current values, and answers a request such as
"臉想要更像底圖" with a short Chinese reply plus ONE fenced block:

    ```settings
    {"denoise": 0.2}
    ```

parse_settings validates that block against SETTINGS - a whitelist, so the model can only move what is listed here (never
the content tier, the seed, the character or the negative prompt), every value must be inside its range (a bad one is
dropped and said so, not clamped) and cfg can never go under SAFETY_MIN_CFG. The GUI then applies the validated values
to its own controls, shows what changed, and keeps the previous values for a one-click undo. No gradio here.
"""

import json
import re

import comfyui_client as client
import pony_zimage_batch

# key -> (label shown to the user, kind, low, high, step); "choice" and "bool" have no range
SETTINGS = {
    "denoise": ("Z-Image 重畫強度", "float", 0.1, 0.8, 0.05),
    "pony_steps": ("Pony 底圖 Steps", "int", 10, 50, 1),
    "pony_cfg": ("Pony 底圖 CFG", "float", client.SAFETY_MIN_CFG, 12.0, 0.5),
    "zimage_steps": ("Z-Image 重畫 Steps", "int", 4, 30, 1),
    "zimage_cfg": ("Z-Image 重畫 CFG", "float", client.SAFETY_MIN_CFG, 6.0, 0.5),
    "resolution": ("畫布比例", "choice", None, None, None),
    "skip_refine": ("只出 Pony 底圖", "bool", None, None, None),
    "per_prompt": ("批次每個 prompt 生幾張", "int", 1, pony_zimage_batch.MAX_PER_PROMPT, 1),
    "use_qwen": ("用 Qwen 改寫", "bool", None, None, None),
}
ORDER = list(SETTINGS)
RESOLUTIONS = ("auto", "square", "portrait", "landscape")
# Told only that "0.2 keeps the face closest", all three Qwen builds raised denoise for 臉想要更像底圖 (2026-11-01): the direction
# has to be said in words, and the agent's set_settings is told the same sentence.
DENOISE_DIRECTION = "LOWER stays closer to the base picture (底圖), HIGHER repaints more, so looking more like the base picture means a lower value"
MEANING = {
    "denoise": f"how far Z-Image repaints the Pony picture. {DENOISE_DIRECTION}. 0.2 keeps the face closest to it, 0.3 gives "
               "stronger texture but faces look older, 0.4 and up change the person",
    "pony_steps": "sampling steps of the Pony picture (default 24): more is finer and slower",
    "pony_cfg": "how strictly the Pony picture follows the prompt (default 6.0): too high looks stiff or oversaturated",
    "zimage_steps": "sampling steps of the Z-Image repaint (default 8: Z-Image Turbo is distilled, more rarely helps)",
    "zimage_cfg": "prompt strength of the Z-Image repaint (default 2.0)",
    "resolution": "canvas shape: auto (portrait with a pose reference, else square), square, portrait (full body, "
                  "standing, selfie, phone shots), landscape (wide scenes, several people side by side)",
    "skip_refine": "true = only the Pony picture, no Z-Image repaint (to check the composition first)",
    "per_prompt": "pictures per prompt line in a batch (the whole batch is capped at 24)",
    "use_qwen": "true = Qwen rewrites the idea into Pony tags + a Z-Image sentence, false = plain translation",
}  # fmt: skip
BLOCK = re.compile(r"```settings[ \t]*\r?\n(.*?)```", re.S)
# Words that make a message a settings request. Only then is the settings text sent to the model at all: told to "ignore
# this unless asked", the 9B model still changed settings when asked to rewrite a prompt.
WANTS = re.compile(
    "設定|參數|強度|denoise|steps?|步數|cfg|比例|直式|橫式|直向|橫向|正方形|畫布|張數|幾張|重畫|還原|只出|底圖|"
    "調高|調低|調大|調小|調整|調成|質感更|更像|\d+\s*張",
    re.I,
)


def wants_settings(message):
    """True when the user's message is about the generator's settings (see WANTS)."""
    return bool(WANTS.search(message or ""))


def limits(key):
    """(low, high) of a ranged setting: the GUI builds its sliders from this, so the two cannot drift apart."""
    _, _, lo, hi, _ = SETTINGS[key]
    return lo, hi


def _fmt(key, value):
    if isinstance(value, bool):
        return "開" if value else "關"
    if SETTINGS[key][1] == "choice":
        return {"auto": "自動", "square": "正方形", "portrait": "直向", "landscape": "橫向"}.get(value, str(value))
    return f"{value:g}"


def _coerce(key, value):
    """The value as the setting's type and snapped to its slider step; ValueError says why it is refused."""
    label, kind, lo, hi, step = SETTINGS[key]
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError("要是 true 或 false")
        return value
    if kind == "choice":
        if value not in RESOLUTIONS:
            raise ValueError(f"要是 {' / '.join(RESOLUTIONS)} 其中一個")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("要是數字")
    if not lo <= value <= hi:  # the asked value is judged as given: snapping must not rescue 1.4 into 1.5
        raise ValueError(f"超出範圍 {lo:g}～{hi:g}")
    number = min(max(round(round(float(value) / step) * step, 2), lo), hi)
    return int(number) if kind == "int" else number


def parse_settings(text):
    """(changes, notes): the validated values of the LAST ```settings block in `text`, and a note (Chinese) for everything
    that was refused. No block gives ({}, [])."""
    found = BLOCK.findall(text or "")
    if not found:
        return {}, []
    try:
        raw = json.loads(found[-1])
    except ValueError:
        return {}, ["設定區塊不是正確的 JSON，沒有套用"]
    if not isinstance(raw, dict):
        return {}, ["設定區塊要是一個 JSON 物件，沒有套用"]
    return validate(raw)


def validate(raw):
    """(changes, notes) for a {key: value} dict: the whitelist and the ranges, the same for a settings block and the agent."""
    changes, notes = {}, []
    for key, value in raw.items():
        if key not in SETTINGS:
            notes.append(f"「{key}」不是可以調整的設定，已忽略")
            continue
        try:
            changes[key] = _coerce(key, value)
        except ValueError as exc:
            notes.append(f"{SETTINGS[key][0]}（{key}）{exc}，已忽略")
    return changes, notes


def diff(changes, current):
    """[(key, old, new)] for the changes that really differ from `current`, in ORDER."""
    return [(k, current.get(k), changes[k]) for k in ORDER if k in changes and changes[k] != current.get(k)]


def summary(changed, notes=(), applied=True):
    """The line(s) shown under the reply: what changed (old → new) or, when not applied, what Qwen suggests, and what
    was refused."""
    head = "⚙️ 已調整：" if applied else "⚙️ Qwen 建議調整（按「套用 Qwen 的設定建議」才會生效）："
    lines = [head + "；".join(f"{SETTINGS[k][0]} {_fmt(k, a)} → {_fmt(k, b)}" for k, a, b in changed)] if changed else []
    if not changed and not notes:
        lines.append("⚙️ 設定區塊裡的值都跟目前一樣，沒有變動")
    lines += [f"⚠️ {n}" for n in notes]
    return "\n\n".join(lines)


def system_extra(current):
    """What Qwen is told about the settings, appended to the chat's system prompt."""
    now = json.dumps({k: current[k] for k in ORDER if k in current}, ensure_ascii=False)
    rows = []
    for key in ORDER:
        _, kind, lo, hi, _ = SETTINGS[key]
        span = f" ({lo:g}-{hi:g})" if lo is not None else (" (true/false)" if kind == "bool" else f" ({'/'.join(RESOLUTIONS)})")
        rows.append(f"- {key}{span}: {MEANING[key]}")
    return (
        "SETTINGS (secondary: ignore this whole section unless the user explicitly asks to change a generator setting "
        "or asks which setting to use for a goal, e.g. strength, steps, cfg, canvas shape, portrait or landscape, "
        "number of pictures). The ONLY settings you may then change are:\n"
        + "\n".join(rows)
        + f"\nCurrent values: {now}\n"
        "Only for such a request, answer in a few Traditional Chinese sentences (what you change and why) and put ONLY "
        "the settings to change in ONE fenced block like\n"
        "```settings\n{\"denoise\": 0.3}\n```\n"
        "Asking to improve, rewrite, extend or shorten a picture prompt or a video description is NOT a settings "
        "request: never write a settings block for it, just answer it normally. Stay inside the ranges, and never say "
        "you changed something without the block. You cannot change the content tier, the seed, the character, the "
        "negative prompt or any safety setting; if asked, say so."
    )
