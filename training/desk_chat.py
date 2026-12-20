"""The director desk's Qwen window: a chat that knows what is on the timeline and writes the wording for it.

Qwen is told what the cut holds (clips with their lengths and transitions, the text track, the title and ending cards)
and answers in short Chinese. When it has wording the user can use it puts exactly that in one fenced block:

    ```text      one line for the text track
    ```title     one or two lines for the title card
    ```ending    one or two lines for the ending card

The GUI's "fill in" buttons copy the last such block into the matching fields; nothing here edits the timeline, so the
user still presses "add to the text track" and sees the result. The chat itself (content gate, Ollama, the animated
"thinking" bubble) is prompt_chat's. No gradio here.
"""

import re

KINDS = ("text", "title", "ending")
MAX_CLIPS_SHOWN = 12
MAX_LINES = 2
MAX_LINE_CHARS = 40

FORMAT = (
    "You are the editing assistant inside a small video desk for short vertical videos. Talk in Traditional Chinese, "
    "briefly (under 120 words outside blocks). You help with: on-screen text lines (one short line, at most about 14 "
    "Chinese characters), the title card (one or two short lines), the ending card (one or two short lines), and, in "
    "words only, the order, pacing and what to trim. You cannot edit the timeline yourself: the user presses buttons "
    "that copy your wording into the fields. Put exactly the wording to use in ONE fenced block using the EXACT tag "
    "matching what the user asks for: ```text with a single line for the text track (on-screen subtitle), ```title "
    "with one or two lines for the title card, or ```ending with one or two lines for the ending card. Put nothing "
    "but the wording inside a block, and talk normally outside it."
)


def extract_lines(text, kind):
    """The non-empty lines (at most MAX_LINES, each cut to MAX_LINE_CHARS) of the LAST ```kind block in `text`; [] if none."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    found = re.findall(rf"```{kind}[ \t]*\r?\n(.*?)```", text or "", flags=re.S)
    if not found:
        return []
    lines = [" ".join(line.split())[:MAX_LINE_CHARS] for line in found[-1].splitlines()]
    return [line for line in lines if line][:MAX_LINES]


def context(clips, texts, title, ending, total):
    """What the cut holds right now, as text for Qwen. clips: [(name, seconds, transition)], texts: the text track's
    entries, title / ending: (line1, line2) or None when that card is off, total: seconds."""
    if not clips:
        return "The timeline is empty: there are no clips yet."
    rows = [f"{n}. {name} - {seconds:.1f} s - {transition}" for n, (name, seconds, transition) in
            enumerate(clips[:MAX_CLIPS_SHOWN], 1)]  # fmt: skip
    if len(clips) > MAX_CLIPS_SHOWN:
        rows.append(f"... and {len(clips) - MAX_CLIPS_SHOWN} more clips")
    lines = [f"The user's cut right now ({len(clips)} clips, about {total:.1f} s, vertical 1080x1920):", *rows]
    lines.append(
        "Text track: " + ("; ".join(f"\"{t['text']}\" {t['start']:g}-{t['end']:g} s" for t in texts) if texts else "empty")
    )
    for label, card in (("Title card", title), ("Ending card", ending)):
        shown = " / ".join(line for line in (card or ()) if line)
        lines.append(f"{label}: {shown if shown else 'none'}")
    return "\n".join(lines)
