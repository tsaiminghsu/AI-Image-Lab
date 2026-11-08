"""The errors the GUI ran into, kept where the Qwen agent can read them.

A traceback used to reach only the terminal the GUI runs in, so "why did that fail?" could not be answered from the page.
gui.py records every failed handler here. A usage error (a missing prompt, a card that is too hot) has no traceback worth
keeping; anything else keeps its traceback, cut to MAX_TRACE_CHARS. The file holds the newest MAX_RECORDS and nothing here
may ever raise: writing the record must not hide the error it is about. Standard library only.
"""

import json
import os
import threading
import time
import traceback

MAX_RECORDS = 200
MAX_TRACE_CHARS = 4000
MAX_MESSAGE_CHARS = 600
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(REPO, "outputs", "agent", "errors.jsonl")

_LOCK = threading.Lock()


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            rows = []
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
            return rows
    except OSError:
        return []


def _trace(exc):
    """The traceback with the repo's own path taken off; the end of it matters most, so that is the part that is kept."""
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).replace(REPO + os.sep, "")
    return text[-MAX_TRACE_CHARS:]


def record(where, exc, *, usage=False, path=None, now=time.time):
    """Add one record: where (the handler's name), the error and, unless usage is true, its traceback."""
    path = path or PATH
    row = {
        "at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now())),
        "where": str(where),
        "type": type(exc).__name__,
        "message": str(exc)[:MAX_MESSAGE_CHARS],
        "usage": bool(usage),
        "trace": None if usage else _trace(exc),
    }
    try:
        with _LOCK:
            rows = (_read(path) + [row])[-MAX_RECORDS:]
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            os.replace(tmp, path)
    except OSError:
        pass
    return row


def recent(count=5, *, faults_only=False, path=None):
    """The last `count` records, oldest first. faults_only leaves out usage errors, which no code change would fix."""
    rows = _read(path or PATH)
    if faults_only:
        rows = [r for r in rows if not r.get("usage")]
    return rows[-count:] if count > 0 else []
