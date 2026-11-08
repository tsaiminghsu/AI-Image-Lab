"""The Qwen panel's conversations, kept on disk so a page reload or a GUI restart picks up where the chat left off.

The chat used to live only in the page (the gr.Chatbot value): F5 or a restart lost it, and with it everything Qwen had
been told. gui.py saves the chat after every turn and loads the current one when the page opens. Layout, under
outputs/agent/chats/:

- <chat_id>.json   {"id", "created", "updated", "messages": [{"role", "content"}]}
- current.json     {"id": <chat_id or null>}: the chat a fresh page opens with ("開新對話" sets it to null)
- files/           copies of the chat's pictures, named by content hash (one copy per picture)

A picture in the page's value is a path in Gradio's cache (an upload, or an output the page was handed), which is a temp
folder: so every picture is copied into files/ when the chat is saved, and the saved chat points there. Standard library
only (plus prompt_chat's marks and error_log); nothing here may break the page: a broken file loads as an empty chat.
"""

import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid

import error_log
import prompt_chat

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(REPO, "outputs", "agent", "chats")
MISSING_PICTURE = "（附圖已不在）"
TITLE_CHARS = 20
LIST_LIMIT = 30
_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")
_LOCK = threading.Lock()
_COPIED = {}  # (source path, size, mtime) -> the copy in files/, so a save does not hash every picture again


def files_dir(root=None):
    return os.path.join(root or ROOT, "files")


def new_id(now=time.time):
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(now())) + "-" + uuid.uuid4().hex[:4]


def valid_id(chat_id):
    return isinstance(chat_id, str) and bool(_ID.match(chat_id))


def _path(chat_id, root=None):
    if not valid_id(chat_id):
        raise ValueError(f"not a chat id: {chat_id!r}")
    return os.path.join(root or ROOT, f"{chat_id}.json")


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _keep_picture(path, root):
    """The copy of `path` in files/ (made now if needed), or None when the file is not there."""
    folder = files_dir(root)
    full = os.path.abspath(path)
    if os.path.dirname(full) == os.path.abspath(folder):
        return full if os.path.isfile(full) else None
    try:
        stat = os.stat(full)
    except OSError:
        return None
    key = (full, stat.st_size, stat.st_mtime)
    done = _COPIED.get(key)
    if done and os.path.isfile(done):
        return done
    digest = hashlib.sha256()
    with open(full, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    target = os.path.join(folder, digest.hexdigest()[:16] + os.path.splitext(full)[1].lower())
    if not os.path.isfile(target):
        os.makedirs(folder, exist_ok=True)
        shutil.copyfile(full, target)
    _COPIED[key] = target
    return target


def _part(part):
    """One piece of a message as ("text", str) or ("file", path); None for anything else (a component)."""
    if isinstance(part, str):
        return ("text", part)
    if not isinstance(part, dict):
        return None
    if part.get("type") == "text" or ("text" in part and "path" not in part and "file" not in part):
        return ("text", str(part.get("text") or ""))
    file = part.get("file") if isinstance(part.get("file"), dict) else part
    if file.get("path"):
        return ("file", str(file["path"]))
    return None


def normalize(history, root=None):
    """The page's chat (in any of the shapes Gradio hands it) as the saved form: {"role", "content"} where content is a
    string, or a list of strings and {"path"} pictures in their order. The "thinking" / agent-progress bubble a turn that
    did not finish leaves behind is dropped; pictures are copied into files/."""
    out = []
    for m in history or []:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        content = m.get("content")
        parts = [p for p in (_part(c) for c in (content if isinstance(content, (list, tuple)) else [content])) if p]
        text = "".join(v for k, v in parts if k == "text")
        if m["role"] == "assistant" and text.strip().startswith(prompt_chat.THINKING_MARK):
            continue
        kept = []
        for kind, value in parts:
            if kind == "text":
                if value:
                    kept.append(value)
            else:
                kept.append({"path": _keep_picture(value, root) or value})  # gone already: load() says so
        if not kept:
            continue
        if all(isinstance(k, str) for k in kept):
            kept = "".join(kept)
        out.append({"role": m["role"], "content": kept})
    return out


def _first_user_text(messages):
    for m in messages:
        if m.get("role") == "user":
            content = m["content"]
            text = content if isinstance(content, str) else "".join(c for c in content if isinstance(c, str))
            text = text.replace(prompt_chat.ATTACH_MARK, "").strip()
            if text:
                return text
    return ""


def save(chat_id, history, root=None, now=time.time):
    """Save the chat under chat_id and make it the current one. An empty chat is not written. Returns the saved messages."""
    messages = normalize(history, root)
    if not messages:
        return messages
    path = _path(chat_id, root)
    with _LOCK:
        try:
            created = _read_json(path).get("created")
        except (OSError, ValueError, AttributeError):
            created = None
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now()))
        _write_json(path, {"id": chat_id, "created": created or stamp, "updated": stamp, "messages": messages})
        _write_json(os.path.join(root or ROOT, "current.json"), {"id": chat_id})
    return messages


def load(chat_id, root=None):
    """The saved chat in the form the page takes; a picture that is no longer there becomes a line of text. A file that
    cannot be read gives an empty chat (recorded in the error log), never an error on the page."""
    try:
        data = _read_json(_path(chat_id, root))
        messages = data["messages"]
        if not isinstance(messages, list):
            raise ValueError("messages is not a list")
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError) as exc:
        error_log.record("chat_store", exc)
        return []
    out = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = [c if isinstance(c, str) else ({"path": c["path"]} if os.path.isfile(str(c.get("path"))) else
                                                     MISSING_PICTURE) for c in content if isinstance(c, (str, dict))]  # fmt: skip
            if all(isinstance(c, str) for c in content):
                content = "\n".join(content)
        out.append({"role": m["role"], "content": content if content is not None else ""})
    return out


def current(root=None):
    """The chat id a fresh page opens with, or None."""
    try:
        chat_id = _read_json(os.path.join(root or ROOT, "current.json")).get("id")
    except (OSError, ValueError, AttributeError):
        return None
    return chat_id if valid_id(chat_id) and os.path.isfile(_path(chat_id, root)) else None


def set_current(chat_id, root=None):
    if chat_id is not None:
        _path(chat_id, root)  # refuses anything that is not a chat id
    with _LOCK:
        _write_json(os.path.join(root or ROOT, "current.json"), {"id": chat_id})


def list_chats(limit=LIST_LIMIT, root=None):
    """[(label, chat_id)] of the saved chats, the most recently saved first."""
    folder = root or ROOT
    try:
        names = [n for n in os.listdir(folder) if n.endswith(".json") and valid_id(n[:-5])]
    except OSError:
        return []
    rows = []
    for name in names:
        try:
            data = _read_json(os.path.join(folder, name))
            messages = data["messages"]
            rows.append((str(data.get("updated") or ""), name[:-5], messages))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
    out = []
    for updated, chat_id, messages in rows[:limit]:
        title = _first_user_text(messages)
        title = title[:TITLE_CHARS] + ("…" if len(title) > TITLE_CHARS else "")
        out.append((f"{updated[5:16]}　{title or '（沒有文字）'}（{len(messages)} 則）", chat_id))
    return out
