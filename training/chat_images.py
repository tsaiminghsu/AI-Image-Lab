"""A picture attached to a message of the Qwen chat.

The chat model can see pictures (qwen3.5 through Ollama), but the chat only took text. A picture goes to the model only
after the same check the folder batch makes (image_batch.describe_with_qwen): a picture that looks like a screenshot or
cover of a site, video or magazine, shows nudity or sexual content, or shows anyone who may be under 18 is refused and
never reaches the chat; a photographic look alone is refused too, unless the person declares the picture is their own
generated fictional adult character (the same declaration the folder batch asks for). The check is a second model call
(about 2 s with the model loaded) and, like every check of this kind, not a guarantee.

One picture per message, at most MAX_BYTES, png / jpg / webp. The picture is sent with its own turn only: the history
never carries it. No gradio here; the GUI hands in the files the page gave it.
"""

import os

import auto_inpaint
import image_batch
import prompt_chat

MAX_ATTACHMENTS = (
    1  # one picture is about 1300 tokens of the 4096 the chat runs with (the same length as every other call)
)
MAX_BYTES = 15 * 1024 * 1024
EXTS = image_batch.IMAGE_EXTS


def _paths(files):
    """The file paths in what the page gave (strings, or dicts with a "path"); anything else is ignored."""
    out = []
    for item in files or []:
        path = item.get("path") if isinstance(item, dict) else item
        if isinstance(path, str) and path:
            out.append(path)
    return out


def split_message(message):
    """(text, paths) of what the chat box holds: a plain string, or the multimodal box's {"text", "files"}."""
    if isinstance(message, dict):
        return (message.get("text") or "").strip(), _paths(message.get("files"))
    return (message or "").strip(), []


TEXT_MAX_BYTES = 200 * 1024
_IMAGE_MAGIC = ((b"\x89PNG\r\n\x1a\n", None), (b"\xff\xd8\xff", None), (b"RIFF", b"WEBP"))


def _is_image(head):
    """True when the first bytes of a file are a PNG, JPEG or WebP: the kind comes from the content, not the extension."""
    return any(head.startswith(m) and (tail is None or head[8:12] == tail) for m, tail in _IMAGE_MAGIC)


def _decode(data):
    """The text of a file's bytes (UTF-8 with or without BOM, UTF-16 with BOM, Big5/CP950), or None when it is not text."""
    if b"\x00" in data and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return None
    # UTF-16 only with its BOM: without one almost any even-length bytes "decode" as UTF-16 and come out as garbage
    bom = data.startswith((b"\xff\xfe", b"\xfe\xff"))
    for enc in ("utf-8-sig", "utf-16", "cp950") if bom else ("utf-8-sig", "cp950"):
        try:
            return data.decode(enc).replace("\r\n", "\n")
        except UnicodeError:
            continue
    return None


def sort_files(paths):
    """(pictures, documents) for what the chat box holds: a PNG/JPEG/WebP (by its content) is a picture for prepare(); any
    other file that reads as text becomes a document (name, text) that goes into the message. Raises prompt_chat.ChatError
    for a file that is neither or too big."""
    pictures, documents = [], []
    for path in paths:
        name = os.path.basename(path)
        try:
            size = os.path.getsize(path)
            with open(path, "rb") as f:
                head = f.read(16)
                if _is_image(head):
                    pictures.append(path)
                    continue
                if size > TEXT_MAX_BYTES:
                    raise prompt_chat.ChatError(
                        f"{name} 不是圖片，文字檔最多 {TEXT_MAX_BYTES // 1024} KB，現在是 {size // 1024} KB"
                    )
                text = _decode(head + f.read())
        except OSError as exc:
            raise prompt_chat.ChatError(f"讀不到附的檔案：{name}（{exc.strerror or exc}）") from exc
        if text is None:
            raise prompt_chat.ChatError(f"{name} 看不出是圖片或文字檔，沒有送出")
        documents.append((name, text.strip()))
    return pictures, documents


def with_documents(text, documents):
    """The message the model gets: what the person typed, then each text file under its name."""
    return "\n\n".join([text, *(f"【附檔 {name}】\n{body}" for name, body in documents)]).strip()


def document_note(documents):
    """The line the bubble shows instead of the whole file."""
    return "\n".join(f"📄 {name}（{len(body)} 字）" for name, body in documents)


def _has_image_magic(path):
    try:
        with open(path, "rb") as f:
            return _is_image(f.read(16))
    except OSError:
        return False


def prepare(paths, *, allow_photoreal=False, describe=image_batch.describe_with_qwen, encode=auto_inpaint._small_jpeg):
    """The base64 JPEGs to send with the message ([] for no picture). Raises prompt_chat.ChatError for a file that cannot
    be used and prompt_chat.ChatBlocked for a picture the check refuses."""
    if not paths:
        return []
    if len(paths) > MAX_ATTACHMENTS:
        raise prompt_chat.ChatError(f"一則訊息最多附 {MAX_ATTACHMENTS} 張圖，現在是 {len(paths)} 張")
    encoded = []
    for path in paths:
        if not path.lower().endswith(EXTS) and not _has_image_magic(path):
            raise prompt_chat.ChatError(f"只能附圖片（{', '.join(EXTS)}）：{os.path.basename(path)}")
        try:
            size = os.path.getsize(path)
        except OSError as exc:
            raise prompt_chat.ChatError(f"讀不到附的圖：{os.path.basename(path)}（{exc.strerror or exc}）") from exc
        if size > MAX_BYTES:
            raise prompt_chat.ChatError(
                f"圖片 {size / 2**20:.0f} MB，超過 {MAX_BYTES // 2**20} MB：{os.path.basename(path)}"
            )
        verdict = describe(path, allow_photoreal=allow_photoreal)
        if verdict["unsuitable"]:
            raise prompt_chat.ChatBlocked(
                f"這張圖沒有送出：{image_batch.reason_label(verdict['reason'])}。"
                + (f"（Qwen 的原始回覆：{verdict['raw']}）" if verdict.get("raw") else "")
                + ("" if allow_photoreal or verdict["reason"] != "real_person"
                   else "如果是你自己生成的虛構成人角色圖，勾選聊天框下方的聲明再附一次。"))  # fmt: skip
        encoded.append(encode(path))
    return encoded
