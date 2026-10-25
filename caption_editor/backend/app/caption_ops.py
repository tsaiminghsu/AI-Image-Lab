"""Pure caption transforms shared by the single-image editor and the batch tools.

Captions are treated as comma-separated tags. That is the kohya/booru convention and it also
works for natural-language captions, whose clauses are comma-separated too. Every transform
returns the original string untouched when it has nothing to do, so an unchanged file is never
rewritten just because its whitespace would have been normalized.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

OpKind = Literal["add", "remove", "replace"]


class OpError(ValueError):
    """The operation itself is invalid (e.g. an empty tag); message is user-facing zh-TW."""


@dataclass(frozen=True)
class Op:
    kind: OpKind
    text: str
    replacement: str = ""
    position: Literal["start", "end"] = "end"
    case_sensitive: bool = False


def split_tags(caption: str) -> list[str]:
    return [t.strip() for t in caption.split(",") if t.strip()]


def join_tags(tags: list[str]) -> str:
    return ", ".join(tags)


def normalize(caption: str) -> str:
    """Drop empty tags (", ,"), leading/trailing commas and surrounding whitespace."""
    return join_tags(split_tags(caption))


def _key(tag: str, case_sensitive: bool) -> str:
    return tag if case_sensitive else tag.casefold()


def validate(op: Op) -> None:
    """Raise OpError up front, so a batch with a bad op fails before touching any file."""
    if op.kind in ("add", "remove") and not split_tags(op.text):
        raise OpError("要新增的文字不能是空的" if op.kind == "add" else "要移除的文字不能是空的")
    if op.kind == "replace" and not op.text:
        raise OpError("要查找的文字不能是空的")


def apply_op(caption: str, op: Op) -> str:
    validate(op)
    if op.kind == "add":
        return _add(caption, op)
    if op.kind == "remove":
        return _remove(caption, op)
    if op.kind == "replace":
        return _replace(caption, op)
    raise OpError(f"未知的操作：{op.kind}")


def _add(caption: str, op: Op) -> str:
    new_tags = split_tags(op.text)
    tags = split_tags(caption)
    seen = {_key(t, op.case_sensitive) for t in tags}
    missing = []
    for tag in new_tags:
        k = _key(tag, op.case_sensitive)
        if k not in seen:
            seen.add(k)
            missing.append(tag)
    if not missing:
        return caption
    return join_tags(missing + tags if op.position == "start" else tags + missing)


def _remove(caption: str, op: Op) -> str:
    targets = {_key(t, op.case_sensitive) for t in split_tags(op.text)}
    tags = split_tags(caption)
    kept = [t for t in tags if _key(t, op.case_sensitive) not in targets]
    if len(kept) == len(tags):
        return caption
    return join_tags(kept)


def count_matches(caption: str, find: str, case_sensitive: bool) -> int:
    if not find:
        return 0
    flags = 0 if case_sensitive else re.IGNORECASE
    return len(re.findall(re.escape(find), caption, flags))


def _replace(caption: str, op: Op) -> str:
    flags = 0 if op.case_sensitive else re.IGNORECASE
    # A function replacement so backslashes in the user's text are taken literally.
    replaced = re.sub(re.escape(op.text), lambda _m: op.replacement, caption, flags=flags)
    if replaced == caption:
        return caption
    return normalize(replaced)
