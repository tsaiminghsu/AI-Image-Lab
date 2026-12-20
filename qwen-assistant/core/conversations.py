"""Persistent multi-conversation storage (JSON files) with Markdown export."""

from __future__ import annotations

import datetime
import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.config import DATA_DIR

CONVERSATIONS_DIR = DATA_DIR / "conversations"


def _now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class Conversation:
    id: str
    title: str
    persona_id: str = "general"
    mode: str = "chat"
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    messages: list[dict[str, Any]] = field(default_factory=list)


class ConversationStore:
    def __init__(self, directory: Path | None = None):
        self.directory = directory or CONVERSATIONS_DIR
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, conv_id: str) -> Path:
        safe_id = "".join(c for c in conv_id if c.isalnum() or c in ("-", "_"))
        if not safe_id:
            raise ValueError("無效的對話 ID")
        return self.directory / f"{safe_id}.json"

    def create(self, title: str = "新對話", persona_id: str = "general", mode: str = "chat") -> Conversation:
        conv = Conversation(
            id=f"conv_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
            title=title,
            persona_id=persona_id,
            mode=mode,
        )
        self.save(conv)
        return conv

    def save(self, conv: Conversation) -> None:
        conv.updated_at = _now_iso()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._path(conv.id).write_text(json.dumps(asdict(conv), ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, conv_id: str) -> Conversation | None:
        path = self._path(conv_id)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return Conversation(
                id=str(data["id"]),
                title=str(data.get("title", "未命名對話")),
                persona_id=str(data.get("persona_id", "general")),
                mode=str(data.get("mode", "chat")),
                created_at=str(data.get("created_at", "")),
                updated_at=str(data.get("updated_at", "")),
                messages=list(data.get("messages", [])),
            )
        except (OSError, ValueError, KeyError):
            return None

    def list_recent(self, limit: int = 40) -> list[Conversation]:
        convs: list[Conversation] = []
        for path in self.directory.glob("*.json"):
            conv = self.load(path.stem)
            if conv is not None:
                convs.append(conv)
        convs.sort(key=lambda c: c.updated_at, reverse=True)
        return convs[:limit]

    def rename(self, conv_id: str, new_title: str) -> Conversation | None:
        conv = self.load(conv_id)
        if conv is None:
            return None
        clean = new_title.strip()
        if clean:
            conv.title = clean[:60]
            self.save(conv)
        return conv

    def delete(self, conv_id: str) -> bool:
        path = self._path(conv_id)
        if path.is_file():
            path.unlink()
            return True
        return False

    def auto_title_from(self, text: str) -> str:
        clean = " ".join(text.strip().split())
        if not clean:
            return "新對話"
        return clean[:28] + ("…" if len(clean) > 28 else "")

    def export_markdown(self, conv: Conversation) -> str:
        lines = [
            f"# {conv.title}",
            "",
            f"- 建立時間：{conv.created_at}",
            f"- 最後更新：{conv.updated_at}",
            f"- 角色：`{conv.persona_id}`｜模式：`{conv.mode}`",
            "",
            "---",
            "",
        ]
        for msg in conv.messages:
            role = "🧑 使用者" if msg.get("role") == "user" else "🤖 Qwen 助手"
            lines.append(f"### {role}")
            lines.append("")
            lines.append(str(msg.get("content", "")))
            lines.append("")
        return "\n".join(lines)
