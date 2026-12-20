"""Tests for personas CRUD, conversation persistence, and Markdown export."""

from __future__ import annotations

from core.conversations import ConversationStore
from core.personas import BUILTIN_PERSONAS, PersonaStore


def test_persona_store_crud(tmp_path):
    store = PersonaStore(path=tmp_path / "personas.json")
    assert len(store.list_all()) == len(BUILTIN_PERSONAS)

    created = store.upsert_custom(
        name="📚 論文助教",
        description="精讀與摘要論文",
        system_prompt="你是一位嚴謹的論文導讀專家。",
    )
    assert created.builtin is False
    assert store.get(created.id).name == "📚 論文助教"

    # Built-in cannot be deleted
    assert store.delete_custom("general") is False
    # Custom can be deleted
    assert store.delete_custom(created.id) is True
    assert len(store.list_all()) == len(BUILTIN_PERSONAS)


def test_conversation_store_lifecycle(tmp_path):
    store = ConversationStore(directory=tmp_path / "convs")
    c = store.create(title="新對話", persona_id="coder", mode="agent")
    c.messages.append({"role": "user", "content": "哈囉"})
    c.messages.append({"role": "assistant", "content": "你好！"})
    store.save(c)

    loaded = store.load(c.id)
    assert loaded is not None
    assert loaded.persona_id == "coder"
    assert len(loaded.messages) == 2

    store.rename(c.id, "Python 除錯討論")
    assert store.load(c.id).title == "Python 除錯討論"

    md = store.export_markdown(store.load(c.id))
    assert "# Python 除錯討論" in md
    assert "哈囉" in md and "你好！" in md

    assert store.delete(c.id) is True
    assert store.load(c.id) is None
