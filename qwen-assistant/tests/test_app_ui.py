"""Tests for Gradio UI assembly and AssistantRuntime state transitions (offline)."""

from __future__ import annotations

import app as qa_app
from core.conversations import ConversationStore
from core.personas import PersonaStore


def test_build_app_and_runtime_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(qa_app, "EXPORTS_DIR", tmp_path / "exports")

    rt = qa_app.AssistantRuntime()
    rt.conversations = ConversationStore(directory=tmp_path / "convs")
    rt.personas = PersonaStore(path=tmp_path / "personas.json")
    monkeypatch.setattr(rt.ollama, "list_models", lambda: ("http://127.0.0.1:21436", ["qwen3.5:9b"]))
    monkeypatch.setattr(rt.ollama, "chat", lambda msgs, **kw: "這是離線測試回覆。")
    monkeypatch.setattr(qa_app, "save_config", lambda cfg: tmp_path / "config.json")

    demo, launch_extra = qa_app.build_app(rt)
    assert demo is not None

    conv = rt.ensure_conversation(None)
    msgs, cleared, steps_md, notice_md, choices, cid = rt.chat_turn(
        "嗨，測試一下",
        None,
        conv.id,
        "general",
        "chat",
        ["files", "python"],
        "qwen3.5:9b",
        0.6,
        6,
    )
    assert cleared == ""
    assert cid == conv.id
    assert len(msgs) == 2
    assert msgs[-1]["content"] == "這是離線測試回覆。"
    assert any(c_id == conv.id for _, c_id in choices)
