"""Offline tests for OpenAI-compatible (Magnitude / Qwen4) support in standalone qwen-assistant."""

from __future__ import annotations

import app as qa_app
from core.conversations import ConversationStore
from core.ollama_client import OllamaManager
from core.personas import PersonaStore


class _FakeResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self) -> dict:
        return self._payload


def test_probe_openai_and_chat_with_multimodal_images():
    mgr = OllamaManager(
        {"model": "auto", "auto_start": False, "temperature": 0.5, "num_predict": 512},
        {"enabled": True, "base_url": "http://127.0.0.1:10100/inference/v1", "label": "Magnitude"},
    )
    models_resp = _FakeResp(
        200,
        {
            "data": [
                {"id": "local:ornith:9b", "name": "ornith:9b", "owned_by": "ollama"},
                {
                    "id": "hf:magnitudedev/Qwen4-35B-A3B-GGUF/NVFP4/Qwen4-35B-A3B-NVFP4-00001-of-00002.gguf",
                    "name": "Qwen4 35B-A3B (NVFP4)",
                    "owned_by": "magnitude",
                },
            ]
        },
    )
    found = mgr.probe_openai(get=lambda u, headers=None, timeout=2.5: models_resp)
    assert found == ["hf:magnitudedev/Qwen4-35B-A3B-GGUF/NVFP4/Qwen4-35B-A3B-NVFP4-00001-of-00002.gguf"]
    assert mgr.display_name(found[0]) == "Qwen4 35B-A3B (NVFP4)"

    captured = {}

    def fake_post(url, headers=None, json=None, timeout=180):
        captured["url"] = url
        captured["json"] = json
        return _FakeResp(200, {"choices": [{"message": {"content": "這是紅色的正方形"}}]})

    reply = mgr.chat(
        [{"role": "user", "content": "看圖", "images": ["/9j/jpegdata"]}],
        model="auto",
        post=fake_post,
    )
    assert reply == "這是紅色的正方形"
    assert captured["url"] == "http://127.0.0.1:10100/inference/v1/chat/completions"
    assert captured["json"]["model"] == found[0]
    assert captured["json"]["reasoning_effort"] == "none"
    content = captured["json"]["messages"][0]["content"]
    assert content[1]["image_url"]["url"] == "data:image/jpeg;base64,/9j/jpegdata"


def test_runtime_auto_selects_qwen4_from_discovered_models(tmp_path, monkeypatch):
    monkeypatch.setattr(qa_app, "EXPORTS_DIR", tmp_path / "exports")
    rt = qa_app.AssistantRuntime()
    rt.conversations = ConversationStore(directory=tmp_path / "convs")
    rt.personas = PersonaStore(path=tmp_path / "personas.json")
    rt.config["ollama"]["model"] = "auto"

    qwen4_id = "hf:magnitudedev/Qwen4-35B-A3B-GGUF/NVFP4/Qwen4-35B-A3B-NVFP4-00001-of-00002.gguf"
    rt.ollama._openai_models = {qwen4_id: "Qwen4 35B-A3B (NVFP4)"}
    monkeypatch.setattr(
        rt.ollama,
        "list_models",
        lambda: ("Magnitude (127.0.0.1:10100)", [qwen4_id, "ornith:9b"]),
    )

    models, selected, status = rt.refresh_models()
    assert selected == qwen4_id
    assert "Magnitude" in status
    assert "Qwen4 35B-A3B (NVFP4)" in rt.header_markdown("general", "chat", selected)
