"""Offline tests for training/qwen4_bridge.py and GUI/h3_idea Qwen4 wiring."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import gpu_topology as gt  # noqa: E402
import h3_idea  # noqa: E402
import qwen4_bridge as qb  # noqa: E402


def test_enabled_precedence_env_vs_saved_file(tmp_path):
    path = str(tmp_path / "qwen_build.json")
    qb.set_enabled(True, path=path)
    assert json.loads(open(path, encoding="utf-8").read()) == {"build": "qwen4"}
    assert qb.enabled({}, path=path) is True
    assert qb.active_choice({}, path=path) == "qwen4"

    # Explicit QWEN_BUILD=Q4_K_M (e.g. conftest.py) overrides saved Qwen4 so offline tests stay isolated
    assert qb.enabled({"QWEN_BUILD": "Q4_K_M"}, path=path) is False
    assert qb.active_choice({"QWEN_BUILD": "Q4_K_M"}, path=path) == "Q4_K_M"

    # Explicit QWEN_BACKEND wins over QWEN_BUILD
    assert qb.enabled({"QWEN_BACKEND": "qwen4", "QWEN_BUILD": "Q4_K_M"}, path=path) is True
    assert qb.enabled({"QWEN_BACKEND": "ollama"}, path=path) is False

    # Switching back to an Ollama build disables Qwen4 in the file
    gt.set_build("Q6_K", path=path)
    assert qb.enabled({}, path=path) is False
    assert qb.active_choice({}, path=path) == "Q6_K"


def test_to_openai_handles_images_mime_json_and_reasoning():
    body = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "describe", "images": ["/9j/abc", "iVBORxyz", "UklGRwebp"]},
        ],
        "options": {"temperature": 0.2, "seed": 7, "num_predict": 256},
        "format": "json",
        "think": False,
    }
    out = qb.to_openai(body, "hf:magnitudedev/Qwen4-35B-A3B")
    assert out["model"] == "hf:magnitudedev/Qwen4-35B-A3B"
    assert out["temperature"] == 0.2
    assert out["seed"] == 7
    assert out["max_tokens"] == 256
    assert out["response_format"] == {"type": "json_object"}
    assert out["reasoning_effort"] == "none"

    parts = out["messages"][1]["content"]
    assert parts[0] == {"type": "text", "text": "describe"}
    assert parts[1]["image_url"]["url"] == "data:image/jpeg;base64,/9j/abc"
    assert parts[2]["image_url"]["url"] == "data:image/png;base64,iVBORxyz"
    assert parts[3]["image_url"]["url"] == "data:image/webp;base64,UklGRwebp"

    think_out = qb.to_openai({"messages": [], "think": True}, "m")
    assert think_out["reasoning_effort"] == "high"


def test_to_ollama_extracts_content_and_usage():
    reply = {
        "choices": [{"message": {"role": "assistant", "content": "你好"}}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 11},
    }
    res = qb.to_ollama(reply)
    assert res["model"] == "qwen4"
    assert res["message"] == {"role": "assistant", "content": "你好"}
    assert res["done"] is True
    assert res["prompt_eval_count"] == 42
    assert res["eval_count"] == 11


def test_magnitude_model_discovery_and_status():
    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "data": [
                    {"id": "local:ornith:9b", "name": "ornith:9b"},
                    {"id": "hf:magnitudedev/Qwen4-35B-A3B-GGUF/NVFP4/Qwen4.gguf", "name": "Qwen4 35B-A3B (NVFP4)"},
                ]
            }

    mid = qb.magnitude_model(get=lambda u, headers=None, timeout=5: FakeResp(), env={})
    assert mid == "hf:magnitudedev/Qwen4-35B-A3B-GGUF/NVFP4/Qwen4.gguf"
    assert "已就緒" in qb.status_text(get=lambda u, headers=None, timeout=5: FakeResp(), env={})

    def down(*args, **kwargs):
        raise qb.requests.ConnectionError("refused")

    assert "尚未連線" in qb.status_text(get=down, env={})


def test_h3_idea_routes_to_qwen4_and_gives_clear_error_when_offline(monkeypatch):
    monkeypatch.setenv("QWEN_BACKEND", "qwen4")
    assert h3_idea.current_model() == "qwen4"
    with pytest.raises(h3_idea.IdeaError, match="Magnitude"):
        h3_idea.start_own_ollama("qwen4")


def test_qwen4_expands_agent_coding_context_without_affecting_qwen35(monkeypatch):
    import agent_tools as at
    import qwen_agent as qa

    for ctx in (qa.QWEN4_CODE, qa.QWEN4_NORMAL):
        assert ctx.prompt_tokens + ctx.num_predict < ctx.ctx()
        assert ctx.read_chars < ctx.observation_chars
        assert ctx.build is None

    assert at.wants_code("請幫我做 code review 並跑 pytest")
    assert at.wants_code("檢查 training/h3_idea.py 這個模組的函式")
    assert not at.wants_code("幫我畫一杯拿鐵")

    host = type("H", (), {"settings": lambda self: {}, "prompt": lambda self: ""})()
    box_code = at.Toolbox(host, qa.Budget(0), code=lambda: None, code_open=True, code_mode=True)
    box_norm = at.Toolbox(host, qa.Budget(0), code=lambda: None, code_open=False, code_mode=True)

    # Default conftest QWEN_BUILD=Q4_K_M keeps original Qwen3.5 contexts
    assert box_code.context() is qa.CODE
    assert box_norm.context() is qa.NORMAL

    # With Qwen4 active, coding window expands automatically
    monkeypatch.setenv("QWEN_BACKEND", "qwen4")
    assert box_code.context() is qa.QWEN4_CODE
    assert box_norm.context() is qa.QWEN4_NORMAL
    assert box_code._window() == {"max_lines": qa.QWEN4_CODE.read_lines, "max_chars": qa.QWEN4_CODE.read_chars}
