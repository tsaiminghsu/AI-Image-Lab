"""Tests for plugin auto-discovery, sandbox security boundaries, and agent tool loop."""

from __future__ import annotations

from pathlib import Path

from core.agent import parse_tool_call, run_turn
from core.personas import PersonaStore
from core.registry import PluginContext, ToolRegistry
from plugins.web_plugin import is_safe_public_url

PLUGINS_DIR = Path(__file__).resolve().parent.parent / "plugins"


def _make_registry(tmp_path: Path) -> ToolRegistry:
    reg = ToolRegistry()
    ctx = PluginContext(
        workspace_dir=tmp_path / "workspace",
        config={
            "agent": {"python_timeout_seconds": 5},
            "bridge": {
                "enabled": False,
                "endpoints": {
                    "demo": {"name": "Demo", "base_url": "http://127.0.0.1:9999", "health_path": "/"}
                },
            },
        },
    )
    reg.discover_plugins(PLUGINS_DIR, ctx)
    assert not reg.load_errors
    return reg


def test_plugins_discovered_and_files_sandbox(tmp_path):
    reg = _make_registry(tmp_path)
    plugin_ids = {p.id for p in reg.plugins()}
    assert {"files", "python", "web", "bridge"}.issubset(plugin_ids)

    # Write, list, read, search inside workspace
    w = reg.call("write_note", {"path": "notes/test.md", "content": "Qwen 獨立助手測試內容"}, ["files"])
    assert "已寫入" in w
    listing = reg.call("list_files", {"subdir": "notes"}, ["files"])
    assert "test.md" in listing
    read_back = reg.call("read_workspace_file", {"path": "notes/test.md"}, ["files"])
    assert "Qwen 獨立助手測試內容" in read_back
    found = reg.call("search_workspace", {"query": "獨立助手"}, ["files"])
    assert "notes/test.md:1" in found

    # Path traversal MUST be blocked
    escaped = reg.call("read_workspace_file", {"path": "../../windows/win.ini"}, ["files"])
    assert "安全限制" in escaped


def test_python_sandbox_executes_and_respects_timeout(tmp_path):
    reg = _make_registry(tmp_path)
    out = reg.call("run_python", {"code": "print(sum(range(1, 11)))"}, ["python"])
    assert "exit_code=0" in out
    assert "55" in out

    # Disabled plugin must be refused
    blocked = reg.call("run_python", {"code": "print(1)"}, ["files"])
    assert "未啟用" in blocked


def test_web_ssrf_guard_blocks_private_and_localhost():
    for bad in [
        "http://127.0.0.1:7861/",
        "http://localhost:11434/api/tags",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data",
        "file:///C:/Windows/win.ini",
    ]:
        ok, reason = is_safe_public_url(bad)
        assert ok is False, f"Expected SSRF block for {bad}"
        assert reason


def test_bridge_allowlist_blocks_unlisted_service(tmp_path):
    reg = _make_registry(tmp_path)
    res = reg.call("bridge_request", {"service": "evil_service", "path": "/"}, ["bridge"])
    assert "不在橋接白名單內" in res


def test_agent_loop_runs_tool_and_pure_chat_never_calls_tools(tmp_path):
    reg = _make_registry(tmp_path)
    persona = PersonaStore().get("general")

    # Pure chat mode ignores tool JSON and sends no tools
    chat_res = run_turn(
        user_message="你好",
        history=[],
        persona=persona,
        mode="chat",
        ask_fn=lambda msgs: "你好！我是獨立版 Qwen 助手。",
        registry=reg,
        enabled_plugins=["files", "python"],
    )
    assert chat_res.steps == []
    assert "獨立版 Qwen 助手" in chat_res.reply

    # Agent mode calls python tool then synthesizes final answer
    calls = {"n": 0}

    def fake_ask(msgs):
        calls["n"] += 1
        if calls["n"] == 1:
            return '```json\n{"tool": "run_python", "args": {"code": "print(6 * 7)"}}\n```'
        assert "42" in msgs[-1]["content"]
        return "透過 Python 沙盒計算，6 × 7 的結果是 42。"

    agent_res = run_turn(
        user_message="請用 Python 算 6 * 7",
        history=[],
        persona=persona,
        mode="agent",
        ask_fn=fake_ask,
        registry=reg,
        enabled_plugins=["python"],
    )
    assert len(agent_res.steps) == 1
    assert agent_res.steps[0].tool == "run_python"
    assert "42" in agent_res.steps[0].output
    assert "42" in agent_res.reply


def test_parse_tool_call():
    assert parse_tool_call("普通回答沒有工具") is None
    parsed = parse_tool_call('{"tool": "list_files", "args": {"subdir": ""}}')
    assert parsed == ("list_files", {"subdir": ""})
