"""Tests for the local project code-inspection plugin and Qwen4 reasoning_effort wiring."""

from __future__ import annotations

from pathlib import Path

from core.ollama_client import OllamaManager
from core.registry import PluginContext, ToolRegistry

PLUGINS_DIR = Path(__file__).resolve().parent.parent / "plugins"


def _make_project_registry(tmp_path: Path) -> tuple[ToolRegistry, Path]:
    proj = tmp_path / "sample_repo"
    (proj / "src").mkdir(parents=True)
    (proj / "src" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n\ndef mul(a: int, b: int) -> int:\n    return a * b\n",
        encoding="utf-8",
    )
    (proj / "node_modules").mkdir()
    (proj / "node_modules" / "ignored.js").write_text("should not be searched\n", encoding="utf-8")

    reg = ToolRegistry()
    ctx = PluginContext(workspace_dir=tmp_path / "workspace", config={"project": {"root_dir": str(proj)}})
    reg.discover_plugins(PLUGINS_DIR, ctx)
    assert not reg.load_errors
    return reg, proj


def test_project_plugin_tree_read_search_and_security(tmp_path):
    reg, _ = _make_project_registry(tmp_path)
    assert "project" in {p.id for p in reg.plugins()}

    tree = reg.call("project_tree", {"depth": 2}, ["project"])
    assert "calc.py" in tree
    assert "node_modules" not in tree

    snippet = reg.call("project_read", {"path": "src/calc.py", "start_line": 1, "end_line": 3}, ["project"])
    assert "1 | def add" in snippet
    assert "2 |     return a + b" in snippet

    hits = reg.call("project_search", {"query": "def mul", "glob": "*.py"}, ["project"])
    assert "src/calc.py:4" in hits
    assert "node_modules" not in hits

    # Traversal outside project root MUST be refused
    blocked = reg.call("project_read", {"path": "../../windows/win.ini"}, ["project"])
    assert "安全限制" in blocked

    # Non-whitelisted check tools MUST be refused
    bad_tool = reg.call("project_run_checks", {"tool": "rm"}, ["project"])
    assert "安全限制" in bad_tool


def test_reasoning_effort_passed_to_openai_backend():
    class _Resp:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "review ok"}}]}

    mgr = OllamaManager(
        {"model": "auto", "auto_start": False, "temperature": 0.4, "num_predict": 4096},
        {"enabled": True, "base_url": "http://127.0.0.1:10100/inference/v1", "reasoning_effort": "low"},
    )
    mgr._openai_models = {"hf:magnitudedev/Qwen4-35B-A3B": "Qwen4 35B-A3B"}

    seen = {}

    def fake_post(url, headers=None, json=None, timeout=180):
        seen.update(json)
        return _Resp()

    out = mgr.chat(
        [{"role": "user", "content": "review"}],
        model="hf:magnitudedev/Qwen4-35B-A3B",
        reasoning_effort="high",
        num_predict=6144,
        post=fake_post,
    )
    assert out == "review ok"
    assert seen["reasoning_effort"] == "high"
    assert seen["max_tokens"] == 6144
