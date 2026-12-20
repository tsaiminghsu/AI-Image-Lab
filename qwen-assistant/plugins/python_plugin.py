"""Isolated Python sandbox execution plugin for calculation, data/CSV analysis, and prototyping."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from core.registry import PluginContext, PluginMeta, ToolRegistry

MAX_OUTPUT_CHARS = 5000


def register(registry: ToolRegistry, context: PluginContext) -> None:
    scratch_dir = context.workspace_dir / "scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    timeout_s = int((context.config.get("agent") or {}).get("python_timeout_seconds", 15))

    registry.register_plugin(
        PluginMeta(
            id="python",
            label="🐍 Python 沙盒",
            description="在隔離子程序執行 Python 進行數學計算、資料分析與腳本驗證（具超時保護）",
            default_enabled=True,
        )
    )

    def run_python(code: str) -> str:
        snippet = (code or "").strip()
        if not snippet:
            return "錯誤：請提供要執行的 Python 程式碼。"
        scratch_dir.mkdir(parents=True, exist_ok=True)
        script_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".py",
                prefix="qwen_run_",
                dir=str(scratch_dir),
                delete=False,
                encoding="utf-8",
            ) as fh:
                fh.write(snippet)
                script_path = Path(fh.name)

            env = {
                "PATH": os.environ.get("PATH", ""),
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
                "PYTHONIOENCODING": "utf-8",
                "PYTHONUTF8": "1",
                "QWEN_WORKSPACE": str(context.workspace_dir.resolve()),
            }
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=str(scratch_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            parts = [f"exit_code={proc.returncode}"]
            if proc.stdout.strip():
                parts.append("stdout:\n" + proc.stdout.strip())
            if proc.stderr.strip():
                parts.append("stderr:\n" + proc.stderr.strip())
            combined = "\n".join(parts)
            if len(combined) > MAX_OUTPUT_CHARS:
                return combined[:MAX_OUTPUT_CHARS] + "\n…（輸出過長已截斷）"
            return combined
        except subprocess.TimeoutExpired:
            return f"執行超時（超過 {timeout_s} 秒已自動終止）。"
        finally:
            if script_path is not None and script_path.exists():
                try:
                    script_path.unlink()
                except OSError:
                    pass

    registry.register_tool(
        name="run_python",
        plugin_id="python",
        description="執行一段 Python 程式碼並回傳標準輸出（工作目錄為 workspace/scratch，含超時保護）",
        parameters={"code": "要執行的 Python 程式碼字串"},
        handler=run_python,
    )
