"""Sandboxed workspace file plugin: list, read, search, and write notes inside `workspace/`."""

from __future__ import annotations

from pathlib import Path

from core.registry import PluginContext, PluginMeta, ToolRegistry

MAX_READ_CHARS = 10000
MAX_WRITE_CHARS = 50000
TEXT_SUFFIXES = {
    ".txt",
    ".md",
    ".markdown",
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
    ".yaml",
    ".yml",
    ".toml",
    ".py",
    ".js",
    ".ts",
    ".html",
    ".css",
    ".log",
    ".ini",
    ".sql",
}


def _safe_resolve(root: Path, rel_path: str) -> Path:
    root_resolved = root.resolve()
    rel = (rel_path or "").strip().lstrip("/\\")
    candidate = (root_resolved / rel).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError("安全限制：僅允許存取 workspace 目錄內的檔案。")
    return candidate


def register(registry: ToolRegistry, context: PluginContext) -> None:
    workspace = context.workspace_dir
    workspace.mkdir(parents=True, exist_ok=True)

    registry.register_plugin(
        PluginMeta(
            id="files",
            label="📁 工作區檔案",
            description="在獨立 workspace/ 目錄內列出、讀取、搜尋與寫入筆記",
            default_enabled=True,
        )
    )

    def list_files(subdir: str = "") -> str:
        target = _safe_resolve(workspace, subdir)
        if not target.exists():
            return f"目錄不存在：{subdir or '.'}"
        if not target.is_dir():
            return f"這不是目錄：{subdir}"
        rows = []
        for entry in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if entry.name.startswith(".") or entry.name == "scratch":
                continue
            rel = entry.relative_to(workspace.resolve()).as_posix()
            if entry.is_dir():
                rows.append(f"[DIR]  {rel}/")
            else:
                size_kb = round(entry.stat().st_size / 1024, 1)
                rows.append(f"[FILE] {rel} ({size_kb} KB)")
        return "\n".join(rows) if rows else "（workspace 目前是空的）"

    def read_workspace_file(path: str) -> str:
        target = _safe_resolve(workspace, path)
        if not target.is_file():
            return f"找不到檔案：{path}"
        if target.suffix.lower() not in TEXT_SUFFIXES:
            return f"僅支援讀取純文字／程式碼檔案（收到：{target.suffix or '無副檔名'}）。"
        text = target.read_text(encoding="utf-8", errors="replace")
        if len(text) > MAX_READ_CHARS:
            return text[:MAX_READ_CHARS] + "\n…（內容過長已截斷）"
        return text

    def write_note(path: str, content: str, append: bool = False) -> str:
        if not path or not path.strip():
            return "錯誤：請提供檔名（例如 notes/todo.md）。"
        target = _safe_resolve(workspace, path)
        if target.suffix.lower() not in TEXT_SUFFIXES:
            return f"僅允許寫入文字／筆記格式（收到：{target.suffix or '無副檔名'}）。"
        if len(content) > MAX_WRITE_CHARS:
            return f"內容超過上限（{MAX_WRITE_CHARS} 字元）。"
        target.parent.mkdir(parents=True, exist_ok=True)
        if append and target.is_file():
            existing = target.read_text(encoding="utf-8", errors="replace")
            target.write_text(existing + ("\n" if existing and not existing.endswith("\n") else "") + content, encoding="utf-8")
            action = "已附加至"
        else:
            target.write_text(content, encoding="utf-8")
            action = "已寫入"
        rel = target.relative_to(workspace.resolve()).as_posix()
        return f"{action} workspace/{rel}（{len(content)} 字元）"

    def search_workspace(query: str) -> str:
        needle = (query or "").strip().lower()
        if not needle:
            return "錯誤：請提供搜尋關鍵字。"
        hits = []
        root_res = workspace.resolve()
        for path in sorted(root_res.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            if "scratch" in path.relative_to(root_res).parts:
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for idx, line in enumerate(lines, 1):
                if needle in line.lower():
                    rel = path.relative_to(root_res).as_posix()
                    hits.append(f"{rel}:{idx}: {line.strip()[:140]}")
                    if len(hits) >= 30:
                        return "\n".join(hits) + "\n…（最多顯示 30 筆）"
        return "\n".join(hits) if hits else f"在 workspace 找不到包含 `{query}` 的文字。"

    registry.register_tool(
        name="list_files",
        plugin_id="files",
        description="列出 workspace 目錄下的檔案與子資料夾",
        parameters={"subdir": "選填子目錄路徑，預設空字串"},
        handler=list_files,
    )
    registry.register_tool(
        name="read_workspace_file",
        plugin_id="files",
        description="讀取 workspace 內的文字／Markdown／CSV／JSON／程式碼檔案",
        parameters={"path": "相對於 workspace 的檔案路徑"},
        handler=read_workspace_file,
    )
    registry.register_tool(
        name="write_note",
        plugin_id="files",
        description="在 workspace 內建立、覆寫或附加筆記檔案",
        parameters={"path": "相對路徑（如 notes/plan.md）", "content": "要寫入的文字內容", "append": "選填布林值，預設 false"},
        handler=write_note,
    )
    registry.register_tool(
        name="search_workspace",
        plugin_id="files",
        description="在 workspace 內所有文字檔中搜尋關鍵字",
        parameters={"query": "搜尋字串"},
        handler=search_workspace,
    )
