"""Local project code-inspection plugin: browse, read, search, git diff, and run whitelisted pytest/ruff checks."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from core.registry import PluginContext, PluginMeta, ToolRegistry

MAX_READ_LINES = 350
MAX_READ_CHARS = 28000
MAX_DIFF_CHARS = 24000
MAX_SEARCH_HITS = 60
CHECK_TIMEOUT_SECONDS = 60

IGNORED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    ".venv",
    ".venv-dev",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "ComfyUI",
    "models",
    "outputs",
    "output",
    "datasets",
    "samples",
    "CosyVoice",
    "Kokoro",
    "LivePortrait",
    "MuseTalk",
    "SadTalker",
}

CODE_SUFFIXES = {
    ".py",
    ".pyi",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".vue",
    ".html",
    ".css",
    ".scss",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".md",
    ".txt",
    ".sql",
    ".sh",
    ".bash",
    ".ps1",
    ".bat",
    ".cmd",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".cs",
    ".rb",
    ".php",
    ".swift",
    ".xml",
    ".dockerfile",
}


def resolve_project_root(context: PluginContext) -> Path:
    """Resolve the active project directory dynamically from config (falls back to parent git repo or workspace)."""
    configured = ((context.config.get("project") or {}).get("root_dir") or "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    app_root = context.workspace_dir.resolve().parent
    if (app_root.parent / ".git").exists():
        return app_root.parent.resolve()
    return app_root.resolve()


def _safe_project_path(root: Path, rel_path: str) -> Path:
    root_res = root.resolve()
    raw = (rel_path or "").strip()
    if not raw or raw in (".", "./"):
        return root_res
    p = Path(raw)
    if p.is_absolute():
        candidate = p.resolve()
    else:
        candidate = (root_res / raw.lstrip("/\\")).resolve()
    if not candidate.is_relative_to(root_res):
        raise ValueError(f"安全限制：路徑 `{rel_path}` 超出目前專案目錄 `{root_res}`。")
    return candidate


def _find_tool_exe(root: Path, tool_name: str) -> str | None:
    """Locate pytest/ruff inside project's .venv-dev / .venv first, then PATH."""
    ext = ".exe" if os.name == "nt" else ""
    scripts_dir = "Scripts" if os.name == "nt" else "bin"
    for venv in (".venv-dev", ".venv", "venv"):
        cand = root / venv / scripts_dir / f"{tool_name}{ext}"
        if cand.is_file():
            return str(cand)
    found = shutil.which(tool_name)
    if found:
        return found
    sibling = Path(sys.executable).parent / f"{tool_name}{ext}"
    return str(sibling) if sibling.is_file() else None


def register(registry: ToolRegistry, context: PluginContext) -> None:
    registry.register_plugin(
        PluginMeta(
            id="project",
            label="💻 本機專案程式碼",
            description="唯讀瀏覽／搜尋指定專案目錄、檢視 git status/diff 與執行 pytest／ruff 檢查",
            default_enabled=True,
        )
    )

    def project_tree(subdir: str = "", depth: int = 2) -> str:
        root = resolve_project_root(context)
        if not root.is_dir():
            return f"錯誤：專案目錄不存在：`{root}`（請在左側「專案目錄」欄位設定正確路徑）"
        start = _safe_project_path(root, subdir)
        if not start.is_dir():
            return f"找不到目錄：{subdir}"
        max_depth = max(1, min(int(depth), 4))
        lines = [f"專案目錄：{root}", f"檢視位置：{start.relative_to(root).as_posix() or '.'}"]
        count = 0

        def walk(cur: Path, level: int) -> None:
            nonlocal count
            if level > max_depth or count >= 180:
                return
            try:
                entries = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                return
            indent = "  " * (level - 1)
            for entry in entries:
                if entry.name in IGNORED_DIRS:
                    continue
                if entry.name.startswith(".") and entry.name not in (".github", ".gitignore", ".env.example"):
                    continue
                count += 1
                if count > 180:
                    lines.append("…（檔案數量較多，已截斷；可指定 subdir 縮小範圍）")
                    return
                if entry.is_dir():
                    lines.append(f"{indent}- {entry.name}/")
                    walk(entry, level + 1)
                else:
                    size_kb = round(entry.stat().st_size / 1024, 1)
                    lines.append(f"{indent}- {entry.name} ({size_kb} KB)")

        walk(start, 1)
        return "\n".join(lines)

    def project_read(path: str, start_line: int = 1, end_line: int = 220) -> str:
        root = resolve_project_root(context)
        target = _safe_project_path(root, path)
        if not target.is_file():
            return f"找不到檔案：{path}"
        if target.suffix.lower() not in CODE_SUFFIXES and target.name not in ("Dockerfile", "Makefile"):
            return f"僅支援讀取純文字／程式碼檔案（收到：{target.name}）。"
        raw_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(raw_lines)
        start = max(1, int(start_line))
        req_end = int(end_line) if end_line else start + 219
        end = min(total, max(start, min(req_end, start + MAX_READ_LINES - 1)))
        rel = target.relative_to(root).as_posix()
        out = [f"# {rel}（共 {total} 行，顯示第 {start}–{end} 行）"]
        char_count = 0
        for idx in range(start, end + 1):
            row = f"{idx:4d} | {raw_lines[idx - 1]}"
            char_count += len(row) + 1
            if char_count > MAX_READ_CHARS:
                out.append("…（內容字數達上限已截斷，請調整 start_line 分段讀取）")
                break
            out.append(row)
        return "\n".join(out)

    def project_search(query: str, subdir: str = "", glob: str = "", case_sensitive: bool = False) -> str:
        needle = (query or "").strip()
        if not needle:
            return "錯誤：請提供搜尋關鍵字或正規表示式。"
        root = resolve_project_root(context)
        start = _safe_project_path(root, subdir)
        if not start.is_dir():
            return f"找不到搜尋目錄：{subdir}"
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            pattern = re.compile(needle, flags)
        except re.error:
            pattern = re.compile(re.escape(needle), flags)

        hits: list[str] = []
        for dirpath, dirnames, filenames in os.walk(start):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if fpath.suffix.lower() not in CODE_SUFFIXES:
                    continue
                if glob and not fpath.match(glob):
                    continue
                try:
                    lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    continue
                rel = fpath.relative_to(root).as_posix()
                for idx, line in enumerate(lines, 1):
                    if pattern.search(line):
                        hits.append(f"{rel}:{idx}: {line.strip()[:180]}")
                        if len(hits) >= MAX_SEARCH_HITS:
                            hits.append(f"…（最多顯示 {MAX_SEARCH_HITS} 筆，可指定 subdir 或 glob 縮小範圍）")
                            return "\n".join(hits)
        return "\n".join(hits) if hits else f"在 `{start.relative_to(root).as_posix() or '.'}` 找不到符合 `{needle}` 的程式碼。"

    def project_git_status() -> str:
        root = resolve_project_root(context)
        git = shutil.which("git")
        if not git:
            return "找不到 `git` 指令。"
        try:
            branch = subprocess.run(
                [git, "branch", "--show-current"], cwd=root, capture_output=True, text=True, timeout=10
            )
            status = subprocess.run(
                [git, "status", "--short"], cwd=root, capture_output=True, text=True, timeout=15
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return f"執行 git 失敗：{exc}"
        if status.returncode != 0:
            return f"此目錄不是 Git 倉庫或無法讀取狀態：{status.stderr.strip()}"
        body = status.stdout.strip() or "（工作區乾淨，無未提交改動）"
        lines = body.splitlines()
        if len(lines) > 80:
            body = "\n".join(lines[:80]) + f"\n…（共 {len(lines)} 項，已顯示前 80 項）"
        return f"專案：{root}\n分支：{branch.stdout.strip() or '(detached)'}\n\n{body}"

    def project_git_diff(path: str = "", staged: bool = False) -> str:
        root = resolve_project_root(context)
        git = shutil.which("git")
        if not git:
            return "找不到 `git` 指令。"
        cmd = [git, "diff"]
        if staged:
            cmd.append("--cached")
        if path and path.strip():
            target = _safe_project_path(root, path)
            cmd.extend(["--", target.relative_to(root).as_posix()])
        try:
            proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
        except (OSError, subprocess.SubprocessError) as exc:
            return f"執行 git diff 失敗：{exc}"
        if proc.returncode != 0:
            return f"git diff 失敗：{proc.stderr.strip()}"
        diff_text = proc.stdout.strip()
        if not diff_text:
            return "（目前沒有差異內容）"
        if len(diff_text) > MAX_DIFF_CHARS:
            return diff_text[:MAX_DIFF_CHARS] + "\n…（diff 過長已截斷，請指定單一檔案 path）"
        return diff_text

    def project_run_checks(tool: str = "pytest", target: str = "") -> str:
        kind = (tool or "pytest").strip().lower()
        if kind not in ("pytest", "ruff"):
            return "安全限制：僅允許執行 `pytest` 或 `ruff` 檢查。"
        root = resolve_project_root(context)
        exe = _find_tool_exe(root, kind)
        if not exe:
            return f"在專案虛擬環境與系統 PATH 中都找不到 `{kind}`。"
        cmd = [exe, "-q"] if kind == "pytest" else [exe, "check"]
        if target and target.strip():
            safe_target = _safe_project_path(root, target)
            cmd.append(safe_target.relative_to(root).as_posix())
        try:
            proc = subprocess.run(
                cmd,
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=CHECK_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return f"執行 `{kind}` 逾時（超過 {CHECK_TIMEOUT_SECONDS} 秒）；建議指定單一測試檔或模組 target。"
        except OSError as exc:
            return f"無法啟動 `{kind}`：{exc}"
        combined = "\n".join(p for p in (proc.stdout.strip(), proc.stderr.strip()) if p).strip()
        if len(combined) > MAX_DIFF_CHARS:
            combined = combined[-MAX_DIFF_CHARS:] + "\n…（僅保留尾端輸出）"
        return f"指令：{' '.join(cmd)}\nexit_code={proc.returncode}\n\n{combined or '(無輸出)'}"

    registry.register_tool(
        name="project_tree",
        plugin_id="project",
        description="列出指定本機專案目錄的檔案樹（自動忽略 node_modules/.venv/models 等目錄）",
        parameters={"subdir": "選填子目錄相對路徑", "depth": "選填展開層數 1-4，預設 2"},
        handler=project_tree,
    )
    registry.register_tool(
        name="project_read",
        plugin_id="project",
        description="讀取本機專案內的程式碼檔案並附上行號（每次最多 350 行）",
        parameters={"path": "相對於專案目錄的檔案路徑", "start_line": "起始行號（預設 1）", "end_line": "結束行號（預設 220）"},
        handler=project_read,
    )
    registry.register_tool(
        name="project_search",
        plugin_id="project",
        description="在專案原始碼中以關鍵字或正規表示式搜尋程式碼位置",
        parameters={"query": "關鍵字或 regex", "subdir": "選填子目錄", "glob": "選填檔名過濾如 *.py", "case_sensitive": "是否區分大小寫"},
        handler=project_search,
    )
    registry.register_tool(
        name="project_git_status",
        plugin_id="project",
        description="查看目前專案的 Git 分支與未提交變更清單",
        parameters={},
        handler=project_git_status,
    )
    registry.register_tool(
        name="project_git_diff",
        plugin_id="project",
        description="取得專案的 git diff 以進行程式碼審查（Code Review）",
        parameters={"path": "選填單一檔案相對路徑", "staged": "是否查看 staged 變更，預設 false"},
        handler=project_git_diff,
    )
    registry.register_tool(
        name="project_run_checks",
        plugin_id="project",
        description="在專案目錄執行唯讀的 pytest 測試或 ruff 靜態程式碼檢查",
        parameters={"tool": "pytest 或 ruff", "target": "選填測試檔或程式碼相對路徑"},
        handler=project_run_checks,
    )
