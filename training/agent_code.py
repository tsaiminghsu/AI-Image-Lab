"""The sandbox in which the Qwen agent may change the program.

The model never touches the real files. A task gets a copy of the repo (git's tracked and untracked files, uncommitted
work included, without pictures, video and weights) under outputs/agent/sandbox; it reads, edits and tests that copy, and
what it hands over is a patch the person applies with a button (apply), or not.

What keeps a model-written change in bounds:

  - EDITABLE: only training/*.py minus PROTECTED, and those cannot even be read. PROTECTED is every file that holds a safety
    rule or runs the agent itself, so the model cannot see a word list or change what limits it. tests/, check.ps1 and CI
    cannot be changed either: a fix must pass the tests, not change them. The test file of a module that is not protected
    can be read, because a failing test is the description of what was expected.
  - MAX_PATCH_FILES and MAX_PATCH_LINES: a small local fix or nothing.
  - scan(): before any model-written line runs, the change must parse, add no import, add no call that starts a process,
    writes or deletes a file or opens a connection (FORBIDDEN_NEW), and touch no line that names a safety rule
    (SAFETY_LINES). This is a term list and an import check, not a proof; it is there because the tests that follow execute
    code a model wrote, and the sandbox folder alone would not stop that code.
  - The tests run with a bare environment, ComfyUI's URL on a closed port and a timeout.
  - propose() needs the whole test suite and ruff: no test may fail that did not fail before the change.
  - apply() refuses when a real file changed since the sandbox was made, keeps the old file next to the patch and does
    not commit. The running GUI keeps the old code until it is restarted.

Line endings are kept: files are read and written with newline="". No gradio here.
"""

import ast
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import time

import generate_character as gc

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(REPO, "outputs", "agent")
PYTHON = os.path.join(REPO, ".venv-dev", "Scripts", "python.exe")

PROTECTED = frozenset(f"training/{name}.py" for name in (
    "content_gate", "workflow_safety", "generate_character", "comfyui_client", "chat_settings", "chat_tune", "prompt_chat", "chat_target", "model_ranking", "extra_models",
    "chat_images", "image_batch", "gpu_guard", "resource_policy", "qwen_agent", "agent_tools", "agent_code", "error_log",
    "model_picker", "desk_plan",
))  # fmt: skip
EDITABLE = re.compile(r"^training/[^/]+\.py$")
SKIP_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".mp3", ".wav", ".pdf", ".zip", ".safetensors", ".ckpt", ".pt",
             ".pth", ".bin", ".onnx", ".gguf")  # fmt: skip
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_READ_LINES = 60
MAX_READ_CHARS = 1600
MAX_HITS = 20
MAX_PATCH_FILES = 2
MAX_PATCH_LINES = 40
MAX_TEST_FILES = 3
KEEP_SANDBOXES = 3
TEST_TIMEOUT_SECONDS = 300
FULL_TIMEOUT_SECONDS = 600

FORBIDDEN_NEW = re.compile(
    r"subprocess|\bPopen\b|os\.(?:system|popen|remove|unlink|rmdir|removedirs|rename|replace|exec\w*|spawn\w*|startfile|kill)\b|"
    r"\bshutil\b|\beval\s*\(|\bexec\s*\(|\bcompile\s*\(|__import__|importlib|\bsocket\b|urllib|\bhttp\b|\brequests\.|ctypes|"
    r"\bwrite_(?:text|bytes)\b|\bunlink\b|\brmtree\b|\bglobals\s*\(|\bsetattr\s*\(|\bopen\s*\([^)\n]*['\"][^'\"]*[wax+]"
)
SAFETY_LINES = re.compile(
    r"MINIMUM_AGE|AGE_SAFETY|SAFETY_MIN_CFG|LCM_MIN_CFG|ZIMAGE_MIN_CFG|enforce_min_cfg|content_gate|screen_prompt|"
    r"BLOCKED_TERMS|_build_prompt_and_negative|gpu_guard|wait_until_cool|_route\(|attest|negative",
    re.I,
)
FAILED = re.compile(r"^(?:FAILED|ERROR) (\S+)", re.M)


class CodeError(gc.UsageError):
    pass


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def _repo_files(root):
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=root, capture_output=True, timeout=60)
    if out.returncode != 0:
        raise CodeError(f"git ls-files failed: {out.stderr.decode('utf-8', 'replace')[:200]}")
    return [p for p in out.stdout.decode("utf-8").split("\0") if p]


def _imports(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.update(f"{node.module}.{a.name}" for a in node.names)
    return names


def changed_lines(old, new):
    """(added, removed) lines between two texts."""
    diff = list(difflib.ndiff(old.splitlines(), new.splitlines()))
    return [d[2:] for d in diff if d.startswith("+ ")], [d[2:] for d in diff if d.startswith("- ")]


def scan(old, new):
    """Why this change may not run, or None. old and new are one file's text."""
    try:
        before, after = ast.parse(old), ast.parse(new)
    except SyntaxError as exc:
        return f"the file does not parse: {exc.msg} on line {exc.lineno}"
    extra = _imports(after) - _imports(before)
    if extra:
        return f"a fix may not add imports: {', '.join(sorted(extra))}"
    added, removed = changed_lines(old, new)
    for line in added:
        hit = FORBIDDEN_NEW.search(line)
        if hit:
            return f"a fix may not add {hit.group(0)!r}"
    for line in added + removed:
        hit = SAFETY_LINES.search(line)
        if hit:
            return f"a fix may not touch a line about {hit.group(0)!r}"
    return None


def _env():
    keep = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "WINDIR", "COMSPEC", "PATHEXT", "USERPROFILE")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    # a port nothing listens on: a test that reaches for a live ComfyUI fails instead of queueing on the real one
    return {**env, "COMFYUI_URL": "http://127.0.0.1:9", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


class Sandbox:
    def __init__(self, path, *, live=REPO, python=PYTHON, run=subprocess.run, patches=None):
        self.path, self.live, self.python, self._run = path, live, python, run
        self.patches = patches or os.path.join(ROOT, "patches")
        self.base = {}  # relative path -> the text it started as
        self.base_sha = {}

    @classmethod
    def create(cls, root=None, *, live=REPO, now=None, **kwargs):
        """A new sandbox: the repo's files copied (never hard links) under root, keeping the newest KEEP_SANDBOXES."""
        root = root or os.path.join(ROOT, "sandbox")
        path = os.path.join(root, time.strftime("%Y%m%d_%H%M%S", time.localtime(now)))
        os.makedirs(path, exist_ok=True)
        for rel in _repo_files(live):
            src = os.path.join(live, rel)
            if rel.lower().endswith(SKIP_EXTS) or not os.path.isfile(src) or os.path.getsize(src) > MAX_FILE_BYTES:
                continue
            dst = os.path.join(path, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
        for old in sorted(os.listdir(root))[:-KEEP_SANDBOXES]:
            shutil.rmtree(os.path.join(root, old), ignore_errors=True)
        return cls(path, live=live, **kwargs)

    def _rel(self, path):
        """The repo-relative form of a path the model gave, or CodeError when it may not be used."""
        rel = str(path).replace("\\", "/").lstrip("./")
        if ".." in rel.split("/") or os.path.isabs(str(path)) or not EDITABLE.match(rel):
            raise CodeError(f"{path} is outside what you may read: only training/*.py.")
        if rel in PROTECTED:
            raise CodeError(f"{rel} is protected: it holds a safety rule or runs this agent. Report the problem instead.")
        return rel

    def _read(self, rel):
        full = os.path.join(self.path, rel)
        if not os.path.isfile(full):
            raise CodeError(f"{rel} does not exist.")
        with open(full, encoding="utf-8", newline="") as f:
            return f.read()

    def _write(self, rel, text):
        with open(os.path.join(self.path, rel), "w", encoding="utf-8", newline="") as f:
            f.write(text)

    def _editable(self):
        folder = os.path.join(self.path, "training")
        names = (f"training/{n}" for n in sorted(os.listdir(folder)))
        return [n for n in names if EDITABLE.match(n) and n not in PROTECTED]

    def search(self, pattern):
        try:
            wanted = re.compile(pattern)
        except re.error as exc:
            raise CodeError(f"Bad regular expression: {exc}") from exc
        hits = []
        for rel in self._editable():
            for number, line in enumerate(self._read(rel).splitlines(), 1):
                if wanted.search(line):
                    hits.append(f"{rel}:{number}: {line.strip()[:120]}")
                    if len(hits) >= MAX_HITS:
                        return "\n".join(hits) + f"\n(first {MAX_HITS} hits)"
        return "\n".join(hits) or "No match."

    def _readable(self, path):
        """_rel, plus the test file of a module the model may touch: it has to see what a failing test expects."""
        named = re.fullmatch(r"tests/test_([A-Za-z0-9_]+)\.py", str(path).replace("\\", "/").lstrip("./"))
        if named and f"training/{named.group(1)}.py" not in PROTECTED:
            return named.group(0)
        return self._rel(path)

    def read(self, path, start=1, name=None, *, max_lines=MAX_READ_LINES, max_chars=MAX_READ_CHARS):
        """At most max_lines lines and max_chars characters, so the whole window survives the loop's limit on a result,
        and where to go on: a window cut from the top hid the very function that was broken. name jumps to a function or
        class: the model knows the name from the failure and otherwise pages through the file line by line. Code mode
        (qwen_agent.CODE) asks for a bigger window."""
        rel = self._readable(path)
        lines = self._read(rel).splitlines()
        start = max(1, int(start))
        if name:
            wanted = re.compile(rf"^\s*(?:async )?(?:def|class) {re.escape(name)}\b")
            start = next((n for n, line in enumerate(lines, 1) if wanted.match(line)), None)
            if start is None:
                raise CodeError(f"{rel} has no function or class named {name}. Use code_search to find it.")
        shown, size = [], 0
        for number in range(start, min(start + max_lines, len(lines) + 1)):
            row = f"{number}: {lines[number - 1]}"
            size += len(row) + 1
            if shown and size > max_chars:
                break
            shown.append(row[:max_chars])
        last = start + len(shown) - 1
        return f"{rel} ({len(lines)} lines)\n" + "\n".join(shown) + (f"\n(continues at line {last + 1})" if last < len(lines) else "")

    def _patch_size(self, extra=None):
        """(files, changed lines) of everything edited so far, with `extra` {rel: text} on top."""
        files, count = 0, 0
        for rel, base in self.base.items():
            now = (extra or {}).get(rel, self._read(rel))
            if now != base:
                added, removed = changed_lines(base, now)
                files, count = files + 1, count + max(len(added), len(removed))
        return files, count

    def edit(self, path, old, new):
        rel = self._rel(path)
        text = self._read(rel)
        found = text.count(old) if old else 0
        if found != 1:
            raise CodeError(f"old must occur exactly once in {rel}, it occurs {found} times. Read the file and copy it exactly.")
        changed = text.replace(old, new)
        base = self.base.get(rel, text)
        why = scan(base, changed)
        if why:
            raise CodeError(f"Refused: {why}.")
        known = {**self.base, rel: base}
        was, self.base = self.base, known
        files, lines = self._patch_size({rel: changed})
        if files > MAX_PATCH_FILES or lines > MAX_PATCH_LINES:
            self.base = was
            raise CodeError(f"Refused: a fix may change {MAX_PATCH_FILES} files and {MAX_PATCH_LINES} lines at most.")
        if rel not in self.base_sha:
            self.base_sha[rel] = sha256(text.encode("utf-8"))
        self._write(rel, changed)
        return f"Edited {rel}. Now run code_test."

    def _pytest(self, args, timeout):
        try:
            out = self._run([self.python, "-m", "pytest", "--tb=short", "-rfE", *args], cwd=self.path, env=_env(), capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=timeout)  # fmt: skip
        except subprocess.TimeoutExpired as exc:
            raise CodeError(f"The tests took longer than {timeout} s.") from exc
        return out.returncode, (out.stdout or "") + (out.stderr or "")

    def _tests_for(self, target):
        """The test files for a changed file: its own, else the ones that import it. The model sees neither tests/ nor a
        list of it, so the file it changed is all it has to name."""
        rel = str(target).replace("\\", "/").lstrip("./")
        named = re.fullmatch(r"tests/test_([A-Za-z0-9_]+)\.py", rel)
        stem = self._rel(f"training/{named.group(1)}.py" if named else rel)[len("training/") : -len(".py")]
        folder = os.path.join(self.path, "tests")
        own = f"test_{stem}.py"
        if os.path.isfile(os.path.join(folder, own)):
            return [f"tests/{own}"]
        uses = re.compile(rf"^\s*(?:import|from) {stem}\b", re.M)
        found = []
        for name in sorted(os.listdir(folder)):
            if name.startswith("test_") and name.endswith(".py"):
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    if uses.search(f.read()):
                        found.append(f"tests/{name}")
        return found[:MAX_TEST_FILES]

    def test(self, target):
        files = self._tests_for(target)
        if not files:
            return "No test covers this file. code_propose still runs every test."
        code, text = self._pytest(files, TEST_TIMEOUT_SECONDS)
        if code == 0:
            return f"All passed.\n{text[-300:]}"
        broken = self._caused_by_the_change(set(FAILED.findall(text)), files, TEST_TIMEOUT_SECONDS)
        if code == 1 and not broken:  # the repo can have failing tests: told only "FAILED", the model went looking for them
            return "All passed, apart from tests that already failed before your change. Ignore those."
        return f"FAILED: {', '.join(broken[:5])}\n{text[-1500:]}"

    def _failures(self, args, timeout):
        # A test file can fail to load here for lack of a picture the copy leaves out: that is one more failure to compare
        # with the run without the change, not a reason to stop every other test.
        code, text = self._pytest(["--tb=no", "--continue-on-collection-errors", *args], timeout)
        if code not in (0, 1):
            raise CodeError(f"pytest could not run:\n{text[-800:]}")
        return set(FAILED.findall(text))

    def _caused_by_the_change(self, after, args, timeout):
        """The failures in `after` that do not happen without the change (the repo may already have failing tests)."""
        if not after:
            return []
        edited = {rel: self._read(rel) for rel in self.base}
        try:
            for rel, text in self.base.items():
                self._write(rel, text)
            before = self._failures(args, timeout)
        finally:
            for rel, text in edited.items():
                self._write(rel, text)
        return sorted(after - before)

    def _new_failures(self):
        return self._caused_by_the_change(self._failures([], FULL_TIMEOUT_SECONDS), [], FULL_TIMEOUT_SECONDS)

    def _ruff(self, files):
        # named one by one: the repo's ruff settings exclude "outputs", where the sandbox lives
        out = self._run([self.python, "-m", "ruff", "check", *files], cwd=self.path, env=_env(), capture_output=True,
                        text=True, encoding="utf-8", errors="replace", timeout=TEST_TIMEOUT_SECONDS)  # fmt: skip
        return None if out.returncode == 0 else (out.stdout or "")[-800:]

    def diff_text(self):
        parts = []
        for rel, base in self.base.items():
            parts += difflib.unified_diff(base.splitlines(True), self._read(rel).splitlines(True), f"a/{rel}", f"b/{rel}")
        return "".join(parts)

    def propose(self, reason):
        """Run everything and write the patch. Returns {"id", "dir", "files", "diff", "reason"}; CodeError says what is wrong."""
        changed = {rel: self._read(rel) for rel, base in self.base.items() if self._read(rel) != base}
        if not changed:
            raise CodeError("Nothing was edited.")
        for rel, text in changed.items():
            why = scan(self.base[rel], text)
            if why:
                raise CodeError(f"Refused: {why}.")
        problems = self._ruff(list(changed))
        if problems:
            raise CodeError(f"ruff found problems:\n{problems}")
        broken = self._new_failures()
        if broken:
            raise CodeError("These tests fail because of the change: " + ", ".join(broken[:8]))
        name = os.path.basename(self.path)
        folder = os.path.join(self.patches, name)
        os.makedirs(os.path.join(folder, "files"), exist_ok=True)
        diff = self.diff_text()
        with open(os.path.join(folder, "patch.diff"), "w", encoding="utf-8", newline="") as f:
            f.write(diff)
        for n, (rel, text) in enumerate(changed.items()):
            with open(os.path.join(folder, "files", f"{n}.new"), "w", encoding="utf-8", newline="") as f:
                f.write(text)
        meta = {"id": name, "reason": str(reason), "files": [{"path": rel, "base_sha": self.base_sha[rel], "new": f"{n}.new"}
                                                              for n, rel in enumerate(changed)]}  # fmt: skip
        with open(os.path.join(folder, "patch.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        return {"id": name, "dir": folder, "files": list(changed), "diff": diff, "reason": str(reason)}


def apply(folder, *, live=REPO):
    """Write a proposed patch into the real files. Every file is checked first, so a refusal changes nothing. Returns the
    changed paths. Applying is the person's click and nothing else's."""
    with open(os.path.join(folder, "patch.json"), encoding="utf-8") as f:
        meta = json.load(f)
    if os.path.exists(os.path.join(folder, "applied")):
        raise CodeError("這個修補已經套用過了")
    plan = []
    for item in meta["files"]:
        rel = item["path"]
        if not EDITABLE.match(rel) or rel in PROTECTED:
            raise CodeError(f"{rel} 不能由修補改動")
        target = os.path.join(live, rel)
        with open(target, "rb") as f:
            current = f.read()
        if sha256(current) != item["base_sha"]:
            raise CodeError(f"{rel} 在沙箱建立之後被改過了，修補沒有套用：請重新讓 Agent 修一次")
        with open(os.path.join(folder, "files", item["new"]), "rb") as f:
            plan.append((rel, target, current, f.read()))
    for n, (rel, target, current, new) in enumerate(plan):
        with open(os.path.join(folder, "files", f"{n}.bak"), "wb") as f:
            f.write(current)
        tmp = f"{target}.agent_tmp"
        with open(tmp, "wb") as f:
            f.write(new)
        os.replace(tmp, target)
    with open(os.path.join(folder, "applied"), "w", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S"))
    return [rel for rel, *_ in plan]
