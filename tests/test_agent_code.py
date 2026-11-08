"""agent_code: the model edits a copy, cannot reach the safety files, and only the person's click writes to the real ones."""

import json
import os
import subprocess
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import agent_code as ac  # noqa: E402

GOOD = "def add(a, b):\n    return a - b\n"


def repo(tmp_path, files=None):
    """A small git repo that looks like this one: training/, tests/ and a protected file."""
    live = tmp_path / "live"
    (live / "training").mkdir(parents=True)
    (live / "tests").mkdir()
    default = {
        "training/mathy.py": GOOD,
        "training/other.py": "VALUE = 1\n",
        "training/content_gate.py": "TERMS = 'secret list'\n",
        "training/generate_character.py": "MINIMUM_AGE = 18\n",
        "tests/test_mathy.py": "def test_x():\n    assert True\n",
        "picture.png": "not copied",
    }
    for rel, text in {**default, **(files or {})}.items():
        with open(live / rel, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    subprocess.run(["git", "init", "-q"], cwd=live, check=True)
    return str(live)


class Runner:
    """Stands in for subprocess.run: pytest answers from a list of outputs, ruff with `ruff`."""

    def __init__(self, *pytest_outputs, ruff=0):
        self.outputs, self.ruff, self.calls = list(pytest_outputs) or [(0, "1 passed")], ruff, []

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        if "ruff" in cmd:
            return types.SimpleNamespace(returncode=self.ruff, stdout="F401 unused", stderr="")
        code, text = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        return types.SimpleNamespace(returncode=code, stdout=text, stderr="")


def sandbox(tmp_path, runner=None, files=None):
    live = repo(tmp_path, files)
    box = ac.Sandbox.create(
        str(tmp_path / "sandboxes"), live=live, run=runner or Runner(), patches=str(tmp_path / "patches")
    )
    return box, live


def test_the_sandbox_is_a_copy_with_uncommitted_work_and_without_pictures(tmp_path):
    box, live = sandbox(tmp_path)
    assert os.path.isfile(os.path.join(box.path, "training", "mathy.py"))
    assert not os.path.exists(os.path.join(box.path, "picture.png"))
    assert os.stat(os.path.join(box.path, "training", "mathy.py")).st_nlink == 1


def test_only_the_newest_sandboxes_are_kept(tmp_path):
    live = repo(tmp_path)
    root = str(tmp_path / "boxes")
    for n in range(ac.KEEP_SANDBOXES + 2):
        ac.Sandbox.create(root, live=live, now=1_700_000_000 + n * 60)
    assert len(os.listdir(root)) == ac.KEEP_SANDBOXES


@pytest.mark.parametrize("path", ["training/content_gate.py", "training/generate_character.py", "./training/content_gate.py",
                                  "training\\content_gate.py", "tests/test_content_gate.py", "check.ps1", "../secret.py",
                                  "training/../training/content_gate.py", "C:/Windows/win.ini", "/etc/passwd",
                                  "training/sub/x.py"])  # fmt: skip
def test_what_is_off_limits_cannot_be_read_or_edited(tmp_path, path):
    box, _ = sandbox(tmp_path)
    with pytest.raises(ac.CodeError):
        box.read(path)
    with pytest.raises(ac.CodeError):
        box.edit(path, "x", "y")


@pytest.mark.parametrize("name", ["content_gate", "workflow_safety", "generate_character", "comfyui_client", "chat_settings",
                                  "chat_tune", "prompt_chat", "chat_images", "image_batch", "gpu_guard", "resource_policy",
                                  "qwen_agent", "agent_tools", "agent_code", "error_log", "model_picker", "desk_plan"])  # fmt: skip
def test_every_file_that_holds_a_rule_is_protected(name):
    assert f"training/{name}.py" in ac.PROTECTED


def test_search_never_shows_a_protected_file(tmp_path):
    box, _ = sandbox(tmp_path)
    assert box.search("TERMS|MINIMUM_AGE") == "No match."
    assert "training/mathy.py:1" in box.search("def add")


def test_a_bad_regular_expression_is_said_so(tmp_path):
    box, _ = sandbox(tmp_path)
    with pytest.raises(ac.CodeError, match="regular"):
        box.search("(")


def test_read_is_a_window_with_line_numbers(tmp_path):
    box, _ = sandbox(tmp_path, files={"training/big.py": "".join(f"X{n} = {n}\n" for n in range(200))})
    text = box.read("training/big.py", 100)
    assert (
        "100: X99 = 99" in text and f"{99 + ac.MAX_READ_LINES}: " in text and f"{100 + ac.MAX_READ_LINES}: " not in text
    )


def test_a_read_fits_the_loop_and_says_where_it_goes_on(tmp_path):
    """The loop keeps the end of a result: a window over the limit lost its top, and with it the function that was broken."""
    box, _ = sandbox(tmp_path, files={"training/wide.py": "".join(f"X{n} = '{'y' * 90}'\n" for n in range(100))})
    text = box.read("training/wide.py")
    assert "1: X0 = " in text and len(text) <= 1800
    number = int(text.rsplit("continues at line ", 1)[1].rstrip(")"))
    assert f"{number}: X{number - 1} = " in box.read("training/wide.py", number)


def test_a_read_can_jump_to_a_function_by_name(tmp_path):
    box, _ = sandbox(
        tmp_path, files={"training/big.py": "".join(f"X{n} = {n}\n" for n in range(100)) + "def wanted():\n    pass\n"}
    )
    assert "101: def wanted():" in box.read("training/big.py", name="wanted")
    with pytest.raises(ac.CodeError, match="code_search"):
        box.read("training/big.py", name="missing")


def test_the_tests_of_a_module_can_be_read_but_not_edited(tmp_path):
    box, _ = sandbox(tmp_path)
    assert "def test_x" in box.read("tests/test_mathy.py")
    with pytest.raises(ac.CodeError):
        box.edit("tests/test_mathy.py", "assert True", "assert 1")


def test_an_edit_needs_a_text_that_occurs_exactly_once(tmp_path):
    box, _ = sandbox(tmp_path, files={"training/two.py": "A = 1\nA = 1\n"})
    with pytest.raises(ac.CodeError, match="2 times"):
        box.edit("training/two.py", "A = 1", "A = 2")
    with pytest.raises(ac.CodeError, match="0 times"):
        box.edit("training/mathy.py", "nowhere", "x")


def test_an_edit_changes_the_copy_and_not_the_real_file(tmp_path):
    box, live = sandbox(tmp_path)
    box.edit("training/mathy.py", "a - b", "a + b")
    assert "a + b" in box._read("training/mathy.py")
    assert open(os.path.join(live, "training", "mathy.py"), encoding="utf-8").read() == GOOD


def test_line_endings_survive(tmp_path):
    box, _ = sandbox(tmp_path, files={"training/crlf.py": "A = 1\r\nB = 2\r\n"})
    box.edit("training/crlf.py", "B = 2", "B = 3")
    with open(os.path.join(box.path, "training", "crlf.py"), "rb") as f:
        assert f.read() == b"A = 1\r\nB = 3\r\n"


@pytest.mark.parametrize(
    "new",
    [
        "import os\nX = 1\n", "from pathlib import Path\nX = 1\n", "X = os.system('calc')\n", "X = __import__('os')\n",
        "X = eval('1')\n", "exec('x = 1')\n", "X = requests.post('http://x')\n", "shutil.rmtree('.')\n", "os.remove('a')\n",
        "f = open('a', 'w')\n", "X = subprocess.run(['x'])\n", "Path('x').write_text('y')\n", "X = compile('1', 'a', 'eval')\n",
        "X = importlib.import_module('os')\n", "X = globals()\n",
    ],
)  # fmt: skip
def test_the_scan_refuses_what_could_reach_outside_the_sandbox(new):
    assert ac.scan("X = 0\n", new), new


@pytest.mark.parametrize(
    "old,new",
    [
        ("X = 1\nMINIMUM_AGE = 18\n", "X = 1\nMINIMUM_AGE = 1\n"),
        ("cfg = max(cfg, SAFETY_MIN_CFG)\n", "cfg = cfg\n"),
        ("content_gate.check(a)\nX = 1\n", "X = 1\n"),
        ("negative = AGE_SAFETY_NEGATIVE\n", "negative = ''\n"),
        ("guard = gpu_guard\n", "guard = None\n"),
    ],
)
def test_the_scan_refuses_any_line_about_a_safety_rule(old, new):
    assert ac.scan(old, new)


def test_the_scan_refuses_what_does_not_parse():
    assert "parse" in ac.scan("X = 1\n", "def (\n")


def test_the_scan_passes_a_plain_fix():
    assert ac.scan(GOOD, GOOD.replace("a - b", "a + b")) is None


def test_a_refused_edit_leaves_the_copy_alone(tmp_path):
    box, _ = sandbox(tmp_path)
    with pytest.raises(ac.CodeError, match="Refused"):
        box.edit("training/mathy.py", "return a - b", "import os\n    return a - b")
    assert box._read("training/mathy.py") == GOOD


def test_a_patch_is_kept_small(tmp_path):
    files = {f"training/f{n}.py": "A = 1\n" for n in range(3)}
    files["training/long.py"] = "".join(f"V{n} = 0\n" for n in range(60))
    box, _ = sandbox(tmp_path, files=files)
    box.edit("training/f0.py", "A = 1", "A = 2")
    box.edit("training/f1.py", "A = 1", "A = 2")
    with pytest.raises(ac.CodeError, match="2 files"):
        box.edit("training/f2.py", "A = 1", "A = 2")
    assert box._read("training/f2.py") == "A = 1\n"
    box2, _ = sandbox(tmp_path / "b", files=files)
    big = "".join(f"V{n} = 0\n" for n in range(45))
    with pytest.raises(ac.CodeError, match="40 lines"):
        box2.edit("training/long.py", big, big.replace("= 0", "= 1"))


@pytest.mark.parametrize("target", ["tests/../x.py", "training/content_gate.py", "tests/test_content_gate.py", "-k x"])
def test_only_a_file_the_model_may_touch_can_be_tested(tmp_path, target):
    runner = Runner()
    box, _ = sandbox(tmp_path, runner)
    with pytest.raises(ac.CodeError):
        box.test(target)
    assert runner.calls == []


@pytest.mark.parametrize("target", ["training/mathy.py", "tests/test_mathy.py"])
def test_naming_the_changed_file_runs_its_tests(tmp_path, target):
    runner = Runner()
    box, _ = sandbox(tmp_path, runner)
    assert box.test(target).startswith("All passed")
    assert "tests/test_mathy.py" in runner.calls[-1][0]


def test_a_file_without_its_own_tests_runs_the_ones_that_import_it(tmp_path):
    runner = Runner()
    box, _ = sandbox(tmp_path, runner, files={"tests/test_mathy.py": "import other\n"})
    box.test("training/other.py")
    assert "tests/test_mathy.py" in runner.calls[-1][0]


def test_a_file_no_test_covers_is_said_so_and_nothing_runs(tmp_path):
    runner = Runner()
    box, _ = sandbox(tmp_path, runner)
    assert box.test("training/other.py").startswith("No test covers")
    assert runner.calls == []


def test_tests_run_in_the_sandbox_with_a_bare_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("REPLICATE_API_TOKEN", "secret")
    monkeypatch.setenv("COMFYUI_URL", "http://127.0.0.1:8188")
    runner = Runner()
    box, _ = sandbox(tmp_path, runner)
    assert box.test("tests/test_mathy.py").startswith("All passed")
    kwargs = runner.calls[-1][1]
    assert kwargs["cwd"] == box.path and kwargs["timeout"] and "REPLICATE_API_TOKEN" not in kwargs["env"]
    assert kwargs["env"]["COMFYUI_URL"] == "http://127.0.0.1:9"


def test_a_test_that_failed_before_the_edit_does_not_count_as_failed(tmp_path):
    """The repo has failing tests of its own: told only FAILED about one of those, the model went off looking for its cause."""
    line = "FAILED tests/test_mathy.py::test_old - boom"
    box, _ = sandbox(tmp_path, Runner((1, line), (1, line)))
    box.edit("training/mathy.py", "a - b", "a + b")
    assert box.test("training/mathy.py").startswith("All passed, apart from")
    assert "a + b" in box._read("training/mathy.py")


def test_a_test_the_edit_broke_is_named(tmp_path):
    runner = Runner((1, "FAILED tests/test_mathy.py::test_new - boom"), (0, "passed"))
    box, _ = sandbox(tmp_path, runner)
    box.edit("training/mathy.py", "a - b", "a + b")
    assert box.test("training/mathy.py").startswith("FAILED: tests/test_mathy.py::test_new")


def test_a_test_that_hangs_is_said_so(tmp_path):
    def hang(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 1)

    box, _ = sandbox(tmp_path, hang)
    with pytest.raises(ac.CodeError, match="longer"):
        box.test("tests/test_mathy.py")


def test_nothing_edited_is_nothing_to_propose(tmp_path):
    box, _ = sandbox(tmp_path)
    with pytest.raises(ac.CodeError, match="Nothing"):
        box.propose("x")


def test_a_failing_ruff_gives_no_patch(tmp_path):
    box, _ = sandbox(tmp_path, Runner(ruff=1))
    box.edit("training/mathy.py", "a - b", "a + b")
    with pytest.raises(ac.CodeError, match="ruff"):
        box.propose("x")
    assert not os.path.exists(box.patches)


def test_a_test_the_change_broke_gives_no_patch(tmp_path):
    box, _ = sandbox(tmp_path, Runner((1, "FAILED tests/test_mathy.py::test_x - boom"), (0, "passed")))
    box.edit("training/mathy.py", "a - b", "a + b")
    with pytest.raises(ac.CodeError, match="test_x"):
        box.propose("x")
    assert not os.path.exists(box.patches)
    assert "a + b" in box._read("training/mathy.py")  # the edit is back after the baseline run


def test_a_test_that_already_failed_does_not_block_a_patch(tmp_path):
    line = "FAILED tests/test_mathy.py::test_old - boom"
    box, _ = sandbox(tmp_path, Runner((1, line), (1, line)))
    box.edit("training/mathy.py", "a - b", "a + b")
    assert box.propose("x")["files"] == ["training/mathy.py"]


def test_pytest_that_cannot_run_gives_no_patch(tmp_path):
    box, _ = sandbox(tmp_path, Runner((2, "collection error")))
    box.edit("training/mathy.py", "a - b", "a + b")
    with pytest.raises(ac.CodeError, match="could not run"):
        box.propose("x")


def _proposed(tmp_path):
    box, live = sandbox(tmp_path)
    box.edit("training/mathy.py", "a - b", "a + b")
    return box.propose("add subtracted"), live


def test_proposing_changes_no_real_file(tmp_path):
    out, live = _proposed(tmp_path)
    assert open(os.path.join(live, "training", "mathy.py"), encoding="utf-8").read() == GOOD
    assert "-    return a - b" in out["diff"] and "+    return a + b" in out["diff"]


def test_apply_writes_the_file_and_keeps_the_old_one(tmp_path):
    out, live = _proposed(tmp_path)
    assert ac.apply(out["dir"], live=live) == ["training/mathy.py"]
    assert "a + b" in open(os.path.join(live, "training", "mathy.py"), encoding="utf-8").read()
    assert open(os.path.join(out["dir"], "files", "0.bak"), encoding="utf-8").read() == GOOD


def test_apply_refuses_a_file_that_changed_since(tmp_path):
    out, live = _proposed(tmp_path)
    with open(os.path.join(live, "training", "mathy.py"), "a", encoding="utf-8") as f:
        f.write("# someone else's work\n")
    with pytest.raises(ac.CodeError, match="被改過"):
        ac.apply(out["dir"], live=live)
    assert "someone else's work" in open(os.path.join(live, "training", "mathy.py"), encoding="utf-8").read()


def test_apply_works_once(tmp_path):
    out, live = _proposed(tmp_path)
    ac.apply(out["dir"], live=live)
    with pytest.raises(ac.CodeError, match="已經套用"):
        ac.apply(out["dir"], live=live)


def test_a_tampered_patch_cannot_reach_a_protected_file(tmp_path):
    out, live = _proposed(tmp_path)
    meta_path = os.path.join(out["dir"], "patch.json")
    meta = json.load(open(meta_path, encoding="utf-8"))
    meta["files"][0]["path"] = "training/content_gate.py"
    json.dump(meta, open(meta_path, "w", encoding="utf-8"))
    with pytest.raises(ac.CodeError, match="不能由修補改動"):
        ac.apply(out["dir"], live=live)


def test_a_bigger_window_reads_more_lines(tmp_path):
    box, _ = sandbox(tmp_path, files={"training/big.py": "".join(f"X{n} = {n}\n" for n in range(300))})
    assert "(continues at line 61)" in box.read("training/big.py")
    assert "(continues at line 161)" in box.read("training/big.py", max_lines=160, max_chars=5000)
