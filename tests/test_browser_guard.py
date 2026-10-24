"""browser_guard: below ~1 GB of free RAM the video render closes the other browser windows and keeps AI Image Lab.
Nothing here touches a real window: the window list, the closer and the memory reading are injected."""

import json

import browser_guard as bg
import pytest

import h3_local as hl

LAB = {"hwnd": 1, "title": "AI Image Lab - Google Chrome", "process": "chrome.exe", "visible": True}
OTHER = {"hwnd": 2, "title": "某個網頁 - Google Chrome", "process": "chrome.exe", "visible": True}
EDGE = {"hwnd": 3, "title": "Docs - Microsoft Edge", "process": "msedge.exe", "visible": True}
EDITOR = {"hwnd": 4, "title": "main.py - Visual Studio Code", "process": "Code.exe", "visible": True}
HIDDEN = {"hwnd": 5, "title": "背景視窗", "process": "chrome.exe", "visible": False}
UNTITLED = {"hwnd": 6, "title": "", "process": "chrome.exe", "visible": True}
WINDOWS = [LAB, OTHER, EDGE, EDITOR, HIDDEN, UNTITLED]


def test_only_visible_titled_browser_windows_without_the_lab_title_are_picked():
    picked = bg.pick_windows(WINDOWS)
    assert [w["hwnd"] for w in picked] == [2, 3]  # not the lab, not the editor, not hidden or untitled ones
    assert [w["hwnd"] for w in bg.pick_windows(WINDOWS, protected={2})] == [3]  # a protected handle stays
    assert bg.pick_windows([dict(OTHER, title="ai image lab (2)")]) == []  # the title match ignores case
    assert bg.pick_windows([dict(OTHER, process="CHROME.EXE")]) == [dict(OTHER, process="CHROME.EXE")]


class Rig:
    """A guard with fake memory, windows and clock."""

    def __init__(self, free, windows=WINDOWS, foreground=None, **kw):
        self.free, self.windows, self.now, self.closed, self.lines = free, windows, 1000.0, [], []
        self.guard = bg.Guard(
            self.lines.append,
            min_mb=kw.pop("min_mb", 1024),
            read_mb=lambda: self.free,
            lister=lambda: self.windows,
            closer=lambda hwnd: self.closed.append(hwnd) or True,
            foreground=lambda: foreground,
            clock=lambda: self.now,
            platform=kw.pop("platform", "win32"),
            **kw,
        )


def test_enough_memory_closes_nothing():
    rig = Rig(free=3000)
    assert rig.guard() == [] and rig.closed == [] and rig.lines == []


def test_below_the_limit_it_closes_the_other_browser_windows_and_says_which():
    rig = Rig(free=800)
    assert rig.guard() == [OTHER["title"], EDGE["title"]] and rig.closed == [2, 3]
    assert "800 MB" in rig.lines[0] and "2 個" in rig.lines[0] and "某個網頁" in rig.lines[0]
    assert "AI Image Lab" in rig.lines[0]


def test_the_window_in_front_when_the_render_started_is_never_closed():
    rig = Rig(free=500, foreground=2)  # the user pressed "generate" in window 2 (whose current tab is another page)
    rig.guard()
    assert rig.closed == [3]


def test_it_asks_again_only_after_the_cooldown():
    rig = Rig(free=500)
    rig.guard()
    rig.now += bg.COOLDOWN_SECONDS - 1
    assert rig.guard() == [] and rig.closed == [2, 3]
    rig.now += 2
    rig.windows = [LAB, dict(OTHER, hwnd=7, title="又開了一個")]
    assert rig.guard() == ["又開了一個"] and rig.closed == [2, 3, 7]


def test_with_nothing_to_close_it_says_so_once_and_never_touches_the_lab():
    rig = Rig(free=500, windows=[LAB, EDITOR])
    for _ in range(3):
        rig.guard()
        rig.now += bg.COOLDOWN_SECONDS + 1
    assert rig.closed == [] and len(rig.lines) == 1 and "沒有其他瀏覽器視窗" in rig.lines[0]
    rig.free = 3000
    rig.guard()  # memory recovered: the next dip may speak again
    rig.free = 400
    rig.now += bg.COOLDOWN_SECONDS + 1
    rig.guard()
    assert len(rig.lines) == 2


def test_it_does_nothing_when_switched_off_or_not_on_windows():
    assert Rig(free=100, min_mb=0).guard() == []
    off = Rig(free=100, platform="linux")
    assert off.guard() == [] and off.closed == []


def test_the_limit_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("BROWSER_GUARD_MB", raising=False)
    assert bg.threshold_mb() == 1024
    monkeypatch.setenv("BROWSER_GUARD_MB", "2048")
    assert bg.threshold_mb() == 2048
    monkeypatch.setenv("BROWSER_GUARD_MB", "0")
    assert bg.threshold_mb() == 0
    monkeypatch.setenv("BROWSER_GUARD_MB", "lots")
    assert bg.threshold_mb() == 1024


class FakeResp:
    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


class QuietGuard:
    def before_image(self):
        pass

    def wait_until_cool(self):
        pass


def run_generate(tmp_path, monkeypatch, png, memory_guard):
    comfy = tmp_path / "comfy" / "output" / "video"
    comfy.mkdir(parents=True)
    (comfy / "h3local_t_00001_.mp4").write_bytes(b"mp4")
    monkeypatch.setattr(hl.client, "COMFYUI_DIR", str(tmp_path / "comfy"))
    monkeypatch.setattr(hl, "missing_files", lambda: [])
    monkeypatch.setattr(hl, "free_vram_mib", lambda: 15000)
    monkeypatch.setattr(hl, "POLL_SECONDS", 0)
    monkeypatch.setattr(hl.client, "upload_reference_image", lambda p: "first.png")
    polls = []

    def get(url, timeout=None):
        polls.append(1)
        done = len(polls) >= 3
        return FakeResp(
            {"abc": {"status": {"completed": True if done else None, "status_str": "success", "messages": []}}}
        )

    lines = []
    meta = hl.generate(
        png, "She smiles at the viewer.", tag="t", seed=1, out_dir=str(tmp_path / "out"), guard=QuietGuard(),
        post=lambda url, json=None, timeout=None: FakeResp({"prompt_id": "abc"}), get=get, server_up=lambda: True,
        memory_guard=memory_guard, log=lines.append,
    )  # fmt: skip
    return meta, polls, lines


@pytest.fixture
def png(tmp_path):
    p = tmp_path / "first.png"
    p.write_bytes(b"\x89PNG fake")
    return str(p)


def test_the_render_checks_memory_on_every_poll(png, tmp_path, monkeypatch):
    calls = []
    meta, polls, _ = run_generate(tmp_path, monkeypatch, png, lambda: calls.append(1))
    assert len(calls) == 2 and meta["seed"] == 1  # two polls were still waiting; the finished one ends the loop


def test_a_failing_memory_check_never_stops_the_render(png, tmp_path, monkeypatch):
    def boom():
        raise RuntimeError("no windows today")

    meta, _, lines = run_generate(tmp_path, monkeypatch, png, boom)
    assert meta["seed"] == 1 and any("記憶體檢查失敗" in line for line in lines)
    assert json.loads((tmp_path / "out" / "h3_local_t.json").read_text(encoding="utf-8"))["seed"] == 1


def test_the_gui_wires_the_guard_into_the_video_button_and_the_command_line_does_not():
    import os

    gui = open(os.path.join(os.path.dirname(__file__), "..", "training", "gui.py"), encoding="utf-8").read()
    assert "memory_guard = browser_guard.Guard()" in gui and "memory_guard=memory_guard" in gui
    cli = open(os.path.join(os.path.dirname(__file__), "..", "training", "h3_local.py"), encoding="utf-8").read()
    assert "browser_guard" not in cli  # the command line never closes a browser
