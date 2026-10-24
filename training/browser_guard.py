"""When a local video render runs short of memory, close the other browser windows and keep the AI Image Lab one.

The render is what needs the RAM (loading the video model fills it before it drops again), and a browser with a few dozen
tabs can hold several GB. A web page cannot close other tabs, and the browser exposes no way to do it from outside without
being started in a special mode, so this works on whole WINDOWS through Windows itself: every visible window of a known
browser whose title does not contain "AI Image Lab" gets a polite close request (WM_CLOSE, what the X button sends), so a
page with a "leave this site?" question can still refuse, and nothing is killed.

What it cannot do, and the user chose it anyway: tabs that share a window with AI Image Lab stay open, and what was not
saved in a closed window (a form, a document) is lost. Two protections against closing the wrong window: the window that
was in front when the render started (the one the user clicked "generate" in) is never closed even if its current tab is
another page, and a window is only closed when its title does not contain KEEP_TITLE.

The check runs from the render's polling loop, only when the GUI asks for it (the command line never closes anything);
BROWSER_GUARD_MB sets the limit in MB (default 1024, 0 turns it off). Only Windows is supported; elsewhere it does nothing.
"""

import os
import sys
import time

MIN_AVAILABLE_MB = 1024
KEEP_TITLE = "AI Image Lab"
BROWSERS = frozenset(
    {"chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe", "iexplore.exe"}
)
COOLDOWN_SECONDS = 20  # after a close request, give the windows time to go before asking again
WM_CLOSE = 0x0010


def threshold_mb():
    """The limit in MB from BROWSER_GUARD_MB (a bad value means the default); 0 or less means off."""
    raw = os.environ.get("BROWSER_GUARD_MB")
    if raw is None or not raw.strip():
        return MIN_AVAILABLE_MB
    try:
        return max(0, int(float(raw)))
    except ValueError:
        return MIN_AVAILABLE_MB


def pick_windows(windows, keep=KEEP_TITLE, protected=()):
    """The windows to close out of [{"hwnd", "title", "process", "visible"}]: visible windows of a known browser that have
    a title, whose title does not contain `keep` and whose handle is not in `protected`."""
    protected = set(protected)
    return [
        w
        for w in windows
        if w.get("visible")
        and (w.get("title") or "").strip()
        and (w.get("process") or "").lower() in BROWSERS
        and keep.lower() not in w["title"].lower()
        and w["hwnd"] not in protected
    ]


def available_mb():
    import psutil

    return psutil.virtual_memory().available // (1024 * 1024)


def list_windows():
    """Every visible top-level window as {"hwnd", "title", "process", "visible"} (Windows only; [] elsewhere)."""
    if not sys.platform.startswith("win"):
        return []
    import ctypes
    from ctypes import wintypes

    import psutil

    user32 = ctypes.windll.user32
    found = []
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def visit(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        title = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, title, length + 1)
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        try:
            process = psutil.Process(pid.value).name()
        except Exception:  # noqa: BLE001 - a process that just ended or one we may not look at
            process = ""
        found.append({"hwnd": int(hwnd), "title": title.value, "process": process, "visible": True})
        return True

    user32.EnumWindows(enum_proc(visit), 0)
    return found


def foreground_hwnd():
    if not sys.platform.startswith("win"):
        return None
    import ctypes

    return int(ctypes.windll.user32.GetForegroundWindow() or 0) or None


def close_window(hwnd):
    """Ask a window to close, as its X button does. True when the request was posted."""
    if not sys.platform.startswith("win"):
        return False
    import ctypes

    return bool(ctypes.windll.user32.PostMessageW(hwnd, WM_CLOSE, 0, 0))


class Guard:
    """Call it every few seconds while the render runs: below the limit it closes the other browser windows (at most once
    per COOLDOWN_SECONDS) and says so in the log. Everything it touches is injectable, so it is tested without a screen."""

    def __init__(
        self,
        log=print,
        *,
        min_mb=None,
        keep=KEEP_TITLE,
        read_mb=available_mb,
        lister=list_windows,
        closer=close_window,
        foreground=foreground_hwnd,
        clock=time.time,
        platform=None,
    ):
        self.log, self.keep = log, keep
        self.min_mb = threshold_mb() if min_mb is None else min_mb
        self.read_mb, self.lister, self.closer, self.clock = read_mb, lister, closer, clock
        self.enabled = (platform or sys.platform).startswith("win") and self.min_mb > 0
        self.last = None
        self.said_nothing = False
        self.protected = set()
        if self.enabled:
            front = foreground()  # the window the user pressed "generate" in
            if front:
                self.protected.add(front)

    def __call__(self):
        """The titles of the windows a close request was sent to ([] when memory is fine or nothing was to be closed)."""
        if not self.enabled:
            return []
        free = self.read_mb()
        if free >= self.min_mb:
            self.said_nothing = False
            return []
        now = self.clock()
        if self.last is not None and now - self.last < COOLDOWN_SECONDS:
            return []
        self.last = now
        targets = pick_windows(self.lister(), self.keep, self.protected)
        closed = [w["title"] for w in targets if self.closer(w["hwnd"])]
        if closed:
            shown = "、".join(f"「{t[:30]}」" for t in closed[:5]) + (f" 等 {len(closed)} 個" if len(closed) > 5 else "")
            self.log(
                f"⚠ 可用記憶體只剩 {free} MB（低於 {self.min_mb} MB）：已請 {len(closed)} 個其他瀏覽器視窗關閉：{shown}"
                f"（保留標題含「{self.keep}」的視窗；同一個視窗裡的其他分頁關不到）"
            )
        elif not self.said_nothing:
            self.said_nothing = True
            self.log(f"⚠ 可用記憶體只剩 {free} MB（低於 {self.min_mb} MB），但沒有其他瀏覽器視窗可以關；請自己關掉不用的程式或分頁")
        return closed
