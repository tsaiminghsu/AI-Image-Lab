"""High-FPS frame capture sources for GTA V live window and offline video replay.

Priority order for live Windows capture:
1. DXcam (GPU Desktop Duplication API, 60-140+ FPS)
2. mss (fast GDI grabber)
3. Pure ctypes Win32 BitBlt fallback (zero extra packages needed)
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class WindowRegion:
    left: int
    top: int
    width: int
    height: int
    title: str

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def as_dxcam_region(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.right, self.bottom)

    def as_mss_monitor(self) -> dict[str, int]:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}


def find_game_window(title_substring: str = "Grand Theft Auto V") -> WindowRegion | None:
    """Locate the client area of the GTA V window using pure ctypes Win32 API."""
    if sys.platform != "win32":
        return None

    user32 = ctypes.windll.user32
    needle = title_substring.lower()
    found: list[WindowRegion] = []

    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        if needle in title.lower():
            rect = wintypes.RECT()
            if user32.GetClientRect(hwnd, ctypes.byref(rect)):
                pt = wintypes.POINT(rect.left, rect.top)
                user32.ClientToScreen(hwnd, ctypes.byref(pt))
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if w >= 320 and h >= 240:
                    found.append(WindowRegion(pt.x, pt.y, w, h, title))
                    return False
        return True

    user32.EnumWindows(enum_proc(_callback), 0)
    return found[0] if found else None


class ScreenCapture:
    """Unified high-FPS screen capture with automatic DXcam -> mss -> Win32 GDI fallback."""

    def __init__(
        self,
        region: WindowRegion | None = None,
        window_title: str = "Grand Theft Auto V",
        target_fps: int = 60,
    ) -> None:
        self._target_fps = target_fps
        self.region = region or find_game_window(window_title)
        self.backend = "none"
        self._dxcam = None
        self._mss = None
        self._init_backend()

    def _init_backend(self) -> None:
        # 1. Try DXcam (fastest, GPU Desktop Duplication)
        try:
            import dxcam

            cam = dxcam.create(output_color="BGR")
            if cam is not None:
                reg = self.region.as_dxcam_region() if self.region else None
                cam.start(region=reg, target_fps=self._target_fps, video_mode=True)
                self._dxcam = cam
                self.backend = "dxcam"
                return
        except Exception:
            self._dxcam = None

        # 2. Try mss
        try:
            import mss

            self._mss = mss.mss()
            self.backend = "mss"
            return
        except Exception:
            self._mss = None

        # 3. Pure Win32 GDI fallback
        if sys.platform == "win32":
            self.backend = "win32_gdi"
        else:
            raise RuntimeError("No supported screen capture backend available")

    def _grab_gdi(self) -> np.ndarray:
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        if self.region:
            left, top, width, height = self.region.left, self.region.top, self.region.width, self.region.height
        else:
            left, top = 0, 0
            width = user32.GetSystemMetrics(0)
            height = user32.GetSystemMetrics(1)

        hdc_screen = user32.GetDC(0)
        hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
        hbmp = gdi32.CreateCompatibleBitmap(hdc_screen, width, height)
        gdi32.SelectObject(hdc_mem, hbmp)
        gdi32.BitBlt(hdc_mem, 0, 0, width, height, hdc_screen, left, top, 0x00CC0020)

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD),
                ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = width
        bmi.biHeight = -height  # top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0

        buf = ctypes.create_string_buffer(width * height * 4)
        gdi32.GetDIBits(hdc_mem, hbmp, 0, height, buf, ctypes.byref(bmi), 0)

        gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(0, hdc_screen)

        arr = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 4))
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)

    def grab(self) -> np.ndarray | None:
        if self.backend == "dxcam" and self._dxcam is not None:
            return self._dxcam.get_latest_frame()
        if self.backend == "mss" and self._mss is not None:
            mon = self.region.as_mss_monitor() if self.region else self._mss.monitors[1]
            raw = np.asarray(self._mss.grab(mon))
            return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        if self.backend == "win32_gdi":
            return self._grab_gdi()
        return None

    def close(self) -> None:
        if self._dxcam is not None:
            try:
                self._dxcam.stop()
            except Exception:
                pass
            self._dxcam = None
        if self._mss is not None:
            try:
                self._mss.close()
            except Exception:
                pass
            self._mss = None

    def __enter__(self) -> ScreenCapture:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class VideoSource:
    """Offline video reader with frame-rate metadata for testing & benchmarking."""

    def __init__(self, video_path: str, step: int = 1, max_frames: int | None = None) -> None:
        self.video_path = video_path
        self.step = max(1, step)
        self.max_frames = max_frames
        self._cap = cv2.VideoCapture(video_path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        raw_idx = 0
        yielded = 0
        while True:
            ok, frame = self._cap.read()
            if not ok:
                break
            raw_idx += 1
            if (raw_idx - 1) % self.step != 0:
                continue
            ts = (raw_idx - 1) / self.fps
            yield raw_idx, ts, frame
            yielded += 1
            if self.max_frames is not None and yielded >= self.max_frames:
                break

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
