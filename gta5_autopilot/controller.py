"""Autonomous driving decision planner and DirectInput scan-code actuator for GTA V.

Uses pure ctypes Windows SendInput with hardware scan codes (KEYEVENTF_SCANCODE), which
works reliably with DirectInput games like GTA V without requiring external libraries.
Defaults to dry_run=True so running tests or observation mode never hijacks your keyboard.
"""

from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .config import AutopilotConfig
from .perception import PerceptionFrame

DrivingAction = Literal["EMERGENCY_BRAKE", "STOP_RED_LIGHT", "FOLLOW_SLOW", "CRUISE", "EVADE_LEFT", "EVADE_RIGHT"]

# DirectInput hardware scan codes for GTA V driving keys
SCAN_W = 0x11  # Throttle
SCAN_A = 0x1E  # Steer Left
SCAN_S = 0x1F  # Brake / Reverse
SCAN_D = 0x20  # Steer Right
SCAN_SPACE = 0x39  # Handbrake

# Virtual-key codes for fail-safe hotkeys (GetAsyncKeyState)
VK_F8 = 0x77  # Toggle live autopilot pause/resume
VK_F9 = 0x78  # Emergency kill switch


@dataclass(frozen=True)
class DrivingCommand:
    """Continuous normalized driving command computed from perception."""

    action: DrivingAction
    throttle: float  # [0.0, 1.0]
    brake: float  # [0.0, 1.0]
    steering: float  # [-1.0 (full left), +1.0 (full right)]
    handbrake: bool
    reason: str


class DrivingPlanner:
    """Rule + PD lane-keeping + ACC/AEB planner translating PerceptionFrame into DrivingCommand."""

    def __init__(self, config: AutopilotConfig | None = None) -> None:
        self.config = config or AutopilotConfig()
        self._prev_offset = 0.0
        self._prev_time: float | None = None

    def reset(self) -> None:
        self._prev_offset = 0.0
        self._prev_time = None

    def plan(self, pf: PerceptionFrame, now_s: float | None = None) -> DrivingCommand:
        t = now_s if now_s is not None else time.perf_counter()
        dt = (t - self._prev_time) if self._prev_time is not None else 0.033
        dt = max(0.005, min(0.5, dt))

        # 1. Lateral steering via PD lane-keeping controller
        offset = pf.lane.lane_center_offset if pf.lane.confidence > 0.1 else 0.0
        d_offset = (offset - self._prev_offset) / dt
        self._prev_offset = offset
        self._prev_time = t

        raw_steer = self.config.steering_kp * offset + self.config.steering_kd * d_offset
        if abs(offset) < self.config.steering_deadzone:
            raw_steer *= 0.35
        steering = float(np.clip(raw_steer, -1.0, 1.0))

        # 2. Check for critical in-lane hazards (AEB)
        critical_hazards = [o for o in pf.objects if o.risk == "CRITICAL" and o.class_id != 9]
        if critical_hazards:
            nearest = min(critical_hazards, key=lambda o: o.distance_m)
            ttc_note = f", TTC {nearest.ttc_s:.1f}s" if nearest.ttc_s is not None else ""
            return DrivingCommand(
                action="EMERGENCY_BRAKE",
                throttle=0.0,
                brake=1.0,
                steering=steering * 0.3,
                handbrake=nearest.distance_m < 5.0,
                reason=f"AEB: {nearest.class_name} @ {nearest.distance_m:.1f}m{ttc_note}",
            )

        # 3. Red traffic light or imminent stop sign
        if pf.traffic_light_state == "RED":
            return DrivingCommand(
                action="STOP_RED_LIGHT",
                throttle=0.0,
                brake=0.85,
                steering=steering * 0.4,
                handbrake=False,
                reason="Red traffic light ahead",
            )
        if pf.stop_sign_ahead:
            return DrivingCommand(
                action="STOP_RED_LIGHT",
                throttle=0.0,
                brake=0.75,
                steering=steering * 0.4,
                handbrake=False,
                reason="Stop sign ahead",
            )

        # 4. Warning / adaptive cruise control (ACC) for yellow light or slower lead vehicle
        warning_hazards = [o for o in pf.objects if o.risk == "WARNING" and o.class_id != 9]
        if pf.traffic_light_state == "YELLOW":
            return DrivingCommand(
                action="FOLLOW_SLOW",
                throttle=0.0,
                brake=0.45,
                steering=steering,
                handbrake=False,
                reason="Yellow light: preparing to stop",
            )
        if warning_hazards:
            nearest = min(warning_hazards, key=lambda o: o.distance_m)
            # Proportional throttle/brake taper between emergency_brake_dist and warning_dist
            span = max(1.0, self.config.warning_dist_m - self.config.emergency_brake_dist_m)
            ratio = float(np.clip((nearest.distance_m - self.config.emergency_brake_dist_m) / span, 0.0, 1.0))
            if nearest.closing_mps > 1.5:
                brake = float(np.clip((1.0 - ratio) * 0.75, 0.15, 0.8))
                throttle = 0.0
            else:
                brake = 0.0
                throttle = self.config.target_cruise_throttle * ratio * 0.55
            return DrivingCommand(
                action="FOLLOW_SLOW",
                throttle=throttle,
                brake=brake,
                steering=steering,
                handbrake=False,
                reason=f"ACC: {nearest.class_name} @ {nearest.distance_m:.1f}m",
            )

        # 5. Caution: slight speed reduction when an in-lane vehicle is moderately ahead
        if pf.closest_in_lane_dist_m is not None and pf.closest_in_lane_dist_m <= self.config.caution_dist_m:
            return DrivingCommand(
                action="CRUISE",
                throttle=self.config.target_cruise_throttle * 0.72,
                brake=0.0,
                steering=steering,
                handbrake=False,
                reason=f"Caution: lead @ {pf.closest_in_lane_dist_m:.1f}m",
            )

        # 6. Clear road cruise (reduce throttle slightly during sharp turns)
        turn_scale = 1.0 - 0.35 * abs(steering)
        return DrivingCommand(
            action="CRUISE",
            throttle=float(np.clip(self.config.target_cruise_throttle * turn_scale, 0.2, 1.0)),
            brake=0.0,
            steering=steering,
            handbrake=False,
            reason="Clear corridor",
        )


def _send_scan_key(scan_code: int, press: bool) -> None:
    """Send a hardware scan code key event via Windows SendInput (DirectInput compatible)."""
    if sys.platform != "win32":
        return

    KEYEVENTF_SCANCODE = 0x0008
    KEYEVENTF_KEYUP = 0x0002
    INPUT_KEYBOARD = 1

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", ctypes.c_ushort),
            ("wScan", ctypes.c_ushort),
            ("dwFlags", ctypes.c_ulong),
            ("time", ctypes.c_ulong),
            ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [("ki", KEYBDINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]

    flags = KEYEVENTF_SCANCODE | (0 if press else KEYEVENTF_KEYUP)
    extra = ctypes.c_ulong(0)
    inp = INPUT(type=INPUT_KEYBOARD)
    inp.union.ki = KEYBDINPUT(0, scan_code, flags, 0, ctypes.pointer(extra))
    ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))


def is_hotkey_pressed(vk_code: int) -> bool:
    """Non-blocking check whether a Windows virtual key is currently pressed."""
    if sys.platform != "win32":
        return False
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)


class DirectInputActuator:
    """PWM-modulated DirectInput keyboard controller with safe key-state tracking."""

    def __init__(self, dry_run: bool = True, pwm_period_s: float = 0.12) -> None:
        self.dry_run = dry_run
        self._pwm_period = max(0.04, pwm_period_s)
        self._pressed: set[int] = set()
        self._t0 = time.perf_counter()

    def _set_key(self, scan_code: int, down: bool) -> None:
        if self.dry_run:
            return
        if down and scan_code not in self._pressed:
            _send_scan_key(scan_code, True)
            self._pressed.add(scan_code)
        elif not down and scan_code in self._pressed:
            _send_scan_key(scan_code, False)
            self._pressed.discard(scan_code)

    def apply(self, cmd: DrivingCommand) -> None:
        """Apply continuous DrivingCommand to W/A/S/D/Space using smooth PWM duty cycles."""
        if self.dry_run:
            return
        phase = ((time.perf_counter() - self._t0) % self._pwm_period) / self._pwm_period

        if cmd.brake > 0.05:
            self._set_key(SCAN_W, False)
            self._set_key(SCAN_S, phase < cmd.brake)
        else:
            self._set_key(SCAN_S, False)
            self._set_key(SCAN_W, phase < cmd.throttle)

        self._set_key(SCAN_SPACE, cmd.handbrake)

        if cmd.steering < -0.08:
            self._set_key(SCAN_D, False)
            self._set_key(SCAN_A, phase < abs(cmd.steering))
        elif cmd.steering > 0.08:
            self._set_key(SCAN_A, False)
            self._set_key(SCAN_D, phase < abs(cmd.steering))
        else:
            self._set_key(SCAN_A, False)
            self._set_key(SCAN_D, False)

    def release_all(self) -> None:
        """Immediately release all held driving keys (fail-safe)."""
        for code in list(self._pressed):
            _send_scan_key(code, False)
        self._pressed.clear()

    def __enter__(self) -> DirectInputActuator:
        return self

    def __exit__(self, *_: object) -> None:
        self.release_all()
