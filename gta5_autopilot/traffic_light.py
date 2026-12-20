"""Traffic light color state classifier and temporal smoother for GTA V.

Standard COCO YOLO only outputs class 'traffic light' without distinguishing
RED / YELLOW / GREEN or filtering out side-facing / rear-facing signal housings.
This module fuses HSV chroma + BGR channel-excess salience (handles both bright
daylight shaded hoods and glowing night/rain bloom) with vertical/horizontal bulb
spatial priors and multi-frame hysteresis voting.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

TrafficLightState = Literal["RED", "YELLOW", "GREEN", "UNKNOWN"]


@dataclass(frozen=True)
class TrafficLightReading:
    state: TrafficLightState
    confidence: float
    red_score: float
    yellow_score: float
    green_score: float
    is_facing_camera: bool


def classify_traffic_light_crop(crop_bgr: np.ndarray) -> TrafficLightReading:
    """Classify a single traffic-light bounding box crop into RED/YELLOW/GREEN/UNKNOWN."""
    if crop_bgr is None or crop_bgr.size == 0:
        return TrafficLightReading("UNKNOWN", 0.0, 0.0, 0.0, 0.0, False)

    h, w = crop_bgr.shape[:2]
    if h < 6 or w < 4:
        return TrafficLightReading("UNKNOWN", 0.0, 0.0, 0.0, 0.0, False)

    # Upscale tiny distant GTA V traffic lights (e.g. 10x20 px) with cubic interpolation for cleaner color cues.
    target_h = max(36, min(96, h * 3))
    scale = target_h / float(h)
    target_w = max(16, int(round(w * scale)))
    resized = cv2.resize(crop_bgr, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

    # Trim outer housing rim / sky halo bleed.
    mx = max(1, int(target_w * 0.12))
    my = max(1, int(target_h * 0.06))
    inner = resized[my : target_h - my, mx : target_w - mx]
    if inner.size == 0:
        inner = resized

    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    b_ch = inner[:, :, 0].astype(np.float32)
    g_ch = inner[:, :, 1].astype(np.float32)
    r_ch = inner[:, :, 2].astype(np.float32)

    # Adaptive brightness gate: handles BOTH bright glowing night/rain bulbs AND shaded
    # daytime GTA V traffic light hoods where red/green bulbs have V ~ 85-130 with rich saturation.
    median_v = float(np.median(val))
    glow_gate = (val >= max(130, int(median_v + 30))) & (sat >= 65)
    shaded_day_gate = (val >= max(78, int(median_v + 18))) & (sat >= 105)
    lit_gate = glow_gate | shaded_day_gate

    # BGR channel-excess confirms real chromatic emission (rejects grey/brown poles & sunlight glare)
    red_excess = np.clip((r_ch - np.maximum(g_ch, b_ch)) / 255.0, 0.0, 1.0)
    green_excess = np.clip((g_ch - np.maximum(r_ch * 0.85, b_ch * 0.85)) / 255.0, 0.0, 1.0)
    yellow_excess = np.clip((np.minimum(r_ch, g_ch) - b_ch) / 255.0, 0.0, 1.0)

    red_mask = (((hue <= 11) | (hue >= 166)) & lit_gate & (red_excess > 0.12)).astype(np.float32)
    yellow_mask = ((hue >= 14) & (hue <= 34) & lit_gate & (yellow_excess > 0.14)).astype(np.float32)
    green_mask = ((hue >= 42) & (hue <= 102) & lit_gate & (green_excess > 0.08)).astype(np.float32)

    # Spatial weighting for vertical traffic light housings (Red=top, Yellow=middle, Green=bottom).
    ih, iw = inner.shape[:2]
    if ih >= iw * 1.15:
        ys = np.linspace(0.0, 1.0, ih, dtype=np.float32)[:, None]
        w_red = np.where(ys <= 0.44, 1.40, 0.45)
        w_yel = np.where((ys >= 0.28) & (ys <= 0.72), 1.30, 0.55)
        w_grn = np.where(ys >= 0.56, 1.40, 0.45)
    else:
        xs = np.linspace(0.0, 1.0, iw, dtype=np.float32)[None, :]
        w_red = np.where(xs <= 0.44, 1.35, 0.55)
        w_yel = np.where((xs >= 0.28) & (xs <= 0.72), 1.25, 0.60)
        w_grn = np.where(xs >= 0.56, 1.35, 0.55)

    # Combine normalized HSV luminance*saturation with BGR excess so shaded rich bulbs score well.
    hsv_energy = (val.astype(np.float32) / 255.0) * (sat.astype(np.float32) / 255.0)
    area = float(max(1, ih * iw))

    red_score = float(np.sum(red_mask * w_red * (0.55 * hsv_energy + 0.45 * red_excess))) / area
    yellow_score = float(np.sum(yellow_mask * w_yel * (0.55 * hsv_energy + 0.45 * yellow_excess))) / area
    green_score = float(np.sum(green_mask * w_grn * (0.55 * hsv_energy + 0.45 * green_excess))) / area

    scores = {"RED": red_score, "YELLOW": yellow_score, "GREEN": green_score}
    best_state: TrafficLightState = max(scores, key=scores.get)  # type: ignore[assignment]
    best_val = scores[best_state]
    total = red_score + yellow_score + green_score + 1e-6

    min_signal_strength = 0.0055
    if best_val < min_signal_strength:
        return TrafficLightReading("UNKNOWN", 0.0, red_score, yellow_score, green_score, False)

    dominance = best_val / total
    if dominance < 0.48:
        return TrafficLightReading("UNKNOWN", dominance * 0.5, red_score, yellow_score, green_score, False)

    conf = min(1.0, dominance * min(1.0, best_val / 0.032))
    return TrafficLightReading(best_state, conf, red_score, yellow_score, green_score, True)


class TrafficLightStabilizer:
    """Temporal majority-vote + hysteresis filter for intersection traffic light state."""

    def __init__(self, window_size: int = 7, min_votes: int = 3) -> None:
        self._window: deque[TrafficLightState] = deque(maxlen=max(3, window_size))
        self._min_votes = max(1, min_votes)
        self._current: TrafficLightState = "UNKNOWN"

    @property
    def state(self) -> TrafficLightState:
        return self._current

    def reset(self) -> None:
        self._window.clear()
        self._current = "UNKNOWN"

    def update(self, readings: list[TrafficLightReading]) -> TrafficLightState:
        """Update stabilized intersection signal state from current frame's relevant traffic lights."""
        facing = [r for r in readings if r.is_facing_camera and r.state != "UNKNOWN"]
        if not facing:
            self._window.append("UNKNOWN")
        else:
            priority = {"RED": 3, "YELLOW": 2, "GREEN": 1, "UNKNOWN": 0}
            best = max(facing, key=lambda r: (round(r.confidence, 1), priority[r.state]))
            self._window.append(best.state)

        counts = {s: self._window.count(s) for s in ("RED", "YELLOW", "GREEN")}
        if counts["RED"] >= max(2, self._min_votes - 1):
            self._current = "RED"
        elif counts["YELLOW"] >= self._min_votes:
            self._current = "YELLOW"
        elif counts["GREEN"] >= self._min_votes and counts["RED"] == 0:
            self._current = "GREEN"
        elif self._window.count("UNKNOWN") >= len(self._window) - 1:
            self._current = "UNKNOWN"

        return self._current
