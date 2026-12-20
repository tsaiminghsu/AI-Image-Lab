"""Adaptive lane detection and ego driving corridor estimation for GTA V.

Features YOLO-assisted vehicle masking (removes detected lead vehicles from the road edge
map so bumpers/tail-lights never corrupt lane lines), wet-asphalt CLAHE edge recovery,
geometric non-crossing validation, and EMA temporal smoothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import CameraProfile


@dataclass(frozen=True)
class LaneEstimate:
    """Estimated left/right lane lines and normalized lateral offset."""

    left_line: tuple[int, int, int, int] | None
    right_line: tuple[int, int, int, int] | None
    corridor_polygon: np.ndarray
    lane_center_offset: float
    confidence: float


class LaneTracker:
    """Stateful lane detector with YOLO-assisted obstacle masking and non-crossing geometry."""

    def __init__(self, ema_alpha: float = 0.28) -> None:
        self._alpha = float(np.clip(ema_alpha, 0.05, 0.95))
        self._smooth_left: np.ndarray | None = None  # [slope, intercept]
        self._smooth_right: np.ndarray | None = None
        self._left_age: int = 99
        self._right_age: int = 99
        self._smooth_offset: float = 0.0

    def reset(self) -> None:
        self._smooth_left = None
        self._smooth_right = None
        self._left_age = 99
        self._right_age = 99
        self._smooth_offset = 0.0

    @staticmethod
    def default_corridor_polygon(width: int, height: int, profile: CameraProfile) -> np.ndarray:
        bl_x, br_x, tl_x, tr_x = profile.corridor_x
        y_top = int(round(profile.horizon_y * height))
        y_bot = int(round(profile.hood_y * height))
        return np.array(
            [
                [int(round(bl_x * width)), y_bot],
                [int(round(tl_x * width)), y_top],
                [int(round(tr_x * width)), y_top],
                [int(round(br_x * width)), y_bot],
            ],
            dtype=np.int32,
        )

    def _fit_side(
        self,
        segments: list[tuple[float, float, float]],
        prev: np.ndarray | None,
        age: int,
    ) -> tuple[np.ndarray | None, int]:
        if segments:
            weights = np.array([w for _, _, w in segments], dtype=np.float64)
            slopes = np.array([m for m, _, _ in segments], dtype=np.float64)
            intercepts = np.array([b for _, b, _ in segments], dtype=np.float64)
            m_avg = float(np.average(slopes, weights=weights))
            b_avg = float(np.average(intercepts, weights=weights))
            curr = np.array([m_avg, b_avg], dtype=np.float64)
            if prev is None or age > 10:
                return curr, 0
            return self._alpha * curr + (1.0 - self._alpha) * prev, 0
        if prev is not None and age < 12:
            return prev, age + 1
        return None, age + 1

    @staticmethod
    def _line_to_endpoints(
        mb: np.ndarray | None,
        y_bot: int,
        y_top: int,
        width: int,
        side: str,
    ) -> tuple[int, int, int, int] | None:
        if mb is None:
            return None
        m, b = float(mb[0]), float(mb[1])
        if abs(m) < 0.25:
            return None
        x_bot = int(round((y_bot - b) / m))
        x_top = int(round((y_top - b) / m))
        mid_x = width * 0.5

        if x_bot < -int(width * 0.35) or x_bot > int(width * 1.35):
            return None
        if x_top < int(width * 0.05) or x_top > int(width * 0.95):
            return None
        # Left lane bottom must stay on the left half; right lane bottom on the right half.
        if side == "left" and (x_bot > mid_x * 0.98 or x_top > mid_x * 1.15):
            return None
        if side == "right" and (x_bot < mid_x * 1.02 or x_top < mid_x * 0.85):
            return None
        return (x_bot, y_bot, x_top, y_top)

    def update(
        self,
        frame_bgr: np.ndarray,
        profile: CameraProfile,
        obstacle_boxes: list[tuple[int, int, int, int]] | None = None,
    ) -> LaneEstimate:
        """Detect lane boundaries and return smoothed lane lines + dynamic ego corridor."""
        height, width = frame_bgr.shape[:2]
        y_top = int(round((profile.horizon_y + 0.03) * height))
        y_bot = int(round(profile.hood_y * height))
        if y_bot <= y_top + 12:
            poly = self.default_corridor_polygon(width, height, profile)
            return LaneEstimate(None, None, poly, 0.0, 0.0)

        band = frame_bgr[y_top:y_bot, :]
        bh, bw = band.shape[:2]

        # Color mask: white & double-yellow road markings with wet-road tolerance.
        hls = cv2.cvtColor(band, cv2.COLOR_BGR2HLS)
        h_ch, l_ch, s_ch = hls[:, :, 0], hls[:, :, 1], hls[:, :, 2]

        l_p80 = float(np.percentile(l_ch, 80))
        white_thresh = int(np.clip(max(135.0, l_p80 + 16.0), 130, 225))
        white_mask = (l_ch >= white_thresh) & (s_ch <= 105)
        yellow_mask = (h_ch >= 14) & (h_ch <= 38) & (s_ch >= 55) & (l_ch >= 65)
        color_mask = (white_mask | yellow_mask).astype(np.uint8) * 255

        # Local contrast CLAHE + Sobel X edge enhancement recovers faint markings on wet/rainy asphalt.
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4))
        gray_eq = clahe.apply(gray)
        blur = cv2.GaussianBlur(gray_eq, (5, 5), 0)
        low_c, high_c = (42, 118) if bh < 160 else (55, 145)
        edges = cv2.Canny(blur, low_c, high_c)
        combined = cv2.bitwise_or(edges, cv2.Canny(color_mask, 45, 135))

        # Road trapezoid mask
        mask = np.zeros((bh, bw), dtype=np.uint8)
        road_poly = np.array(
            [
                [int(bw * 0.08), bh],
                [int(bw * 0.30), 0],
                [int(bw * 0.70), 0],
                [int(bw * 0.92), bh],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [road_poly], 255)

        # Mask out 3rd-person ego vehicle body
        if profile.ego_car_zone is not None:
            ex1, ey1, ex2, ey2 = profile.ego_car_zone.to_pixels(width, height)
            ry1 = max(0, ey1 - y_top)
            ry2 = min(bh, ey2 - y_top)
            if ry2 > ry1:
                mask[ry1:ry2, ex1:ex2] = 0

        # YOLO-assisted obstacle masking: suppress vehicle boxes so bumpers/tail-lights never
        # create false diagonal lane lines (prevents X-crossing lines in heavy traffic / rain!).
        if obstacle_boxes:
            pad = 6
            for ox1, oy1, ox2, oy2 in obstacle_boxes:
                ry1 = max(0, oy1 - pad - y_top)
                ry2 = min(bh, oy2 + pad - y_top)
                rx1 = max(0, ox1 - pad)
                rx2 = min(bw, ox2 + pad)
                if ry2 > ry1 and rx2 > rx1:
                    mask[ry1:ry2, rx1:rx2] = 0

        masked = cv2.bitwise_and(combined, mask)
        hough_thresh = 20 if bh < 160 else 28
        raw_lines = cv2.HoughLinesP(
            masked,
            rho=1,
            theta=np.pi / 180.0,
            threshold=hough_thresh,
            minLineLength=max(14, int(bh * 0.13)),
            maxLineGap=max(18, int(bh * 0.22)),
        )

        left_segs: list[tuple[float, float, float]] = []
        right_segs: list[tuple[float, float, float]] = []
        mid_x = width * 0.5

        if raw_lines is not None:
            for seg in raw_lines.reshape(-1, 4):
                x1, ly1, x2, ly2 = int(seg[0]), int(seg[1]), int(seg[2]), int(seg[3])
                if x1 == x2:
                    continue
                fy1 = ly1 + y_top
                fy2 = ly2 + y_top
                slope = (fy2 - fy1) / float(x2 - x1)
                if abs(slope) < 0.28 or abs(slope) > 2.5:
                    continue
                length = float(np.hypot(x2 - x1, fy2 - fy1))
                intercept = fy1 - slope * x1
                seg_mid_x = 0.5 * (x1 + x2)
                if slope < 0 and seg_mid_x < mid_x * 0.98:
                    left_segs.append((slope, intercept, length))
                elif slope > 0 and seg_mid_x > mid_x * 1.02:
                    right_segs.append((slope, intercept, length))

        self._smooth_left, self._left_age = self._fit_side(left_segs, self._smooth_left, self._left_age)
        self._smooth_right, self._right_age = self._fit_side(right_segs, self._smooth_right, self._right_age)

        left_line = self._line_to_endpoints(self._smooth_left, y_bot, y_top, width, side="left")
        right_line = self._line_to_endpoints(self._smooth_right, y_bot, y_top, width, side="right")

        # Strict non-crossing validation: if left and right ever cross at horizon or bottom,
        # keep only the fresher/better-supported side (never draw an X!).
        if left_line is not None and right_line is not None:
            bot_gap = right_line[0] - left_line[0]
            top_gap = right_line[2] - left_line[2]
            if bot_gap < width * 0.14 or top_gap < width * 0.03:
                if len(left_segs) >= len(right_segs):
                    right_line = None
                    self._smooth_right = None
                else:
                    left_line = None
                    self._smooth_left = None

        default_poly = self.default_corridor_polygon(width, height, profile)
        bl_x, tl_x = int(default_poly[0, 0]), int(default_poly[1, 0])
        tr_x, br_x = int(default_poly[2, 0]), int(default_poly[3, 0])

        confidence = 0.0
        raw_offset = 0.0

        if left_line is not None and right_line is not None:
            bl_x = int(0.60 * left_line[0] + 0.40 * bl_x)
            tl_x = int(0.60 * left_line[2] + 0.40 * tl_x)
            tr_x = int(0.60 * right_line[2] + 0.40 * tr_x)
            br_x = int(0.60 * right_line[0] + 0.40 * br_x)
            lane_center_top = 0.5 * (left_line[2] + right_line[2])
            lane_center_bot = 0.5 * (left_line[0] + right_line[0])
            target_x = 0.6 * lane_center_top + 0.4 * lane_center_bot
            raw_offset = (target_x - mid_x) / (width * 0.25)
            confidence = 1.0 if (self._left_age == 0 and self._right_age == 0) else 0.7
        elif left_line is not None:
            nom_bot_w = br_x - bl_x
            nom_top_w = tr_x - tl_x
            est_center_top = left_line[2] + 0.5 * nom_top_w
            est_center_bot = left_line[0] + 0.5 * nom_bot_w
            raw_offset = ((0.6 * est_center_top + 0.4 * est_center_bot) - mid_x) / (width * 0.25)
            confidence = 0.50 if self._left_age == 0 else 0.30
        elif right_line is not None:
            nom_bot_w = br_x - bl_x
            nom_top_w = tr_x - tl_x
            est_center_top = right_line[2] - 0.5 * nom_top_w
            est_center_bot = right_line[0] - 0.5 * nom_bot_w
            raw_offset = ((0.6 * est_center_top + 0.4 * est_center_bot) - mid_x) / (width * 0.25)
            confidence = 0.50 if self._right_age == 0 else 0.30

        raw_offset = float(np.clip(raw_offset, -1.0, 1.0))
        if confidence > 0.0:
            self._smooth_offset = self._alpha * raw_offset + (1.0 - self._alpha) * self._smooth_offset
        else:
            self._smooth_offset *= 0.85

        corridor_poly = np.array(
            [[bl_x, y_bot], [tl_x, y_top], [tr_x, y_top], [br_x, y_bot]],
            dtype=np.int32,
        )
        return LaneEstimate(
            left_line=left_line,
            right_line=right_line,
            corridor_polygon=corridor_poly,
            lane_center_offset=float(self._smooth_offset),
            confidence=confidence,
        )
