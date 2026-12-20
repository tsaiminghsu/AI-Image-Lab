"""Real-time HUD visualizer for GTA V YOLO autopilot perception & control."""

from __future__ import annotations

import cv2
import numpy as np

from .controller import DrivingCommand
from .perception import PerceivedObject, PerceptionFrame, RiskLevel

# BGR colors by risk level
RISK_COLORS: dict[RiskLevel, tuple[int, int, int]] = {
    "CRITICAL": (45, 45, 255),  # Bright Red
    "WARNING": (0, 165, 255),  # Orange
    "CAUTION": (0, 225, 235),  # Yellow
    "SAFE": (110, 215, 110),  # Soft Green
}

TL_COLORS: dict[str, tuple[int, int, int]] = {
    "RED": (40, 40, 255),
    "YELLOW": (0, 215, 255),
    "GREEN": (70, 230, 70),
    "UNKNOWN": (140, 140, 140),
}


def _draw_label(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.48,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, 1)
    y0 = max(th + 6, y)
    cv2.rectangle(img, (x, y0 - th - 6), (x + tw + 8, y0 + baseline - 2), bg_color, -1)
    cv2.putText(img, text, (x + 4, y0 - 4), font, scale, text_color, 1, cv2.LINE_AA)


def _format_object_label(obj: PerceivedObject) -> str:
    prefix = f"#{obj.track_id} " if obj.track_id is not None else ""
    if obj.class_id == 9 and obj.traffic_light is not None:
        return f"{prefix}TL:{obj.traffic_light.state} {obj.distance_m:.0f}m"
    ttc_str = f" TTC:{obj.ttc_s:.1f}s" if obj.ttc_s is not None and obj.ttc_s < 8.0 else ""
    return f"{prefix}{obj.class_name} {obj.distance_m:.1f}m{ttc_str}"


def draw_hud(
    frame_bgr: np.ndarray,
    pf: PerceptionFrame,
    cmd: DrivingCommand | None = None,
    fps: float | None = None,
    show_roi_box: bool = True,
    live_active: bool = False,
    title: str | None = None,
    ego_speed_kmh: float | None = None,
) -> np.ndarray:
    """Render an informative, clean autopilot HUD onto a copy of frame_bgr."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    # 1. Translucent ego driving corridor polygon
    overlay = canvas.copy()
    corridor_color = (45, 45, 230) if (cmd and cmd.action in ("EMERGENCY_BRAKE", "STOP_RED_LIGHT")) else (80, 195, 90)
    cv2.fillPoly(overlay, [pf.lane.corridor_polygon], corridor_color)
    cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)
    cv2.polylines(canvas, [pf.lane.corridor_polygon], True, corridor_color, 2, cv2.LINE_AA)

    # 2. Detected lane lines
    if pf.lane.left_line is not None:
        lx1, ly1, lx2, ly2 = pf.lane.left_line
        cv2.line(canvas, (lx1, ly1), (lx2, ly2), (255, 215, 0), 3, cv2.LINE_AA)
    if pf.lane.right_line is not None:
        rx1, ry1, rx2, ry2 = pf.lane.right_line
        cv2.line(canvas, (rx1, ry1), (rx2, ry2), (255, 215, 0), 3, cv2.LINE_AA)

    # 3. Subtle dashed/thin ROI indicator (helpful when tuning first-person windshield crop)
    if show_roi_box and pf.inference_roi_px != (0, 0, 0, 0):
        rx1, ry1, rx2, ry2 = pf.inference_roi_px
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (180, 180, 180), 1)

    # 4. Bounding boxes sorted so SAFE draws behind CRITICAL
    order = {"SAFE": 0, "CAUTION": 1, "WARNING": 2, "CRITICAL": 3}
    for obj in sorted(pf.objects, key=lambda o: order[o.risk]):
        color = RISK_COLORS[obj.risk]
        if obj.class_id == 9 and obj.traffic_light is not None:
            color = TL_COLORS.get(obj.traffic_light.state, color)
        thickness = 3 if obj.risk in ("CRITICAL", "WARNING") else 2
        cv2.rectangle(canvas, (obj.x1, obj.y1), (obj.x2, obj.y2), color, thickness)
        text_color = (15, 15, 15) if obj.risk == "CAUTION" else (255, 255, 255)
        _draw_label(canvas, _format_object_label(obj), obj.x1, obj.y1, color, text_color)

    # 5. Top-left telemetry card
    panel_w = 345
    panel_h = 128 if cmd is not None else 92
    card = canvas.copy()
    cv2.rectangle(card, (12, 12), (12 + panel_w, 12 + panel_h), (18, 20, 26), -1)
    cv2.addWeighted(card, 0.72, canvas, 0.28, 0, canvas)
    cv2.rectangle(canvas, (12, 12), (12 + panel_w, 12 + panel_h), (75, 85, 100), 1)

    mode_badge = "LIVE CTRL" if live_active else "DRY-RUN"
    header_text = title if title is not None else f"GTA V YOLO AUTOPILOT [{mode_badge}]"
    fps_val = fps if fps is not None else (1000.0 / max(1.0, pf.total_ms))
    cv2.putText(
        canvas,
        header_text[:34],
        (22, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (100, 235, 255),
        1,
        cv2.LINE_AA,
    )
    spd_str = f" | {ego_speed_kmh:.0f} km/h" if ego_speed_kmh is not None else ""
    cv2.putText(
        canvas,
        f"CAM: {pf.camera_mode} | {fps_val:.1f} FPS{spd_str}",
        (22, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
    lead_str = f"{pf.closest_in_lane_dist_m:.1f}m" if pf.closest_in_lane_dist_m is not None else "--"
    ttc_str = f"{pf.min_ttc_s:.1f}s" if pf.min_ttc_s is not None else "--"
    ll_str = " | NIGHT+" if pf.low_light_active else ""
    cv2.putText(
        canvas,
        f"LEAD: {lead_str} | TTC: {ttc_str} | OBJ: {len(pf.objects)}{ll_str}",
        (22, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )

    if cmd is not None:
        act_color = (60, 70, 255) if cmd.action in ("EMERGENCY_BRAKE", "STOP_RED_LIGHT") else (90, 235, 130)
        cv2.putText(
            canvas,
            f"CMD: {cmd.action} | {cmd.reason[:28]}",
            (22, 102),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            act_color,
            1,
            cv2.LINE_AA,
        )
        # Steering + throttle/brake gauge bar
        bar_y = 114
        bar_x = 22
        bar_w = 150
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + 12), (55, 60, 70), -1)
        mid = bar_x + bar_w // 2
        sx = int(mid + cmd.steering * (bar_w // 2))
        cv2.rectangle(canvas, (min(mid, sx), bar_y), (max(mid, sx), bar_y + 12), (255, 200, 60), -1)
        cv2.line(canvas, (mid, bar_y - 2), (mid, bar_y + 14), (240, 240, 240), 1)

        # Throttle / Brake bar
        tb_x = bar_x + bar_w + 18
        tb_w = 140
        cv2.rectangle(canvas, (tb_x, bar_y), (tb_x + tb_w, bar_y + 12), (55, 60, 70), -1)
        if cmd.brake > 0.05:
            bw = int(tb_w * min(1.0, cmd.brake))
            cv2.rectangle(canvas, (tb_x, bar_y), (tb_x + bw, bar_y + 12), (45, 55, 255), -1)
        else:
            tw = int(tb_w * min(1.0, cmd.throttle))
            cv2.rectangle(canvas, (tb_x, bar_y), (tb_x + tw, bar_y + 12), (70, 220, 100), -1)

    # 6. Top-right traffic light status pill
    tl_color = TL_COLORS.get(pf.traffic_light_state, (140, 140, 140))
    pill_x1 = w - 180
    cv2.rectangle(canvas, (pill_x1, 14), (w - 14, 52), (20, 22, 28), -1)
    cv2.rectangle(canvas, (pill_x1, 14), (w - 14, 52), tl_color, 2)
    cv2.circle(canvas, (pill_x1 + 20, 33), 9, tl_color, -1)
    cv2.putText(
        canvas,
        f"SIGNAL: {pf.traffic_light_state}",
        (pill_x1 + 36, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    return canvas
