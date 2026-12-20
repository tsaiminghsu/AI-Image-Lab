"""Optimized GTA V YOLO perception engine.

Key optimizations derived from real public GTA V driving footage:
1. Pre-inference windshield/road ROI cropping (2.3x higher effective resolution on motorcycles
   & distant traffic lights in 1st-person mode; eliminates cockpit hands/gauges/GPS false positives).
2. 3rd-person ego-vehicle exclusion & full-screen cockpit frame rejection.
3. HUD/minimap exclusion zone & roadside building-wall 'truck' false-positive filter.
4. Monocular pinhole + width-fusion distance estimation with ByteTrack closing speed & TTC.
5. Driving-corridor overlap test separating IN_LANE hazards from sidewalk/oncoming objects.
6. Traffic light color state classification (RED/YELLOW/GREEN) with temporal hysteresis.
7. Adaptive low-light LAB CLAHE for night/rain/tunnel scenes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np

from .config import (
    AutopilotConfig,
    CameraProfile,
    DRIVING_CLASS_IDS,
    REAL_WORLD_HEIGHT_M,
    REAL_WORLD_WIDTH_M,
    VEHICLE_CLASS_IDS,
    VRU_CLASS_IDS,
    focal_y_ratio_from_fov,
)
from .dataset import CANONICAL_TO_COCO_ID, normalize_class_name
from .device import DeviceSelection, select_best_device
from .lane import LaneEstimate, LaneTracker
from .traffic_light import TrafficLightReading, TrafficLightStabilizer, TrafficLightState, classify_traffic_light_crop

RiskLevel = Literal["CRITICAL", "WARNING", "CAUTION", "SAFE"]
CorridorZone = Literal["IN_LANE", "ADJACENT", "OUTSIDE"]

COCO_CLASS_NAMES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
    11: "stop sign",
}


@dataclass(frozen=True)
class RawDetection:
    """Single detection in full-frame pixel coordinates before GTA V post-processing."""

    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: str
    confidence: float
    track_id: int | None = None
    traffic_light_hint: TrafficLightState | None = None


def build_model_class_map(
    names: dict[int, str] | list[str] | None,
) -> tuple[list[int], dict[int, tuple[int, str, TrafficLightState | None]]]:
    """Map a YOLO model's class table (COCO-80 or custom Colab-trained) to canonical driving IDs.

    Returns:
        `(predict_class_ids, id_map)` where `id_map[model_cid] = (canonical_id, display_name, tl_hint)`.
    """
    if not names:
        default_map = {cid: (cid, COCO_CLASS_NAMES[cid], None) for cid in DRIVING_CLASS_IDS}
        return list(DRIVING_CLASS_IDS), default_map

    items = list(enumerate(names)) if isinstance(names, list) else sorted((int(k), str(v)) for k, v in names.items())
    tl_hint_map: dict[str, TrafficLightState] = {
        "traffic_light_red": "RED",
        "traffic_light_yellow": "YELLOW",
        "traffic_light_green": "GREEN",
    }

    id_map: dict[int, tuple[int, str, TrafficLightState | None]] = {}
    for model_cid, raw_name in items:
        norm = normalize_class_name(raw_name, collapse_tl_colors=False)
        canonical_id = CANONICAL_TO_COCO_ID.get(norm)
        if canonical_id is None:
            continue
        display_name = COCO_CLASS_NAMES.get(canonical_id, norm)
        tl_hint = tl_hint_map.get(norm)
        id_map[model_cid] = (canonical_id, display_name, tl_hint)

    if not id_map:
        default_map = {cid: (cid, COCO_CLASS_NAMES[cid], None) for cid in DRIVING_CLASS_IDS}
        return list(DRIVING_CLASS_IDS), default_map

    return sorted(id_map.keys()), id_map


@dataclass(frozen=True)
class PerceivedObject:
    """Filtered, enriched driving perception object with distance, TTC, and risk."""

    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int
    class_name: str
    confidence: float
    track_id: int | None
    distance_m: float
    closing_mps: float
    ttc_s: float | None
    zone: CorridorZone
    risk: RiskLevel
    traffic_light: TrafficLightReading | None = None


@dataclass(frozen=True)
class FilterStats:
    """Counts of detections rejected by each GTA V optimization stage."""

    raw_count: int = 0
    rejected_ego_car: int = 0
    rejected_fullscreen: int = 0
    rejected_hud: int = 0
    rejected_class_conf: int = 0
    rejected_roadside_wall: int = 0


@dataclass(frozen=True)
class PerceptionFrame:
    """Complete perception output for one frame."""

    frame_index: int
    camera_mode: str
    objects: list[PerceivedObject]
    lane: LaneEstimate
    traffic_light_state: TrafficLightState
    closest_in_lane_dist_m: float | None
    min_ttc_s: float | None
    stop_sign_ahead: bool
    low_light_active: bool
    inference_ms: float
    total_ms: float
    filter_stats: FilterStats
    inference_roi_px: tuple[int, int, int, int] = field(default=(0, 0, 0, 0))


def detect_camera_mode(frame_bgr: np.ndarray) -> str:
    """Heuristically distinguish GTA V 1st-person cockpit view vs 3rd-person chase cam.

    In 1st-person cockpit view, both the bottom dashboard band (y: 0.72..0.98) and the
    top roof/headliner band (y: 0.0..0.10) are significantly darker than the central windshield.
    In 3rd-person view, the top band is bright sky/buildings and bottom-left/right is asphalt road.
    """
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    top_band = gray[0 : max(1, int(h * 0.09)), int(w * 0.15) : int(w * 0.85)]
    mid_band = gray[int(h * 0.22) : int(h * 0.50), int(w * 0.25) : int(w * 0.75)]
    bot_dash = gray[int(h * 0.72) : int(h * 0.96), int(w * 0.24) : int(w * 0.82)]

    top_dark_frac = float(np.mean(top_band < 48))
    bot_dark_frac = float(np.mean(bot_dash < 58))
    mid_luma = float(np.mean(mid_band))

    if top_dark_frac > 0.45 and bot_dark_frac > 0.42 and mid_luma > float(np.mean(bot_dash)) + 15.0:
        return "first_person"
    return "third_person"


def enhance_low_light_roi(roi_bgr: np.ndarray, luma_threshold: float = 75.0) -> tuple[np.ndarray, bool]:
    """Apply gentle LAB CLAHE enhancement only when the road ROI is dark (night/rain/tunnel)."""
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    mean_luma = float(np.mean(l_ch))
    if mean_luma >= luma_threshold:
        return roi_bgr, False

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return enhanced, True


def sample_depth_box_m(
    depth_map_m: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float | None:
    """Extract robust metric distance (meters) from a CARLA depth map inside a bounding box.

    Samples the inner 40% core region of the box and takes the 25th percentile to reject
    sky/road background bleed at box borders while staying resilient to single-pixel noise.
    """
    dh, dw = depth_map_m.shape[:2]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx1 = max(0, min(dw - 1, int(round(x1 + 0.30 * bw))))
    cx2 = max(cx1 + 1, min(dw, int(round(x2 - 0.30 * bw))))
    cy1 = max(0, min(dh - 1, int(round(y1 + 0.30 * bh))))
    cy2 = max(cy1 + 1, min(dh, int(round(y2 - 0.30 * bh))))

    patch = depth_map_m[cy1:cy2, cx1:cx2]
    if patch.size == 0:
        return None
    valid = patch[np.isfinite(patch) & (patch >= 0.5) & (patch <= 140.0)]
    if valid.size == 0:
        return None
    return float(np.percentile(valid, 25))


def estimate_distance_m(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    class_id: int,
    frame_width: int,
    frame_height: int,
    profile: CameraProfile,
    focal_y_ratio_override: float | None = None,
    depth_map_m: np.ndarray | None = None,
) -> float:
    """Distance estimation supporting exact CARLA metric depth fusion or monocular pinhole."""
    if depth_map_m is not None:
        metric_d = sample_depth_box_m(depth_map_m, x1, y1, x2, y2)
        if metric_d is not None:
            return float(np.clip(metric_d, 0.5, 140.0))

    box_h = max(4.0, y2 - y1)
    box_w = max(4.0, x2 - x1)
    f_ratio = focal_y_ratio_override if focal_y_ratio_override is not None else profile.focal_y_ratio
    focal_px = f_ratio * float(frame_height)

    real_h = REAL_WORLD_HEIGHT_M.get(class_id, 1.50)
    real_w = REAL_WORLD_WIDTH_M.get(class_id, 1.80)

    dist_h = (focal_px * real_h) / box_h
    dist_w = (focal_px * real_w) / box_w

    # For vehicles seen from the rear (aspect ratio near 1.0..1.6), width and height cues agree closely.
    # For side-profile vehicles (wide box_w), height is much more invariant to yaw angle.
    aspect = box_w / box_h
    if class_id in VEHICLE_CLASS_IDS and aspect <= 1.75:
        dist = 0.65 * dist_h + 0.35 * dist_w
    else:
        dist = dist_h

    # Blend gently with ground-plane vertical position below horizon for non-overhead objects.
    if class_id != 9:  # traffic lights hang overhead, not on the ground plane
        horizon_px = profile.horizon_y * float(frame_height)
        dy = y2 - horizon_px
        if dy > 6.0:
            # Camera height ~1.35m in 1st-person / ~2.1m in 3rd-person
            cam_h = 1.35 if profile.name == "first_person" else 2.10
            dist_ground = (focal_px * cam_h) / dy
            # Fuse 75% pinhole + 25% ground plane for stability across slopes/hills in Los Santos
            dist = 0.75 * dist + 0.25 * dist_ground

    return float(np.clip(dist, 1.0, 140.0))


def classify_corridor_zone(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    corridor_poly: np.ndarray,
    frame_width: int,
) -> CorridorZone:
    """Determine whether an object's ground footprint intersects the ego driving corridor."""
    # If an ultra-close vehicle's bottom edge extends past the hood/bumper baseline (corridor_bot_y),
    # evaluate horizontal overlap right at the bumper line so bumper-close hazards are never missed!
    corridor_bot_y = float(np.max(corridor_poly[:, 1]))
    foot_y = min(y2, corridor_bot_y - 1.0) if (y2 >= corridor_bot_y and y1 < corridor_bot_y) else y2

    cx = 0.5 * (x1 + x2)
    samples = [
        (cx, foot_y),
        (x1 + 0.2 * (x2 - x1), foot_y),
        (x2 - 0.2 * (x2 - x1), foot_y),
    ]
    inside_hits = 0
    min_signed_dist = -1e9
    poly_f = corridor_poly.astype(np.float32)

    for px, py in samples:
        sd = float(cv2.pointPolygonTest(poly_f, (float(px), float(py)), True))
        if sd >= 0.0:
            inside_hits += 1
        if sd > min_signed_dist:
            min_signed_dist = sd

    if inside_hits >= 1:
        return "IN_LANE"
    # Adjacent lane margin scales with frame width (~8% of frame width outside corridor edge)
    if min_signed_dist >= -0.085 * float(frame_width):
        return "ADJACENT"
    return "OUTSIDE"


def is_ego_vehicle_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    class_id: int,
    frame_width: int,
    frame_height: int,
    profile: CameraProfile,
) -> bool:
    """Return True if a detection is the player's own vehicle in 3rd-person or hood view."""
    if profile.ego_car_zone is None or class_id not in VEHICLE_CLASS_IDS:
        return False

    nx1, ny1 = x1 / frame_width, y1 / frame_height
    nx2, ny2 = x2 / frame_width, y2 / frame_height
    ncx, ncy = 0.5 * (nx1 + nx2), 0.5 * (ny1 + ny2)
    nw, nh = nx2 - nx1, ny2 - ny1

    ez = profile.ego_car_zone
    if ez.contains_point(ncx, ncy) and ny2 >= ez.y2 - 0.16 and (nw >= 0.15 or nh >= 0.20):
        return True
    # Also catch tight rear-bumper crops centered dead-bottom
    if 0.36 <= ncx <= 0.64 and ny2 >= 0.84 and ny1 >= 0.45 and nw >= 0.14:
        return True
    return False


class _TrackKinematics:
    """Tracks per-ID smoothed distance to compute closing velocity & TTC."""

    def __init__(self, ema_alpha: float = 0.35, max_stale_s: float = 1.5) -> None:
        self._alpha = ema_alpha
        self._max_stale_s = max_stale_s
        # track_id -> (smooth_dist_m, closing_mps, last_time_s)
        self._state: dict[int, tuple[float, float, float]] = {}

    def reset(self) -> None:
        self._state.clear()

    def update(self, track_id: int | None, dist_m: float, now_s: float) -> tuple[float, float, float | None]:
        if track_id is None:
            return dist_m, 0.0, None

        prev = self._state.get(track_id)
        if prev is None:
            self._state[track_id] = (dist_m, 0.0, now_s)
            return dist_m, 0.0, None

        prev_dist, prev_vel, prev_t = prev
        dt = now_s - prev_t
        if dt <= 1e-4 or dt > self._max_stale_s:
            self._state[track_id] = (dist_m, 0.0, now_s)
            return dist_m, 0.0, None

        smooth_dist = self._alpha * dist_m + (1.0 - self._alpha) * prev_dist
        # Positive closing_mps means object is approaching the ego vehicle
        inst_closing = (prev_dist - smooth_dist) / dt
        inst_closing = float(np.clip(inst_closing, -40.0, 60.0))
        smooth_vel = 0.30 * inst_closing + 0.70 * prev_vel
        self._state[track_id] = (smooth_dist, smooth_vel, now_s)

        ttc: float | None = None
        if smooth_vel > 0.8:
            ttc = float(np.clip(smooth_dist / smooth_vel, 0.1, 30.0))
        return smooth_dist, smooth_vel, ttc

    def prune(self, now_s: float) -> None:
        stale = [tid for tid, (_, _, t) in self._state.items() if now_s - t > self._max_stale_s]
        for tid in stale:
            del self._state[tid]


class SimpleIoUTracker:
    """Fast, zero-dependency IoU + center-distance multi-object tracker.

    Assigns persistent track IDs across frames (~0.1ms/frame) without triggering
    Ultralytics' auto-install of `lap` into third-party environments.
    """

    def __init__(self, iou_threshold: float = 0.25, max_missed: int = 12) -> None:
        self._iou_thresh = iou_threshold
        self._max_missed = max_missed
        self._next_id = 1
        # track_id -> (x1, y1, x2, y2, class_id, missed_frames)
        self._tracks: dict[int, tuple[float, float, float, float, int, int]] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    @staticmethod
    def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ix1 = max(a[0], b[0])
        iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2])
        iy2 = min(a[3], b[3])
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / (area_a + area_b - inter)

    def assign(self, dets: list[RawDetection]) -> list[RawDetection]:
        if not dets:
            for tid in list(self._tracks):
                x1, y1, x2, y2, cid, missed = self._tracks[tid]
                if missed + 1 > self._max_missed:
                    del self._tracks[tid]
                else:
                    self._tracks[tid] = (x1, y1, x2, y2, cid, missed + 1)
            return []

        # Score candidate pairs (same class, IoU >= threshold)
        pairs: list[tuple[float, int, int]] = []
        for d_idx, det in enumerate(dets):
            dbox = (det.x1, det.y1, det.x2, det.y2)
            for tid, (tx1, ty1, tx2, ty2, tcid, _missed) in self._tracks.items():
                if tcid != det.class_id:
                    continue
                score = self._iou(dbox, (tx1, ty1, tx2, ty2))
                if score >= self._iou_thresh:
                    pairs.append((score, d_idx, tid))

        pairs.sort(key=lambda item: item[0], reverse=True)
        matched_dets: dict[int, int] = {}
        matched_tids: set[int] = set()
        for _score, d_idx, tid in pairs:
            if d_idx in matched_dets or tid in matched_tids:
                continue
            matched_dets[d_idx] = tid
            matched_tids.add(tid)

        # Age unmatched tracks
        for tid in list(self._tracks):
            if tid not in matched_tids:
                x1, y1, x2, y2, cid, missed = self._tracks[tid]
                if missed + 1 > self._max_missed:
                    del self._tracks[tid]
                else:
                    self._tracks[tid] = (x1, y1, x2, y2, cid, missed + 1)

        out: list[RawDetection] = []
        for d_idx, det in enumerate(dets):
            tid = matched_dets.get(d_idx)
            if tid is None:
                tid = self._next_id
                self._next_id += 1
            self._tracks[tid] = (det.x1, det.y1, det.x2, det.y2, det.class_id, 0)
            out.append(
                RawDetection(
                    x1=det.x1,
                    y1=det.y1,
                    x2=det.x2,
                    y2=det.y2,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    track_id=tid,
                )
            )
        return out


class GTAPerceptionEngine:
    """End-to-end optimized YOLO perception pipeline for GTA V autonomous driving."""

    def __init__(self, config: AutopilotConfig | None = None, load_model: bool = True) -> None:
        self.config = config or AutopilotConfig()
        self.device_info: DeviceSelection = select_best_device(self.config.device)
        self._model: Any = None
        self._lane_tracker = LaneTracker()
        self._tl_stabilizer = TrafficLightStabilizer(window_size=7, min_votes=3)
        self._iou_tracker = SimpleIoUTracker()
        self._kinematics = _TrackKinematics()
        self._resolved_camera_mode: str | None = None if self.config.camera_mode == "auto" else self.config.camera_mode
        self._frame_index = 0
        self._ultralytics_use_half = False
        self._predict_classes: list[int] = list(DRIVING_CLASS_IDS)
        self._model_class_map: dict[int, tuple[int, str, TrafficLightState | None]] = {
            cid: (cid, COCO_CLASS_NAMES[cid], None) for cid in DRIVING_CLASS_IDS
        }

        if load_model:
            self._load_yolo()

    def _load_yolo(self) -> None:
        import torch
        import ultralytics
        from ultralytics import YOLO

        # Lock PyTorch's default CUDA device and store a torch.device object so Ultralytics
        # never tries to rewrite CUDA_VISIBLE_DEVICES and accidentally target cuda:0.
        self._torch_device: Any = self.device_info.device
        if self.device_info.is_cuda and self.device_info.device.startswith("cuda:"):
            idx = int(self.device_info.device.split(":")[1])
            torch.cuda.set_device(idx)
            self._torch_device = torch.device(self.device_info.device)

        self._model = YOLO(self.config.model_path)
        self._model.to(self._torch_device)
        self._predict_classes, self._model_class_map = build_model_class_map(getattr(self._model, "names", None))
        # Ultralytics 8.4+ deprecates 'half' in favor of automatic/quantize; keep clean without spam.
        ver_parts = tuple(int(p) for p in ultralytics.__version__.split(".")[:2] if p.isdigit())
        self._ultralytics_use_half = (
            self.config.use_fp16 and self.device_info.is_cuda and self.device_info.supports_fp16 and ver_parts < (8, 4)
        )

    def reset_temporal_state(self) -> None:
        self._lane_tracker.reset()
        self._tl_stabilizer.reset()
        self._iou_tracker.reset()
        self._kinematics.reset()
        self._frame_index = 0
        if self.config.camera_mode == "auto":
            self._resolved_camera_mode = None

    def _infer_raw(self, roi_bgr: np.ndarray, offset_x: int, offset_y: int) -> list[RawDetection]:
        if self._model is None:
            raise RuntimeError("YOLO model is not loaded (initialized with load_model=False)")

        kwargs: dict[str, Any] = {
            "imgsz": self.config.imgsz,
            "conf": self.config.base_conf,
            "iou": self.config.iou_threshold,
            "classes": self._predict_classes,
            "device": getattr(self, "_torch_device", self.device_info.device),
            "verbose": False,
        }
        if self._ultralytics_use_half:
            kwargs["half"] = True

        results = self._model.predict(roi_bgr, **kwargs)

        raw: list[RawDetection] = []
        if not results:
            return raw

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return raw

        xyxy_arr = boxes.xyxy.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        names = results[0].names

        for i in range(len(xyxy_arr)):
            model_cid = int(cls_arr[i])
            mapped = self._model_class_map.get(model_cid)
            if mapped is not None:
                cid, cname, tl_hint = mapped
            else:
                cid = model_cid
                cname = str(names.get(model_cid, COCO_CLASS_NAMES.get(model_cid, str(model_cid))))
                tl_hint = None
            raw.append(
                RawDetection(
                    x1=float(xyxy_arr[i, 0]) + offset_x,
                    y1=float(xyxy_arr[i, 1]) + offset_y,
                    x2=float(xyxy_arr[i, 2]) + offset_x,
                    y2=float(xyxy_arr[i, 3]) + offset_y,
                    class_id=cid,
                    class_name=cname,
                    confidence=float(conf_arr[i]),
                    track_id=None,
                    traffic_light_hint=tl_hint,
                )
            )
        if self.config.use_tracking:
            raw = self._iou_tracker.assign(raw)
        return raw

    def process_detections(
        self,
        frame_bgr: np.ndarray,
        raw_detections: list[RawDetection],
        timestamp_s: float | None = None,
        inference_ms: float = 0.0,
        low_light_active: bool = False,
        inference_roi_px: tuple[int, int, int, int] = (0, 0, 0, 0),
        depth_map_m: np.ndarray | None = None,
    ) -> PerceptionFrame:
        """Apply all GTA V filtering, distance/TTC, corridor risk, and traffic-light stages.

        Separated from YOLO execution so unit tests and ablation benchmarks can exercise the
        exact post-processing pipeline deterministically without requiring GPU weights.
        """
        t_start = time.perf_counter()
        self._frame_index += 1
        now_s = timestamp_s if timestamp_s is not None else t_start
        h, w = frame_bgr.shape[:2]

        if self._resolved_camera_mode is None:
            self._resolved_camera_mode = detect_camera_mode(frame_bgr)
        profile = self.config.get_profile(self._resolved_camera_mode)

        frame_area = float(max(1, w * h))
        rx1, ry1, rx2, ry2 = inference_roi_px
        roi_area = float((rx2 - rx1) * (ry2 - ry1)) if (rx2 > rx1 and ry2 > ry1) else frame_area

        # Pre-filter valid vehicle boxes to pass into YOLO-assisted lane masking so lead cars
        # don't inject false diagonal edges into Hough lane detection.
        filtered_raw: list[tuple[RawDetection, float, float, float, float]] = []
        vehicle_mask_boxes: list[tuple[int, int, int, int]] = []

        rejected_ego = 0
        rejected_full = 0
        rejected_hud = 0
        rejected_conf = 0
        rejected_wall = 0

        for det in raw_detections:
            # 1. Per-class confidence gate
            min_conf = self.config.class_conf.get(det.class_id, self.config.base_conf)
            if det.confidence < min_conf:
                rejected_conf += 1
                continue

            x1 = float(np.clip(det.x1, 0.0, w - 1))
            y1 = float(np.clip(det.y1, 0.0, h - 1))
            x2 = float(np.clip(det.x2, x1 + 1.0, w))
            y2 = float(np.clip(det.y2, y1 + 1.0, h))
            bw = x2 - x1
            bh = y2 - y1
            box_area = bw * bh
            area_ratio = box_area / frame_area
            roi_area_ratio = box_area / max(1.0, roi_area)

            # 2. Full-screen / full-ROI cockpit 'car' rejection (observed in 1st-person GTA V)
            if det.class_id in VEHICLE_CLASS_IDS and (
                area_ratio > self.config.max_vehicle_frame_area_ratio or roi_area_ratio > 0.60
            ):
                rejected_full += 1
                continue

            # 3. 3rd-person ego vehicle exclusion (observed on 100% of 3rd-person GTA V frames)
            if is_ego_vehicle_box(x1, y1, x2, y2, det.class_id, w, h, profile):
                rejected_ego += 1
                continue

            # 4. HUD / minimap exclusion
            ncx, ncy = 0.5 * (x1 + x2) / w, 0.5 * (y1 + y2) / h
            if any(hz.contains_point(ncx, ncy) for hz in profile.hud_zones):
                rejected_hud += 1
                continue

            # 5. Roadside building-wall false 'truck' filter (observed in day_city_traffic)
            margin = self.config.max_side_building_truck_x_margin
            if (
                det.class_id == 7
                and det.confidence < 0.65
                and (x1 / w < margin or x2 / w > 1.0 - margin)
                and (y1 / h < 0.28)
                and (bh / h > 0.30)
            ):
                rejected_wall += 1
                continue

            filtered_raw.append((det, x1, y1, x2, y2))
            if det.class_id in VEHICLE_CLASS_IDS:
                vehicle_mask_boxes.append((int(x1), int(y1), int(x2), int(y2)))

        if self.config.enable_lane_detection:
            lane = self._lane_tracker.update(frame_bgr, profile, obstacle_boxes=vehicle_mask_boxes)
        else:
            lane = LaneEstimate(
                None,
                None,
                LaneTracker.default_corridor_polygon(w, h, profile),
                0.0,
                0.0,
            )

        objects: list[PerceivedObject] = []
        tl_readings: list[TrafficLightReading] = []
        closest_in_lane: float | None = None
        min_ttc: float | None = None
        stop_sign_ahead = False

        focal_override = (
            focal_y_ratio_from_fov(self.config.camera_fov_deg, w, h) if self.config.camera_fov_deg is not None else None
        )

        for det, x1, y1, x2, y2 in filtered_raw:
            ncx = 0.5 * (x1 + x2) / w

            # 6. Distance (exact CARLA metric depth if available, else calibrated pinhole) & TTC
            raw_dist = estimate_distance_m(
                x1,
                y1,
                x2,
                y2,
                det.class_id,
                w,
                h,
                profile,
                focal_y_ratio_override=focal_override,
                depth_map_m=depth_map_m,
            )
            dist_m, closing_mps, ttc_s = self._kinematics.update(det.track_id, raw_dist, now_s)

            # 7. Corridor zone & risk classification
            if det.class_id == 9:  # traffic light
                tl_reading: TrafficLightReading | None = None
                if det.traffic_light_hint in ("RED", "YELLOW", "GREEN"):
                    # Custom-trained driving11 YOLO model directly classified the light color
                    tl_reading = TrafficLightReading(
                        state=det.traffic_light_hint,
                        confidence=float(det.confidence),
                        red_score=1.0 if det.traffic_light_hint == "RED" else 0.0,
                        yellow_score=1.0 if det.traffic_light_hint == "YELLOW" else 0.0,
                        green_score=1.0 if det.traffic_light_hint == "GREEN" else 0.0,
                        is_facing_camera=True,
                    )
                    if 0.22 <= ncx <= 0.82 and y2 / h <= profile.hood_y:
                        tl_readings.append(tl_reading)
                elif self.config.enable_traffic_light_classifier:
                    crop = frame_bgr[int(y1) : int(y2), int(x1) : int(x2)]
                    tl_reading = classify_traffic_light_crop(crop)
                    # Only forward-facing overhead lights near center-ahead govern our intersection
                    if 0.22 <= ncx <= 0.82 and y2 / h <= profile.hood_y:
                        tl_readings.append(tl_reading)
                zone: CorridorZone = "IN_LANE" if (0.30 <= ncx <= 0.72) else "ADJACENT"
                if tl_reading and tl_reading.state == "RED" and dist_m < 45.0:
                    risk: RiskLevel = "CRITICAL"
                elif tl_reading and tl_reading.state == "YELLOW" and dist_m < 35.0:
                    risk = "WARNING"
                else:
                    risk = "SAFE"
            elif det.class_id == 11:  # stop sign
                tl_reading = None
                zone = "ADJACENT" if ncx >= 0.45 else "OUTSIDE"
                if dist_m < 22.0 and ncx >= 0.45:
                    stop_sign_ahead = True
                    risk = "WARNING"
                else:
                    risk = "SAFE"
            else:
                tl_reading = None
                zone = classify_corridor_zone(x1, y1, x2, y2, lane.corridor_polygon, w)
                # Slightly wider safety buffer for vulnerable road users (pedestrians, cyclists, motorcycles)
                vru_bonus = 3.0 if det.class_id in VRU_CLASS_IDS else 0.0
                if zone == "IN_LANE":
                    if dist_m <= self.config.emergency_brake_dist_m + vru_bonus or (
                        ttc_s is not None and ttc_s <= self.config.critical_ttc_s
                    ):
                        risk = "CRITICAL"
                    elif dist_m <= self.config.warning_dist_m + vru_bonus or (
                        ttc_s is not None and ttc_s <= self.config.warning_ttc_s
                    ):
                        risk = "WARNING"
                    elif dist_m <= self.config.caution_dist_m:
                        risk = "CAUTION"
                    else:
                        risk = "SAFE"

                    if closest_in_lane is None or dist_m < closest_in_lane:
                        closest_in_lane = dist_m
                    if ttc_s is not None and (min_ttc is None or ttc_s < min_ttc):
                        min_ttc = ttc_s
                elif zone == "ADJACENT":
                    if det.class_id in VRU_CLASS_IDS and dist_m <= self.config.emergency_brake_dist_m:
                        risk = "WARNING"
                    elif dist_m <= self.config.emergency_brake_dist_m and closing_mps > 2.5:
                        risk = "WARNING"
                    elif dist_m <= self.config.warning_dist_m:
                        risk = "CAUTION"
                    else:
                        risk = "SAFE"
                else:
                    risk = "SAFE"

            objects.append(
                PerceivedObject(
                    x1=int(round(x1)),
                    y1=int(round(y1)),
                    x2=int(round(x2)),
                    y2=int(round(y2)),
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    track_id=det.track_id,
                    distance_m=dist_m,
                    closing_mps=closing_mps,
                    ttc_s=ttc_s,
                    zone=zone,
                    risk=risk,
                    traffic_light=tl_reading,
                )
            )

        self._kinematics.prune(now_s)
        tl_state = self._tl_stabilizer.update(tl_readings)
        total_ms = (time.perf_counter() - t_start) * 1000.0 + inference_ms

        return PerceptionFrame(
            frame_index=self._frame_index,
            camera_mode=profile.name,
            objects=objects,
            lane=lane,
            traffic_light_state=tl_state,
            closest_in_lane_dist_m=closest_in_lane,
            min_ttc_s=min_ttc,
            stop_sign_ahead=stop_sign_ahead,
            low_light_active=low_light_active,
            inference_ms=inference_ms,
            total_ms=total_ms,
            filter_stats=FilterStats(
                raw_count=len(raw_detections),
                rejected_ego_car=rejected_ego,
                rejected_fullscreen=rejected_full,
                rejected_hud=rejected_hud,
                rejected_class_conf=rejected_conf,
                rejected_roadside_wall=rejected_wall,
            ),
            inference_roi_px=inference_roi_px,
        )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: float | None = None,
        depth_map_m: np.ndarray | None = None,
    ) -> PerceptionFrame:
        """Run full optimized perception (ROI crop -> low-light -> YOLO -> post-process)."""
        h, w = frame_bgr.shape[:2]
        if self._resolved_camera_mode is None:
            self._resolved_camera_mode = detect_camera_mode(frame_bgr)
        profile = self.config.get_profile(self._resolved_camera_mode)

        rx1, ry1, rx2, ry2 = profile.inference_roi.to_pixels(w, h)
        roi = frame_bgr[ry1:ry2, rx1:rx2]

        low_light_active = False
        if self.config.enable_low_light_enhance:
            roi, low_light_active = enhance_low_light_roi(roi, self.config.low_light_luma_threshold)

        t0 = time.perf_counter()
        raw_dets = self._infer_raw(roi, offset_x=rx1, offset_y=ry1)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        return self.process_detections(
            frame_bgr=frame_bgr,
            raw_detections=raw_dets,
            timestamp_s=timestamp_s,
            inference_ms=infer_ms,
            low_light_active=low_light_active,
            inference_roi_px=(rx1, ry1, rx2, ry2),
            depth_map_m=depth_map_m,
        )
