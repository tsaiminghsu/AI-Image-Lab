"""Configuration presets and geometry parameters for GTA V YOLO autopilot."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

CameraMode = Literal["third_person", "first_person", "hood", "carla_front", "auto"]

# COCO class IDs relevant to driving perception (ignore clocks, cell phones, skateboards, etc.)
DRIVING_CLASS_IDS: tuple[int, ...] = (
    0,  # person
    1,  # bicycle
    2,  # car
    3,  # motorcycle
    5,  # bus
    7,  # truck
    9,  # traffic light
    11,  # stop sign
)

VEHICLE_CLASS_IDS: frozenset[int] = frozenset({1, 2, 3, 5, 7})
VRU_CLASS_IDS: frozenset[int] = frozenset({0, 1, 3})  # Vulnerable Road Users

# Approximate real-world physical heights (meters) for monocular pinhole distance estimation.
REAL_WORLD_HEIGHT_M: dict[int, float] = {
    0: 1.70,  # person
    1: 1.40,  # bicycle + rider
    2: 1.50,  # passenger car
    3: 1.45,  # motorcycle + rider
    5: 3.10,  # bus
    7: 2.85,  # box truck / semi
    9: 0.90,  # traffic light housing
    11: 0.75,  # stop sign octagon
}

# Approximate real-world physical widths (meters) used as secondary cue when height is occluded.
REAL_WORLD_WIDTH_M: dict[int, float] = {
    0: 0.52,
    1: 0.65,
    2: 1.85,
    3: 0.80,
    5: 2.55,
    7: 2.45,
    9: 0.35,
    11: 0.75,
}

# Per-class confidence thresholds: smaller critical classes (traffic light, motorcycle, stop sign)
# benefit from a lower threshold when combined with spatial & temporal filtering.
DEFAULT_CLASS_CONF: dict[int, float] = {
    0: 0.35,  # person
    1: 0.30,  # bicycle
    2: 0.30,  # car
    3: 0.24,  # motorcycle (small from rear view, critical hazard)
    5: 0.35,  # bus
    7: 0.35,  # truck
    9: 0.20,  # traffic light (small distant signal, filtered by color classifier)
    11: 0.30,  # stop sign
}


@dataclass(frozen=True)
class NormalizedRect:
    """Axis-aligned rectangle in normalized frame coordinates [0.0, 1.0]."""

    x1: float
    y1: float
    x2: float
    y2: float

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        px1 = max(0, min(width - 1, int(round(self.x1 * width))))
        py1 = max(0, min(height - 1, int(round(self.y1 * height))))
        px2 = max(px1 + 1, min(width, int(round(self.x2 * width))))
        py2 = max(py1 + 1, min(height, int(round(self.y2 * height))))
        return px1, py1, px2, py2

    def contains_point(self, nx: float, ny: float) -> bool:
        return self.x1 <= nx <= self.x2 and self.y1 <= ny <= self.y2


@dataclass(frozen=True)
class CameraProfile:
    """Camera-view specific ROI, ego-vehicle exclusion, and corridor geometry.

    All coordinates are normalized [0.0, 1.0] relative to full frame (W, H).
    """

    name: str
    # Pre-inference crop sent to YOLO (boosts effective resolution on road & eliminates dashboard FPs)
    inference_roi: NormalizedRect
    # Region where the ego-vehicle itself sits in 3rd-person view (None for 1st-person/hood)
    ego_car_zone: NormalizedRect | None
    # HUD / minimap exclusion regions (bottom-left GTA V radar)
    hud_zones: tuple[NormalizedRect, ...]
    # Normalized horizon Y (vanishing point) and hood/bumper baseline Y
    horizon_y: float
    hood_y: float
    # Ego driving corridor trapezoid: (bottom_left_x, bottom_right_x, top_left_x, top_right_x)
    corridor_x: tuple[float, float, float, float]
    # Vertical focal length factor (f_px = focal_y_ratio * frame_height)
    focal_y_ratio: float = 0.85


CAMERA_PROFILES: dict[str, CameraProfile] = {
    "third_person": CameraProfile(
        name="third_person",
        inference_roi=NormalizedRect(0.0, 0.08, 1.0, 0.94),
        ego_car_zone=NormalizedRect(0.31, 0.48, 0.69, 0.98),
        hud_zones=(NormalizedRect(0.0, 0.74, 0.22, 1.0),),
        horizon_y=0.44,
        hood_y=0.92,
        corridor_x=(0.24, 0.76, 0.43, 0.57),
        focal_y_ratio=0.82,
    ),
    "first_person": CameraProfile(
        name="first_person",
        # Crop strictly to windshield area: removes steering wheel, hands, gauges, GPS screen, A-pillars
        # and gives ~2.3x higher effective pixel resolution on motorcycles & distant traffic lights!
        inference_roi=NormalizedRect(0.16, 0.14, 0.96, 0.66),
        ego_car_zone=None,
        hud_zones=(NormalizedRect(0.0, 0.74, 0.22, 1.0),),
        horizon_y=0.41,
        hood_y=0.63,
        corridor_x=(0.30, 0.72, 0.44, 0.56),
        focal_y_ratio=0.90,
    ),
    "hood": CameraProfile(
        name="hood",
        inference_roi=NormalizedRect(0.0, 0.08, 1.0, 0.84),
        ego_car_zone=NormalizedRect(0.25, 0.78, 0.75, 1.0),
        hud_zones=(NormalizedRect(0.0, 0.74, 0.22, 1.0),),
        horizon_y=0.45,
        hood_y=0.82,
        corridor_x=(0.24, 0.76, 0.43, 0.57),
        focal_y_ratio=0.88,
    ),
    "carla_front": CameraProfile(
        name="carla_front",
        # Clean unobstructed CARLA 1.0 UE5 automotive RGB sensor (level pitch=0, fov=90 default).
        inference_roi=NormalizedRect(0.0, 0.05, 1.0, 0.96),
        ego_car_zone=None,
        hud_zones=(),
        horizon_y=0.50,
        hood_y=0.95,
        corridor_x=(0.20, 0.80, 0.43, 0.57),
        # Exact focal_y_ratio for 16:9 frame at horizontal FOV=90 deg: (0.5 * 16/9) = 0.8889
        focal_y_ratio=0.8889,
    ),
}


def focal_y_ratio_from_fov(fov_deg: float, width: int, height: int) -> float:
    """Compute exact pinhole focal_y_ratio (f_px / height) from CARLA horizontal FOV (degrees)."""
    fov_rad = math.radians(max(20.0, min(160.0, float(fov_deg))))
    f_px = (float(width) * 0.5) / math.tan(fov_rad * 0.5)
    return f_px / float(max(1, height))


@dataclass
class AutopilotConfig:
    """Top-level configuration for GTA V YOLO perception and autonomous control."""

    model_path: str = "yolo11s.pt"
    camera_mode: CameraMode = "auto"
    camera_fov_deg: float | None = None
    device: str = "auto"
    imgsz: int = 640
    base_conf: float = 0.20
    iou_threshold: float = 0.48
    use_tracking: bool = True
    tracker: str = "bytetrack.yaml"
    use_fp16: bool = True

    # Low-light enhancement for GTA V night / rain scenes
    enable_low_light_enhance: bool = True
    low_light_luma_threshold: float = 75.0

    # Traffic-light tiling/upscaling boost on upper road zone when small signals exist
    enable_traffic_light_classifier: bool = True
    enable_lane_detection: bool = True

    # Filtering rules learned from GTA V footage
    max_vehicle_frame_area_ratio: float = 0.42  # Rejects full-screen cockpit 'car' boxes
    max_side_building_truck_x_margin: float = 0.06  # Rejects roadside walls tagged as 'truck'

    # Safety & control thresholds
    emergency_brake_dist_m: float = 9.0
    warning_dist_m: float = 18.0
    caution_dist_m: float = 30.0
    critical_ttc_s: float = 2.0
    warning_ttc_s: float = 3.8

    # Controller settings (dry_run=True by default so keyboard is never hijacked unexpectedly)
    dry_run: bool = True
    target_cruise_throttle: float = 0.55
    steering_kp: float = 1.15
    steering_kd: float = 0.25
    steering_deadzone: float = 0.06

    class_conf: dict[int, float] = field(default_factory=lambda: dict(DEFAULT_CLASS_CONF))

    def get_profile(self, mode: str | None = None) -> CameraProfile:
        key = mode or self.camera_mode
        if key not in CAMERA_PROFILES:
            key = "third_person"
        return CAMERA_PROFILES[key]
