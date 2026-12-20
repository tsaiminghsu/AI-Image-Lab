"""Offline unit tests for gta5_autopilot (no GPU, no YOLO weights, no game window needed)."""

from __future__ import annotations

import numpy as np

from gta5_autopilot.config import AutopilotConfig, CAMERA_PROFILES
from gta5_autopilot.controller import DrivingPlanner
from gta5_autopilot.device import is_cuda_capability_supported
from gta5_autopilot.lane import LaneTracker
from gta5_autopilot.perception import (
    GTAPerceptionEngine,
    RawDetection,
    classify_corridor_zone,
    detect_camera_mode,
    enhance_low_light_roi,
    estimate_distance_m,
    is_ego_vehicle_box,
)
from gta5_autopilot.traffic_light import TrafficLightReading, TrafficLightStabilizer, classify_traffic_light_crop
from gta5_autopilot.visualizer import draw_hud


def _make_traffic_light_crop(color: str, shaded: bool = False) -> np.ndarray:
    """Create a synthetic vertical traffic light crop (dark housing + 1 lit bulb)."""
    crop = np.full((60, 24, 3), 25, dtype=np.uint8)
    if color == "RED":
        bgr = (20, 22, 128) if shaded else (30, 35, 240)
        crop[6:20, 6:18] = bgr
    elif color == "YELLOW":
        bgr = (18, 125, 138) if shaded else (25, 225, 245)
        crop[23:37, 6:18] = bgr
    elif color == "GREEN":
        bgr = (40, 130, 28) if shaded else (70, 240, 50)
        crop[40:54, 6:18] = bgr
    return crop


def test_traffic_light_classifier_bright_and_shaded() -> None:
    for expected in ("RED", "YELLOW", "GREEN"):
        bright = classify_traffic_light_crop(_make_traffic_light_crop(expected, shaded=False))
        assert bright.state == expected
        assert bright.is_facing_camera is True
        assert bright.confidence > 0.4

        shaded = classify_traffic_light_crop(_make_traffic_light_crop(expected, shaded=True))
        assert shaded.state == expected
        assert shaded.is_facing_camera is True

    # Side-facing dark housing should be UNKNOWN and not facing camera
    dark_pole = np.full((60, 24, 3), 38, dtype=np.uint8)
    res = classify_traffic_light_crop(dark_pole)
    assert res.state == "UNKNOWN"
    assert res.is_facing_camera is False


def test_traffic_light_stabilizer_filters_flicker() -> None:
    stab = TrafficLightStabilizer(window_size=5, min_votes=3)
    red = TrafficLightReading("RED", 0.9, 0.1, 0.0, 0.0, True)
    green = TrafficLightReading("GREEN", 0.9, 0.0, 0.0, 0.1, True)
    unk = TrafficLightReading("UNKNOWN", 0.0, 0.0, 0.0, 0.0, False)

    # Single flicker should not switch to RED immediately
    assert stab.update([red]) == "UNKNOWN"
    # Second red vote triggers safety-biased RED
    assert stab.update([red]) == "RED"
    # Single missed frame (e.g. wiper blade) keeps RED steady
    assert stab.update([unk]) == "RED"
    # Needs sustained GREEN with zero RED in window to clear
    for _ in range(5):
        state = stab.update([green])
    assert state == "GREEN"


def test_cuda_arch_compatibility_check() -> None:
    cu126_arches = ["sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]
    assert is_cuda_capability_supported(7, 5, cu126_arches) is True  # RTX 2070
    assert is_cuda_capability_supported(12, 0, cu126_arches) is False  # RTX 5060 Ti on cu126

    cu128_arches = ["sm_75", "sm_86", "sm_90", "sm_120"]
    assert is_cuda_capability_supported(12, 0, cu128_arches) is True  # RTX 5060 Ti on cu128


def test_camera_mode_auto_detection() -> None:
    # 1st-person cockpit: dark roof + bright windshield + dark dashboard
    fp = np.full((360, 640, 3), 160, dtype=np.uint8)
    fp[:36, :] = 18
    fp[255:, :] = 22
    assert detect_camera_mode(fp) == "first_person"

    # 3rd-person chase cam: bright sky top + textured mid-bright road bottom
    tp = np.full((360, 640, 3), 150, dtype=np.uint8)
    tp[:120, :] = 210
    tp[220:, :] = 115
    assert detect_camera_mode(tp) == "third_person"


def test_ego_car_and_cockpit_rejection() -> None:
    cfg = AutopilotConfig(camera_mode="third_person", enable_lane_detection=False)
    engine = GTAPerceptionEngine(cfg, load_model=False)
    frame = np.full((720, 1280, 3), 130, dtype=np.uint8)

    raw = [
        # Player's own white car centered bottom (must be rejected)
        RawDetection(450, 380, 820, 670, class_id=2, class_name="car", confidence=0.93, track_id=1),
        # Full-screen false box (must be rejected)
        RawDetection(0, 0, 1275, 715, class_id=2, class_name="car", confidence=0.45, track_id=2),
        # HUD minimap false box bottom-left (must be rejected)
        RawDetection(20, 560, 160, 680, class_id=2, class_name="car", confidence=0.40, track_id=3),
        # Roadside building wall misclassified as truck on right edge (must be rejected)
        RawDetection(1100, 140, 1278, 420, class_id=7, class_name="truck", confidence=0.46, track_id=4),
        # Genuine lead car ahead in lane (must be kept!)
        RawDetection(580, 340, 700, 445, class_id=2, class_name="car", confidence=0.88, track_id=5),
    ]
    pf = engine.process_detections(frame, raw, timestamp_s=1.0, inference_roi_px=(0, 58, 1280, 677))
    assert pf.filter_stats.rejected_ego_car == 1
    assert pf.filter_stats.rejected_fullscreen == 1
    assert pf.filter_stats.rejected_hud == 1
    assert pf.filter_stats.rejected_roadside_wall == 1
    assert len(pf.objects) == 1
    assert pf.objects[0].track_id == 5
    assert pf.objects[0].zone == "IN_LANE"
    assert is_ego_vehicle_box(450, 380, 820, 670, 2, 1280, 720, CAMERA_PROFILES["third_person"]) is True


def test_first_person_roi_relative_fullscreen_rejection() -> None:
    cfg = AutopilotConfig(camera_mode="first_person", enable_lane_detection=False)
    engine = GTAPerceptionEngine(cfg, load_model=False)
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    roi_px = CAMERA_PROFILES["first_person"].inference_roi.to_pixels(1280, 720)
    rx1, ry1, rx2, ry2 = roi_px

    # Box covering ~95% of first-person ROI (only ~40% of full frame, caught by ROI ratio > 0.60!)
    raw = [RawDetection(rx1 + 4, ry1 + 4, rx2 - 4, ry2 - 4, class_id=2, class_name="car", confidence=0.35, track_id=1)]
    pf = engine.process_detections(frame, raw, timestamp_s=1.0, inference_roi_px=roi_px)
    assert pf.filter_stats.rejected_fullscreen == 1
    assert len(pf.objects) == 0


def test_distance_ttc_and_planner_aeb_and_red_light() -> None:
    cfg = AutopilotConfig(camera_mode="first_person", enable_lane_detection=False)
    engine = GTAPerceptionEngine(cfg, load_model=False)
    planner = DrivingPlanner(cfg)
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)

    # Frame 1: car ahead at medium distance
    pf1 = engine.process_detections(
        frame,
        [RawDetection(585, 320, 695, 410, class_id=2, class_name="car", confidence=0.90, track_id=10)],
        timestamp_s=1.0,
    )
    # Frame 2 (0.2s later): same car much larger -> closing fast -> CRITICAL AEB
    pf2 = engine.process_detections(
        frame,
        [RawDetection(530, 300, 750, 470, class_id=2, class_name="car", confidence=0.92, track_id=10)],
        timestamp_s=1.2,
    )
    assert pf2.objects[0].distance_m < pf1.objects[0].distance_m
    assert pf2.objects[0].closing_mps > 0.0
    assert pf2.objects[0].ttc_s is not None
    cmd = planner.plan(pf2, now_s=1.2)
    assert cmd.action == "EMERGENCY_BRAKE"
    assert cmd.brake == 1.0
    assert cmd.throttle == 0.0

    # HUD rendering smoke check
    hud = draw_hud(frame, pf2, cmd=cmd, fps=60.0)
    assert hud.shape == frame.shape


def test_lane_tracker_detects_clear_lanes_and_never_crosses() -> None:
    frame = np.full((720, 1280, 3), 50, dtype=np.uint8)
    # Draw crisp left (yellow) and right (white) perspective lane markings
    import cv2

    cv2.line(frame, (300, 660), (560, 340), (0, 210, 240), 10)
    cv2.line(frame, (980, 660), (720, 340), (245, 245, 245), 10)

    tracker = LaneTracker()
    est = tracker.update(frame, CAMERA_PROFILES["third_person"])
    assert est.left_line is not None
    assert est.right_line is not None
    assert est.right_line[0] > est.left_line[0]
    assert est.right_line[2] > est.left_line[2]
    assert est.confidence > 0.5
    assert abs(est.lane_center_offset) < 0.25


def test_low_light_enhance_and_distance_monotonicity() -> None:
    dark = np.full((120, 200, 3), 28, dtype=np.uint8)
    bright = np.full((120, 200, 3), 160, dtype=np.uint8)
    _, active_dark = enhance_low_light_roi(dark, luma_threshold=75.0)
    _, active_bright = enhance_low_light_roi(bright, luma_threshold=75.0)
    assert active_dark is True
    assert active_bright is False

    prof = CAMERA_PROFILES["first_person"]
    d_near = estimate_distance_m(540, 300, 740, 440, 2, 1280, 720, prof)
    d_far = estimate_distance_m(610, 305, 670, 350, 2, 1280, 720, prof)
    assert d_near < d_far

    poly = LaneTracker.default_corridor_polygon(1280, 720, prof)
    assert classify_corridor_zone(600, 320, 680, 420, poly, 1280) == "IN_LANE"
    assert classify_corridor_zone(20, 320, 120, 420, poly, 1280) == "OUTSIDE"


def _encode_carla_depth_bgra(depth_m_grid: np.ndarray) -> bytes:
    """Encode a 2D float depth map (meters in [0, 1000]) into CARLA 24-bit BGRA raw bytes."""
    norm = np.clip(depth_m_grid / 1000.0, 0.0, 1.0)
    val = np.round(norm * 16777215.0).astype(np.uint32)
    r = (val & 0xFF).astype(np.uint8)
    g = ((val >> 8) & 0xFF).astype(np.uint8)
    b = ((val >> 16) & 0xFF).astype(np.uint8)
    a = np.full_like(r, 255)
    bgra = np.stack([b, g, r, a], axis=-1)
    return bgra.tobytes()


def test_carla_rgb_and_depth_decoding_and_fusion() -> None:
    from gta5_autopilot.carla_bridge import decode_carla_depth_m, decode_carla_rgb
    from gta5_autopilot.config import focal_y_ratio_from_fov

    # Exact FOV=90 on 1280x720 -> f_px = 640 -> ratio = 640/720 = 0.88888...
    assert abs(focal_y_ratio_from_fov(90.0, 1280, 720) - (640.0 / 720.0)) < 1e-5

    bgra = np.zeros((360, 640, 4), dtype=np.uint8)
    bgra[:, :, 0] = 10
    bgra[:, :, 1] = 20
    bgra[:, :, 2] = 30
    bgra[:, :, 3] = 255
    bgr = decode_carla_rgb(bgra.tobytes(), 640, 360)
    assert bgr.shape == (360, 640, 3)
    assert tuple(bgr[0, 0]) == (10, 20, 30)

    # Encode exact metric depth: background=90m, vehicle box=14.5m
    depth_true = np.full((720, 1280), 90.0, dtype=np.float32)
    depth_true[340:470, 560:720] = 14.5
    depth_dec = decode_carla_depth_m(_encode_carla_depth_bgra(depth_true), 1280, 720)
    assert abs(float(depth_dec[400, 640]) - 14.5) < 0.01
    assert abs(float(depth_dec[10, 10]) - 90.0) < 0.01

    # Verify GTAPerceptionEngine fuses metric depth directly instead of pinhole heuristic
    cfg = AutopilotConfig(camera_mode="carla_front", camera_fov_deg=90.0, enable_lane_detection=False)
    engine = GTAPerceptionEngine(cfg, load_model=False)
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    pf = engine.process_detections(
        frame,
        [RawDetection(560, 340, 720, 470, class_id=2, class_name="car", confidence=0.92, track_id=1)],
        timestamp_s=1.0,
        depth_map_m=depth_dec,
    )
    assert len(pf.objects) == 1
    assert abs(pf.objects[0].distance_m - 14.5) < 0.05


def test_carla_frame_sync_and_chaos_control_adapter() -> None:
    from types import SimpleNamespace

    from gta5_autopilot.carla_bridge import ChaosControlAdapter, FrameSyncBuffer
    from gta5_autopilot.controller import DrivingCommand

    buf = FrameSyncBuffer()
    buf.push(SimpleNamespace(frame=9, payload="stale"))
    buf.push(SimpleNamespace(frame=10, payload="aligned"))
    got = buf.get_for_frame(10, timeout_s=0.5)
    assert got is not None and got.payload == "aligned"

    adapter = ChaosControlAdapter(target_speed_kmh=36.0, max_steer_rate=0.10)
    # Sudden full-right command must be slew-rate limited to <= 0.10 on first tick (Chaos stability)
    cmd_turn = DrivingCommand("CRUISE", throttle=0.6, brake=0.0, steering=1.0, handbrake=False, reason="test")
    out1 = adapter.adapt(cmd_turn, current_speed_mps=5.0)
    assert 0.0 < out1.steer <= 0.101
    assert out1.throttle > 0.0

    # Over speed limit -> throttle cuts to 0 and gentle braking applies
    cmd_straight = DrivingCommand("CRUISE", throttle=0.6, brake=0.0, steering=0.0, handbrake=False, reason="test")
    out_fast = adapter.adapt(cmd_straight, current_speed_mps=15.0)  # 54 km/h > 36 km/h target
    assert out_fast.throttle == 0.0
    assert out_fast.brake > 0.0

    # Emergency brake forces zero throttle, full brake, zero target speed
    cmd_aeb = DrivingCommand("EMERGENCY_BRAKE", throttle=0.0, brake=1.0, steering=0.0, handbrake=True, reason="aeb")
    out_aeb = adapter.adapt(cmd_aeb, current_speed_mps=10.0)
    assert out_aeb.throttle == 0.0
    assert out_aeb.brake == 1.0
    assert out_aeb.hand_brake is True
    assert out_aeb.target_speed_mps == 0.0


def test_carla_session_end_to_end_mock_and_cleanup() -> None:
    """Exercise CarlaAutopilotSession end-to-end with a lightweight CARLA 1.0 UE5 mock."""
    from types import SimpleNamespace

    from gta5_autopilot.carla_bridge import CarlaAutopilotSession, CarlaConfig

    class _FakeBP:
        def __init__(self, bp_id: str) -> None:
            self.id = bp_id
            self.attrs: dict[str, str] = {"role_name": "", "number_of_wheels": "4"}

        def has_attribute(self, name: str) -> bool:
            return name in self.attrs

        def get_attribute(self, name: str) -> str:
            return self.attrs[name]

        def set_attribute(self, name: str, value: str) -> None:
            self.attrs[name] = value

    class _FakeSensor:
        def __init__(self, kind: str) -> None:
            self.kind = kind
            self.cb = None
            self.stopped = False
            self.destroyed = False

        def listen(self, cb) -> None:
            self.cb = cb

        def stop(self) -> None:
            self.stopped = True

        def destroy(self) -> None:
            self.destroyed = True

    class _FakeVehicle:
        def __init__(self) -> None:
            self.controls: list = []
            self.ackermann_controls: list = []
            self.destroyed = False
            self.attributes = {"role_name": "hero"}

        def get_velocity(self):
            return SimpleNamespace(x=8.0, y=0.0, z=0.0)

        def get_transform(self):
            return SimpleNamespace(
                location=SimpleNamespace(x=10.0, y=20.0, z=0.5),
                rotation=SimpleNamespace(pitch=0.0, yaw=0.0, roll=0.0),
            )

        def apply_control(self, ctrl) -> None:
            self.controls.append(ctrl)

        def apply_ackermann_control(self, ctrl) -> None:
            self.ackermann_controls.append(ctrl)

        def set_autopilot(self, *_args) -> None:
            pass

        def destroy(self) -> None:
            self.destroyed = True

    sensors: list[_FakeSensor] = []
    spawned_vehicle = _FakeVehicle()
    settings_history: list[bool] = []
    spectator_tf: list = []

    class _FakeWorld:
        def __init__(self) -> None:
            self.sync = False
            self.delta = None
            self.frame = 100

        def get_settings(self):
            return SimpleNamespace(synchronous_mode=self.sync, fixed_delta_seconds=self.delta)

        def apply_settings(self, s) -> None:
            self.sync = s.synchronous_mode
            self.delta = s.fixed_delta_seconds
            settings_history.append(bool(self.sync))

        def get_actors(self):
            return SimpleNamespace(filter=lambda _pat: [])

        def get_blueprint_library(self):
            return SimpleNamespace(
                find=lambda name: _FakeBP(name),
                filter=lambda _pat: [_FakeBP("vehicle.tesla.model3")],
            )

        def get_map(self):
            return SimpleNamespace(get_spawn_points=lambda: [SimpleNamespace()])

        def spawn_actor(self, bp, _tf, attach_to=None):
            if bp.id.startswith("sensor."):
                s = _FakeSensor(bp.id)
                sensors.append(s)
                return s
            return spawned_vehicle

        def get_spectator(self):
            return SimpleNamespace(set_transform=lambda tf: spectator_tf.append(tf))

        def tick(self) -> int:
            self.frame += 1
            rgb_bytes = np.full((360, 640, 4), 120, dtype=np.uint8).tobytes()
            depth_grid = np.full((360, 640), 7.5, dtype=np.float32)  # 7.5m -> triggers AEB!
            depth_bytes = _encode_carla_depth_bgra(depth_grid)
            for s in sensors:
                if s.cb is None:
                    continue
                raw = rgb_bytes if "rgb" in s.kind else depth_bytes
                s.cb(
                    SimpleNamespace(frame=self.frame, width=640, height=360, raw_data=raw, timestamp=self.frame * 0.05)
                )
            return self.frame

    fake_world = _FakeWorld()
    fake_tm = SimpleNamespace(sync=False, set_synchronous_mode=lambda v: setattr(fake_tm, "sync", v))

    class _FakeClient:
        def __init__(self, host: str, port: int) -> None:
            self.host, self.port = host, port

        def set_timeout(self, _t: float) -> None:
            pass

        def get_client_version(self) -> str:
            return "1.0.0"

        def get_server_version(self) -> str:
            return "1.0.0"

        def get_world(self):
            return fake_world

        def get_trafficmanager(self, _p: int):
            return fake_tm

    fake_carla = SimpleNamespace(
        Client=_FakeClient,
        Location=lambda x=0.0, y=0.0, z=0.0: SimpleNamespace(x=x, y=y, z=z),
        Rotation=lambda pitch=0.0, yaw=0.0, roll=0.0: SimpleNamespace(pitch=pitch, yaw=yaw, roll=roll),
        Transform=lambda loc, rot=None: SimpleNamespace(location=loc, rotation=rot),
        VehicleControl=lambda **kw: SimpleNamespace(**kw),
        VehicleAckermannControl=lambda **kw: SimpleNamespace(**kw),
    )

    carla_cfg = CarlaConfig(
        image_width=640,
        image_height=360,
        fov=90.0,
        enable_depth_sensor=True,
        control_mode="ackermann",
    )
    ap_cfg = AutopilotConfig(enable_lane_detection=False)

    with CarlaAutopilotSession(carla_cfg, ap_cfg, carla_module=fake_carla, load_yolo=False) as session:
        assert session.version_info == ("1.0.0", "1.0.0")
        assert fake_world.sync is True
        assert fake_tm.sync is True
        res = session.step(
            raw_detections_override=[
                RawDetection(260, 170, 380, 270, class_id=2, class_name="car", confidence=0.95, track_id=1)
            ]
        )
        assert res is not None
        _bgr, pf, cmd, adapted, speed_kmh = res
        assert pf.camera_mode == "carla_front"
        assert abs(pf.objects[0].distance_m - 7.5) < 0.05
        assert cmd.action == "EMERGENCY_BRAKE"
        assert adapted.target_speed_mps == 0.0
        assert abs(speed_kmh - 28.8) < 0.1
        assert len(spawned_vehicle.ackermann_controls) == 1
        assert len(spectator_tf) == 1

    # Guaranteed cleanup: sensors stopped & destroyed, vehicle destroyed, sync mode restored to False
    assert fake_world.sync is False
    assert spawned_vehicle.destroyed is True
    assert len(sensors) == 2 and all(s.stopped and s.destroyed for s in sensors)
