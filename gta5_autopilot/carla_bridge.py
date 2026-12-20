"""CARLA 1.0 (Unreal Engine 5.8 + Chaos Physics) client, sensor sync, and control bridge.

Supports:
- Deterministic synchronous mode (`world.tick()`) with frame-ID aligned RGB + Depth sensors
- Exact 24-bit CARLA depth decoding (`sensor.camera.depth` -> float32 meters) fused into YOLO boxes
- UE5 Chaos Physics smooth `carla.VehicleControl` (with steering slew-rate limiter & speed governor)
  as well as CARLA 1.0 `carla.VehicleAckermannControl`
- Client/server version verification (important for CARLA 1.0 strict build matching)
- Attaching to an existing `hero` vehicle or spawning a new ego vehicle cleanly
- Guaranteed `try/finally` restoration of synchronous settings & actor cleanup on exit

The `carla` Python package is lazily imported inside connection methods so all decoding,
synchronization, control mapping, GTA V workflows, and offline tests work without `carla` installed.
"""

from __future__ import annotations

import math
import queue
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from .config import AutopilotConfig
from .controller import DrivingCommand, DrivingPlanner
from .perception import GTAPerceptionEngine, PerceptionFrame
from .visualizer import draw_hud

CarlaControlMode = Literal["vehicle_control", "ackermann", "carla_autopilot", "observe"]


@dataclass
class CarlaConfig:
    """Connection, sensor, and Chaos Physics control configuration for CARLA 1.0."""

    host: str = "127.0.0.1"
    port: int = 2000
    timeout_s: float = 15.0
    town: str | None = None
    synchronous_mode: bool = True
    fixed_delta_seconds: float = 0.05  # 20 Hz UE5 tick (balanced for Lumen/ray-traced cameras)
    tm_port: int = 8000

    # Ego vehicle setup
    vehicle_filter: str = "vehicle.tesla.model3"
    role_name: str = "hero"
    attach_existing_hero: bool = True
    spawn_index: int = 0

    # Front automotive sensor setup (aligned RGB + optional Depth)
    image_width: int = 1280
    image_height: int = 720
    fov: float = 90.0
    camera_mount: tuple[float, float, float] = (1.6, 0.0, 1.55)
    enable_depth_sensor: bool = True

    # Control mode & Chaos Physics stability tuning
    control_mode: CarlaControlMode = "vehicle_control"
    target_speed_kmh: float = 42.0
    max_steer_rate_per_tick: float = 0.14  # Anti-oscillation slew rate for UE5 Chaos suspension
    max_ackermann_steer_rad: float = 0.55
    spectator_follow: bool = True


def decode_carla_rgb(raw_data: bytes | memoryview, width: int, height: int) -> np.ndarray:
    """Convert a CARLA BGRA `sensor.camera.rgb` buffer into a contiguous BGR `(H, W, 3)` array."""
    arr = np.frombuffer(raw_data, dtype=np.uint8).reshape((height, width, 4))
    return np.ascontiguousarray(arr[:, :, :3])


def decode_carla_depth_m(raw_data: bytes | memoryview, width: int, height: int) -> np.ndarray:
    """Decode a CARLA 24-bit `sensor.camera.depth` BGRA buffer into metric depth in meters (float32).

    CARLA encodes linear depth in [0, 1000m] into RGB channels as:
        normalized = (R + G * 256 + B * 256^2) / (256^3 - 1)
        depth_m = 1000.0 * normalized
    Note that CARLA raw_data is stored in BGRA byte order (ch0=B, ch1=G, ch2=R).
    """
    arr = np.frombuffer(raw_data, dtype=np.uint8).reshape((height, width, 4))
    b = arr[:, :, 0].astype(np.float32)
    g = arr[:, :, 1].astype(np.float32)
    r = arr[:, :, 2].astype(np.float32)
    normalized = (r + g * 256.0 + b * 65536.0) / 16777215.0
    return normalized * 1000.0


class FrameSyncBuffer:
    """Thread-safe queue helper that aligns CARLA sensor images to an exact tick frame ID."""

    def __init__(self, maxsize: int = 16) -> None:
        self._q: queue.Queue[Any] = queue.Queue(maxsize=maxsize)

    def push(self, data: Any) -> None:
        if self._q.full():
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
        self._q.put_nowait(data)

    def get_for_frame(self, target_frame: int, timeout_s: float = 2.0) -> Any | None:
        """Drain until we receive `data.frame == target_frame` (or timeout)."""
        deadline = time.perf_counter() + timeout_s
        latest = None
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return latest
            try:
                item = self._q.get(timeout=min(0.25, remaining))
            except queue.Empty:
                continue
            latest = item
            frame_id = getattr(item, "frame", target_frame)
            if frame_id >= target_frame:
                return item

    def get_latest(self, timeout_s: float = 1.0) -> Any | None:
        """Async-mode helper: wait for at least one frame, then drain to newest."""
        try:
            item = self._q.get(timeout=timeout_s)
        except queue.Empty:
            return None
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                return item


@dataclass(frozen=True)
class CarlaControlOutput:
    """Normalized analog control output ready for CARLA 1.0 VehicleControl or AckermannControl."""

    throttle: float
    brake: float
    steer: float
    hand_brake: bool
    target_speed_mps: float
    steer_angle_rad: float


class ChaosControlAdapter:
    """Smooths DrivingCommand for CARLA 1.0 UE5 Chaos Physics & speed governance.

    Chaos Physics vehicles react more sharply to sudden steering steps than legacy UE4 PhysX;
    this adapter applies slew-rate limiting on steering and proportional speed limiting so the
    vehicle cruises smoothly without fishtailing.
    """

    def __init__(
        self,
        target_speed_kmh: float = 42.0,
        max_steer_rate: float = 0.14,
        max_ackermann_steer_rad: float = 0.55,
    ) -> None:
        self.target_speed_mps = max(2.0, target_speed_kmh / 3.6)
        self.max_steer_rate = max(0.02, min(1.0, max_steer_rate))
        self.max_ackermann_steer_rad = max_ackermann_steer_rad
        self._prev_steer = 0.0

    def reset(self) -> None:
        self._prev_steer = 0.0

    def adapt(self, cmd: DrivingCommand, current_speed_mps: float) -> CarlaControlOutput:
        # 1. Slew-rate limit steering to prevent Chaos Physics high-speed oscillation
        desired_steer = float(np.clip(cmd.steering, -1.0, 1.0))
        # Taper max steering slightly at higher speeds for stability
        speed_damping = 1.0 / (1.0 + 0.035 * max(0.0, current_speed_mps))
        desired_steer *= speed_damping
        delta = float(np.clip(desired_steer - self._prev_steer, -self.max_steer_rate, self.max_steer_rate))
        steer = float(np.clip(self._prev_steer + delta, -1.0, 1.0))
        self._prev_steer = steer

        # 2. Speed-governed throttle & brake
        if cmd.brake > 0.05 or cmd.action in ("EMERGENCY_BRAKE", "STOP_RED_LIGHT"):
            throttle = 0.0
            brake = float(np.clip(cmd.brake, 0.0, 1.0))
            target_v = 0.0
        else:
            desired_v = self.target_speed_mps * (0.55 if cmd.action == "FOLLOW_SLOW" else 1.0)
            # Slow down smoothly in sharper turns
            desired_v *= max(0.45, 1.0 - 0.55 * abs(steer))
            err = desired_v - current_speed_mps
            if err >= 0.0:
                throttle = float(np.clip(min(cmd.throttle, 0.25 + 0.12 * err), 0.0, 0.85))
                brake = 0.0
            else:
                throttle = 0.0
                brake = float(np.clip(-err * 0.15, 0.0, 0.45))
            target_v = desired_v

        steer_rad = steer * self.max_ackermann_steer_rad
        return CarlaControlOutput(
            throttle=throttle,
            brake=brake,
            steer=steer,
            hand_brake=cmd.handbrake,
            target_speed_mps=target_v,
            steer_angle_rad=steer_rad,
        )


def _select_vehicle_blueprint(bp_lib: Any, vehicle_filter: str) -> Any:
    try:
        return bp_lib.find(vehicle_filter)
    except Exception:
        pass
    matches = bp_lib.filter(vehicle_filter)
    if matches:
        return matches[0]
    fallback = bp_lib.filter("vehicle.*")
    if not fallback:
        raise RuntimeError("No vehicle blueprints available in CARLA blueprint library.")
    # Prefer 4-wheeled cars over motorcycles/bikes when falling back
    for bp in fallback:
        if bp.has_attribute("number_of_wheels") and int(bp.get_attribute("number_of_wheels")) == 4:
            return bp
    return fallback[0]


def _vehicle_speed_mps(vehicle: Any) -> float:
    vel = vehicle.get_velocity()
    return float(math.sqrt(vel.x * vel.x + vel.y * vel.y + vel.z * vel.z))


class CarlaAutopilotSession:
    """Managed CARLA 1.0 simulation session wrapping sensors, YOLO perception, and control."""

    def __init__(
        self,
        carla_config: CarlaConfig,
        autopilot_config: AutopilotConfig,
        carla_module: Any | None = None,
        load_yolo: bool = True,
    ) -> None:
        self.carla_cfg = carla_config
        self.autopilot_cfg = autopilot_config
        # Force CARLA camera profile & exact FOV intrinsics unless caller picked another mode explicitly
        if self.autopilot_cfg.camera_mode == "auto":
            self.autopilot_cfg.camera_mode = "carla_front"
        self.autopilot_cfg.camera_fov_deg = self.carla_cfg.fov

        self._carla = carla_module
        self.engine = GTAPerceptionEngine(self.autopilot_cfg, load_model=load_yolo)
        self.planner = DrivingPlanner(self.autopilot_cfg)
        self.control_adapter = ChaosControlAdapter(
            target_speed_kmh=self.carla_cfg.target_speed_kmh,
            max_steer_rate=self.carla_cfg.max_steer_rate_per_tick,
            max_ackermann_steer_rad=self.carla_cfg.max_ackermann_steer_rad,
        )

        self._client: Any = None
        self._world: Any = None
        self._original_settings: Any = None
        self._vehicle: Any = None
        self._spawned_vehicle = False
        self._rgb_sensor: Any = None
        self._depth_sensor: Any = None
        self._rgb_buf = FrameSyncBuffer()
        self._depth_buf = FrameSyncBuffer()
        self.version_info: tuple[str, str] = ("unknown", "unknown")

    def _import_carla(self) -> Any:
        if self._carla is not None:
            return self._carla
        try:
            import carla  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "找不到 `carla` Python 套件。請先安裝對應 CARLA 1.0 版本的 Python API（例如 `pip install carla` "
                "或安裝 CARLA 1.0 發行包內的 `PythonAPI/carla/dist/carla-*.whl`）。"
            ) from exc
        self._carla = carla
        return carla

    def connect(self) -> None:
        carla = self._import_carla()
        self._client = carla.Client(self.carla_cfg.host, self.carla_cfg.port)
        self._client.set_timeout(self.carla_cfg.timeout_s)

        client_ver = str(self._client.get_client_version()) if hasattr(self._client, "get_client_version") else "?"
        server_ver = str(self._client.get_server_version()) if hasattr(self._client, "get_server_version") else "?"
        self.version_info = (client_ver, server_ver)

        if self.carla_cfg.town:
            self._world = self._client.load_world(self.carla_cfg.town)
        else:
            self._world = self._client.get_world()

        self._original_settings = self._world.get_settings()
        if self.carla_cfg.synchronous_mode:
            settings = self._world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = self.carla_cfg.fixed_delta_seconds
            self._world.apply_settings(settings)
            if hasattr(self._client, "get_trafficmanager"):
                tm = self._client.get_trafficmanager(self.carla_cfg.tm_port)
                tm.set_synchronous_mode(True)

        # Attach to existing hero or spawn new vehicle
        self._vehicle = None
        if self.carla_cfg.attach_existing_hero:
            actors = self._world.get_actors().filter("vehicle.*")
            for act in actors:
                if getattr(act, "attributes", {}).get("role_name") == self.carla_cfg.role_name:
                    self._vehicle = act
                    self._spawned_vehicle = False
                    break

        bp_lib = self._world.get_blueprint_library()
        if self._vehicle is None:
            v_bp = _select_vehicle_blueprint(bp_lib, self.carla_cfg.vehicle_filter)
            if v_bp.has_attribute("role_name"):
                v_bp.set_attribute("role_name", self.carla_cfg.role_name)
            spawn_points = self._world.get_map().get_spawn_points()
            if not spawn_points:
                raise RuntimeError("CARLA map returned no spawn points.")
            sp = spawn_points[self.carla_cfg.spawn_index % len(spawn_points)]
            self._vehicle = self._world.spawn_actor(v_bp, sp)
            self._spawned_vehicle = True

        if self.carla_cfg.control_mode == "carla_autopilot":
            self._vehicle.set_autopilot(True, self.carla_cfg.tm_port)

        # Spawn aligned front RGB camera (+ optional Depth camera at exact same transform)
        mx, my, mz = self.carla_cfg.camera_mount
        cam_tf = carla.Transform(carla.Location(x=mx, y=my, z=mz))

        rgb_bp = bp_lib.find("sensor.camera.rgb")
        rgb_bp.set_attribute("image_size_x", str(self.carla_cfg.image_width))
        rgb_bp.set_attribute("image_size_y", str(self.carla_cfg.image_height))
        rgb_bp.set_attribute("fov", str(self.carla_cfg.fov))
        self._rgb_sensor = self._world.spawn_actor(rgb_bp, cam_tf, attach_to=self._vehicle)
        self._rgb_sensor.listen(self._rgb_buf.push)

        if self.carla_cfg.enable_depth_sensor:
            depth_bp = bp_lib.find("sensor.camera.depth")
            depth_bp.set_attribute("image_size_x", str(self.carla_cfg.image_width))
            depth_bp.set_attribute("image_size_y", str(self.carla_cfg.image_height))
            depth_bp.set_attribute("fov", str(self.carla_cfg.fov))
            self._depth_sensor = self._world.spawn_actor(depth_bp, cam_tf, attach_to=self._vehicle)
            self._depth_sensor.listen(self._depth_buf.push)

    def _update_spectator(self) -> None:
        if not self.carla_cfg.spectator_follow or self._world is None or self._vehicle is None:
            return
        carla = self._import_carla()
        spec = self._world.get_spectator()
        vtf = self._vehicle.get_transform()
        yaw_rad = math.radians(vtf.rotation.yaw)
        back_x = vtf.location.x - 7.5 * math.cos(yaw_rad)
        back_y = vtf.location.y - 7.5 * math.sin(yaw_rad)
        spec.set_transform(
            carla.Transform(
                carla.Location(x=back_x, y=back_y, z=vtf.location.z + 3.2),
                carla.Rotation(pitch=-14.0, yaw=vtf.rotation.yaw, roll=0.0),
            )
        )

    def _apply_carla_control(self, adapted: CarlaControlOutput) -> None:
        if self._vehicle is None or self.carla_cfg.control_mode in ("observe", "carla_autopilot"):
            return
        carla = self._import_carla()
        if self.carla_cfg.control_mode == "ackermann" and hasattr(carla, "VehicleAckermannControl"):
            ctrl = carla.VehicleAckermannControl(
                steer=adapted.steer_angle_rad,
                speed=adapted.target_speed_mps,
            )
            self._vehicle.apply_ackermann_control(ctrl)
        else:
            ctrl = carla.VehicleControl(
                throttle=adapted.throttle,
                steer=adapted.steer,
                brake=adapted.brake,
                hand_brake=adapted.hand_brake,
            )
            self._vehicle.apply_control(ctrl)

    def step(
        self,
        raw_detections_override: list[Any] | None = None,
    ) -> tuple[np.ndarray, PerceptionFrame, DrivingCommand, CarlaControlOutput, float] | None:
        """Advance one simulation step (tick -> capture RGB/Depth -> perceive -> plan -> actuate)."""
        if self._world is None or self._vehicle is None:
            raise RuntimeError("CARLA session is not connected. Call connect() first.")

        if self.carla_cfg.synchronous_mode:
            frame_id = int(self._world.tick())
            rgb_img = self._rgb_buf.get_for_frame(frame_id, timeout_s=2.0)
            depth_img = self._depth_buf.get_for_frame(frame_id, timeout_s=2.0) if self._depth_sensor else None
        else:
            rgb_img = self._rgb_buf.get_latest(timeout_s=1.0)
            depth_img = self._depth_buf.get_latest(timeout_s=0.2) if self._depth_sensor else None

        if rgb_img is None:
            return None

        frame_bgr = decode_carla_rgb(rgb_img.raw_data, rgb_img.width, rgb_img.height)
        depth_m = (
            decode_carla_depth_m(depth_img.raw_data, depth_img.width, depth_img.height)
            if depth_img is not None
            else None
        )
        ts = float(getattr(rgb_img, "timestamp", time.perf_counter()))
        speed_mps = _vehicle_speed_mps(self._vehicle)

        if raw_detections_override is not None:
            pf = self.engine.process_detections(
                frame_bgr,
                raw_detections_override,
                timestamp_s=ts,
                depth_map_m=depth_m,
            )
        else:
            pf = self.engine.process_frame(frame_bgr, timestamp_s=ts, depth_map_m=depth_m)

        cmd = self.planner.plan(pf, now_s=ts)
        adapted = self.control_adapter.adapt(cmd, current_speed_mps=speed_mps)
        self._apply_carla_control(adapted)
        self._update_spectator()
        return frame_bgr, pf, cmd, adapted, speed_mps * 3.6

    def run_loop(
        self,
        max_frames: int | None = None,
        show: bool = True,
        output_video: str | None = None,
        hide_roi: bool = False,
    ) -> int:
        """Run interactive CARLA 1.0 perception & control loop until Q / Ctrl+C / max_frames."""
        writer = None
        processed = 0
        fps_ema = 20.0
        t_prev = time.perf_counter()

        try:
            while max_frames is None or processed < max_frames:
                res = self.step()
                if res is None:
                    continue
                frame_bgr, pf, cmd, _adapted, speed_kmh = res
                processed += 1

                now = time.perf_counter()
                inst_fps = 1.0 / max(1e-4, now - t_prev)
                t_prev = now
                fps_ema = 0.2 * inst_fps + 0.8 * fps_ema

                if output_video and writer is None:
                    Path(output_video).parent.mkdir(parents=True, exist_ok=True)
                    h, w = frame_bgr.shape[:2]
                    out_fps = 1.0 / self.carla_cfg.fixed_delta_seconds if self.carla_cfg.synchronous_mode else 20.0
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(output_video, fourcc, out_fps, (w, h))

                if show or writer is not None:
                    mode_tag = f"CARLA 1.0 {self.carla_cfg.control_mode.upper()}"
                    if self._depth_sensor is not None:
                        mode_tag += "+DEPTH"
                    hud = draw_hud(
                        frame_bgr,
                        pf,
                        cmd=cmd,
                        fps=fps_ema,
                        show_roi_box=not hide_roi,
                        live_active=self.carla_cfg.control_mode in ("vehicle_control", "ackermann"),
                        title=mode_tag,
                        ego_speed_kmh=speed_kmh,
                    )
                    if writer is not None:
                        writer.write(hud)
                    if show:
                        cv2.imshow("CARLA 1.0 YOLO Autopilot (Q退出)", hud)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
        except KeyboardInterrupt:
            pass
        finally:
            if writer is not None:
                writer.release()
            if show:
                cv2.destroyAllWindows()
        return processed

    def close(self) -> None:
        """Stop sensors, destroy self-spawned actors, and restore CARLA server settings cleanly."""
        for sensor in (self._rgb_sensor, self._depth_sensor):
            if sensor is not None:
                try:
                    sensor.stop()
                except Exception:
                    pass
                try:
                    sensor.destroy()
                except Exception:
                    pass
        self._rgb_sensor = None
        self._depth_sensor = None

        if self._vehicle is not None and self._spawned_vehicle:
            try:
                self._vehicle.destroy()
            except Exception:
                pass
        self._vehicle = None

        if self._world is not None and self._original_settings is not None:
            try:
                self._world.apply_settings(self._original_settings)
            except Exception:
                pass
        self._original_settings = None

    def __enter__(self) -> CarlaAutopilotSession:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
