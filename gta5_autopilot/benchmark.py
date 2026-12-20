"""Baseline vs Optimized GTA V YOLO perception benchmark & side-by-side exporter."""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .capture import VideoSource
from .config import AutopilotConfig, DRIVING_CLASS_IDS
from .controller import DrivingPlanner
from .perception import GTAPerceptionEngine
from .visualizer import draw_hud


@dataclass
class ClipBenchmarkResult:
    clip_name: str
    camera_mode: str
    sampled_frames: int
    # Baseline vanilla YOLO metrics
    baseline_fps: float
    baseline_total_boxes: int
    baseline_nondriving_fp: int
    baseline_ego_or_cockpit_fp: int
    baseline_motorcycle_hits: int
    baseline_traffic_light_hits: int
    # Optimized GTA V Autopilot metrics
    optimized_fps: float
    optimized_infer_ms: float
    optimized_total_boxes: int
    optimized_rejected_total: int
    optimized_rejected_ego: int
    optimized_rejected_fullscreen: int
    optimized_rejected_wall: int
    optimized_motorcycle_hits: int
    optimized_traffic_light_hits: int
    optimized_red_light_frames: int
    optimized_green_light_frames: int
    optimized_lane_detected_pct: float
    optimized_aeb_frames: int
    comparison_images: list[str]


def _make_side_by_side(left_bgr: np.ndarray, right_bgr: np.ndarray, title_left: str, title_right: str) -> np.ndarray:
    h, w = left_bgr.shape[:2]
    tw = min(640, w)
    th = int(round(h * (tw / float(w))))
    l_img = cv2.resize(left_bgr, (tw, th), interpolation=cv2.INTER_AREA)
    r_img = cv2.resize(right_bgr, (tw, th), interpolation=cv2.INTER_AREA)

    banner_h = 34
    combined = np.zeros((th + banner_h, tw * 2 + 4, 3), dtype=np.uint8)
    combined[:, :] = (20, 22, 28)
    combined[banner_h : banner_h + th, 0:tw] = l_img
    combined[banner_h : banner_h + th, tw + 4 : tw * 2 + 4] = r_img

    cv2.putText(combined, title_left, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (110, 140, 255), 2, cv2.LINE_AA)
    cv2.putText(
        combined,
        title_right,
        (tw + 16, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (95, 240, 140),
        2,
        cv2.LINE_AA,
    )
    return combined


def benchmark_video(
    video_path: str,
    config: AutopilotConfig,
    output_dir: str,
    step: int = 3,
    max_frames: int = 180,
    save_annotated_video: bool = False,
) -> ClipBenchmarkResult:
    """Compare vanilla YOLO vs optimized GTAPerceptionEngine on a single GTA V video."""
    from ultralytics import YOLO

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    clip_name = Path(video_path).stem

    # 1. Optimized engine
    engine = GTAPerceptionEngine(config=config, load_model=True)
    planner = DrivingPlanner(config=config)
    device = getattr(engine, "_torch_device", engine.device_info.device)

    # 2. Vanilla baseline YOLO (full frame, all 80 COCO classes, conf=0.25, no GTA V ROI/filters)
    baseline_model = YOLO(config.model_path)
    baseline_model.to(device)

    # Collect sampled frames in memory (<= 180 frames at 720p is light & guarantees identical inputs)
    frames: list[tuple[int, float, np.ndarray]] = []
    with VideoSource(video_path, step=step, max_frames=max_frames) as src:
        src_fps = src.fps
        for fidx, ts, frame in src:
            frames.append((fidx, ts, frame))

    if not frames:
        raise ValueError(f"No frames read from {video_path}")

    # Warmup GPU + CUDA torchvision NMS on a real frame (all-black dummy skips NMS kernel compile!)
    warmup_frame = frames[0][2]
    baseline_model.predict(warmup_frame, imgsz=config.imgsz, device=device, verbose=False)
    engine._model.predict(warmup_frame, imgsz=config.imgsz, device=device, verbose=False)

    n = len(frames)
    snap_indices = {int(n * 0.25), int(n * 0.50), int(n * 0.75)}
    driving_set = set(DRIVING_CLASS_IDS)

    # --- Pass A: Baseline Vanilla YOLO ---
    base_total = 0
    base_nondriving = 0
    base_ego_cockpit = 0
    base_moto = 0
    base_tl = 0
    base_snaps: dict[int, np.ndarray] = {}

    t0 = time.perf_counter()
    for i, (_fidx, _ts, frame) in enumerate(frames):
        h, w = frame.shape[:2]
        res = baseline_model.predict(frame, imgsz=config.imgsz, conf=0.25, device=device, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy_arr = res.boxes.xyxy.cpu().numpy()
            cls_arr = res.boxes.cls.cpu().numpy()
            for j in range(len(xyxy_arr)):
                cid = int(cls_arr[j])
                base_total += 1
                if cid not in driving_set:
                    base_nondriving += 1
                if cid == 3:
                    base_moto += 1
                elif cid == 9:
                    base_tl += 1
                x1, y1, x2, y2 = xyxy_arr[j].tolist()
                area_r = ((x2 - x1) * (y2 - y1)) / float(w * h)
                ncx = 0.5 * (x1 + x2) / w
                ny2 = y2 / h
                # Count ego-car / full-screen cockpit / steering-wheel hands FPs
                if cid in (2, 5, 7) and (area_r > 0.42 or (0.30 < ncx < 0.70 and ny2 > 0.85 and (x2 - x1) / w > 0.16)):
                    base_ego_cockpit += 1
                elif cid == 0 and y1 / h > 0.62 and ny2 > 0.92:
                    base_ego_cockpit += 1
        if i in snap_indices:
            base_snaps[i] = res.plot()
    base_dt = max(1e-6, time.perf_counter() - t0)
    base_fps = n / base_dt

    # --- Pass B: Optimized GTA V Autopilot ---
    engine.reset_temporal_state()
    planner.reset()

    opt_total = 0
    opt_rej_total = 0
    opt_rej_ego = 0
    opt_rej_full = 0
    opt_rej_wall = 0
    opt_moto = 0
    opt_tl = 0
    opt_red_frames = 0
    opt_green_frames = 0
    opt_lane_frames = 0
    opt_aeb_frames = 0
    infer_ms_sum = 0.0
    cam_mode_seen = "unknown"
    comparison_images: list[str] = []

    writer = None
    if save_annotated_video:
        h0, w0 = frames[0][2].shape[:2]
        out_vid = str(out_path / f"{clip_name}_optimized.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_vid, fourcc, max(10.0, src_fps / step), (w0, h0))

    t1 = time.perf_counter()
    for i, (fidx, ts, frame) in enumerate(frames):
        pf = engine.process_frame(frame, timestamp_s=ts)
        cmd = planner.plan(pf, now_s=ts)
        cam_mode_seen = pf.camera_mode
        infer_ms_sum += pf.inference_ms
        opt_total += len(pf.objects)
        fs = pf.filter_stats
        opt_rej_ego += fs.rejected_ego_car
        opt_rej_full += fs.rejected_fullscreen
        opt_rej_wall += fs.rejected_roadside_wall
        opt_rej_total += (
            fs.rejected_ego_car
            + fs.rejected_fullscreen
            + fs.rejected_hud
            + fs.rejected_class_conf
            + fs.rejected_roadside_wall
        )
        for obj in pf.objects:
            if obj.class_id == 3:
                opt_moto += 1
            elif obj.class_id == 9:
                opt_tl += 1
        if pf.traffic_light_state == "RED":
            opt_red_frames += 1
        elif pf.traffic_light_state == "GREEN":
            opt_green_frames += 1
        if pf.lane.confidence > 0.0:
            opt_lane_frames += 1
        if cmd.action == "EMERGENCY_BRAKE":
            opt_aeb_frames += 1

        if i in snap_indices or writer is not None:
            hud = draw_hud(frame, pf, cmd=cmd, show_roi_box=True, live_active=False)
            if writer is not None:
                writer.write(hud)
            if i in snap_indices and i in base_snaps:
                cmp_img = _make_side_by_side(
                    base_snaps[i],
                    hud,
                    f"Baseline Vanilla YOLO ({Path(config.model_path).stem})",
                    f"Optimized GTA V Autopilot [{cam_mode_seen}]",
                )
                cmp_file = str(out_path / f"{clip_name}_compare_f{fidx}.jpg")
                cv2.imwrite(cmp_file, cmp_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                comparison_images.append(cmp_file)

    opt_dt = max(1e-6, time.perf_counter() - t1)
    opt_fps = n / opt_dt
    if writer is not None:
        writer.release()

    return ClipBenchmarkResult(
        clip_name=clip_name,
        camera_mode=cam_mode_seen,
        sampled_frames=n,
        baseline_fps=round(base_fps, 1),
        baseline_total_boxes=base_total,
        baseline_nondriving_fp=base_nondriving,
        baseline_ego_or_cockpit_fp=base_ego_cockpit,
        baseline_motorcycle_hits=base_moto,
        baseline_traffic_light_hits=base_tl,
        optimized_fps=round(opt_fps, 1),
        optimized_infer_ms=round(infer_ms_sum / n, 2),
        optimized_total_boxes=opt_total,
        optimized_rejected_total=opt_rej_total,
        optimized_rejected_ego=opt_rej_ego,
        optimized_rejected_fullscreen=opt_rej_full,
        optimized_rejected_wall=opt_rej_wall,
        optimized_motorcycle_hits=opt_moto,
        optimized_traffic_light_hits=opt_tl,
        optimized_red_light_frames=opt_red_frames,
        optimized_green_light_frames=opt_green_frames,
        optimized_lane_detected_pct=round(100.0 * opt_lane_frames / n, 1),
        optimized_aeb_frames=opt_aeb_frames,
        comparison_images=comparison_images,
    )


def run_benchmark_suite(
    video_paths: list[str],
    config: AutopilotConfig,
    output_dir: str,
    step: int = 3,
    max_frames: int = 180,
    save_annotated_video: bool = False,
) -> list[ClipBenchmarkResult]:
    """Run benchmark across multiple GTA V driving clips and save JSON summary."""
    results: list[ClipBenchmarkResult] = []
    for vp in video_paths:
        res = benchmark_video(
            video_path=vp,
            config=config,
            output_dir=output_dir,
            step=step,
            max_frames=max_frames,
            save_annotated_video=save_annotated_video,
        )
        results.append(res)

    summary_path = os.path.join(output_dir, "benchmark_summary.json")
    with open(summary_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump([asdict(r) for r in results], f, ensure_ascii=False, indent=2)
    return results


def summarize_class_counts(engine: GTAPerceptionEngine, video_path: str, step: int = 5) -> dict[str, int]:
    """Helper to inspect class distribution on a clip."""
    counts: Counter[str] = Counter()
    with VideoSource(video_path, step=step) as src:
        for _fidx, ts, frame in src:
            pf = engine.process_frame(frame, timestamp_s=ts)
            for obj in pf.objects:
                counts[obj.class_name] += 1
    return dict(counts.most_common())
