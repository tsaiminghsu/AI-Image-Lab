"""Command-line interface for GTA V YOLO Autonomous Driving Perception & Control."""

from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

import cv2

from .benchmark import run_benchmark_suite
from .capture import ScreenCapture, VideoSource, WindowRegion
from .carla_bridge import CarlaAutopilotSession, CarlaConfig
from .colab_train import write_colab_training_notebook
from .config import AutopilotConfig
from .controller import DirectInputActuator, DrivingPlanner, VK_F8, VK_F9, is_hotkey_pressed
from .dataset import (
    SUPPORTED_FORMATS,
    auto_label_sources,
    convert_dataset,
    detect_format,
    load_dataset,
    merge_datasets,
    package_for_colab,
    validate_dataset,
)
from .perception import GTAPerceptionEngine
from .visualizer import draw_hud


def _build_config(args: argparse.Namespace) -> AutopilotConfig:
    return AutopilotConfig(
        model_path=args.model,
        camera_mode=args.camera,
        device=args.device,
        imgsz=args.imgsz,
        use_tracking=not args.no_track,
        enable_low_light_enhance=not args.no_low_light,
        enable_lane_detection=not args.no_lane,
        dry_run=not getattr(args, "live_control", False),
    )


def cmd_video(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    engine = GTAPerceptionEngine(cfg, load_model=True)
    planner = DrivingPlanner(cfg)
    print(f"[裝置] {engine.device_info.device} ({engine.device_info.name}) - {engine.device_info.reason}")

    out_writer = None
    t_prev = time.perf_counter()
    fps_ema = 30.0
    processed = 0

    with VideoSource(args.input, step=args.step, max_frames=args.max_frames) as src:
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_writer = cv2.VideoWriter(args.output, fourcc, max(10.0, src.fps / args.step), (src.width, src.height))

        for _fidx, ts, frame in src:
            pf = engine.process_frame(frame, timestamp_s=ts)
            cmd = planner.plan(pf, now_s=ts)
            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-4, now - t_prev)
            t_prev = now
            fps_ema = 0.2 * inst_fps + 0.8 * fps_ema
            processed += 1

            hud = draw_hud(frame, pf, cmd=cmd, fps=fps_ema, show_roi_box=not args.hide_roi, live_active=False)
            if out_writer is not None:
                out_writer.write(hud)
            if args.show:
                cv2.imshow("GTA V YOLO Autopilot", hud)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    if out_writer is not None:
        out_writer.release()
    if args.show:
        cv2.destroyAllWindows()

    print(f"[完成] 共處理 {processed} 幀，平均速度約 {fps_ema:.1f} FPS")
    if args.output:
        print(f"[輸出] {args.output}")
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    engine = GTAPerceptionEngine(cfg, load_model=True)
    planner = DrivingPlanner(cfg)

    region = None
    if args.region:
        parts = [int(p.strip()) for p in args.region.split(",")]
        if len(parts) != 4:
            print("[錯誤] --region 格式必須為 left,top,width,height", file=sys.stderr)
            return 2
        region = WindowRegion(parts[0], parts[1], parts[2], parts[3], "custom")

    print(f"[裝置] {engine.device_info.device} ({engine.device_info.name}) - {engine.device_info.reason}")
    print("[快捷鍵] F8：暫停／啟用鍵盤接管 | F9：緊急停止並退出 | 預覽視窗按 Q：退出")

    active_control = bool(args.live_control)
    f8_was_down = False
    fps_ema = 30.0
    t_prev = time.perf_counter()

    with (
        ScreenCapture(region=region, window_title=args.window_title, target_fps=args.target_fps) as cap,
        DirectInputActuator(dry_run=not active_control) as actuator,
    ):
        print(f"[擷取] 後端：{cap.backend} | 目標視窗：{cap.region.title if cap.region else '主螢幕全畫面'}")
        print(f"[控制模式] {'即時鍵盤控制 (LIVE)' if active_control else '僅視覺辨識觀察 (DRY-RUN)'}")

        while True:
            if is_hotkey_pressed(VK_F9):
                print("\n[F9] 緊急停止，已釋放所有按鍵。")
                actuator.release_all()
                break

            f8_now = is_hotkey_pressed(VK_F8)
            if f8_now and not f8_was_down:
                active_control = not active_control
                actuator.dry_run = not active_control
                if not active_control:
                    actuator.release_all()
                print(f"[F8] 控制狀態切換為：{'LIVE 接管中' if active_control else 'DRY-RUN 暫停中'}")
            f8_was_down = f8_now

            frame = cap.grab()
            if frame is None:
                time.sleep(0.005)
                continue

            now = time.perf_counter()
            pf = engine.process_frame(frame, timestamp_s=now)
            cmd = planner.plan(pf, now_s=now)

            if active_control:
                actuator.apply(cmd)

            inst_fps = 1.0 / max(1e-4, now - t_prev)
            t_prev = now
            fps_ema = 0.2 * inst_fps + 0.8 * fps_ema

            if not args.headless:
                hud = draw_hud(
                    frame,
                    pf,
                    cmd=cmd,
                    fps=fps_ema,
                    show_roi_box=not args.hide_roi,
                    live_active=active_control,
                )
                cv2.imshow("GTA V YOLO Autopilot (Q退出 / F8切換控制 / F9急停)", hud)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    if not args.headless:
        cv2.destroyAllWindows()
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    paths: list[str] = []
    for item in args.inputs:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(str(f) for f in p.glob("*.mp4")))
        elif p.is_file():
            paths.append(str(p))
        else:
            paths.extend(sorted(m for m in glob.glob(item) if Path(m).is_file()))

    if not paths:
        print("[錯誤] 找不到任何測試影片。", file=sys.stderr)
        return 2

    results = run_benchmark_suite(
        video_paths=paths,
        config=cfg,
        output_dir=args.output_dir,
        step=args.step,
        max_frames=args.max_frames,
        save_annotated_video=args.save_video,
    )
    print("\n=== GTA V YOLO 基準 vs 優化比較結果 ===")
    for r in results:
        print(
            f"- {r.clip_name} [{r.camera_mode}] ({r.sampled_frames} 幀):\n"
            f"    FPS: {r.baseline_fps} -> {r.optimized_fps} (推論 {r.optimized_infer_ms} ms)\n"
            f"    原版非行車類別誤報: {r.baseline_nondriving_fp} | 原版自車/座艙誤報: {r.baseline_ego_or_cockpit_fp} -> 優化後全數排除\n"
            f"    機車偵測次數: {r.baseline_motorcycle_hits} -> {r.optimized_motorcycle_hits} | "
            f"紅綠燈偵測次數: {r.baseline_traffic_light_hits} -> {r.optimized_traffic_light_hits}\n"
            f"    號誌判定幀數: 紅燈={r.optimized_red_light_frames}, 綠燈={r.optimized_green_light_frames} | "
            f"車道辨識覆蓋率: {r.optimized_lane_detected_pct}%"
        )
    print(f"\n[報表與對比圖已輸出至] {args.output_dir}")
    return 0


def cmd_carla(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    if args.camera == "auto":
        cfg.camera_mode = "carla_front"

    carla_cfg = CarlaConfig(
        host=args.host,
        port=args.port,
        timeout_s=args.timeout,
        town=args.town,
        synchronous_mode=not args.async_mode,
        fixed_delta_seconds=args.fixed_delta,
        tm_port=args.tm_port,
        vehicle_filter=args.vehicle,
        attach_existing_hero=not args.force_spawn,
        image_width=args.width,
        image_height=args.height,
        fov=args.fov,
        enable_depth_sensor=not args.no_depth,
        control_mode=args.control_mode,
        target_speed_kmh=args.target_speed,
        spectator_follow=not args.no_spectator,
    )

    with CarlaAutopilotSession(carla_cfg, cfg, load_yolo=True) as session:
        c_ver, s_ver = session.version_info
        print(f"[CARLA 1.0] 連線成功 {args.host}:{args.port} | client={c_ver}, server={s_ver}")
        if c_ver != s_ver and c_ver != "?" and s_ver != "?":
            print(f"[警告] CARLA client ({c_ver}) 與 server ({s_ver}) 版本不同，CARLA 1.0 建議使用完全一致的建置版本。")
        print(
            f"[裝置] {session.engine.device_info.device} ({session.engine.device_info.name}) | "
            f"模式={carla_cfg.control_mode} | 深度融合={'ON' if carla_cfg.enable_depth_sensor else 'OFF'} | "
            f"同步Tick={'ON' if carla_cfg.synchronous_mode else 'OFF'}"
        )
        processed = session.run_loop(
            max_frames=args.max_frames,
            show=not args.headless,
            output_video=args.output,
            hide_roi=args.hide_roi,
        )
    print(f"[完成] CARLA 1.0 會話已安全結束並還原伺服器設定，共處理 {processed} 幀。")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from ultralytics import YOLO

    from .device import select_best_device

    dev = select_best_device(args.device)
    print(f"[匯出] 模型={args.model} -> 格式={args.format}, imgsz={args.imgsz}, 裝置={dev.device}")
    model = YOLO(args.model)
    out = model.export(format=args.format, imgsz=args.imgsz, half=dev.supports_fp16, device=dev.device)
    print(f"[完成] 已匯出：{out}")
    return 0


def cmd_dataset_build(args: argparse.Namespace) -> int:
    sources: list[str] = []
    for item in args.inputs:
        p = Path(item)
        if p.exists():
            sources.append(str(p))
        else:
            sources.extend(sorted(m for m in glob.glob(item) if Path(m).exists()))
    if not sources:
        print("[錯誤] 找不到任何輸入影片或圖片資料夾。", file=sys.stderr)
        return 2

    if args.export_formats == ["all"]:
        extra_exports = tuple(f for f in SUPPORTED_FORMATS if f != "yolo")
    else:
        extra_exports = tuple(args.export_formats)

    ds = auto_label_sources(
        sources=sources,
        output_dir=args.output_dir,
        model_path=args.model,
        schema=args.schema,
        camera_mode=args.camera,
        device=args.device,
        imgsz=args.imgsz,
        step=args.step,
        max_frames_per_video=args.max_frames,
        min_frame_diff=args.min_diff,
        min_conf=args.min_conf,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        extra_exports=extra_exports,
        dataset_name=args.name,
    )

    out_dir = Path(args.output_dir)
    print(f"\n=== 資料集自動標記完成：{ds.name} ({args.schema}) ===")
    print(f"- 圖片數：{len(ds.samples)}（分割：{ds.split_counts()}）")
    print(f"- 總標註框數：{ds.total_annotations()}")
    for cname, cnt in ds.class_counts().items():
        print(f"    {cname:<22s}: {cnt}")
    print(f"- YOLO 資料集位置：{out_dir / 'data.yaml'}")
    if extra_exports:
        print(f"- 通用平台格式已匯出至：{out_dir / 'exports'} ({', '.join(extra_exports)})")

    zip_path: Path | None = None
    if args.zip:
        zip_path = package_for_colab(out_dir, args.zip, include_exports=args.zip_include_exports)
        size_mb = zip_path.stat().st_size / (1024 * 1024)
        print(f"- Colab 上傳用壓縮檔：{zip_path} ({size_mb:.1f} MB)")

    if not args.no_notebook:
        nb_path = out_dir / "train_yolo_colab.ipynb"
        write_colab_training_notebook(
            output_path=nb_path,
            dataset_name=args.name,
            zip_filename=zip_path.name if zip_path else f"{args.name}_colab.zip",
            base_model=Path(args.model).name if Path(args.model).suffix == ".pt" else "yolo11s.pt",
            imgsz=args.imgsz,
        )
        print(f"- Colab 訓練筆記本：{nb_path}")
    return 0


def cmd_dataset_convert(args: argparse.Namespace) -> int:
    detected = detect_format(Path(args.input)) if args.from_format == "auto" else args.from_format
    ds = convert_dataset(
        source=args.input,
        output_dir=args.output,
        to_format=args.to_format,
        from_format=detected,
        target_schema=args.schema,
        copy_images=not args.no_copy_images,
        as_predictions=args.as_predictions,
    )
    print(f"[轉換完成] {detected} -> {args.to_format} | 圖片={len(ds.samples)}, 框數={ds.total_annotations()}")
    print(f"[輸出位置] {args.output}")
    return 0


def cmd_dataset_merge(args: argparse.Namespace) -> int:
    ds = merge_datasets(
        sources=args.inputs,
        output_dir=args.output,
        name=args.name,
        target_schema=None if args.schema == "auto" else args.schema,
        drop_unmapped=args.drop_unmapped,
        output_format=args.to_format,
        copy_images=not args.no_copy_images,
    )
    print(
        f"[合併完成] 來源數={len(args.inputs)} -> 格式={args.to_format} | "
        f"圖片={len(ds.samples)}, 類別={len(ds.classes)}, 框數={ds.total_annotations()}"
    )
    print(f"[分割] {ds.split_counts()} | [輸出] {args.output}")
    if args.zip and args.to_format == "yolo":
        zp = package_for_colab(args.output, args.zip)
        print(f"[Colab ZIP] {zp} ({zp.stat().st_size / (1024 * 1024):.1f} MB)")
    return 0


def cmd_dataset_validate(args: argparse.Namespace) -> int:
    fmt = detect_format(Path(args.input)) if args.format == "auto" else args.format
    ds = load_dataset(args.input, fmt=fmt)
    rep = validate_dataset(ds)
    print(f"=== 資料集驗證報告：{ds.name} (偵測格式：{fmt}) ===")
    print(f"- 狀態：{'通過 (OK)' if rep.ok else '失敗 (ERRORS)'}")
    print(f"- 圖片數：{rep.num_images}（空白標註：{rep.empty_label_images}）")
    print(f"- 總標註框數：{rep.num_annotations}")
    print(f"- 分割：{rep.splits}")
    print("- 類別分布：")
    for cname, cnt in rep.class_counts.items():
        print(f"    {cname:<22s}: {cnt}")
    if rep.warnings:
        print("- 警告：")
        for w in rep.warnings:
            print(f"    [WARN] {w}")
    if rep.errors:
        print("- 錯誤：")
        for e in rep.errors:
            print(f"    [ERR] {e}")
    return 0 if rep.ok else 1


def cmd_colab_notebook(args: argparse.Namespace) -> int:
    out = write_colab_training_notebook(
        output_path=args.output,
        dataset_name=args.name,
        zip_filename=args.zip_name,
        base_model=args.base_model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        drive_folder=args.drive_folder,
    )
    print(f"[完成] 已產生 Google Colab YOLO 訓練筆記本：{out}")
    return 0


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--model", default="d:/AI-Image-Lab/models/yolo11s.pt", help="YOLO 權重路徑（.pt / .onnx / .engine）"
    )
    p.add_argument(
        "--camera",
        choices=["auto", "third_person", "first_person", "hood", "carla_front"],
        default="auto",
        help="鏡頭視角預設（GTA V 預設 auto；CARLA 1.0 預設 carla_front）",
    )
    p.add_argument("--device", default="auto", help="推論裝置（auto / cpu / cuda:0 / cuda:1）")
    p.add_argument("--imgsz", type=int, default=640, help="YOLO 推論解析度（預設 640，遠距離號誌可用 768 或 960）")
    p.add_argument("--no-track", action="store_true", help="停用 ByteTrack 追蹤（關閉速度／TTC 計算）")
    p.add_argument("--no-low-light", action="store_true", help="停用夜間／雨天自動低光增強")
    p.add_argument("--no-lane", action="store_true", help="停用車道線偵測")
    p.add_argument("--hide-roi", action="store_true", help="隱藏 HUD 上的 ROI 推論框線")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gta5_autopilot",
        description="GTA V 自動駕駛 YOLO 感知與輔助駕駛系統（支援即時視窗、影片測試與優化基準評測）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_live = sub.add_parser("live", help="即時擷取 GTA V 遊戲視窗並執行 YOLO 感知與（可選）鍵盤控制")
    _add_common_args(p_live)
    p_live.add_argument("--window-title", default="Grand Theft Auto V", help="遊戲視窗標題關鍵字")
    p_live.add_argument("--region", default=None, help="手動指定擷取區域 left,top,width,height")
    p_live.add_argument("--target-fps", type=int, default=60, help="DXcam 目標擷取 FPS")
    p_live.add_argument(
        "--live-control", action="store_true", help="啟動時直接開啟鍵盤接管（預設為安全的 DRY-RUN 觀察模式）"
    )
    p_live.add_argument("--headless", action="store_true", help="不開啟 OpenCV 預覽視窗")
    p_live.set_defaults(func=cmd_live)

    p_vid = sub.add_parser("video", help="對離線 GTA V 錄影或公開影片執行 YOLO 感知並輸出 HUD 影片")
    _add_common_args(p_vid)
    p_vid.add_argument("--input", required=True, help="輸入影片路徑")
    p_vid.add_argument("--output", default=None, help="輸出標註影片路徑（.mp4）")
    p_vid.add_argument("--step", type=int, default=1, help="影格取樣間隔（預設 1 = 全幀處理）")
    p_vid.add_argument("--max-frames", type=int, default=None, help="最多處理影格數")
    p_vid.add_argument("--show", action="store_true", help="處理時同步顯示預覽視窗")
    p_vid.set_defaults(func=cmd_video)

    p_bench = sub.add_parser("benchmark", help="在公開 GTA V 影片上對比原版 YOLO 與優化版系統")
    _add_common_args(p_bench)
    p_bench.add_argument("inputs", nargs="+", help="影片檔案、資料夾或萬用字元路徑")
    p_bench.add_argument("--output-dir", default="samples/gta5/benchmark", help="比較圖與 JSON 報表輸出資料夾")
    p_bench.add_argument("--step", type=int, default=3, help="影格取樣間隔（預設每 3 幀取 1 幀）")
    p_bench.add_argument("--max-frames", type=int, default=180, help="每段影片最多取樣影格數")
    p_bench.add_argument("--save-video", action="store_true", help="同時輸出優化後的完整標註影片")
    p_bench.set_defaults(func=cmd_benchmark)

    p_carla = sub.add_parser("carla", help="連線至 CARLA 1.0 (UE5) 模擬器執行 YOLO 感知、深度融合與車輛控制")
    _add_common_args(p_carla)
    p_carla.add_argument("--host", default="127.0.0.1", help="CARLA 1.0 伺服器位址（預設 127.0.0.1）")
    p_carla.add_argument("--port", type=int, default=2000, help="CARLA 1.0 RPC 連接埠（預設 2000）")
    p_carla.add_argument("--timeout", type=float, default=15.0, help="連線逾時秒數")
    p_carla.add_argument("--town", default=None, help="選填：切換地圖（例如 Town10HD、Town12、Town13、Town15）")
    p_carla.add_argument("--tm-port", type=int, default=8000, help="Traffic Manager 連接埠（預設 8000）")
    p_carla.add_argument("--vehicle", default="vehicle.tesla.model3", help="自車藍圖名稱或萬用字元")
    p_carla.add_argument("--force-spawn", action="store_true", help="一律生成新車，不附掛場上既有 hero 車輛")
    p_carla.add_argument("--width", type=int, default=1280, help="前鏡頭寬度（預設 1280）")
    p_carla.add_argument("--height", type=int, default=720, help="前鏡頭高度（預設 720）")
    p_carla.add_argument("--fov", type=float, default=90.0, help="前鏡頭水平視角 FOV（預設 90.0）")
    p_carla.add_argument(
        "--no-depth", action="store_true", help="停用 sensor.camera.depth 精準深度融合（改純單目測距）"
    )
    p_carla.add_argument("--async-mode", action="store_true", help="改用非同步模式（預設為 UE5 穩定的同步 Tick 模式）")
    p_carla.add_argument("--fixed-delta", type=float, default=0.05, help="同步模式每步秒數（預設 0.05 = 20Hz）")
    p_carla.add_argument(
        "--control-mode",
        choices=["vehicle_control", "ackermann", "carla_autopilot", "observe"],
        default="vehicle_control",
        help="車輛控制模式：vehicle_control（Chaos 防震盪類比控制）/ ackermann / carla_autopilot / observe（純觀察）",
    )
    p_carla.add_argument("--target-speed", type=float, default=42.0, help="目標巡航時速 km/h（預設 42.0）")
    p_carla.add_argument("--no-spectator", action="store_true", help="關閉 UE5 視窗旁觀者跟隨鏡頭")
    p_carla.add_argument("--output", default=None, help="選填：同步錄製 HUD 標註影片（.mp4）")
    p_carla.add_argument("--max-frames", type=int, default=None, help="選填：最多執行步數")
    p_carla.add_argument("--headless", action="store_true", help="不開啟 OpenCV 預覽視窗")
    p_carla.set_defaults(func=cmd_carla)

    p_exp = sub.add_parser("export", help="將 YOLO 模型匯出為 ONNX 或 TensorRT (.engine) 加速實時推論")
    p_exp.add_argument("--model", default="d:/AI-Image-Lab/models/yolo11s.pt", help="來源 .pt 權重")
    p_exp.add_argument("--format", choices=["onnx", "engine"], default="onnx", help="匯出格式")
    p_exp.add_argument("--imgsz", type=int, default=640, help="固定輸入解析度")
    p_exp.add_argument("--device", default="auto", help="匯出裝置")
    p_exp.set_defaults(func=cmd_export)

    p_ds_build = sub.add_parser(
        "dataset-build",
        help="從行車影片／圖片自動標記產出 Colab YOLO 訓練資料集，並同步匯出各標記平台通用格式",
    )
    p_ds_build.add_argument("inputs", nargs="+", help="來源影片檔、圖片資料夾或萬用字元路徑")
    p_ds_build.add_argument("--output-dir", default="datasets/yolo_driving", help="輸出資料集資料夾")
    p_ds_build.add_argument("--name", default="yolo_driving", help="資料集名稱")
    p_ds_build.add_argument(
        "--model", default="d:/AI-Image-Lab/models/yolo11s.pt", help="用於自動標記的 YOLO 權重路徑"
    )
    p_ds_build.add_argument(
        "--schema",
        choices=["driving8", "driving11"],
        default="driving8",
        help="類別配置：driving8（標準8類）或 driving11（細分紅／黃／綠／未知號誌共11類）",
    )
    p_ds_build.add_argument(
        "--camera",
        choices=["auto", "third_person", "first_person", "hood", "carla_front"],
        default="auto",
        help="鏡頭視角預設（預設 auto，檔名含 carla 自動用 carla_front）",
    )
    p_ds_build.add_argument("--device", default="auto", help="推論裝置（auto / cpu / cuda:0 / cuda:1）")
    p_ds_build.add_argument("--imgsz", type=int, default=640, help="自動標記推論解析度")
    p_ds_build.add_argument("--step", type=int, default=5, help="影片抽幀間隔（預設每 5 幀取 1 幀）")
    p_ds_build.add_argument("--max-frames", type=int, default=120, help="每段影片最多抽取幀數")
    p_ds_build.add_argument("--min-diff", type=float, default=3.5, help="去重門檻（畫面平均像素差低於此值略過）")
    p_ds_build.add_argument("--min-conf", type=float, default=0.25, help="寫入標註的最低信心門檻")
    p_ds_build.add_argument("--val-ratio", type=float, default=0.2, help="驗證集比例（預設 0.2，採尾段時間區塊切分防資料外洩）")
    p_ds_build.add_argument("--test-ratio", type=float, default=0.0, help="測試集比例（預設 0.0）")
    p_ds_build.add_argument(
        "--export-formats",
        nargs="*",
        default=["all"],
        choices=["all", *SUPPORTED_FORMATS],
        help="額外匯出的通用標記平台格式（預設 all = coco/voc/cvat/label_studio/labelme/createml）",
    )
    p_ds_build.add_argument("--zip", default=None, help="選填：同步打包 Colab 上傳用 .zip 路徑")
    p_ds_build.add_argument("--zip-include-exports", action="store_true", help="壓縮檔一併包含 exports/ 通用格式")
    p_ds_build.add_argument("--no-notebook", action="store_true", help="不產生 train_yolo_colab.ipynb")
    p_ds_build.set_defaults(func=cmd_dataset_build)

    p_ds_conv = sub.add_parser(
        "dataset-convert",
        help="跨標記平台通用格式雙向轉換（YOLO / COCO / VOC / CVAT / Label Studio / LabelMe / CreateML）",
    )
    p_ds_conv.add_argument("--input", required=True, help="來源資料集資料夾或標註檔（自動偵測格式）")
    p_ds_conv.add_argument("--output", required=True, help="輸出資料夾")
    p_ds_conv.add_argument(
        "--from-format",
        choices=["auto", *SUPPORTED_FORMATS],
        default="auto",
        help="來源格式（預設 auto 自動偵測）",
    )
    p_ds_conv.add_argument(
        "--to-format",
        required=True,
        choices=list(SUPPORTED_FORMATS),
        help="目標平台格式",
    )
    p_ds_conv.add_argument(
        "--schema",
        choices=["driving8", "driving11"],
        default=None,
        help="選填：將類別正規化並對應至 driving8 或 driving11",
    )
    p_ds_conv.add_argument("--no-copy-images", action="store_true", help="僅轉換標註檔，不複製圖片")
    p_ds_conv.add_argument(
        "--as-predictions",
        action="store_true",
        help="匯出為 Label Studio 時寫入 predictions 欄位（供人工預標審核）",
    )
    p_ds_conv.set_defaults(func=cmd_dataset_convert)

    p_ds_merge = sub.add_parser(
        "dataset-merge",
        help="合併多個不同平台的已標記資料集（如 Roboflow COCO + LabelImg VOC + 自動標記 YOLO）",
    )
    p_ds_merge.add_argument("inputs", nargs="+", help="兩個以上來源資料集路徑（可混用不同格式）")
    p_ds_merge.add_argument("--output", required=True, help="合併後輸出資料夾")
    p_ds_merge.add_argument("--name", default="merged_driving", help="合併後資料集名稱")
    p_ds_merge.add_argument(
        "--schema",
        choices=["driving8", "driving11", "auto"],
        default="driving8",
        help="目標類別配置（auto 表示自動正規化取聯集）",
    )
    p_ds_merge.add_argument("--drop-unmapped", action="store_true", help="丟棄不在目標 schema 內的類別框")
    p_ds_merge.add_argument("--to-format", choices=list(SUPPORTED_FORMATS), default="yolo", help="輸出格式（預設 yolo）")
    p_ds_merge.add_argument("--no-copy-images", action="store_true", help="不複製圖片")
    p_ds_merge.add_argument("--zip", default=None, help="選填：同步打包 Colab 上傳用 .zip")
    p_ds_merge.set_defaults(func=cmd_dataset_merge)

    p_ds_val = sub.add_parser("dataset-validate", help="驗證資料集完整性、座標範圍、類別分布與資料外洩檢查")
    p_ds_val.add_argument("input", help="資料集資料夾或標註檔")
    p_ds_val.add_argument("--format", choices=["auto", *SUPPORTED_FORMATS], default="auto", help="來源格式（預設 auto）")
    p_ds_val.set_defaults(func=cmd_dataset_validate)

    p_nb = sub.add_parser("colab-notebook", help="產生 Google Colab YOLO 權重訓練筆記本 (.ipynb)")
    p_nb.add_argument("--output", default="datasets/yolo_driving/train_yolo_colab.ipynb", help="輸出 .ipynb 路徑")
    p_nb.add_argument("--name", default="yolo_driving", help="資料集與實驗名稱")
    p_nb.add_argument("--zip-name", default="yolo_driving_colab.zip", help="Google Drive 上的資料集壓縮檔名")
    p_nb.add_argument("--base-model", default="yolo11s.pt", help="預訓練底模（如 yolo11s.pt / yolo11m.pt）")
    p_nb.add_argument("--epochs", type=int, default=80, help="預設訓練 epochs")
    p_nb.add_argument("--imgsz", type=int, default=640, help="預設訓練解析度")
    p_nb.add_argument("--drive-folder", default="YOLO_Training", help="Google Drive 工作資料夾名稱")
    p_nb.set_defaults(func=cmd_colab_notebook)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
