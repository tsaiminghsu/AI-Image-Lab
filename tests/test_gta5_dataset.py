"""Offline unit tests for YOLO dataset builder, 7-platform universal converter, and Colab notebook."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from gta5_autopilot.colab_train import build_colab_training_notebook, write_colab_training_notebook
from gta5_autopilot.config import AutopilotConfig
from gta5_autopilot.dataset import (
    BBoxAnnotation,
    DRIVING8_CLASSES,
    DRIVING11_CLASSES,
    Dataset,
    ImageSample,
    SUPPORTED_FORMATS,
    auto_label_sources,
    convert_dataset,
    detect_format,
    dump_yolo_data_yaml,
    export_dataset,
    load_dataset,
    merge_datasets,
    normalize_class_name,
    package_for_colab,
    parse_yolo_data_yaml,
    validate_dataset,
)
from gta5_autopilot.perception import GTAPerceptionEngine, RawDetection, build_model_class_map
from gta5_autopilot.traffic_light import TrafficLightReading


def _make_sample_dataset(tmp_path: Path) -> Dataset:
    """Create a small synthetic dataset with real images and multi-split annotations."""
    src_imgs = tmp_path / "src_images"
    src_imgs.mkdir(parents=True, exist_ok=True)

    specs = [
        (
            "clip_a_001.jpg",
            "train",
            640,
            360,
            [
                BBoxAnnotation(2, "car", 120.0, 140.0, 260.0, 250.0, confidence=0.91, attributes={"zone": "IN_LANE"}),
                BBoxAnnotation(
                    6,
                    "traffic_light",
                    310.0,
                    30.0,
                    334.0,
                    82.0,
                    confidence=0.84,
                    attributes={"traffic_light_state": "red"},
                ),
            ],
        ),
        (
            "clip_a_002.jpg",
            "train",
            640,
            360,
            [
                BBoxAnnotation(0, "person", 40.0, 180.0, 88.0, 310.0, confidence=0.88),
                BBoxAnnotation(3, "motorcycle", 410.0, 165.0, 490.0, 260.0, confidence=0.79),
            ],
        ),
        (
            "clip_a_003.jpg",
            "val",
            640,
            360,
            [
                BBoxAnnotation(5, "truck", 200.0, 100.0, 420.0, 290.0, confidence=0.86),
                BBoxAnnotation(7, "stop_sign", 520.0, 110.0, 565.0, 158.0, confidence=0.77),
            ],
        ),
        # Negative sample (zero annotations) must survive round-trips cleanly
        ("clip_a_004.jpg", "val", 640, 360, []),
    ]

    samples: list[ImageSample] = []
    for idx, (fname, split, w, h, anns) in enumerate(specs):
        img = np.full((h, w, 3), 40 + idx * 35, dtype=np.uint8)
        img_path = src_imgs / fname
        cv2.imwrite(str(img_path), img)
        samples.append(
            ImageSample(
                image_id=f"{split}/{Path(fname).stem}",
                file_name=fname,
                width=w,
                height=h,
                split=split,  # type: ignore[arg-type]
                image_path=img_path,
                annotations=anns,
            )
        )

    return Dataset(name="unit_driving", classes=list(DRIVING8_CLASSES), samples=samples)


@pytest.mark.parametrize("fmt", SUPPORTED_FORMATS)
def test_universal_format_roundtrip_and_autodetect(tmp_path: Path, fmt: str) -> None:
    """Every supported platform format must export, auto-detect, and re-import accurately."""
    orig = _make_sample_dataset(tmp_path)
    out_dir = tmp_path / f"export_{fmt}"
    export_dataset(orig, out_dir, fmt=fmt, copy_images=True)  # type: ignore[arg-type]

    assert detect_format(out_dir) == fmt
    reloaded = load_dataset(out_dir, fmt="auto")

    assert len(reloaded.samples) == len(orig.samples)
    assert reloaded.total_annotations() == orig.total_annotations()
    assert reloaded.split_counts() == orig.split_counts()

    orig_by_name = {s.file_name: s for s in orig.samples}
    tol = 1.5 if fmt == "voc" else 0.75
    for s in reloaded.samples:
        ref = orig_by_name[s.file_name]
        assert s.width == ref.width
        assert s.height == ref.height
        assert s.split == ref.split
        assert len(s.annotations) == len(ref.annotations)
        for got_a, ref_a in zip(s.annotations, ref.annotations, strict=True):
            assert got_a.class_name == ref_a.class_name
            assert abs(got_a.x1 - ref_a.x1) <= tol
            assert abs(got_a.y1 - ref_a.y1) <= tol
            assert abs(got_a.x2 - ref_a.x2) <= tol
            assert abs(got_a.y2 - ref_a.y2) <= tol


def test_label_studio_predictions_and_config_xml(tmp_path: Path) -> None:
    ds = _make_sample_dataset(tmp_path)
    out_dir = tmp_path / "ls_pred"
    export_dataset(ds, out_dir, fmt="label_studio", copy_images=True, as_predictions=True)

    assert (out_dir / "label_config.xml").is_file()
    xml_text = (out_dir / "label_config.xml").read_text(encoding="utf-8")
    assert "<RectangleLabels" in xml_text
    assert 'value="traffic_light"' in xml_text

    tasks = json.loads((out_dir / "tasks.json").read_text(encoding="utf-8"))
    assert "predictions" in tasks[0]
    assert "annotations" not in tasks[0]

    reloaded = load_dataset(out_dir, fmt="auto")
    assert reloaded.total_annotations() == ds.total_annotations()


def test_labelme_polygon_auto_converts_to_bbox(tmp_path: Path) -> None:
    lm_dir = tmp_path / "labelme_poly"
    lm_dir.mkdir()
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    cv2.imwrite(str(lm_dir / "frame1.jpg"), img)
    payload = {
        "version": "5.4.1",
        "flags": {},
        "shapes": [
            {
                "label": "automobile",
                "points": [[50.0, 60.0], [150.0, 65.0], [160.0, 140.0], [45.0, 135.0]],
                "shape_type": "polygon",
            }
        ],
        "imagePath": "frame1.jpg",
        "imageData": None,
        "imageHeight": 200,
        "imageWidth": 300,
    }
    (lm_dir / "frame1.json").write_text(json.dumps(payload), encoding="utf-8")

    assert detect_format(lm_dir) == "labelme"
    yolo_out = tmp_path / "poly_yolo"
    converted = convert_dataset(lm_dir, yolo_out, to_format="yolo", target_schema="driving8")
    assert len(converted.samples) == 1
    ann = converted.samples[0].annotations[0]
    assert ann.class_name == "car"
    assert ann.class_id == DRIVING8_CLASSES.index("car")
    assert (ann.x1, ann.y1, ann.x2, ann.y2) == (45.0, 60.0, 160.0, 140.0)


def test_merge_mixed_platform_datasets_and_package_colab_zip(tmp_path: Path) -> None:
    """Merge COCO (Roboflow aliases) + VOC (LabelImg) + LabelMe into one Colab-ready YOLO dataset."""
    # Source 1: COCO with alternative platform names ('pedestrian', 'automobile', 'red_light')
    img1 = tmp_path / "img1.jpg"
    cv2.imwrite(str(img1), np.full((360, 640, 3), 80, dtype=np.uint8))
    ds_coco = Dataset(
        name="roboflow_coco",
        classes=["pedestrian", "automobile", "red_light"],
        samples=[
            ImageSample(
                "train/same_name",
                "same_name.jpg",
                640,
                360,
                "train",
                img1,
                [
                    BBoxAnnotation(0, "pedestrian", 10, 20, 50, 120),
                    BBoxAnnotation(1, "automobile", 100, 100, 300, 240),
                    BBoxAnnotation(2, "red_light", 320, 20, 340, 65),
                ],
            )
        ],
    )
    coco_dir = export_dataset(ds_coco, tmp_path / "src_coco", fmt="coco")

    # Source 2: VOC with colliding filename `same_name.jpg` and alias 'motorbike'
    ds_voc = Dataset(
        name="labelimg_voc",
        classes=["motorbike", "stop sign"],
        samples=[
            ImageSample(
                "train/same_name",
                "same_name.jpg",
                640,
                360,
                "train",
                img1,
                [
                    BBoxAnnotation(0, "motorbike", 200, 150, 280, 240),
                    BBoxAnnotation(1, "stop sign", 500, 80, 550, 130),
                ],
            )
        ],
    )
    voc_dir = export_dataset(ds_voc, tmp_path / "src_voc", fmt="voc")

    # Source 3: LabelMe in val split
    ds_lm = Dataset(
        name="xany_labelme",
        classes=["lorry"],
        samples=[
            ImageSample(
                "val/val_01",
                "val_01.jpg",
                640,
                360,
                "val",
                img1,
                [BBoxAnnotation(0, "lorry", 150, 90, 420, 300)],
            )
        ],
    )
    lm_dir = export_dataset(ds_lm, tmp_path / "src_lm", fmt="labelme")

    merged_dir = tmp_path / "merged_yolo"
    merged = merge_datasets(
        sources=[coco_dir, voc_dir, lm_dir],
        output_dir=merged_dir,
        name="unified_driving",
        target_schema="driving8",
        output_format="yolo",
    )

    assert len(merged.samples) == 3  # Collision resolved cleanly with prefix
    assert len({(s.split, s.file_name) for s in merged.samples}) == 3
    counts = merged.class_counts()
    assert counts["person"] == 1
    assert counts["car"] == 1
    assert counts["traffic_light"] == 1  # red_light collapsed into traffic_light for driving8
    assert counts["motorcycle"] == 1
    assert counts["stop_sign"] == 1
    assert counts["truck"] == 1

    # Validate YAML parsing without PyYAML
    parsed = parse_yolo_data_yaml(merged_dir / "data.yaml")
    assert parsed["names"] == DRIVING8_CLASSES
    assert parsed["nc"] == 8

    # Package Colab ZIP and verify clean layout
    zip_out = package_for_colab(merged_dir, tmp_path / "colab_bundle.zip")
    assert zip_out.is_file()
    with zipfile.ZipFile(zip_out, "r") as zf:
        names = set(zf.namelist())
        assert "data.yaml" in names
        assert "classes.txt" in names
        assert any(n.startswith("images/train/") for n in names)
        assert any(n.startswith("labels/val/") for n in names)


def test_validation_catches_errors_and_leakage(tmp_path: Path) -> None:
    good = _make_sample_dataset(tmp_path)
    rep_ok = validate_dataset(good)
    assert rep_ok.ok is True
    assert rep_ok.errors == []

    bad = Dataset(
        name="broken",
        classes=["car"],
        samples=[
            ImageSample("train/dup", "dup.jpg", 640, 360, "train", None, [BBoxAnnotation(5, "ghost", 10, 10, 5, 50)]),
            ImageSample("val/dup", "dup.jpg", 640, 360, "val", None, [BBoxAnnotation(0, "car", -50, 0, 700, 300)]),
        ],
    )
    rep_bad = validate_dataset(bad)
    assert rep_bad.ok is False
    assert len(rep_bad.errors) >= 3  # invalid class_id, degenerate box, out of bounds
    assert any("leakage" in w.lower() for w in rep_bad.warnings)


def test_yaml_dump_and_parse_roundtrip(tmp_path: Path) -> None:
    text = dump_yolo_data_yaml(DRIVING11_CLASSES, has_val=True, has_test=True, root_path=".")
    p = tmp_path / "data.yaml"
    p.write_text(text, encoding="utf-8")
    parsed = parse_yolo_data_yaml(p)
    assert parsed["path"] == "."
    assert parsed["train"] == "images/train"
    assert parsed["val"] == "images/val"
    assert parsed["test"] == "images/test"
    assert parsed["nc"] == 11
    assert parsed["names"] == DRIVING11_CLASSES


def test_colab_notebook_structure_and_file(tmp_path: Path) -> None:
    nb = build_colab_training_notebook(dataset_name="demo_ds", zip_filename="demo_ds.zip", epochs=50)
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 7
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "demo_ds.zip" in joined
    assert "flipud=0.0" in joined
    assert "drive.mount" in joined
    assert "best.pt" in joined

    nb_file = write_colab_training_notebook(tmp_path / "train.ipynb", dataset_name="demo_ds")
    loaded = json.loads(nb_file.read_text(encoding="utf-8"))
    assert loaded["nbformat"] == 4


def test_custom_yolo_class_mapping_and_direct_tl_hint() -> None:
    # 1. Custom driving8 (0..7)
    d8_names = {i: n for i, n in enumerate(DRIVING8_CLASSES)}
    pred_ids, id_map = build_model_class_map(d8_names)
    assert pred_ids == list(range(8))
    assert id_map[4][0] == 5  # bus -> COCO 5
    assert id_map[5][0] == 7  # truck -> COCO 7
    assert id_map[6][0] == 9  # traffic_light -> COCO 9
    assert id_map[7][0] == 11  # stop_sign -> COCO 11

    # 2. Custom driving11 (direct traffic light color classes!)
    d11_names = {i: n for i, n in enumerate(DRIVING11_CLASSES)}
    pred11, map11 = build_model_class_map(d11_names)
    assert pred11 == list(range(11))
    assert map11[7] == (9, "traffic light", "RED")
    assert map11[8] == (9, "traffic light", "YELLOW")
    assert map11[9] == (9, "traffic light", "GREEN")
    assert map11[10] == (9, "traffic light", None)

    # 3. GTAPerceptionEngine honors traffic_light_hint directly even on dark crop
    cfg = AutopilotConfig(camera_mode="carla_front", enable_lane_detection=False)
    engine = GTAPerceptionEngine(cfg, load_model=False)
    black_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    det_red = RawDetection(
        600, 120, 624, 180, class_id=9, class_name="traffic light", confidence=0.89, traffic_light_hint="RED"
    )
    pf = engine.process_detections(black_frame, [det_red], timestamp_s=1.0)
    assert len(pf.objects) == 1
    assert pf.objects[0].traffic_light is not None
    assert pf.objects[0].traffic_light.state == "RED"
    assert pf.objects[0].risk == "CRITICAL"

    # 4. Alias normalization sanity
    assert normalize_class_name("Traffic Light") == "traffic_light"
    assert normalize_class_name("red-traffic-light", collapse_tl_colors=True) == "traffic_light"
    assert normalize_class_name("red-traffic-light", collapse_tl_colors=False) == "traffic_light_red"


def test_auto_label_sources_offline_with_mock_engine(tmp_path: Path) -> None:
    """Verify video auto-labeling pipeline, temporal split, driving11 mapping, and multi-platform export."""
    vid_path = tmp_path / "carla_test_clip.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    for i in range(10):
        # Distinct brightness per frame so deduplication keeps all sampled frames
        frame = np.full((180, 320, 3), (i * 24) % 250, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    class _MockEngine:
        def __init__(self) -> None:
            self._resolved_camera_mode: str | None = None

        def reset_temporal_state(self) -> None:
            self._resolved_camera_mode = None

        def process_frame(self, frame_bgr: np.ndarray, timestamp_s: float = 0.0) -> SimpleNamespace:
            tl = TrafficLightReading("RED", 0.92, 0.2, 0.0, 0.0, True)
            objs = [
                SimpleNamespace(
                    x1=80,
                    y1=70,
                    x2=180,
                    y2=140,
                    class_id=2,
                    class_name="car",
                    confidence=0.90,
                    zone="IN_LANE",
                    distance_m=15.0,
                    traffic_light=None,
                ),
                SimpleNamespace(
                    x1=150,
                    y1=15,
                    x2=166,
                    y2=45,
                    class_id=9,
                    class_name="traffic light",
                    confidence=0.81,
                    zone="IN_LANE",
                    distance_m=28.0,
                    traffic_light=tl,
                ),
            ]
            return SimpleNamespace(
                objects=objs, camera_mode=self._resolved_camera_mode or "carla_front", low_light_active=False
            )

    out_dir = tmp_path / "built_ds"
    ds = auto_label_sources(
        sources=[vid_path],
        output_dir=out_dir,
        schema="driving11",
        step=1,
        max_frames_per_video=10,
        min_frame_diff=1.0,
        val_ratio=0.2,
        extra_exports=("coco", "voc", "cvat", "label_studio", "labelme", "createml"),
        dataset_name="mock_carla",
        engine=_MockEngine(),
    )

    assert len(ds.samples) == 10
    assert ds.split_counts() == {"train": 8, "val": 2}
    assert ds.class_counts()["car"] == 10
    assert ds.class_counts()["traffic_light_red"] == 10
    assert (out_dir / "data.yaml").is_file()
    assert (out_dir / "dataset_manifest.json").is_file()
    assert (out_dir / "exports" / "coco" / "annotations" / "instances_all.json").is_file()
    assert (out_dir / "exports" / "cvat" / "annotations.xml").is_file()
    assert (out_dir / "exports" / "label_studio" / "tasks.json").is_file()
    assert (out_dir / "exports" / "label_studio" / "label_config.xml").is_file()
    assert (out_dir / "exports" / "voc" / "ImageSets" / "Main" / "train.txt").is_file()
    assert (out_dir / "exports" / "createml" / "train" / "_annotations.createml.json").is_file()
