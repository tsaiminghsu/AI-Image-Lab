"""YOLO dataset builder, validator, merger, and universal multi-platform annotation converter.

Supports bidirectional import/export across 7 major labeling platforms & training formats:
- `yolo`: Ultralytics YOLO (v8/v11/v12) for Google Colab training, Roboflow, X-AnyLabeling
- `coco`: MS COCO JSON for Roboflow, CVAT, Label Studio, Supervisely, FiftyOne, MMDetection
- `voc`: Pascal VOC XML for LabelImg, CVAT, Roboflow, SuperAnnotate
- `cvat`: CVAT for Images 1.1 XML (with label schema & box attributes)
- `label_studio`: Label Studio JSON (pre-annotations & ground-truth tasks + label_config.xml)
- `labelme`: LabelMe / X-AnyLabeling per-image JSON (rectangles & polygon-to-bbox import)
- `createml`: Apple CreateML / Roboflow JSON

Designed with zero dependency on PyYAML or PyTorch for format conversion, merging, and
validation so it works cleanly in lightweight dev/CI environments as well as GPU venvs.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from xml.dom import minidom

import cv2
import numpy as np

SplitName = Literal["train", "val", "test"]
FormatName = Literal["yolo", "coco", "voc", "cvat", "label_studio", "labelme", "createml"]
SchemaName = Literal["driving8", "driving11"]

SUPPORTED_FORMATS: tuple[FormatName, ...] = (
    "yolo",
    "coco",
    "voc",
    "cvat",
    "label_studio",
    "labelme",
    "createml",
)

IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".avi", ".mkv", ".mov", ".webm"})

# Built-in driving class schemas (0-indexed contiguous IDs ready for YOLO training)
DRIVING8_CLASSES: list[str] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic_light",
    "stop_sign",
]

DRIVING11_CLASSES: list[str] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "stop_sign",
    "traffic_light_red",
    "traffic_light_yellow",
    "traffic_light_green",
    "traffic_light_unknown",
]

SCHEMAS: dict[str, list[str]] = {
    "driving8": DRIVING8_CLASSES,
    "driving11": DRIVING11_CLASSES,
}

# Mapping from COCO driving class IDs (used by GTAPerceptionEngine) to canonical class names
COCO_ID_TO_CANONICAL: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic_light",
    11: "stop_sign",
}

# Reverse mapping from canonical driving names to COCO class IDs used by GTAPerceptionEngine
CANONICAL_TO_COCO_ID: dict[str, int] = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
    "traffic_light": 9,
    "traffic_light_red": 9,
    "traffic_light_yellow": 9,
    "traffic_light_green": 9,
    "traffic_light_unknown": 9,
    "stop_sign": 11,
}

# Cross-platform class name normalization aliases (Roboflow, BDD100K, KITTI, COCO, LabelImg, etc.)
CLASS_ALIASES: dict[str, str] = {
    "person": "person",
    "pedestrian": "person",
    "walker": "person",
    "human": "person",
    "people": "person",
    "rider": "person",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "cyclist": "bicycle",
    "car": "car",
    "auto": "car",
    "automobile": "car",
    "sedan": "car",
    "suv": "car",
    "van": "car",
    "taxi": "car",
    "vehicle": "car",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "moto": "motorcycle",
    "scooter": "motorcycle",
    "bus": "bus",
    "coach": "bus",
    "truck": "truck",
    "lorry": "truck",
    "pickup": "truck",
    "semi": "truck",
    "trailer": "truck",
    "traffic_light": "traffic_light",
    "trafficlight": "traffic_light",
    "traffic_signal": "traffic_light",
    "signal": "traffic_light",
    "tl": "traffic_light",
    "traffic_light_red": "traffic_light_red",
    "red_light": "traffic_light_red",
    "red_traffic_light": "traffic_light_red",
    "tl_red": "traffic_light_red",
    "red": "traffic_light_red",
    "traffic_light_yellow": "traffic_light_yellow",
    "yellow_light": "traffic_light_yellow",
    "amber_light": "traffic_light_yellow",
    "yellow_traffic_light": "traffic_light_yellow",
    "tl_yellow": "traffic_light_yellow",
    "yellow": "traffic_light_yellow",
    "traffic_light_green": "traffic_light_green",
    "green_light": "traffic_light_green",
    "green_traffic_light": "traffic_light_green",
    "tl_green": "traffic_light_green",
    "green": "traffic_light_green",
    "traffic_light_unknown": "traffic_light_unknown",
    "traffic_light_off": "traffic_light_unknown",
    "tl_unknown": "traffic_light_unknown",
    "stop_sign": "stop_sign",
    "stopsign": "stop_sign",
    "stop": "stop_sign",
}

_LABEL_COLORS: list[str] = [
    "#22C55E",
    "#06B6D4",
    "#3B82F6",
    "#F97316",
    "#A855F7",
    "#EC4899",
    "#EAB308",
    "#EF4444",
    "#F59E0B",
    "#10B981",
    "#64748B",
]


def normalize_class_name(name: str, collapse_tl_colors: bool = False) -> str:
    """Normalize an annotation class name across labeling platforms.

    Args:
        name: Raw class label from any dataset or platform.
        collapse_tl_colors: If True, map `traffic_light_{red,yellow,green,unknown}` to `traffic_light`.
    """
    cleaned = re.sub(r"[\s\-/]+", "_", name.strip().lower()).strip("_")
    mapped = CLASS_ALIASES.get(cleaned, cleaned)
    if collapse_tl_colors and mapped.startswith("traffic_light_"):
        return "traffic_light"
    return mapped


@dataclass
class BBoxAnnotation:
    """Canonical axis-aligned bounding box in absolute pixel coordinates."""

    class_id: int
    class_name: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float | None = None
    attributes: dict[str, str] = field(default_factory=dict)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def clamped(self, img_w: int, img_h: int) -> BBoxAnnotation:
        x1 = max(0.0, min(float(img_w), self.x1))
        y1 = max(0.0, min(float(img_h), self.y1))
        x2 = max(x1, min(float(img_w), self.x2))
        y2 = max(y1, min(float(img_h), self.y2))
        return BBoxAnnotation(
            class_id=self.class_id,
            class_name=self.class_name,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            confidence=self.confidence,
            attributes=dict(self.attributes),
        )

    def to_yolo(self, img_w: int, img_h: int) -> tuple[int, float, float, float, float]:
        """Convert to normalized YOLO `(class_id, x_center, y_center, width, height)`."""
        box = self.clamped(img_w, img_h)
        w = max(1, img_w)
        h = max(1, img_h)
        xc = ((box.x1 + box.x2) * 0.5) / w
        yc = ((box.y1 + box.y2) * 0.5) / h
        bw = (box.x2 - box.x1) / w
        bh = (box.y2 - box.y1) / h
        return (
            box.class_id,
            max(0.0, min(1.0, xc)),
            max(0.0, min(1.0, yc)),
            max(0.0, min(1.0, bw)),
            max(0.0, min(1.0, bh)),
        )

    @classmethod
    def from_yolo(
        cls,
        class_id: int,
        class_name: str,
        xc: float,
        yc: float,
        bw: float,
        bh: float,
        img_w: int,
        img_h: int,
        confidence: float | None = None,
    ) -> BBoxAnnotation:
        x1 = (xc - bw * 0.5) * img_w
        y1 = (yc - bh * 0.5) * img_h
        x2 = (xc + bw * 0.5) * img_w
        y2 = (yc + bh * 0.5) * img_h
        return cls(
            class_id=class_id,
            class_name=class_name,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            confidence=confidence,
        ).clamped(img_w, img_h)


@dataclass
class ImageSample:
    """Single image with its split assignment and bounding box annotations."""

    image_id: str
    file_name: str
    width: int
    height: int
    split: SplitName = "train"
    image_path: Path | None = None
    annotations: list[BBoxAnnotation] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Dataset:
    """Universal canonical dataset representation shared across all 7 format adapters."""

    name: str
    classes: list[str]
    samples: list[ImageSample] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def class_counts(self) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for sample in self.samples:
            for ann in sample.annotations:
                counts[ann.class_name] += 1
        return {c: counts.get(c, 0) for c in self.classes}

    def split_counts(self) -> dict[str, int]:
        counts: Counter[str] = Counter(s.split for s in self.samples)
        return dict(counts)

    def total_annotations(self) -> int:
        return sum(len(s.annotations) for s in self.samples)

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "num_classes": len(self.classes),
            "classes": list(self.classes),
            "num_images": len(self.samples),
            "num_annotations": self.total_annotations(),
            "splits": self.split_counts(),
            "class_counts": self.class_counts(),
            "metadata": dict(self.metadata),
        }


@dataclass
class ValidationReport:
    """Result of validating a dataset for YOLO training readiness."""

    ok: bool
    num_images: int
    num_annotations: int
    empty_label_images: int
    splits: dict[str, int]
    class_counts: dict[str, int]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Lightweight YAML helpers (zero dependency on PyYAML)
# ---------------------------------------------------------------------------


def _format_yaml_scalar(value: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_./\-]+", value):
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def dump_yolo_data_yaml(
    classes: list[str],
    has_val: bool = True,
    has_test: bool = False,
    root_path: str = ".",
) -> str:
    """Emit a clean Ultralytics-compatible `data.yaml` string without requiring PyYAML."""
    lines = [
        "# Ultralytics YOLO dataset configuration",
        "# Generated by gta5_autopilot.dataset (Colab & universal platform compatible)",
        f"path: {_format_yaml_scalar(root_path)}",
        "train: images/train",
        f"val: {'images/val' if has_val else 'images/train'}",
    ]
    if has_test:
        lines.append("test: images/test")
    lines.append("")
    lines.append(f"nc: {len(classes)}")
    lines.append("names:")
    for idx, cname in enumerate(classes):
        lines.append(f"  {idx}: {_format_yaml_scalar(cname)}")
    lines.append("")
    return "\n".join(lines)


def parse_yolo_data_yaml(yaml_path: Path) -> dict[str, Any]:
    """Parse an Ultralytics `data.yaml` file (supports both list and dict `names:`)."""
    text = yaml_path.read_text(encoding="utf-8")
    result: dict[str, Any] = {"names": {}}
    in_names = False
    names_list: list[str] = []
    names_dict: dict[int, str] = {}

    for raw_line in text.splitlines():
        # Strip inline comments outside quotes
        line = re.sub(r"\s+#.*$", "", raw_line).rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue

        if in_names:
            if not line.startswith((" ", "\t")):
                in_names = False
            else:
                stripped = line.strip()
                m_dict = re.match(r"^(\d+)\s*:\s*(.+)$", stripped)
                m_list = re.match(r"^-\s+(.+)$", stripped)
                if m_dict:
                    idx = int(m_dict.group(1))
                    val = m_dict.group(2).strip().strip("'\"")
                    names_dict[idx] = val
                    continue
                if m_list:
                    names_list.append(m_list.group(1).strip().strip("'\""))
                    continue

        m_kv = re.match(r"^([A-Za-z0-9_]+)\s*:\s*(.*)$", line.strip())
        if not m_kv:
            continue
        key, val = m_kv.group(1), m_kv.group(2).strip()
        if key == "names":
            if val.startswith("[") and val.endswith("]"):
                inner = val[1:-1].strip()
                if inner:
                    for item in inner.split(","):
                        names_list.append(item.strip().strip("'\""))
            elif val.startswith("{") and val.endswith("}"):
                inner = val[1:-1].strip()
                for item in inner.split(","):
                    if ":" in item:
                        k, v = item.split(":", 1)
                        names_dict[int(k.strip())] = v.strip().strip("'\"")
            else:
                in_names = True
        elif key == "nc":
            try:
                result["nc"] = int(val)
            except ValueError:
                pass
        else:
            result[key] = val.strip("'\"")

    if names_dict:
        max_id = max(names_dict.keys())
        result["names"] = [names_dict.get(i, f"class_{i}") for i in range(max_id + 1)]
    elif names_list:
        result["names"] = names_list
    else:
        result["names"] = []

    return result


# ---------------------------------------------------------------------------
# Image & XML helpers
# ---------------------------------------------------------------------------


def _read_image_size(image_path: Path) -> tuple[int, int]:
    """Read `(width, height)` from an image file using OpenCV."""
    data = np.fromfile(str(image_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to read image: {image_path}")
    h, w = img.shape[:2]
    return int(w), int(h)


def _copy_image_if_needed(src: Path | None, dst: Path) -> None:
    if src is None or not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)


def _pretty_xml(elem: ET.Element) -> str:
    rough = ET.tostring(elem, encoding="utf-8")
    parsed = minidom.parseString(rough)
    lines = parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8").splitlines()
    return "\n".join(line for line in lines if line.strip()) + "\n"


def _normalize_split(raw: str) -> SplitName:
    s = raw.strip().lower()
    if s in ("val", "valid", "validation"):
        return "val"
    if s in ("test", "testing"):
        return "test"
    return "train"


def _ensure_class_id(classes: list[str], class_name: str) -> int:
    if class_name not in classes:
        classes.append(class_name)
    return classes.index(class_name)


def _find_image_for_stem(search_dirs: list[Path], stem: str, exact_name: str | None = None) -> Path | None:
    for d in search_dirs:
        if not d.is_dir():
            continue
        if exact_name:
            cand = d / exact_name
            if cand.is_file():
                return cand
        for ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
            cand = d / f"{stem}{ext}"
            if cand.is_file():
                return cand
    return None


# ---------------------------------------------------------------------------
# Format auto-detection
# ---------------------------------------------------------------------------


def detect_format(source: Path) -> FormatName:
    """Auto-detect the annotation format of a dataset directory or annotation file."""
    source = Path(source)
    if source.is_file():
        suffix = source.suffix.lower()
        name_l = source.name.lower()
        if name_l in ("data.yaml", "dataset.yaml") or suffix in (".yaml", ".yml"):
            return "yolo"
        if suffix == ".xml":
            root = ET.parse(source).getroot()
            if root.tag == "annotations":
                return "cvat"
            if root.tag == "annotation":
                return "voc"
        if suffix == ".json":
            data = json.loads(source.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if "images" in data and "annotations" in data and "categories" in data:
                    return "coco"
                if "shapes" in data and "imagePath" in data:
                    return "labelme"
            elif isinstance(data, list) and data:
                first = data[0]
                if isinstance(first, dict):
                    if "image" in first and "annotations" in first:
                        return "createml"
                    if "data" in first and ("annotations" in first or "predictions" in first):
                        return "label_studio"
        raise ValueError(f"Unable to detect annotation format for file: {source}")

    if not source.is_dir():
        raise FileNotFoundError(f"Dataset path not found: {source}")

    # 1. YOLO: data.yaml / dataset.yaml / labels/ dir
    if (source / "data.yaml").is_file() or (source / "dataset.yaml").is_file():
        return "yolo"
    if (source / "labels").is_dir() and (source / "images").is_dir():
        return "yolo"

    # 2. CVAT XML
    for xml_cand in (source / "annotations.xml", source / "cvat.xml"):
        if xml_cand.is_file():
            try:
                if ET.parse(xml_cand).getroot().tag == "annotations":
                    return "cvat"
            except ET.ParseError:
                pass

    # 3. COCO vs Pascal VOC (check contents inside annotations/Annotations — Windows NTFS is case-insensitive!)
    ann_dir = source / "annotations"
    if not ann_dir.is_dir():
        ann_dir = source / "Annotations"
    if ann_dir.is_dir():
        if any(ann_dir.glob("*.json")):
            return "coco"
        if any(ann_dir.glob("*.xml")):
            return "voc"
    if (source / "JPEGImages").is_dir() or (source / "ImageSets").is_dir():
        return "voc"
    if list(source.glob("*coco*.json")) or list(source.glob("*/*_annotations.coco.json")):
        return "coco"

    # 5. CreateML
    if list(source.glob("*createml*.json")) or list(source.glob("*/*createml*.json")):
        return "createml"

    # 6. Label Studio
    for ls_cand in (source / "tasks.json", source / "label_studio.json", source / "project.json"):
        if ls_cand.is_file():
            try:
                payload = json.loads(ls_cand.read_text(encoding="utf-8"))
                if isinstance(payload, list) and (not payload or "data" in payload[0]):
                    return "label_studio"
            except (json.JSONDecodeError, KeyError, TypeError):
                pass

    # 7. LabelMe (per-image JSONs with `shapes`)
    json_files = list(source.glob("*.json")) or list(source.glob("*/*.json"))
    for jf in json_files[:5]:
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and "shapes" in payload:
                return "labelme"
            if isinstance(payload, dict) and "images" in payload and "categories" in payload:
                return "coco"
            if isinstance(payload, list) and payload and isinstance(payload[0], dict):
                if "image" in payload[0] and "annotations" in payload[0]:
                    return "createml"
                if "data" in payload[0]:
                    return "label_studio"
        except (json.JSONDecodeError, OSError):
            continue

    # 8. Flat VOC XMLs (LabelImg / Roboflow VOC)
    xml_files = list(source.glob("*.xml")) or list(source.glob("*/*.xml"))
    for xf in xml_files[:5]:
        try:
            tag = ET.parse(xf).getroot().tag
            if tag == "annotation":
                return "voc"
            if tag == "annotations":
                return "cvat"
        except ET.ParseError:
            continue

    # 9. Flat YOLO (classes.txt + .txt)
    if (source / "classes.txt").is_file():
        return "yolo"

    raise ValueError(f"Could not auto-detect annotation format in directory: {source}")


# ---------------------------------------------------------------------------
# 1. Ultralytics YOLO format (import & export)
# ---------------------------------------------------------------------------


def export_yolo(
    dataset: Dataset,
    output_dir: Path,
    copy_images: bool = True,
    root_path_in_yaml: str = ".",
) -> Path:
    """Export canonical Dataset to Ultralytics YOLO format (Colab / YOLOv8 / YOLO11 ready)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    present_splits: set[str] = set()
    for sample in dataset.samples:
        split = sample.split
        present_splits.add(split)

        img_dir = output_dir / "images" / split
        lbl_dir = output_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        if copy_images:
            _copy_image_if_needed(sample.image_path, img_dir / sample.file_name)

        stem = Path(sample.file_name).stem
        lines: list[str] = []
        for ann in sample.annotations:
            cid, xc, yc, bw, bh = ann.to_yolo(sample.width, sample.height)
            if bw <= 0.0 or bh <= 0.0:
                continue
            lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        (lbl_dir / f"{stem}.txt").write_text(
            ("\n".join(lines) + "\n") if lines else "",
            encoding="utf-8",
            newline="\n",
        )

    # Write classes.txt (LabelImg / X-AnyLabeling / Label Studio compatibility)
    (output_dir / "classes.txt").write_text(
        "\n".join(dataset.classes) + ("\n" if dataset.classes else ""),
        encoding="utf-8",
        newline="\n",
    )

    # Write Ultralytics data.yaml
    yaml_text = dump_yolo_data_yaml(
        classes=dataset.classes,
        has_val="val" in present_splits,
        has_test="test" in present_splits,
        root_path=root_path_in_yaml,
    )
    (output_dir / "data.yaml").write_text(yaml_text, encoding="utf-8", newline="\n")
    return output_dir


def import_yolo(source: Path, classes_override: list[str] | None = None) -> Dataset:
    """Import an Ultralytics YOLO dataset (`data.yaml` or `images/`+`labels/`+`classes.txt`)."""
    source = Path(source)
    if source.is_file():
        yaml_path: Path | None = source
        root_dir = source.parent
    else:
        root_dir = source
        yaml_path = (
            source / "data.yaml"
            if (source / "data.yaml").is_file()
            else (source / "dataset.yaml" if (source / "dataset.yaml").is_file() else None)
        )

    classes: list[str] = []
    split_dirs: dict[SplitName, Path] = {}

    if yaml_path is not None:
        cfg = parse_yolo_data_yaml(yaml_path)
        classes = list(cfg.get("names", []))
        base = root_dir
        raw_path = cfg.get("path")
        if raw_path and raw_path != ".":
            cand = Path(raw_path)
            if not cand.is_absolute():
                cand = (root_dir / cand).resolve()
            if cand.is_dir():
                base = cand
        for key, split_name in (("train", "train"), ("val", "val"), ("valid", "val"), ("test", "test")):
            if key in cfg and cfg[key]:
                rel = Path(cfg[key])
                d = rel if rel.is_absolute() else (base / rel)
                if d.is_dir():
                    split_dirs[split_name] = d  # type: ignore[index]

    if not classes and (root_dir / "classes.txt").is_file():
        classes = [
            line.strip()
            for line in (root_dir / "classes.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if not classes and (root_dir / "notes.json").is_file():
        notes = json.loads((root_dir / "notes.json").read_text(encoding="utf-8"))
        cats = sorted(notes.get("categories", []), key=lambda c: int(c["id"]))
        classes = [str(c["name"]) for c in cats]

    if classes_override:
        classes = list(classes_override)

    # Fallback discovery for split folders
    if not split_dirs:
        for split_name in ("train", "val", "test"):
            for cand in (root_dir / "images" / split_name, root_dir / split_name / "images"):
                if cand.is_dir():
                    split_dirs[split_name] = cand  # type: ignore[index]
                    break
        if not split_dirs:
            if (root_dir / "images").is_dir():
                split_dirs["train"] = root_dir / "images"
            else:
                split_dirs["train"] = root_dir

    samples: list[ImageSample] = []
    seen_ids: set[str] = set()

    for split_name, img_dir in split_dirs.items():
        # Resolve matching label dir
        lbl_candidates = [
            root_dir / "labels" / split_name,
            img_dir.parent / "labels",
            root_dir / "labels",
            img_dir,
        ]
        if img_dir.name == split_name and img_dir.parent.name == "images":
            lbl_candidates.insert(0, img_dir.parent.parent / "labels" / split_name)
        lbl_dir = next((d for d in lbl_candidates if d.is_dir()), img_dir)

        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            w, h = _read_image_size(img_path)
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            anns: list[BBoxAnnotation] = []
            if lbl_path.is_file():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(float(parts[0]))
                    xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
                    conf = float(parts[5]) if len(parts) >= 6 else None
                    while len(classes) <= cid:
                        classes.append(f"class_{len(classes)}")
                    anns.append(
                        BBoxAnnotation.from_yolo(
                            class_id=cid,
                            class_name=classes[cid],
                            xc=xc,
                            yc=yc,
                            bw=bw,
                            bh=bh,
                            img_w=w,
                            img_h=h,
                            confidence=conf,
                        )
                    )
            img_id = f"{split_name}/{img_path.stem}"
            if img_id in seen_ids:
                continue
            seen_ids.add(img_id)
            samples.append(
                ImageSample(
                    image_id=img_id,
                    file_name=img_path.name,
                    width=w,
                    height=h,
                    split=split_name,
                    image_path=img_path.resolve(),
                    annotations=anns,
                )
            )

    return Dataset(name=root_dir.name, classes=classes, samples=samples, metadata={"source_format": "yolo"})


# ---------------------------------------------------------------------------
# 2. MS COCO JSON format (Roboflow, CVAT, Label Studio, Supervisely, FiftyOne)
# ---------------------------------------------------------------------------


def _build_coco_payload(dataset: Dataset, samples: list[ImageSample], split_label: str) -> dict[str, Any]:
    categories = [
        {"id": idx + 1, "name": cname, "supercategory": "driving"} for idx, cname in enumerate(dataset.classes)
    ]
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1

    for img_idx, sample in enumerate(samples, start=1):
        images.append(
            {
                "id": img_idx,
                "file_name": sample.file_name,
                "width": sample.width,
                "height": sample.height,
                "split": sample.split,
            }
        )
        for ann in sample.annotations:
            box = ann.clamped(sample.width, sample.height)
            if box.width <= 0.0 or box.height <= 0.0:
                continue
            entry: dict[str, Any] = {
                "id": ann_id,
                "image_id": img_idx,
                "category_id": box.class_id + 1,
                "bbox": [round(box.x1, 2), round(box.y1, 2), round(box.width, 2), round(box.height, 2)],
                "area": round(box.area, 2),
                "iscrowd": 0,
                "segmentation": [],
            }
            if box.confidence is not None:
                entry["score"] = round(box.confidence, 4)
            if box.attributes:
                entry["attributes"] = dict(box.attributes)
            annotations.append(entry)
            ann_id += 1

    return {
        "info": {
            "description": f"{dataset.name} ({split_label})",
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "date_created": datetime.now(timezone.utc).isoformat(),
            "contributor": "gta5_autopilot.dataset",
        },
        "licenses": [{"id": 1, "name": "Custom", "url": ""}],
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }


def export_coco(dataset: Dataset, output_dir: Path, copy_images: bool = True) -> Path:
    """Export canonical Dataset to MS COCO JSON format (per-split + combined JSON)."""
    output_dir = Path(output_dir)
    ann_dir = output_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    by_split: dict[str, list[ImageSample]] = defaultdict(list)
    for sample in dataset.samples:
        by_split[sample.split].append(sample)
        if copy_images:
            _copy_image_if_needed(sample.image_path, output_dir / "images" / sample.split / sample.file_name)

    for split_name, split_samples in by_split.items():
        payload = _build_coco_payload(dataset, split_samples, split_name)
        (ann_dir / f"instances_{split_name}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    all_payload = _build_coco_payload(dataset, dataset.samples, "all")
    (ann_dir / "instances_all.json").write_text(
        json.dumps(all_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return output_dir


def import_coco(source: Path) -> Dataset:
    """Import MS COCO JSON (single file, `annotations/instances_*.json`, or Roboflow split folders)."""
    source = Path(source)
    json_entries: list[tuple[SplitName, Path, list[Path]]] = []

    if source.is_file():
        root_dir = source.parent
        split_guess = _normalize_split(
            "val" if "val" in source.stem.lower() else ("test" if "test" in source.stem.lower() else "train")
        )
        json_entries.append(
            (split_guess, source, [root_dir, root_dir.parent / "images" / split_guess, root_dir.parent / "images"])
        )
    else:
        root_dir = source
        ann_dir = source / "annotations"
        # Standard COCO layout: annotations/instances_train.json, instances_val.json, instances_test.json
        if ann_dir.is_dir():
            split_files = [
                p for p in sorted(ann_dir.glob("*.json")) if "all" not in p.stem.lower()
            ]
            if not split_files:
                split_files = sorted(ann_dir.glob("*.json"))
            for jf in split_files:
                stem_l = jf.stem.lower()
                sp: SplitName = "val" if "val" in stem_l else ("test" if "test" in stem_l else "train")
                json_entries.append((sp, jf, [source / "images" / sp, source / "images", source / sp, source]))
        # Roboflow COCO layout: train/_annotations.coco.json, valid/_annotations.coco.json
        if not json_entries:
            for sub_name, sp in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")):
                sub_dir = source / sub_name
                if sub_dir.is_dir():
                    for jf in sorted(sub_dir.glob("*.json")):
                        json_entries.append((sp, jf, [sub_dir, source / "images" / sp, source / "images"]))  # type: ignore[arg-type]
        if not json_entries:
            for jf in sorted(source.glob("*.json")):
                json_entries.append(("train", jf, [source, source / "images"]))

    if not json_entries:
        raise FileNotFoundError(f"No COCO JSON files found under: {source}")

    classes: list[str] = []
    samples: list[ImageSample] = []

    for default_split, jf, search_dirs in json_entries:
        payload = json.loads(jf.read_text(encoding="utf-8"))
        cat_id_to_name: dict[int, str] = {}
        for cat in sorted(payload.get("categories", []), key=lambda c: int(c["id"])):
            cname = str(cat["name"])
            cat_id_to_name[int(cat["id"])] = cname
            _ensure_class_id(classes, cname)

        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in payload.get("annotations", []):
            anns_by_img[int(ann["image_id"])].append(ann)

        for img_info in payload.get("images", []):
            iid = int(img_info["id"])
            fname = Path(str(img_info["file_name"])).name
            split_name = _normalize_split(str(img_info.get("split", default_split)))
            img_path = _find_image_for_stem(search_dirs, Path(fname).stem, exact_name=fname)
            w = int(img_info.get("width", 0))
            h = int(img_info.get("height", 0))
            if (w <= 0 or h <= 0) and img_path is not None:
                w, h = _read_image_size(img_path)

            box_list: list[BBoxAnnotation] = []
            for ann in anns_by_img.get(iid, []):
                bbox = ann.get("bbox")
                if not bbox or len(bbox) < 4:
                    continue
                bx, by, bw, bh = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                cname = cat_id_to_name.get(int(ann["category_id"]), f"class_{ann['category_id']}")
                cid = _ensure_class_id(classes, cname)
                attrs = {str(k): str(v) for k, v in ann.get("attributes", {}).items()} if isinstance(ann.get("attributes"), dict) else {}
                score = float(ann["score"]) if "score" in ann and ann["score"] is not None else None
                box_list.append(
                    BBoxAnnotation(
                        class_id=cid,
                        class_name=cname,
                        x1=bx,
                        y1=by,
                        x2=bx + bw,
                        y2=by + bh,
                        confidence=score,
                        attributes=attrs,
                    ).clamped(w, h)
                )

            samples.append(
                ImageSample(
                    image_id=f"{split_name}/{Path(fname).stem}",
                    file_name=fname,
                    width=w,
                    height=h,
                    split=split_name,
                    image_path=img_path.resolve() if img_path else None,
                    annotations=box_list,
                )
            )

    return Dataset(name=root_dir.name, classes=classes, samples=samples, metadata={"source_format": "coco"})


# ---------------------------------------------------------------------------
# 3. Pascal VOC XML format (LabelImg, CVAT, Roboflow, SuperAnnotate)
# ---------------------------------------------------------------------------


def export_voc(dataset: Dataset, output_dir: Path, copy_images: bool = True) -> Path:
    """Export canonical Dataset to Pascal VOC XML format (LabelImg & CVAT ready)."""
    output_dir = Path(output_dir)
    ann_dir = output_dir / "Annotations"
    img_dir = output_dir / "JPEGImages"
    sets_dir = output_dir / "ImageSets" / "Main"
    ann_dir.mkdir(parents=True, exist_ok=True)
    sets_dir.mkdir(parents=True, exist_ok=True)
    if copy_images:
        img_dir.mkdir(parents=True, exist_ok=True)

    stems_by_split: dict[str, list[str]] = defaultdict(list)

    for sample in dataset.samples:
        stem = Path(sample.file_name).stem
        stems_by_split[sample.split].append(stem)

        if copy_images:
            _copy_image_if_needed(sample.image_path, img_dir / sample.file_name)

        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = "JPEGImages"
        ET.SubElement(root, "filename").text = sample.file_name
        ET.SubElement(root, "path").text = f"JPEGImages/{sample.file_name}"
        src_el = ET.SubElement(root, "source")
        ET.SubElement(src_el, "database").text = dataset.name

        size_el = ET.SubElement(root, "size")
        ET.SubElement(size_el, "width").text = str(sample.width)
        ET.SubElement(size_el, "height").text = str(sample.height)
        ET.SubElement(size_el, "depth").text = "3"
        ET.SubElement(root, "segmented").text = "0"

        for ann in sample.annotations:
            box = ann.clamped(sample.width, sample.height)
            if box.width <= 0.0 or box.height <= 0.0:
                continue
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = box.class_name
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"
            bb = ET.SubElement(obj, "bndbox")
            ET.SubElement(bb, "xmin").text = str(int(round(box.x1)))
            ET.SubElement(bb, "ymin").text = str(int(round(box.y1)))
            ET.SubElement(bb, "xmax").text = str(int(round(box.x2)))
            ET.SubElement(bb, "ymax").text = str(int(round(box.y2)))

        (ann_dir / f"{stem}.xml").write_text(_pretty_xml(root), encoding="utf-8", newline="\n")

    for split_name, stems in stems_by_split.items():
        (sets_dir / f"{split_name}.txt").write_text("\n".join(stems) + "\n", encoding="utf-8", newline="\n")

    trainval = stems_by_split.get("train", []) + stems_by_split.get("val", [])
    if trainval:
        (sets_dir / "trainval.txt").write_text("\n".join(trainval) + "\n", encoding="utf-8", newline="\n")

    (output_dir / "predefined_classes.txt").write_text(
        "\n".join(dataset.classes) + ("\n" if dataset.classes else ""),
        encoding="utf-8",
        newline="\n",
    )
    return output_dir


def import_voc(source: Path) -> Dataset:
    """Import Pascal VOC XML (standard VOC tree, LabelImg flat dir, or Roboflow split dirs)."""
    source = Path(source)
    root_dir = source.parent if source.is_file() else source

    # Load ImageSets split lookup if present
    stem_to_split: dict[str, SplitName] = {}
    sets_dir = root_dir / "ImageSets" / "Main"
    if sets_dir.is_dir():
        for sp in ("train", "val", "test"):
            sf = sets_dir / f"{sp}.txt"
            if sf.is_file():
                for line in sf.read_text(encoding="utf-8").splitlines():
                    tok = line.strip().split()
                    if tok:
                        stem_to_split[tok[0]] = sp  # type: ignore[assignment]

    classes: list[str] = []
    for cls_file in (root_dir / "predefined_classes.txt", root_dir / "labels.txt", root_dir / "classes.txt"):
        if cls_file.is_file():
            classes = [line.strip() for line in cls_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            break

    xml_entries: list[tuple[Path, SplitName, list[Path]]] = []
    if source.is_file():
        xml_entries.append((source, "train", [root_dir, root_dir / "JPEGImages"]))
    elif (root_dir / "Annotations").is_dir():
        search = [root_dir / "JPEGImages", root_dir / "images", root_dir]
        for xf in sorted((root_dir / "Annotations").glob("*.xml")):
            xml_entries.append((xf, stem_to_split.get(xf.stem, "train"), search))
    else:
        # Check split subfolders (Roboflow VOC) or flat LabelImg dir
        for sub_name, sp in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")):
            sub = root_dir / sub_name
            if sub.is_dir():
                for xf in sorted(sub.glob("*.xml")):
                    xml_entries.append((xf, sp, [sub, root_dir / "JPEGImages"]))  # type: ignore[arg-type]
        if not xml_entries:
            for xf in sorted(root_dir.glob("*.xml")):
                xml_entries.append((xf, stem_to_split.get(xf.stem, "train"), [root_dir, root_dir / "JPEGImages"]))

    samples: list[ImageSample] = []
    for xf, split_name, search_dirs in xml_entries:
        root = ET.parse(xf).getroot()
        fname = (root.findtext("filename") or f"{xf.stem}.jpg").strip()
        fname = Path(fname).name
        img_path = _find_image_for_stem(search_dirs, Path(fname).stem, exact_name=fname)

        size_el = root.find("size")
        w = int(float(size_el.findtext("width") or 0)) if size_el is not None else 0
        h = int(float(size_el.findtext("height") or 0)) if size_el is not None else 0
        if (w <= 0 or h <= 0) and img_path is not None:
            w, h = _read_image_size(img_path)

        anns: list[BBoxAnnotation] = []
        for obj in root.findall("object"):
            cname = (obj.findtext("name") or "").strip()
            bb = obj.find("bndbox")
            if not cname or bb is None:
                continue
            cid = _ensure_class_id(classes, cname)
            anns.append(
                BBoxAnnotation(
                    class_id=cid,
                    class_name=cname,
                    x1=float(bb.findtext("xmin") or 0.0),
                    y1=float(bb.findtext("ymin") or 0.0),
                    x2=float(bb.findtext("xmax") or 0.0),
                    y2=float(bb.findtext("ymax") or 0.0),
                ).clamped(w, h)
            )

        samples.append(
            ImageSample(
                image_id=f"{split_name}/{Path(fname).stem}",
                file_name=fname,
                width=w,
                height=h,
                split=split_name,
                image_path=img_path.resolve() if img_path else None,
                annotations=anns,
            )
        )

    return Dataset(name=root_dir.name, classes=classes, samples=samples, metadata={"source_format": "voc"})


# ---------------------------------------------------------------------------
# 4. CVAT for Images 1.1 XML format (CVAT native import/export)
# ---------------------------------------------------------------------------


def export_cvat(dataset: Dataset, output_dir: Path, copy_images: bool = True) -> Path:
    """Export canonical Dataset to CVAT for Images 1.1 XML format."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = output_dir / "images"
    if copy_images:
        img_dir.mkdir(parents=True, exist_ok=True)

    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = dataset.name
    ET.SubElement(task, "size").text = str(len(dataset.samples))
    ET.SubElement(task, "mode").text = "annotation"
    labels_el = ET.SubElement(task, "labels")
    for idx, cname in enumerate(dataset.classes):
        lbl = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl, "name").text = cname
        ET.SubElement(lbl, "color").text = _LABEL_COLORS[idx % len(_LABEL_COLORS)]
        ET.SubElement(lbl, "type").text = "rectangle"

    for idx, sample in enumerate(dataset.samples):
        if copy_images:
            _copy_image_if_needed(sample.image_path, img_dir / sample.file_name)

        img_el = ET.SubElement(
            root,
            "image",
            {
                "id": str(idx),
                "name": sample.file_name,
                "width": str(sample.width),
                "height": str(sample.height),
                "subset": sample.split,
            },
        )
        for ann in sample.annotations:
            box = ann.clamped(sample.width, sample.height)
            if box.width <= 0.0 or box.height <= 0.0:
                continue
            box_el = ET.SubElement(
                img_el,
                "box",
                {
                    "label": box.class_name,
                    "occluded": "0",
                    "source": "auto" if box.confidence is not None else "manual",
                    "xtl": f"{box.x1:.2f}",
                    "ytl": f"{box.y1:.2f}",
                    "xbr": f"{box.x2:.2f}",
                    "ybr": f"{box.y2:.2f}",
                    "z_order": "0",
                },
            )
            if box.confidence is not None:
                a_el = ET.SubElement(box_el, "attribute", {"name": "confidence"})
                a_el.text = f"{box.confidence:.4f}"
            for k, v in box.attributes.items():
                a_el = ET.SubElement(box_el, "attribute", {"name": k})
                a_el.text = str(v)

    (output_dir / "annotations.xml").write_text(_pretty_xml(root), encoding="utf-8", newline="\n")
    return output_dir


def import_cvat(source: Path) -> Dataset:
    """Import CVAT for Images 1.1 XML (`annotations.xml`)."""
    source = Path(source)
    if source.is_file():
        xml_path = source
        root_dir = source.parent
    else:
        root_dir = source
        xml_path = source / "annotations.xml"
        if not xml_path.is_file():
            cands = sorted(source.glob("*.xml"))
            if not cands:
                raise FileNotFoundError(f"No CVAT XML found under: {source}")
            xml_path = cands[0]

    root = ET.parse(xml_path).getroot()
    classes: list[str] = []
    for lbl in root.findall(".//meta//labels/label/name"):
        if lbl.text and lbl.text.strip():
            _ensure_class_id(classes, lbl.text.strip())

    search_dirs = [root_dir / "images", root_dir]
    samples: list[ImageSample] = []

    for img_el in root.findall("image"):
        fname = Path(img_el.attrib["name"]).name
        w = int(float(img_el.attrib.get("width", 0)))
        h = int(float(img_el.attrib.get("height", 0)))
        split_name = _normalize_split(img_el.attrib.get("subset", "train"))
        img_path = _find_image_for_stem(search_dirs, Path(fname).stem, exact_name=fname)
        if (w <= 0 or h <= 0) and img_path is not None:
            w, h = _read_image_size(img_path)

        anns: list[BBoxAnnotation] = []
        for box_el in img_el.findall("box"):
            cname = box_el.attrib["label"].strip()
            cid = _ensure_class_id(classes, cname)
            attrs: dict[str, str] = {}
            conf: float | None = None
            for attr_el in box_el.findall("attribute"):
                aname = attr_el.attrib.get("name", "")
                aval = (attr_el.text or "").strip()
                if aname == "confidence":
                    try:
                        conf = float(aval)
                    except ValueError:
                        pass
                elif aname:
                    attrs[aname] = aval
            anns.append(
                BBoxAnnotation(
                    class_id=cid,
                    class_name=cname,
                    x1=float(box_el.attrib["xtl"]),
                    y1=float(box_el.attrib["ytl"]),
                    x2=float(box_el.attrib["xbr"]),
                    y2=float(box_el.attrib["ybr"]),
                    confidence=conf,
                    attributes=attrs,
                ).clamped(w, h)
            )

        samples.append(
            ImageSample(
                image_id=f"{split_name}/{Path(fname).stem}",
                file_name=fname,
                width=w,
                height=h,
                split=split_name,
                image_path=img_path.resolve() if img_path else None,
                annotations=anns,
            )
        )

    task_name = root.findtext(".//meta/task/name") or root_dir.name
    return Dataset(name=task_name, classes=classes, samples=samples, metadata={"source_format": "cvat"})


# ---------------------------------------------------------------------------
# 5. Label Studio JSON format (+ ready-to-paste label_config.xml)
# ---------------------------------------------------------------------------


def export_label_studio(
    dataset: Dataset,
    output_dir: Path,
    copy_images: bool = True,
    as_predictions: bool = False,
    image_url_prefix: str = "/data/local-files/?d=images",
) -> Path:
    """Export canonical Dataset to Label Studio tasks JSON + `label_config.xml`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[dict[str, Any]] = []
    for idx, sample in enumerate(dataset.samples, start=1):
        if copy_images:
            _copy_image_if_needed(sample.image_path, output_dir / "images" / sample.split / sample.file_name)

        results: list[dict[str, Any]] = []
        for a_idx, ann in enumerate(sample.annotations, start=1):
            box = ann.clamped(sample.width, sample.height)
            if box.width <= 0.0 or box.height <= 0.0:
                continue
            w_f = float(max(1, sample.width))
            h_f = float(max(1, sample.height))
            item: dict[str, Any] = {
                "id": f"r{idx}_{a_idx}",
                "type": "rectanglelabels",
                "from_name": "label",
                "to_name": "image",
                "original_width": sample.width,
                "original_height": sample.height,
                "image_rotation": 0,
                "value": {
                    "x": round((box.x1 / w_f) * 100.0, 4),
                    "y": round((box.y1 / h_f) * 100.0, 4),
                    "width": round((box.width / w_f) * 100.0, 4),
                    "height": round((box.height / h_f) * 100.0, 4),
                    "rotation": 0,
                    "rectanglelabels": [box.class_name],
                },
            }
            if box.confidence is not None:
                item["score"] = round(box.confidence, 4)
            results.append(item)

        task: dict[str, Any] = {
            "id": idx,
            "data": {
                "image": f"{image_url_prefix}/{sample.split}/{sample.file_name}",
                "file_name": sample.file_name,
                "split": sample.split,
                "width": sample.width,
                "height": sample.height,
            },
        }
        if as_predictions:
            task["predictions"] = [{"model_version": dataset.name, "result": results}]
        else:
            task["annotations"] = [{"id": idx, "result": results}]
        tasks.append(task)

    (output_dir / "tasks.json").write_text(
        json.dumps(tasks, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Generate ready-to-use Label Studio Labeling Interface XML
    cfg_lines = [
        "<View>",
        '  <Image name="image" value="$image" zoom="true" zoomControl="true"/>',
        '  <RectangleLabels name="label" toName="image">',
    ]
    for idx, cname in enumerate(dataset.classes):
        color = _LABEL_COLORS[idx % len(_LABEL_COLORS)]
        cfg_lines.append(f'    <Label value="{cname}" background="{color}"/>')
    cfg_lines.extend(["  </RectangleLabels>", "</View>", ""])
    (output_dir / "label_config.xml").write_text("\n".join(cfg_lines), encoding="utf-8", newline="\n")
    return output_dir


def import_label_studio(source: Path) -> Dataset:
    """Import Label Studio JSON export (`tasks.json` / project export JSON)."""
    source = Path(source)
    if source.is_file():
        json_path = source
        root_dir = source.parent
    else:
        root_dir = source
        json_path = next(
            (p for p in (source / "tasks.json", source / "label_studio.json", source / "project.json") if p.is_file()),
            None,
        )
        if json_path is None:
            cands = sorted(source.glob("*.json"))
            if not cands:
                raise FileNotFoundError(f"No Label Studio JSON found under: {source}")
            json_path = cands[0]

    tasks = json.loads(json_path.read_text(encoding="utf-8"))
    classes: list[str] = []
    samples: list[ImageSample] = []

    for task in tasks:
        data = task.get("data", {})
        raw_img = str(data.get("file_name") or data.get("image") or f"task_{task.get('id', len(samples))}.jpg")
        # Strip query params or URL paths
        fname = Path(raw_img.split("?d=")[-1].split("?")[0]).name
        split_name = _normalize_split(str(data.get("split", "train")))

        search_dirs = [root_dir / "images" / split_name, root_dir / "images", root_dir]
        img_path = _find_image_for_stem(search_dirs, Path(fname).stem, exact_name=fname)

        # Prefer completed annotations; fall back to predictions
        containers = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        results = containers[-1].get("result", []) if containers else (
            task["predictions"][-1].get("result", []) if task.get("predictions") else []
        )

        w = int(data.get("width", 0))
        h = int(data.get("height", 0))
        if (w <= 0 or h <= 0) and results:
            w = int(results[0].get("original_width", 0))
            h = int(results[0].get("original_height", 0))
        if (w <= 0 or h <= 0) and img_path is not None:
            w, h = _read_image_size(img_path)

        anns: list[BBoxAnnotation] = []
        for res in results:
            if res.get("type") not in ("rectanglelabels", "rectangle"):
                continue
            val = res.get("value", {})
            labels = val.get("rectanglelabels") or []
            if not labels:
                continue
            cname = str(labels[0])
            cid = _ensure_class_id(classes, cname)
            rw = int(res.get("original_width") or w)
            rh = int(res.get("original_height") or h)
            x1 = (float(val["x"]) / 100.0) * rw
            y1 = (float(val["y"]) / 100.0) * rh
            x2 = x1 + (float(val["width"]) / 100.0) * rw
            y2 = y1 + (float(val["height"]) / 100.0) * rh
            score = float(res["score"]) if "score" in res and res["score"] is not None else None
            anns.append(
                BBoxAnnotation(
                    class_id=cid,
                    class_name=cname,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=score,
                ).clamped(rw, rh)
            )
            if w <= 0:
                w, h = rw, rh

        samples.append(
            ImageSample(
                image_id=f"{split_name}/{Path(fname).stem}",
                file_name=fname,
                width=w,
                height=h,
                split=split_name,
                image_path=img_path.resolve() if img_path else None,
                annotations=anns,
            )
        )

    return Dataset(name=root_dir.name, classes=classes, samples=samples, metadata={"source_format": "label_studio"})


# ---------------------------------------------------------------------------
# 6. LabelMe / X-AnyLabeling per-image JSON format
# ---------------------------------------------------------------------------


def export_labelme(dataset: Dataset, output_dir: Path, copy_images: bool = True) -> Path:
    """Export canonical Dataset to LabelMe / X-AnyLabeling per-image JSON format."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for sample in dataset.samples:
        split_dir = output_dir / sample.split
        split_dir.mkdir(parents=True, exist_ok=True)
        if copy_images:
            _copy_image_if_needed(sample.image_path, split_dir / sample.file_name)

        shapes: list[dict[str, Any]] = []
        for ann in sample.annotations:
            box = ann.clamped(sample.width, sample.height)
            if box.width <= 0.0 or box.height <= 0.0:
                continue
            shape: dict[str, Any] = {
                "label": box.class_name,
                "points": [[round(box.x1, 2), round(box.y1, 2)], [round(box.x2, 2), round(box.y2, 2)]],
                "group_id": None,
                "description": json.dumps(box.attributes, ensure_ascii=False) if box.attributes else "",
                "shape_type": "rectangle",
                "flags": {},
            }
            if box.confidence is not None:
                shape["score"] = round(box.confidence, 4)
            shapes.append(shape)

        payload = {
            "version": "5.4.1",
            "flags": {},
            "shapes": shapes,
            "imagePath": sample.file_name,
            "imageData": None,
            "imageHeight": sample.height,
            "imageWidth": sample.width,
        }
        stem = Path(sample.file_name).stem
        (split_dir / f"{stem}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    (output_dir / "classes.txt").write_text(
        "\n".join(dataset.classes) + ("\n" if dataset.classes else ""),
        encoding="utf-8",
        newline="\n",
    )
    return output_dir


def import_labelme(source: Path) -> Dataset:
    """Import LabelMe / X-AnyLabeling per-image JSONs (rectangles & polygon bounding boxes)."""
    source = Path(source)
    root_dir = source.parent if source.is_file() else source
    json_entries: list[tuple[Path, SplitName]] = []

    if source.is_file():
        json_entries.append((source, "train"))
    else:
        for sub_name, sp in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")):
            sub = root_dir / sub_name
            if sub.is_dir():
                for jf in sorted(sub.glob("*.json")):
                    json_entries.append((jf, sp))  # type: ignore[arg-type]
        if not json_entries:
            for jf in sorted(root_dir.glob("*.json")):
                json_entries.append((jf, "train"))

    classes: list[str] = []
    if (root_dir / "classes.txt").is_file():
        classes = [
            line.strip()
            for line in (root_dir / "classes.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    samples: list[ImageSample] = []
    for jf, split_name in json_entries:
        payload = json.loads(jf.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "shapes" not in payload:
            continue
        fname = Path(str(payload.get("imagePath") or f"{jf.stem}.jpg")).name
        img_path = _find_image_for_stem([jf.parent, root_dir / "images" / split_name, root_dir], Path(fname).stem, fname)
        w = int(payload.get("imageWidth") or 0)
        h = int(payload.get("imageHeight") or 0)
        if (w <= 0 or h <= 0) and img_path is not None:
            w, h = _read_image_size(img_path)

        anns: list[BBoxAnnotation] = []
        for shape in payload.get("shapes", []):
            pts = shape.get("points") or []
            if len(pts) < 2:
                continue
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            cname = str(shape.get("label", "")).strip()
            if not cname:
                continue
            cid = _ensure_class_id(classes, cname)
            score = float(shape["score"]) if "score" in shape and shape["score"] is not None else None
            anns.append(
                BBoxAnnotation(
                    class_id=cid,
                    class_name=cname,
                    x1=min(xs),
                    y1=min(ys),
                    x2=max(xs),
                    y2=max(ys),
                    confidence=score,
                ).clamped(w, h)
            )

        samples.append(
            ImageSample(
                image_id=f"{split_name}/{Path(fname).stem}",
                file_name=fname,
                width=w,
                height=h,
                split=split_name,
                image_path=img_path.resolve() if img_path else None,
                annotations=anns,
            )
        )

    return Dataset(name=root_dir.name, classes=classes, samples=samples, metadata={"source_format": "labelme"})


# ---------------------------------------------------------------------------
# 7. CreateML JSON format (Apple CreateML & Roboflow)
# ---------------------------------------------------------------------------


def export_createml(dataset: Dataset, output_dir: Path, copy_images: bool = True) -> Path:
    """Export canonical Dataset to CreateML JSON format (center x, y, width, height in pixels)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    by_split: dict[str, list[ImageSample]] = defaultdict(list)
    for sample in dataset.samples:
        by_split[sample.split].append(sample)

    for split_name, split_samples in by_split.items():
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        for sample in split_samples:
            if copy_images:
                _copy_image_if_needed(sample.image_path, split_dir / sample.file_name)
            ann_entries: list[dict[str, Any]] = []
            for ann in sample.annotations:
                box = ann.clamped(sample.width, sample.height)
                if box.width <= 0.0 or box.height <= 0.0:
                    continue
                ann_entries.append(
                    {
                        "label": box.class_name,
                        "coordinates": {
                            "x": round((box.x1 + box.x2) * 0.5, 2),
                            "y": round((box.y1 + box.y2) * 0.5, 2),
                            "width": round(box.width, 2),
                            "height": round(box.height, 2),
                        },
                    }
                )
            records.append(
                {
                    "image": sample.file_name,
                    "width": sample.width,
                    "height": sample.height,
                    "annotations": ann_entries,
                }
            )
        (split_dir / "_annotations.createml.json").write_text(
            json.dumps(records, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return output_dir


def import_createml(source: Path) -> Dataset:
    """Import CreateML JSON (`_annotations.createml.json` per split or single file)."""
    source = Path(source)
    root_dir = source.parent if source.is_file() else source
    entries: list[tuple[SplitName, Path]] = []

    if source.is_file():
        entries.append(("train", source))
    else:
        for sub_name, sp in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")):
            sub = root_dir / sub_name
            if sub.is_dir():
                for jf in sorted(sub.glob("*createml*.json")):
                    entries.append((sp, jf))  # type: ignore[arg-type]
        if not entries:
            for jf in sorted(root_dir.glob("*createml*.json")):
                entries.append(("train", jf))

    if not entries:
        raise FileNotFoundError(f"No CreateML JSON files found under: {source}")

    classes: list[str] = []
    samples: list[ImageSample] = []

    for split_name, jf in entries:
        records = json.loads(jf.read_text(encoding="utf-8"))
        for rec in records:
            fname = Path(str(rec["image"])).name
            img_path = _find_image_for_stem([jf.parent, root_dir / "images" / split_name, root_dir], Path(fname).stem, fname)
            w = int(rec.get("width") or 0)
            h = int(rec.get("height") or 0)
            if (w <= 0 or h <= 0) and img_path is not None:
                w, h = _read_image_size(img_path)

            anns: list[BBoxAnnotation] = []
            for item in rec.get("annotations", []):
                cname = str(item["label"]).strip()
                coords = item["coordinates"]
                cx = float(coords["x"])
                cy = float(coords["y"])
                bw = float(coords["width"])
                bh = float(coords["height"])
                cid = _ensure_class_id(classes, cname)
                x1, y1, x2, y2 = cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5
                ann = BBoxAnnotation(class_id=cid, class_name=cname, x1=x1, y1=y1, x2=x2, y2=y2)
                anns.append(ann.clamped(w, h) if (w > 0 and h > 0) else ann)

            samples.append(
                ImageSample(
                    image_id=f"{split_name}/{Path(fname).stem}",
                    file_name=fname,
                    width=w,
                    height=h,
                    split=split_name,
                    image_path=img_path.resolve() if img_path else None,
                    annotations=anns,
                )
            )

    return Dataset(name=root_dir.name, classes=classes, samples=samples, metadata={"source_format": "createml"})


# ---------------------------------------------------------------------------
# Unified Dispatch: load_dataset / export_dataset / convert_dataset
# ---------------------------------------------------------------------------


def load_dataset(source: Path | str, fmt: FormatName | Literal["auto"] = "auto") -> Dataset:
    """Load a labeled dataset from any supported platform format."""
    src = Path(source)
    resolved: FormatName = detect_format(src) if fmt == "auto" else fmt
    loaders = {
        "yolo": import_yolo,
        "coco": import_coco,
        "voc": import_voc,
        "cvat": import_cvat,
        "label_studio": import_label_studio,
        "labelme": import_labelme,
        "createml": import_createml,
    }
    if resolved not in loaders:
        raise ValueError(f"Unsupported input format: {resolved}. Supported: {', '.join(SUPPORTED_FORMATS)}")
    return loaders[resolved](src)


def export_dataset(
    dataset: Dataset,
    output_dir: Path | str,
    fmt: FormatName,
    copy_images: bool = True,
    as_predictions: bool = False,
) -> Path:
    """Export canonical Dataset to any supported platform format."""
    out = Path(output_dir)
    if fmt == "yolo":
        return export_yolo(dataset, out, copy_images=copy_images)
    if fmt == "coco":
        return export_coco(dataset, out, copy_images=copy_images)
    if fmt == "voc":
        return export_voc(dataset, out, copy_images=copy_images)
    if fmt == "cvat":
        return export_cvat(dataset, out, copy_images=copy_images)
    if fmt == "label_studio":
        return export_label_studio(dataset, out, copy_images=copy_images, as_predictions=as_predictions)
    if fmt == "labelme":
        return export_labelme(dataset, out, copy_images=copy_images)
    if fmt == "createml":
        return export_createml(dataset, out, copy_images=copy_images)
    raise ValueError(f"Unsupported output format: {fmt}. Supported: {', '.join(SUPPORTED_FORMATS)}")


def remap_dataset_classes(
    dataset: Dataset,
    target_classes: list[str] | None = None,
    normalize_names: bool = True,
    drop_unmapped: bool = False,
) -> Dataset:
    """Remap and normalize class names/IDs across platforms into a target schema."""
    collapse_tl = target_classes is not None and "traffic_light" in target_classes and "traffic_light_red" not in target_classes
    new_classes: list[str] = list(target_classes) if target_classes is not None else []
    new_samples: list[ImageSample] = []

    for sample in dataset.samples:
        remapped_anns: list[BBoxAnnotation] = []
        for ann in sample.annotations:
            cname = normalize_class_name(ann.class_name, collapse_tl_colors=collapse_tl) if normalize_names else ann.class_name
            if target_classes is not None:
                if cname not in new_classes:
                    if drop_unmapped:
                        continue
                    new_classes.append(cname)
                new_cid = new_classes.index(cname)
            else:
                new_cid = _ensure_class_id(new_classes, cname)
            remapped_anns.append(
                BBoxAnnotation(
                    class_id=new_cid,
                    class_name=cname,
                    x1=ann.x1,
                    y1=ann.y1,
                    x2=ann.x2,
                    y2=ann.y2,
                    confidence=ann.confidence,
                    attributes=dict(ann.attributes),
                )
            )
        new_samples.append(
            ImageSample(
                image_id=sample.image_id,
                file_name=sample.file_name,
                width=sample.width,
                height=sample.height,
                split=sample.split,
                image_path=sample.image_path,
                annotations=remapped_anns,
                metadata=dict(sample.metadata),
            )
        )

    return Dataset(name=dataset.name, classes=new_classes, samples=new_samples, metadata=dict(dataset.metadata))


def convert_dataset(
    source: Path | str,
    output_dir: Path | str,
    to_format: FormatName,
    from_format: FormatName | Literal["auto"] = "auto",
    target_schema: SchemaName | None = None,
    copy_images: bool = True,
    as_predictions: bool = False,
) -> Dataset:
    """Convert any dataset from one platform format to another."""
    ds = load_dataset(source, fmt=from_format)
    if target_schema is not None:
        ds = remap_dataset_classes(ds, target_classes=SCHEMAS[target_schema], normalize_names=True, drop_unmapped=True)
    export_dataset(ds, output_dir, fmt=to_format, copy_images=copy_images, as_predictions=as_predictions)
    return ds


def merge_datasets(
    sources: list[Path | str],
    output_dir: Path | str,
    name: str = "merged_driving",
    target_schema: SchemaName | None = "driving8",
    drop_unmapped: bool = False,
    output_format: FormatName = "yolo",
    copy_images: bool = True,
) -> Dataset:
    """Merge multiple datasets (even from mixed labeling platforms) into one unified dataset."""
    loaded: list[Dataset] = []
    for src in sources:
        loaded.append(load_dataset(src, fmt="auto"))

    target_classes = list(SCHEMAS[target_schema]) if target_schema is not None else None
    unified_classes: list[str] = list(target_classes) if target_classes is not None else []
    merged_samples: list[ImageSample] = []
    used_filenames: set[tuple[str, str]] = set()

    for idx, ds in enumerate(loaded):
        remapped = remap_dataset_classes(
            ds,
            target_classes=unified_classes if target_classes is not None else None,
            normalize_names=True,
            drop_unmapped=drop_unmapped,
        )
        # Keep unified_classes synced when unioning arbitrary schemas
        for cname in remapped.classes:
            _ensure_class_id(unified_classes, cname)

        prefix = re.sub(r"[^A-Za-z0-9_]+", "_", ds.name).strip("_") or f"src{idx}"
        for sample in remapped.samples:
            fname = sample.file_name
            if (sample.split, fname) in used_filenames:
                fname = f"{prefix}_{fname}"
            used_filenames.add((sample.split, fname))

            fixed_anns: list[BBoxAnnotation] = []
            for ann in sample.annotations:
                cid = unified_classes.index(ann.class_name)
                fixed_anns.append(
                    BBoxAnnotation(
                        class_id=cid,
                        class_name=ann.class_name,
                        x1=ann.x1,
                        y1=ann.y1,
                        x2=ann.x2,
                        y2=ann.y2,
                        confidence=ann.confidence,
                        attributes=dict(ann.attributes),
                    )
                )
            merged_samples.append(
                ImageSample(
                    image_id=f"{sample.split}/{Path(fname).stem}",
                    file_name=fname,
                    width=sample.width,
                    height=sample.height,
                    split=sample.split,
                    image_path=sample.image_path,
                    annotations=fixed_anns,
                    metadata={**sample.metadata, "merged_from": ds.name},
                )
            )

    merged = Dataset(
        name=name,
        classes=unified_classes,
        samples=merged_samples,
        metadata={"merged_sources": [str(s) for s in sources]},
    )
    export_dataset(merged, output_dir, fmt=output_format, copy_images=copy_images)
    return merged


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_dataset(dataset: Dataset) -> ValidationReport:
    """Validate dataset geometry, class IDs, image dimensions, and split hygiene."""
    errors: list[str] = []
    warnings: list[str] = []
    empty_images = 0
    stems_by_split: dict[str, set[str]] = defaultdict(set)

    if not dataset.classes:
        errors.append("Dataset has zero classes defined.")
    if not dataset.samples:
        errors.append("Dataset contains zero images.")

    for sample in dataset.samples:
        if sample.width <= 0 or sample.height <= 0:
            errors.append(f"{sample.file_name}: invalid image dimensions ({sample.width}x{sample.height}).")
        if sample.image_path is not None and not sample.image_path.is_file():
            errors.append(f"{sample.file_name}: image file does not exist at {sample.image_path}.")
        stems_by_split[sample.split].add(Path(sample.file_name).stem)

        if not sample.annotations:
            empty_images += 1
        for i, ann in enumerate(sample.annotations):
            if ann.class_id < 0 or ann.class_id >= len(dataset.classes):
                errors.append(f"{sample.file_name} box #{i}: class_id {ann.class_id} out of range [0, {len(dataset.classes)-1}].")
            if ann.x2 <= ann.x1 or ann.y2 <= ann.y1:
                errors.append(f"{sample.file_name} box #{i}: degenerate box ({ann.x1},{ann.y1},{ann.x2},{ann.y2}).")
            if sample.width > 0 and sample.height > 0:
                if ann.x1 < -1.0 or ann.y1 < -1.0 or ann.x2 > sample.width + 1.0 or ann.y2 > sample.height + 1.0:
                    errors.append(f"{sample.file_name} box #{i}: coordinates out of image bounds ({sample.width}x{sample.height}).")

    # Check train/val overlap
    overlap = stems_by_split["train"] & stems_by_split["val"]
    if overlap:
        warnings.append(f"{len(overlap)} image stems appear in both train and val splits (data leakage risk).")

    split_counts = dataset.split_counts()
    if split_counts.get("train", 0) == 0:
        warnings.append("No images in 'train' split.")
    if split_counts.get("val", 0) == 0:
        warnings.append("No images in 'val' split (Ultralytics will need a validation split for mAP evaluation).")

    class_counts = dataset.class_counts()
    zero_classes = [c for c, n in class_counts.items() if n == 0]
    if zero_classes:
        warnings.append(f"Classes with 0 annotations: {', '.join(zero_classes)}.")

    if dataset.samples and (empty_images / len(dataset.samples)) > 0.35:
        warnings.append(f"High ratio of empty-label images: {empty_images}/{len(dataset.samples)}.")

    return ValidationReport(
        ok=len(errors) == 0,
        num_images=len(dataset.samples),
        num_annotations=dataset.total_annotations(),
        empty_label_images=empty_images,
        splits=split_counts,
        class_counts=class_counts,
        errors=errors,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Auto-labeling pipeline (GTA V / CARLA videos & images -> Colab YOLO dataset)
# ---------------------------------------------------------------------------


def _frame_is_distinct(prev_gray_small: np.ndarray | None, frame_bgr: np.ndarray, min_diff: float) -> tuple[bool, np.ndarray]:
    small = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA)
    if prev_gray_small is None or min_diff <= 0.0:
        return True, small
    mad = float(np.mean(np.abs(small.astype(np.float32) - prev_gray_small.astype(np.float32))))
    if mad >= min_diff:
        return True, small
    return False, prev_gray_small


def _assign_temporal_splits(
    num_items: int,
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
) -> list[SplitName]:
    """Assign contiguous temporal tail blocks to val/test to prevent consecutive-frame leakage."""
    if num_items <= 0:
        return []
    if num_items == 1:
        return ["train"]
    n_test = int(round(num_items * max(0.0, min(0.4, test_ratio))))
    n_val = max(1, int(round(num_items * max(0.0, min(0.5, val_ratio))))) if val_ratio > 0.0 else 0
    if n_val + n_test >= num_items:
        n_test = 0
        n_val = max(1, num_items // 5)
    n_train = num_items - n_val - n_test
    return (["train"] * n_train) + (["val"] * n_val) + (["test"] * n_test)


def _perceived_to_annotations(
    perceived_objects: list[Any],
    schema: SchemaName,
    min_conf: float = 0.22,
) -> list[BBoxAnnotation]:
    """Convert GTAPerceptionEngine PerceivedObject list into canonical BBoxAnnotation list."""
    classes = SCHEMAS[schema]
    anns: list[BBoxAnnotation] = []
    for obj in perceived_objects:
        if float(obj.confidence) < min_conf:
            continue
        base_name = COCO_ID_TO_CANONICAL.get(int(obj.class_id))
        if base_name is None:
            base_name = normalize_class_name(str(obj.class_name), collapse_tl_colors=(schema == "driving8"))

        attrs: dict[str, str] = {
            "zone": str(obj.zone),
            "distance_m": f"{float(obj.distance_m):.1f}",
        }
        if base_name == "traffic_light" and obj.traffic_light is not None:
            tl_state = str(obj.traffic_light.state).lower()
            attrs["traffic_light_state"] = tl_state
            if schema == "driving11":
                if tl_state in ("red", "yellow", "green"):
                    base_name = f"traffic_light_{tl_state}"
                else:
                    base_name = "traffic_light_unknown"
        elif base_name == "traffic_light" and schema == "driving11":
            base_name = "traffic_light_unknown"

        if base_name not in classes:
            continue

        anns.append(
            BBoxAnnotation(
                class_id=classes.index(base_name),
                class_name=base_name,
                x1=float(obj.x1),
                y1=float(obj.y1),
                x2=float(obj.x2),
                y2=float(obj.y2),
                confidence=float(obj.confidence),
                attributes=attrs,
            )
        )
    return anns


def auto_label_sources(
    sources: list[Path | str],
    output_dir: Path | str,
    model_path: str = "d:/AI-Image-Lab/models/yolo11s.pt",
    schema: SchemaName = "driving8",
    camera_mode: str = "auto",
    device: str = "auto",
    imgsz: int = 640,
    step: int = 5,
    max_frames_per_video: int | None = 120,
    min_frame_diff: float = 3.5,
    min_conf: float = 0.25,
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    jpeg_quality: int = 93,
    extra_exports: tuple[FormatName, ...] = (),
    dataset_name: str = "yolo_driving",
    engine: Any | None = None,
) -> Dataset:
    """Auto-label driving videos and/or image folders using the optimized GTAPerceptionEngine.

    Produces a Colab-ready Ultralytics YOLO dataset (`images/`, `labels/`, `data.yaml`,
    `classes.txt`, `dataset_manifest.json`) plus optional universal platform exports in
    `<output_dir>/exports/<format>/`.
    """
    from .config import AutopilotConfig
    from .perception import GTAPerceptionEngine

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = out_dir / "_staging_images"
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Expand input directories/files into ordered list of (clip_name, kind, path)
    video_items: list[tuple[str, Path]] = []
    image_items: list[tuple[str, list[Path]]] = []
    for raw_src in sources:
        p = Path(raw_src)
        if p.is_file():
            if p.suffix.lower() in VIDEO_EXTS:
                video_items.append((p.stem, p))
            elif p.suffix.lower() in IMAGE_EXTS:
                image_items.append((p.parent.name or "images", [p]))
        elif p.is_dir():
            vids = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS)
            imgs = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
            for v in vids:
                video_items.append((v.stem, v))
            if imgs:
                image_items.append((p.name, imgs))

    if not video_items and not image_items:
        raise FileNotFoundError(f"No supported videos or images found in: {sources}")

    if engine is None:
        cfg = AutopilotConfig(
            model_path=model_path,
            camera_mode=camera_mode,  # type: ignore[arg-type]
            device=device,
            imgsz=imgsz,
            enable_lane_detection=False,  # Faster auto-labeling; boxes & traffic lights don't need Hough lanes
            enable_traffic_light_classifier=True,
            use_tracking=False,
        )
        engine = GTAPerceptionEngine(cfg, load_model=True)

    classes = list(SCHEMAS[schema])
    all_samples: list[ImageSample] = []

    try:
        # Process each video clip independently (clean temporal split per clip -> no leakage)
        for clip_name, vpath in video_items:
            cap = cv2.VideoCapture(str(vpath))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {vpath}")

            # Reset camera mode & temporal stabilizer between distinct video clips
            engine.reset_temporal_state()
            # Auto-select carla_front profile for CARLA clips when camera_mode == 'auto'
            if camera_mode == "auto" and "carla" in clip_name.lower():
                engine._resolved_camera_mode = "carla_front"

            clip_samples: list[ImageSample] = []
            prev_gray: np.ndarray | None = None
            frame_idx = 0
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            safe_clip = re.sub(r"[^A-Za-z0-9_]+", "_", clip_name).strip("_")

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if (frame_idx - 1) % max(1, step) != 0:
                    continue

                is_distinct, prev_gray = _frame_is_distinct(prev_gray, frame, min_frame_diff)
                if not is_distinct:
                    continue

                pf = engine.process_frame(frame, timestamp_s=frame_idx / max(1.0, fps))
                anns = _perceived_to_annotations(pf.objects, schema=schema, min_conf=min_conf)

                h, w = frame.shape[:2]
                fname = f"{safe_clip}_f{frame_idx:06d}.jpg"
                saved_path = staging_dir / fname
                ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
                if not ok_enc:
                    raise RuntimeError(f"JPEG encode failed for {fname}")
                buf.tofile(str(saved_path))

                clip_samples.append(
                    ImageSample(
                        image_id=f"{safe_clip}_f{frame_idx:06d}",
                        file_name=fname,
                        width=w,
                        height=h,
                        split="train",
                        image_path=saved_path.resolve(),
                        annotations=anns,
                        metadata={
                            "source_video": vpath.name,
                            "frame_index": frame_idx,
                            "camera_mode": pf.camera_mode,
                            "low_light": pf.low_light_active,
                        },
                    )
                )
                if max_frames_per_video is not None and len(clip_samples) >= max_frames_per_video:
                    break

            cap.release()

            splits = _assign_temporal_splits(len(clip_samples), val_ratio=val_ratio, test_ratio=test_ratio)
            for s, sp in zip(clip_samples, splits, strict=True):
                s.split = sp
                s.image_id = f"{sp}/{Path(s.file_name).stem}"
            all_samples.extend(clip_samples)

        # Process standalone image collections
        for group_name, img_paths in image_items:
            engine.reset_temporal_state()
            grp_samples: list[ImageSample] = []
            safe_grp = re.sub(r"[^A-Za-z0-9_]+", "_", group_name).strip("_")
            for ipath in img_paths:
                data = np.fromfile(str(ipath), dtype=np.uint8)
                frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                pf = engine.process_frame(frame)
                anns = _perceived_to_annotations(pf.objects, schema=schema, min_conf=min_conf)
                h, w = frame.shape[:2]
                fname = f"{safe_grp}_{ipath.name}"
                grp_samples.append(
                    ImageSample(
                        image_id=Path(fname).stem,
                        file_name=fname,
                        width=w,
                        height=h,
                        split="train",
                        image_path=ipath.resolve(),
                        annotations=anns,
                        metadata={"source_image": ipath.name, "camera_mode": pf.camera_mode},
                    )
                )
            splits = _assign_temporal_splits(len(grp_samples), val_ratio=val_ratio, test_ratio=test_ratio)
            for s, sp in zip(grp_samples, splits, strict=True):
                s.split = sp
                s.image_id = f"{sp}/{Path(s.file_name).stem}"
            all_samples.extend(grp_samples)

        dataset = Dataset(
            name=dataset_name,
            classes=classes,
            samples=all_samples,
            metadata={
                "schema": schema,
                "model_path": str(model_path),
                "step": step,
                "min_frame_diff": min_frame_diff,
                "min_conf": min_conf,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )

        # Primary export: Ultralytics YOLO format at output_dir root
        export_yolo(dataset, out_dir, copy_images=True)

        # Re-point sample image_path to final images/{split}/{file_name} before deleting staging dir
        for sample in dataset.samples:
            sample.image_path = (out_dir / "images" / sample.split / sample.file_name).resolve()

        # Optional universal platform exports (annotations share images or copy lightweightly)
        if extra_exports:
            exports_root = out_dir / "exports"
            for fmt in extra_exports:
                if fmt == "yolo":
                    continue
                export_dataset(
                    dataset,
                    exports_root / fmt,
                    fmt=fmt,
                    copy_images=False,  # Avoid duplicating GBs of images; images live in ../../images/
                    as_predictions=(fmt == "label_studio"),
                )

        # Write dataset_manifest.json with validation report & platform guide
        report = validate_dataset(dataset)
        manifest = {
            **dataset.summary(),
            "validation": {
                "ok": report.ok,
                "empty_label_images": report.empty_label_images,
                "errors": report.errors,
                "warnings": report.warnings,
            },
            "exports": [f for f in extra_exports if f != "yolo"],
        }
        (out_dir / "dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return dataset
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def package_for_colab(
    dataset_dir: Path | str,
    zip_path: Path | str,
    include_exports: bool = False,
) -> Path:
    """Create a clean, flat `.zip` archive ready to upload to Google Drive / Colab."""
    ds_dir = Path(dataset_dir).resolve()
    out_zip = Path(zip_path).resolve()
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    include_roots = {"images", "labels"}
    include_files = {"data.yaml", "classes.txt", "dataset_manifest.json"}
    if include_exports:
        include_roots.add("exports")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, dirs, files in os.walk(ds_dir):
            rel_root = Path(root).relative_to(ds_dir)
            if rel_root == Path("."):
                dirs[:] = [d for d in dirs if d in include_roots]
                for fname in sorted(files):
                    if fname in include_files:
                        zf.write(Path(root) / fname, arcname=fname)
            else:
                for fname in sorted(files):
                    full_path = Path(root) / fname
                    arc = str(full_path.relative_to(ds_dir)).replace("\\", "/")
                    zf.write(full_path, arcname=arc)

    return out_zip
