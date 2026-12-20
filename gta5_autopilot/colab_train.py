"""Generate ready-to-run Google Colab Jupyter Notebooks for Ultralytics YOLO training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _md_cell(source: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def _code_cell(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def build_colab_training_notebook(
    dataset_name: str = "yolo_driving",
    zip_filename: str = "yolo_driving_colab.zip",
    base_model: str = "yolo11s.pt",
    epochs: int = 80,
    imgsz: int = 640,
    drive_folder: str = "YOLO_Training",
) -> dict[str, Any]:
    """Build a self-contained nbformat v4 Google Colab notebook for YOLO training."""
    cells: list[dict[str, Any]] = [
        _md_cell(
            f"""# 🚀 Google Colab YOLO 權重訓練筆記本（`{dataset_name}`）

本筆記本支援直接使用 `gta5_autopilot` 自動標記產出的資料集，或從 **Roboflow / CVAT / Label Studio / LabelImg / LabelMe / CreateML** 轉換而來的標準 Ultralytics YOLO 資料集。

### 使用前準備
1. 在上方選單點 **執行階段 → 變更執行階段類型 → GPU（T4 / L4 / A100）**
2. 將 `{zip_filename}` 上傳到你的 Google Drive（預設路徑：`MyDrive/{drive_folder}/{zip_filename}`）
3. 由上而下依序執行每一格即可，訓練好的 `best.pt` 與 `best.onnx` 會自動存回 Google Drive！
"""
        ),
        _code_cell(
            """#@title 1. 檢查 GPU 並自動選擇建議 Batch Size
import torch

if not torch.cuda.is_available():
    raise RuntimeError("❌ 目前沒有連到 GPU！請到上方『執行階段 -> 變更執行階段類型』選擇 T4 / L4 / A100 GPU。")

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"✅ 已連線 GPU：{gpu_name} ({vram_gb:.1f} GB VRAM)")

if vram_gb >= 35:
    AUTO_BATCH = 32
elif vram_gb >= 20:
    AUTO_BATCH = 24
else:
    AUTO_BATCH = 16
print(f"💡 建議 BATCH_SIZE = {AUTO_BATCH}")
"""
        ),
        _code_cell(
            """#@title 2. 安裝 Ultralytics 與相依套件
!pip install -q --upgrade ultralytics pyyaml
import ultralytics
ultralytics.checks()
"""
        ),
        _code_cell(
            f"""#@title 3. 掛載 Google Drive 並準備資料集（支援 Drive ZIP / Drive 資料夾 / 直接上傳）
from pathlib import Path
import shutil
import zipfile
import yaml

from google.colab import drive
drive.mount('/content/drive')

#@markdown ### 資料集來源設定
DRIVE_ROOT = "/content/drive/MyDrive/{drive_folder}"  #@param {{type:"string"}}
ZIP_PATH = f"{{DRIVE_ROOT}}/{zip_filename}"  #@param {{type:"string"}}
USE_DIRECT_UPLOAD = False  #@param {{type:"boolean"}}
LOCAL_DATASET_DIR = Path("/content/datasets/{dataset_name}")

Path(DRIVE_ROOT).mkdir(parents=True, exist_ok=True)
if LOCAL_DATASET_DIR.exists():
    shutil.rmtree(LOCAL_DATASET_DIR)
LOCAL_DATASET_DIR.mkdir(parents=True, exist_ok=True)

if USE_DIRECT_UPLOAD:
    from google.colab import files
    print("📤 請選擇本機的資料集 .zip 檔案...")
    uploaded = files.upload()
    zip_file = Path(next(iter(uploaded.keys())))
else:
    zip_file = Path(ZIP_PATH)
    if not zip_file.exists():
        # 若使用者已經直接解壓成資料夾放到 Drive，自動複製到本機 SSD 加速讀取
        folder_cand = Path(DRIVE_ROOT) / "{dataset_name}"
        if (folder_cand / "data.yaml").is_file():
            print(f"📂 偵測到已解壓資料夾：{{folder_cand}}，複製到 Colab 本機 SSD...")
            shutil.copytree(folder_cand, LOCAL_DATASET_DIR, dirs_exist_ok=True)
            zip_file = None
        else:
            raise FileNotFoundError(
                f"找不到 {{zip_file}} 或 {{folder_cand}}！請先將 {zip_filename} 上傳到 Google Drive 的 {{DRIVE_ROOT}}。"
            )

if zip_file is not None:
    print(f"📦 解壓縮 {{zip_file}} -> {{LOCAL_DATASET_DIR}} ...")
    with zipfile.ZipFile(zip_file, "r") as zf:
        zf.extractall(LOCAL_DATASET_DIR)

# 若 zip 內多包了一層資料夾，自動找到真正的 data.yaml
yaml_candidates = list(LOCAL_DATASET_DIR.rglob("data.yaml"))
if not yaml_candidates:
    raise FileNotFoundError("解壓後找不到 data.yaml，請確認壓縮檔為標準 YOLO 資料集格式。")

DATA_YAML = yaml_candidates[0]
DATASET_ROOT = DATA_YAML.parent

# 自動修正 data.yaml 的 path 為 Colab 絕對路徑，避免 Ultralytics 找不到圖片
cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
cfg["path"] = str(DATASET_ROOT.resolve())
if "train" not in cfg:
    cfg["train"] = "images/train"
if "val" not in cfg:
    cfg["val"] = "images/val" if (DATASET_ROOT / "images/val").is_dir() else cfg["train"]
DATA_YAML.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

print(f"✅ 資料集就緒：{{DATA_YAML}}")
print(DATA_YAML.read_text(encoding="utf-8"))
"""
        ),
        _code_cell(
            """#@title 4. 資料集完整性檢查與標註視覺化抽樣（開練前先目視確認框準不準！）
from collections import Counter
import random
import cv2
import matplotlib.pyplot as plt

names = cfg["names"]
if isinstance(names, list):
    names = {i: n for i, n in enumerate(names)}

for split_key in ("train", "val", "test"):
    rel = cfg.get(split_key)
    if not rel:
        continue
    img_dir = DATASET_ROOT / rel
    lbl_dir = DATASET_ROOT / str(rel).replace("images", "labels", 1)
    if not img_dir.is_dir():
        continue
    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
    cls_counter = Counter()
    empty = 0
    for ip in imgs:
        lp = lbl_dir / f"{ip.stem}.txt"
        if not lp.is_file():
            empty += 1
            continue
        lines = [l.strip() for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            empty += 1
        for line in lines:
            cls_counter[int(float(line.split()[0]))] += 1
    print(f"[{split_key}] 圖片={len(imgs)}, 空白標註={empty}, 總框數={sum(cls_counter.values())}")
    for cid, cnt in sorted(cls_counter.items()):
        print(f"    {cid}: {names.get(cid, cid)} -> {cnt}")

# 隨機抽 6 張訓練圖畫框確認
train_imgs = sorted((DATASET_ROOT / cfg["train"]).glob("*.*"))
sample_imgs = random.sample(train_imgs, min(6, len(train_imgs)))
train_lbl_dir = DATASET_ROOT / str(cfg["train"]).replace("images", "labels", 1)

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, ip in zip(axes.flat, sample_imgs):
    img = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    lp = train_lbl_dir / f"{ip.stem}.txt"
    if lp.is_file():
        for line in lp.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
            x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
            x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 80), 2)
            cv2.putText(img, str(names.get(cid, cid)), (x1, max(16, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 80), 2)
    ax.imshow(img)
    ax.set_title(ip.name, fontsize=9)
    ax.axis("off")
for ax in axes.flat[len(sample_imgs):]:
    ax.axis("off")
plt.tight_layout()
plt.show()
"""
        ),
        _code_cell(
            f"""#@title 5. 開始訓練 YOLO 權重（行車視角最佳化參數，並即時備份到 Google Drive）
from ultralytics import YOLO

BASE_MODEL = "{base_model}"  #@param ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolov8s.pt", "yolov8m.pt"]
EPOCHS = {epochs}  #@param {{type:"integer"}}
IMGSZ = {imgsz}  #@param {{type:"slider", min:512, max:1280, step:64}}
BATCH_SIZE = AUTO_BATCH  #@param {{type:"raw"}}
RUN_NAME = "{dataset_name}_yolo"  #@param {{type:"string"}}
PATIENCE = 20  #@param {{type:"integer"}}

PROJECT_DIR = f"{{DRIVE_ROOT}}/runs"
model = YOLO(BASE_MODEL)

# 行車／道路視角專用增強：
# - flipud=0.0：絕對不要上下翻轉（天空與路面顛倒會破壞紅綠燈與地平面特徵）
# - fliplr=0.5：左右鏡像安全有效
# - hsv_v=0.45：強化白天／夜晚／雨天亮度泛化
results = model.train(
    data=str(DATA_YAML),
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH_SIZE,
    patience=PATIENCE,
    project=PROJECT_DIR,
    name=RUN_NAME,
    exist_ok=True,
    device=0,
    workers=4,
    cos_lr=True,
    mosaic=1.0,
    close_mosaic=10,
    fliplr=0.5,
    flipud=0.0,
    hsv_h=0.015,
    hsv_s=0.6,
    hsv_v=0.45,
    scale=0.5,
    translate=0.1,
    save=True,
    save_period=10,
    plots=True,
)
print(f"🎉 訓練完成！結果已存於：{{results.save_dir}}")
"""
        ),
        _code_cell(
            """#@title 6. 驗證指標（mAP50 / mAP50-95）與輸出圖表
from pathlib import Path
from IPython.display import Image, display

run_dir = Path(results.save_dir)
best_pt = run_dir / "weights" / "best.pt"
assert best_pt.is_file(), f"找不到 best.pt：{best_pt}"

best_model = YOLO(str(best_pt))
metrics = best_model.val(data=str(DATA_YAML), imgsz=IMGSZ)
print(f"📊 mAP50     : {metrics.box.map50:.4f}")
print(f"📊 mAP50-95  : {metrics.box.map:.4f}")
print(f"📊 Precision : {metrics.box.mp:.4f}")
print(f"📊 Recall    : {metrics.box.mr:.4f}")

for img_name in ("results.png", "confusion_matrix.png", "val_batch0_pred.jpg"):
    p = run_dir / img_name
    if p.is_file():
        print(f"--- {img_name} ---")
        display(Image(filename=str(p), width=850))
"""
        ),
        _code_cell(
            """#@title 7. 匯出 ONNX 並打包下載（下載後可直接給本機 gta5_autopilot 使用！）
import shutil

onnx_path = best_model.export(format="onnx", imgsz=IMGSZ, simplify=True)
export_dir = Path(DRIVE_ROOT) / "exported_weights"
export_dir.mkdir(parents=True, exist_ok=True)

dst_pt = export_dir / f"{RUN_NAME}_best.pt"
dst_onnx = export_dir / f"{RUN_NAME}_best.onnx"
shutil.copy2(best_pt, dst_pt)
shutil.copy2(onnx_path, dst_onnx)

print(f"✅ 已同步至 Google Drive：")
print(f"   - PyTorch 權重：{dst_pt}")
print(f"   - ONNX 推論檔 ：{dst_onnx}")
print("")
print("💡 下載回 Windows 本機後，直接這樣執行即可（引擎會自動對應你的自訂類別）：")
print(f"   ComfyUI\\.venv\\Scripts\\python.exe -m gta5_autopilot live --model models\\{RUN_NAME}_best.pt")

# 若要立即透過瀏覽器下載 best.pt，取消下行註解：
# from google.colab import files; files.download(str(dst_pt))
"""
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "T4",
                "machine_shape": "hm",
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def write_colab_training_notebook(
    output_path: Path | str,
    dataset_name: str = "yolo_driving",
    zip_filename: str = "yolo_driving_colab.zip",
    base_model: str = "yolo11s.pt",
    epochs: int = 80,
    imgsz: int = 640,
    drive_folder: str = "YOLO_Training",
) -> Path:
    """Write the Google Colab YOLO training notebook `.ipynb` to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nb = build_colab_training_notebook(
        dataset_name=dataset_name,
        zip_filename=zip_filename,
        base_model=base_model,
        epochs=epochs,
        imgsz=imgsz,
        drive_folder=drive_folder,
    )
    out.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return out
