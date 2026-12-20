# GTA V 自動駕駛 YOLO 感知與輔助駕駛系統（`gta5_autopilot`）

專為 **Grand Theft Auto V** 打造的即時 YOLO 感知、紅綠燈狀態辨識、車道走廊追蹤與安全鍵盤輔助控制系統。本系統以 3 段公開 YouTube GTA V 實景駕駛影片（白天市區第三人稱、高車流第一人稱座艙、雨天市區紅綠燈）作為基準反覆調優，徹底解決一般教學版 YOLO 套在 GTA V 上最常見的誤報與漏偵問題。

## 依據公開 GTA V 影片分析出的核心優化

| 痛點（原版 YOLO 實測現象） | 本系統優化方案 | 公開影片實測改善 |
|---|---|---|
| **第三人稱誤偵測自車**：玩家自己的車每幀被判為 `car 0.93`（180/180 幀） | 自車區域幾何排除（`is_ego_vehicle_box`）與車道邊緣遮罩 | 180 → **0 誤報** |
| **第一人稱座艙誤報**：雙手被判為 `person`（616 次）、儀表板為 `clock`（71 次）、中控 GPS 為 `cell phone`（180 次）、車窗框為覆蓋全畫面的 `car` | **推論前前擋風玻璃 ROI 裁切** + ROI 相對面積過濾（`> 60%` 剔除）+ 僅保留行車相關 8 類別 | 單片高達 814 次誤報 → **0 誤報** |
| **遠處機車與小紅綠燈漏偵**：第一人稱車內裝佔去 60%+ 像素，縮放到 640px 後關鍵目標過小 | 前擋風玻璃 ROI 裁切讓道路有效解析度提升約 **2.3 倍**，並針對機車／號誌採用專屬低門檻＋時序濾波 | `night_rain` 號誌偵測 **99 → 202 次（+104%）**；原本漏偵的正前方機車騎士成功捕獲 |
| **COCO 無法分辨紅／黃／綠燈**，且白晝遮陽罩陰影與雨天光暈亮度落差極大 | 融合 **HSV 飽和度 + BGR 通道淨差值 + 垂直/水平燈位先驗**，搭配多幀多數決遲滯穩定器（`TrafficLightStabilizer`） | 白天陰影紅燈 **0 → 28 幀**；雨天紅燈穩定觸發 **72 幀**，側向暗燈箱自動忽略 |
| **塞車時前車尾燈／車窗邊緣破壞車道線**，且雨天濕路面反光覆蓋率低 | **YOLO 感知輔助車道遮罩**（先扣除車輛框）＋ **CLAHE 濕路面邊緣強化**＋ **嚴格防 X 形交叉檢查** | `night_rain` 車道覆蓋率 **3.3% → 93.3%**；白天／高速達 **100%** |
| **路旁行人／對向來車引發幽靈急煞** | 動態梯形行車走廊（`IN_LANE` / `ADJACENT` / `OUTSIDE`）＋單目針孔／地平面融合測距＋IoU 追蹤估算逼近速度與 **TTC** | 僅對車道內威脅觸發 AEB／ACC，路旁行人標為綠色 `SAFE` |
| **雙顯卡環境相容性**：系統 Python（`cu126`）跑 RTX 5060 Ti（`sm_120`）會直接報 `no kernel image` | `select_best_device()` 自動檢查 PyTorch 支援的 CUDA 架構，無法支援時自動切換至可用 GPU（如 RTX 2070） | `ComfyUI\.venv`（cu128）用 RTX 5060 Ti 達 **12.2 ms／幀**；系統 Python（cu126）自動改用 RTX 2070 不當機 |

## 快速開始

### 1. 即時連結 GTA V 遊戲視窗（預設安全觀察模式 `DRY-RUN`）

建議使用已裝有 `torch 2.11+cu128`（支援 RTX 5060 Ti）的 `ComfyUI\.venv` 執行，或直接用系統 Python 3.12（會自動使用 `dxcam` 與 RTX 2070）：

```powershell
# 僅視覺辨識與 HUD 預覽（不接管鍵盤，最安全）
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe -m gta5_autopilot live --model d:\AI-Image-Lab\models\yolo11s.pt

# 若要啟用鍵盤接管（W/A/S/D/Space DirectInput 掃描碼）：
# 建議啟動後進遊戲按 F8 切換啟用／暫停，隨時按 F9 緊急停止並釋放所有按鍵
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe -m gta5_autopilot live --model d:\AI-Image-Lab\models\yolo11s.pt --camera auto
```

> **安全快捷鍵**：
> - `F8`：即時切換「鍵盤接管 (LIVE)」與「僅觀察 (DRY-RUN)」（切換回 DRY-RUN 會立刻釋放所有按鍵）
> - `F9`：緊急停止（立即釋放全部按鍵並結束程式）
> - 預覽視窗按 `Q`：正常退出

### 2. 對離線影片或公開錄影進行辨識並輸出 HUD 影片

```powershell
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe -m gta5_autopilot video `
  --input d:\AI-Image-Lab\samples\gta5\night_rain.mp4 `
  --output d:\AI-Image-Lab\samples\gta5\night_rain_hud.mp4 `
  --model d:\AI-Image-Lab\models\yolo11s.pt
```

### 3. 執行原版 YOLO vs 優化版對比基準

```powershell
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe -m gta5_autopilot benchmark `
  d:\AI-Image-Lab\samples\gta5 `
  --output-dir d:\AI-Image-Lab\samples\gta5\benchmark_v2 `
  --step 5 --max-frames 180 --save-video
```

### 4. 連線 CARLA 1.0（Unreal Engine 5.8 + Chaos Physics）

本系統原生支援 **CARLA 1.0（UE 5.8）** Python API，重點針對 UE5 新架構設計：
- **同步 Tick＋雙感測器影格對齊**：預設啟用 `synchronous_mode`（20Hz，`fixed_delta_seconds=0.05`）並以 `frame_id` 精準對齊 `sensor.camera.rgb` 與 `sensor.camera.depth`，避免 UE5 Lumen 渲染掉幀造成圖框錯位。
- **24-bit 公制深度融合測距**：自動解碼 `sensor.camera.depth`（公尺）並取每個 YOLO 偵測框中心 40% 核心區域的 25 百分位數，取代單目針孔估算達成公分級測距與 TTC；若加 `--no-depth` 則依真實水平 `FOV` 自動套用精確焦距退回純 RGB 模式。
- **UE5 Chaos Physics 平滑類比控制**：支援 `vehicle_control`（含轉向變化率限制防止 Chaos 懸吊高速震盪＋時速控制）與 CARLA 1.0 原生 `ackermann`（`VehicleAckermannControl`），也支援 `carla_autopilot` / `observe` 純觀察錄影模式。
- **安全結束還原**：按 `Q` 或 `Ctrl+C` 離開時保證停止感測器、銷毀自建車輛並還原伺服器 `synchronous_mode`，不會讓 CARLA 伺服器卡死。

```powershell
# 先確認已安裝對應 CARLA 1.0 版本的 Python wheel（pip install carla 或安裝 CARLA 1.0 發行包內的 .whl）
# 1. 啟動 CARLA 1.0 伺服器後，以 YOLO 感知＋深度融合＋Chaos 類比控制自駕：
python -m gta5_autopilot carla --host 127.0.0.1 --port 2000 --control-mode vehicle_control --target-speed 45

# 2. 使用 CARLA 1.0 原生 Ackermann 控制（更平順的目標速度／前輪轉角控制）：
python -m gta5_autopilot carla --control-mode ackermann --town Town10HD --output samples/carla/run_hud.mp4

# 3. 讓 CARLA Traffic Manager 自動開車，只掛載我們的 YOLO + 深度融合 HUD 觀察或錄影：
python -m gta5_autopilot carla --control-mode carla_autopilot
```

### 5. 匯出 ONNX / TensorRT（`.engine`）進一步壓低延遲

```powershell
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe -m gta5_autopilot export `
  --model d:\AI-Image-Lab\models\yolo11s.pt --format onnx --imgsz 640
```

### 6. 產出 Google Colab YOLO 訓練資料集 & 跨平台通用格式轉換

內建自動標記與 **7 大標記平台雙向通用轉換引擎**（`yolo` / `coco` / `voc` / `cvat` / `label_studio` / `labelme` / `createml`）：

| 格式代號 | 相容平台與生態 | 結構說明 |
|---|---|---|
| `yolo` | **Google Colab / Ultralytics (v8/v11/v12)、Roboflow、X-AnyLabeling** | `data.yaml` + `classes.txt` + `images/{train,val}/` + `labels/{train,val}/*.txt` |
| `coco` | **Roboflow、CVAT、Label Studio、Supervisely、FiftyOne、MMDetection** | `annotations/instances_{train,val,all}.json` |
| `voc` | **LabelImg、CVAT、Roboflow、SuperAnnotate** | `Annotations/*.xml` + `ImageSets/Main/*.txt` + `predefined_classes.txt` |
| `cvat` | **CVAT for Images 1.1** | `annotations.xml`（含類別定義、色彩與框屬性） |
| `label_studio` | **Label Studio** | `tasks.json`（支援預標 `predictions` 人工審核）+ `label_config.xml` |
| `labelme` | **LabelMe、X-AnyLabeling、AnyLabeling** | 每張圖獨立 `.json`（匯入時支援矩形與多邊形自動轉外接框） |
| `createml` | **Apple CreateML、Roboflow** | `{split}/_annotations.createml.json` |

```powershell
# 1. 從 GTA V / CARLA 影片自動標記並產出 Colab 資料集 + ZIP + 全平台格式 + Colab 筆記本
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe -m gta5_autopilot dataset-build `
  d:\AI-Image-Lab\samples\gta5 d:\AI-Image-Lab\samples\carla `
  --output-dir d:\AI-Image-Lab\datasets\yolo_driving `
  --schema driving8 `
  --export-formats all `
  --zip d:\AI-Image-Lab\datasets\yolo_driving_colab.zip

# 2. 跨標記平台雙向轉換（自動偵測來源格式，例如 Roboflow COCO 或 LabelImg VOC 轉 Colab YOLO）
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe -m gta5_autopilot dataset-convert `
  --input path\to\roboflow_coco_export `
  --output datasets\converted_yolo `
  --to-format yolo --schema driving8

# 3. 合併多個不同平台的已標記資料集並打包給 Colab
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe -m gta5_autopilot dataset-merge `
  datasets\yolo_driving path\to\cvat_export path\to\labelimg_voc `
  --output datasets\merged_colab --schema driving8 --zip datasets\merged_colab.zip

# 4. 驗證資料集完整性（座標邊界、類別分布、train/val 外洩檢查）
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe -m gta5_autopilot dataset-validate datasets\yolo_driving
```

> **Colab 訓練完的 `best.pt` 直接無縫接回本系統**：`GTAPerceptionEngine` 會自動讀取權重內的 `names` 表並正規化對應（同時支援 `driving8`、`driving11` 紅黃綠號誌直判，以及原版 COCO-80 權重），下載回本機直接 `--model models\best.pt` 即可使用。

## 鏡頭視角建議

- `--camera auto`（預設）：依畫面上下緣暗度分布自動辨識第一人稱座艙與第三人稱追尾視角。
- `--camera hood`：若你在 GTA V 內開啟「引擎蓋視角（Hood Cam）」，可手動指定此模式，視野最乾淨、無座艙遮擋、辨識遠距離號誌與車道最穩。

## 模組結構

- `config.py`：視角設定檔（`third_person` / `first_person` / `hood`）、距離參數、類別門檻與安全閾值
- `device.py`：CUDA 架構相容性檢查與雙顯卡自動選擇
- `perception.py`：ROI 裁切、夜間 CLAHE 增強、YOLO 推論、零依賴 `SimpleIoUTracker`、自車／HUD／牆面過濾、距離與 TTC 計算
- `traffic_light.py`：紅／黃／綠燈色彩＋燈位分類器與時序遲滯穩定器
- `lane.py`：YOLO 輔助車輛遮罩車道偵測與防交叉行車走廊
- `capture.py`：`DXcam` → `mss` → Win32 GDI 自動降級螢幕擷取與 GTA V 視窗自動定位
- `controller.py`：AEB 緊急煞車／紅燈停車／ACC 跟車／PD 車道維持決策器與純 `ctypes` DirectInput 掃描碼控制器
- `visualizer.py`：HUD 疊加繪製（行車走廊、車道線、風險色框、號誌燈號、方向盤／油門煞車條）
- `benchmark.py`：公開影片原版 vs 優化版量化評測與左右對比圖輸出
