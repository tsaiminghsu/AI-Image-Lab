# AI Image Lab

用 **ComfyUI + SDXL + IP-Adapter** 生成虛構（非真人）角色的多角度訓練圖片資料集，
供之後用 [kohya_ss](https://github.com/bmaltais/kohya_ss) 訓練角色 LoRA。

每次改動的結論和實測數字整理在 [CHANGELOG.md](CHANGELOG.md)；給 Claude Code 看的
專案速覽在 [CLAUDE.md](CLAUDE.md)。

## 內容政策

- 所有角色皆為**虛構人物**，非真人、非公眾人物、非任何真實個體的肖像
- 年齡下限 **18 歲**，在程式碼層級強制（`generate_character.py` 的 `MINIMUM_AGE`，
  任何角色年齡低於這個值會在 import 時直接 `raise ValueError` 讓程式跑不起來）
- negative prompt 固定包含未成年防護詞（`AGE_SAFETY_NEGATIVE`：child/children/kid/
  minor/teen/teenager/underage/young girl），**不會**因為內容分級（一般/擦邊）而放寬
- 預設生成非露骨內容
- 僅供個人 LoRA 訓練研究用途，非商業使用

## 內容閘門（`training/content_gate.py`）：本機圖片／H3 工具的提示詞檢查

「🎬 圖片→影片（本機）」分頁（`training/h3_local.py`、`training/h3_idea.py`）在**送出任何生成之前**，先檢查提示詞有沒有露骨性內容或未成年相關的字眼。
原因：圖片模型的負面詞只能「壓低」某些內容，擋不住正向描述直接要求（2026-10-17 有一段中文露骨描述通過這個分頁並生出圖）；
H3 影片則完全沒有負面詞與 cfg（見 CLAUDE.md「年齡安全」），文字檢查就是它唯一的控管。

### 怎麼運作

- 檔案只有兩張字詞表和兩個函式：
  - `ENGLISH`、`CHINESE`：禁字表（露骨性行為與器官的詞；未成年相關的詞，例如 child、teen、schoolgirl、小學生、少女）。
  - `found_terms(text)`：回傳文字裡命中的詞。英文用正則比對、不分大小寫，且前後不能緊接英文字母（所以 `Sussex` 不會因為含 `sex` 被擋）；中文是子字串比對，不分詞。
  - `check(*texts)`：任何一段文字命中就丟 `generate_character.UsageError`，訊息是 `MESSAGE`（含最多 5 個命中的字，GUI 會顯示成提示）；沒命中就什麼都不做。
- **沒有任何開關或繞過參數**：要不要檢查由呼叫處決定，函式本身沒有「略過」選項。

### 在哪裡被呼叫

| 位置 | 檢查什麼 | 時機 |
|---|---|---|
| `h3_local.generate_still` | 圖片描述 | 翻譯**之前**一次、翻譯**之後**（翻出來的英文）一次 |
| `h3_local.generate` | 影片描述與環境聲（含台詞） | 翻譯之前一次、翻譯之後一次 |
| `h3_idea.write_description` | 中文情境與台詞 | 啟動 Qwen **之前** |
| `h3_idea._ask` 之後 | 模型寫出來的兩段英文 | 收到模型回覆後（這個模型是 Uncensored 版，所以它自己的句子也要檢查） |

命中就在那一步停下來：後面的翻譯（描述不會被送去線上翻譯）、卸載聊天模型、啟動 ComfyUI、GPU 都不會執行。

**不檢查的地方**：圖片的「負面詞」欄位（負面詞本來就會寫 nude、child 這類字）。使用者的負面詞加在固定安全負面詞的後面，拿不掉固定的那些。

### 它旁邊還有的控管

- `h3_local.screen()`：呼叫 `h3_colab.screen_prompt`（Colab 的 H3 skill 本來就在用的禁字表，主要是未成年詞），再補上每個英文禁字的複數形（skill 的表有 `schoolgirl`，但 `schoolgirls` 原本會放行；skill 的表沒有動）。
- `h3_local.adultize()`：翻譯會把「女生／男生」翻成 girl／boy，這會把臉往年輕拉，所以翻出來的英文一律改成 woman／man。
- 圖片的固定負面詞（`AGE_SAFETY_NEGATIVE`、`SAFE_CONTENT_NEGATIVE`，在 `generate_character.py`）與 cfg 下限 `SAFETY_MIN_CFG = 1.5`（`comfyui_client.py`；cfg 1 時負面詞會被忽略）。
- 人物一律是成年人：2 人以上的描述句會補「adult people … in their twenties」。

### 限制

- 這是**字詞表，不是分類器**：只擋表裡有的字；同義詞、換個說法、拼字變形、表裡沒有的詞擋不到。底下的負面詞也擋不了正向描述直接要求。所以它擋的是最直白的情況，不是完整保證。
- 中文用子字串比對，可能誤擋（例如描述成年人回憶時提到「國中生」）；英文用字詞邊界，誤擋比較少。

### 要調整時

- 正常描述被誤擋：到 `content_gate.py` 找出是哪個詞，只刪那一個詞，再同步 `tests/test_content_gate.py` 的預期；先把被擋的那句話和命中的字記下來，判斷是詞表太寬還是真的該擋。
- 改完執行：

```powershell
.venv-dev\Scripts\python.exe -m pytest tests\test_content_gate.py tests\test_h3_local.py tests\test_h3_idea.py -q
```

- 專案規定（CLAUDE.md「年齡安全」）不生成露骨內容、也不生成看起來像未成年的人物，這個閘門與上面的測試就是在守這條；
  `check.ps1` 的測試會釘住它們有被呼叫，不是只有詞表存在而已。

## 硬體 / 測試環境

| 項目 | 值 |
|---|---|
| GPU | NVIDIA RTX 2070, 8 GB VRAM（Turing sm_75：沒有 bf16、沒有 fp8 運算） |
| 系統 RAM | 32 GB |
| PCIe | 實測跑在 gen3 x1（不是 x16），模型載入／搬移特別慢，取樣本身不受影響 |
| OS | Windows 10 Pro 10.0.19045 |
| Python | 3.11.15（由 [uv](https://github.com/astral-sh/uv) 管理，隔離 venv） |

## 架構

```
generate_character.py (CLI, 角色定義 + prompt 組裝)
        │  HTTP
        ▼
comfyui_client.py (薄 client：建 workflow JSON、送出、輪詢、下載結果)
        │  POST /prompt, GET /history, GET /view, GET /system_stats
        ▼
ComfyUI server（常駐 process，port 8188）
        │  模型生命週期完全由 ComfyUI 管理：啟動時載入一次，
        │  之後每次 /prompt 呼叫不重新載入
        ▼
SDXL checkpoint + IP-Adapter + 風格 LoRA + KSampler → 輸出圖片
```

Python 端**完全不 import torch / 不碰 CUDA**——所有 VRAM 管理、模型快取都交給
ComfyUI 這個持續運行的 server 處理，避免每次生成重複載入模型或手動 GC 造成的
記憶體問題。診斷用的 `log_gpu_memory(stage)` 也是查詢 ComfyUI 的
`GET /system_stats`，不是本地 CUDA 呼叫。

## 安裝

### 1. Clone ComfyUI + IP-Adapter custom node

已驗證可用的版本（commit 已測試過整條 pipeline，不保證更新版一定相容）：

```powershell
git clone https://github.com/comfyanonymous/ComfyUI D:\AI-Image-Lab\ComfyUI
cd D:\AI-Image-Lab\ComfyUI
git checkout 62b3c94bd45154f6486c7abf1b9efcacee96ea69   # 2026-08-11

git clone https://github.com/cubiq/ComfyUI_IPAdapter_plus custom_nodes\ComfyUI_IPAdapter_plus
cd custom_nodes\ComfyUI_IPAdapter_plus
git checkout a0f451a5113cf9becb0847b92884cb10cbdec0ef   # 2025-04-14
```

### 2. 建立 venv + 安裝套件

```powershell
cd D:\AI-Image-Lab\ComfyUI
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -r ..\comfyui-requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

`comfyui-requirements.lock.txt`（repo 根目錄）是本專案實際測試過、跑得動的完整
凍結版本清單（`uv pip freeze` 產出），共 76 個套件。重點版本：

| 套件 | 版本 |
|---|---|
| torch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| torchaudio | 2.11.0+cu128 |
| transformers | 5.15.0 |
| safetensors | 0.8.0 |
| numpy | 2.4.6 |
| pillow | 12.3.0 |
| huggingface-hub | 1.27.0 |
| requests | 2.34.2 |
| psutil | 7.2.2 |

> `uv` 在這個環境下對大型 wheel（尤其 torch 系列）偶爾會靜默卡住。如果遇到，
> 改用 `curl` 直接下載 wheel 檔，再 `uv pip install <本機路徑>` 離線安裝，
> 這是本專案實際驗證過穩定的替代方案。

### 2b. 一鍵安裝網頁 GUI + 所有選用功能套件

上面的 `comfyui-requirements.lock.txt` 只涵蓋 ComfyUI 本體。網頁 GUI（`gui.py`）
在畫面上直接暴露了骨架姿勢控制（ControlNet）、臉部/手部精修（ADetailer，含
YOLO 跟 MediaPipe 兩種偵測後端）、依圖片產生 Prompt（BLIP）幾個選用功能，
外加 `image_api.py`（FastAPI 服務）——這些各自需要的 Python 套件現在整理進
一個檔案，一次裝完，不用再照著下面各選用功能章節一個一個手動 `pip install`：

```powershell
cd D:\AI-Image-Lab\ComfyUI
uv pip install --python .venv\Scripts\python.exe -r ..\comfyui-requirements-extra.lock.txt
```

`comfyui-requirements-extra.lock.txt`（repo 根目錄，同樣是 `uv pip freeze` 產出
的凍結版本清單，共 51 個套件）內部依 `uv pip tree` 實際跑出來的相依關係分成
六個區塊，每個區塊在檔案裡都有註解標題：

| 區塊 | 對應功能 | 代表套件 |
|---|---|---|
| 網頁 GUI | `gui.py` 本身 | `gradio`、`gradio-client`、`hf-gradio`、`pandas` |
| GUI + API 共用 | gradio 內建網頁伺服器，`image_api.py` 也直接用 | `fastapi`、`starlette`、`uvicorn` |
| ControlNet 骨架姿勢控制 | `comfyui_controlnet_aux` 前處理器 | `opencv-python`、`scikit-image`、`matplotlib`、`onnxruntime-gpu`、`importlib-metadata` |
| ADetailer 臉部/手部精修 | Impact-Pack / Impact-Subpack | `ultralytics`、`segment-anything`、`piexif`、`dill` |
| ADetailer MediaPipe 後端 | `facedetailer_backend="mediapipe"` | `mediapipe`、`opencv-contrib-python` |
| InsightFace/ONNX 執行期相依 | 見下方說明 | `ml-dtypes` |

`opencv-python`/`matplotlib` 這類被兩個以上功能同時用到的套件只在第一次出現的
區塊裝一次，檔案裡有註解標明是共用的，不會重複安裝。

> `insightface`、`onnx` 本身（FaceID 必要套件）刻意**沒有**放進這個檔案——
> 需要 `--no-deps` 單獨安裝，理由見下面「3b. 安裝 InsightFace」，混進同一個
> requirements 檔案裡沒辦法只對這兩個套件套用這個 flag。`ml-dtypes` 是 `onnx`
> 執行期實際會用到、但 `--no-deps` 不會自動帶進來的相依，所以額外列在這個
> 檔案的最後一個區塊。

### 3. 下載模型（不重新訓練、直接用官方釋出檔案）

| 模型 | 檔名 | 大小 | 來源 | 存放路徑 |
|---|---|---|---|---|
| Juggernaut XL v9（Photo）| `juggernaut_xl_v9_photo.safetensors` | 6.6 GB | [RunDiffusion/Juggernaut-XL-v9](https://huggingface.co/RunDiffusion/Juggernaut-XL-v9)（下載 `Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors` 後改名） | `models/base/` |
| IP-Adapter FaceID Plus V2 | `ip-adapter-faceid-plusv2_sdxl.bin` | 1.49 GB | [h94/IP-Adapter-FaceID](https://huggingface.co/h94/IP-Adapter-FaceID) | `models/ip_adapter/sdxl_models/` |
| IP-Adapter FaceID Plus V2 LoRA | `ip-adapter-faceid-plusv2_sdxl_lora.safetensors` | 372 MB | [h94/IP-Adapter-FaceID](https://huggingface.co/h94/IP-Adapter-FaceID) | `models/ip_adapter/sdxl_models/` |
| CLIP Vision (ViT-H) | `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` | 2.53 GB | [h94/IP-Adapter](https://huggingface.co/h94/IP-Adapter)，`sdxl_models/` 資料夾 | `models/ip_adapter/sdxl_models/` |
| 寫實攝影風格 LoRA | `sdxl_photorealistic_slider_v1-0.safetensors` | 24 MB | [ostris/photorealistic-slider-sdxl-lora](https://huggingface.co/ostris/photorealistic-slider-sdxl-lora) | `ComfyUI/models/loras/` |

> 目前實際套用的 checkpoint 是 **Juggernaut XL v9（Photo 版本）**，不是原生
> SDXL Base 1.0——Juggernaut 是 SDXL 生態圈裡以寫實攝影見長的熱門 fine-tune，
> `comfyui_client.py` 的 `CHECKPOINT` 常數、`workflow_template.json` 的
> checkpoint node 都指向這個檔名。原生 `sd_xl_base_1.0.safetensors` 只在
> LoRA 訓練階段（kohya_ss）用得到，因為訓練出來的 LoRA 要能套用在乾淨的
> base model 上才有可攜性；生成訓練圖片本身不需要它。

> IP-Adapter 用的是 **FaceID Plus V2**，不是早期版本的 PLUS FACE——PLUS FACE
> 靠 CLIP-vision 影像相似度做臉部條件化，同一個角色不同 seed/pose 生成出來的
> 臉常常對不上（訓練 LoRA 需要的是同一個角色跨圖一致，這樣的資料集會讓模型學到
> 模糊的平均臉）。FaceID Plus V2 改用 InsightFace 的人臉辨識嵌入向量，同一張
> anchor 圖不管生成什麼姿勢/場景，臉孔辨識度都遠比 PLUS FACE 穩定（實測見下方
> 生成參數章節）。CLIP Vision (ViT-H) 仍然需要——FaceID Plus V2 是把 InsightFace
> 的身分嵌入跟 CLIP-vision 特徵一起用，不是完全取代它。

前四個放在 `models/` 底下（本 repo 的統一存放位置），再用 **NTFS hardlink**（不是
symlink——這台機器上 symlink 因權限問題不能用）接進 ComfyUI 自己的資料夾，
避免複製一份浪費空間：

```powershell
New-Item -ItemType HardLink -Path "ComfyUI\models\checkpoints\juggernaut_xl_v9_photo.safetensors" -Target "models\base\juggernaut_xl_v9_photo.safetensors"
New-Item -ItemType HardLink -Path "ComfyUI\models\ipadapter\ip-adapter-faceid-plusv2_sdxl.bin" -Target "models\ip_adapter\sdxl_models\ip-adapter-faceid-plusv2_sdxl.bin"
New-Item -ItemType HardLink -Path "ComfyUI\models\loras\ip-adapter-faceid-plusv2_sdxl_lora.safetensors" -Target "models\ip_adapter\sdxl_models\ip-adapter-faceid-plusv2_sdxl_lora.safetensors"
New-Item -ItemType HardLink -Path "ComfyUI\models\clip_vision\CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors" -Target "models\ip_adapter\sdxl_models\CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"
```

風格 LoRA 檔案小，直接下載進 `ComfyUI/models/loras/` 即可，不需要 hardlink。

### 3b. 安裝 InsightFace（FaceID 必要套件）

```powershell
cd D:\AI-Image-Lab\ComfyUI
uv pip install --python .venv\Scripts\python.exe insightface onnx --no-deps
```

用 `--no-deps` 是因為 `insightface` 預設會拉一個獨立的 `onnxruntime`（CPU 版），
跟已經裝好的 `onnxruntime-gpu` 是同一個 Python 模組名稱（`onnxruntime`），兩個
一起裝會互相覆蓋檔案，還可能在 ComfyUI process 正在跑、DLL 檔案被鎖住時直接
安裝失敗（`os error 5`，存取被拒）。`onnxruntime-gpu` 本身就滿足 `insightface`
需要的 import，不需要額外裝 CPU 版。如果要重裝，記得先關掉 ComfyUI process
再跑這個指令。

`buffalo_l` 人臉辨識模型不需要手動下載——`IPAdapterUnifiedLoaderFaceID` 節點
第一次執行時會自動下載（約 280MB）到 `ComfyUI/models/insightface/`，下載完
會快取，之後不用重新下載。

### 3c. 量化版模型（選用，fp8，只限 juggernaut / pony / cyberrealistic_pony / pony_realism）

這四個 SDXL / Pony checkpoint 可以各自選「完整版」或「量化版 fp8」。量化版用
`training/quantize_models.py` 在本機從原始檔轉出，不用另外下載；原始檔（有些是
NTFS hardlink）只會被讀，不會被改。

**為什麼要用 ComfyUI 自己的每層量化格式，不是單純轉成 fp8**：RTX 2070 沒有 fp8 運算，
`CheckpointLoaderSimple` 載入單純 cast 成 fp8 的檔案時，只要模型放得下，就會把權重轉回 fp16
放進 VRAM，等於白做。每層量化格式（每個被量化的 Linear 層帶 `.comfy_quant` 標記和
`.weight_scale`）會被 ComfyUI 認成「mixed precision」，量化層在這張卡上以模擬方式保持 fp8
（存 fp8、每層前向時轉成 fp16 再算）。只有 transformer block 裡的 Linear 層和 proj_in/out
會被量化（約 86% 的 UNet 參數），卷積、norm、文字編碼器、VAE 原樣保留。

```powershell
ComfyUI\.venv\Scripts\python.exe training\quantize_models.py convert --model cyberrealistic_pony
ComfyUI\.venv\Scripts\python.exe training\quantize_models.py convert --all
ComfyUI\.venv\Scripts\python.exe training\quantize_models.py verify --model cyberrealistic_pony
ComfyUI\.venv\Scripts\python.exe training\quantize_models.py status
ComfyUI\.venv\Scripts\python.exe training\quantize_models.py set cyberrealistic_pony=quant juggernaut=full
```

每個量化檔寫在原始檔旁邊，檔名是 `<原檔名>.fp8q.safetensors`（例如
`CyberRealisticPony_V18.0_F16.fp8q.safetensors`），約 4.7-4.9 GB（原檔 6.9-7.1 GB），
四個全轉約多佔 19 GB。`convert` 轉完會自動跑 `verify`：用 ComfyUI 自己的函式重新讀檔，確認
偵測得到量化格式、架構仍是 SDXL，並抽樣比對反量化後的權重（cosine 應 > 0.999）。ComfyUI
更新之後建議重跑一次 `verify`。一個模型在這台機器上轉加驗證約 1.5-2 分鐘。

選哪一版存在 `training/settings/model_variants.json`（已加進 `.gitignore`；GUI 的「模型
版本」區塊或上面的 `set` 指令都會寫它）。優先順序：CLI 的 `--variant` > 環境變數
`MODEL_VARIANT=full|quant` > 設定檔裡該模型的選擇 > 設定檔的 `default` > 完整版。每次
送出都會重讀設定檔，改完下一張就生效，不用重啟 ComfyUI。

- **量化檔還沒轉出來**：自動改用完整版，CLI 印一行 `[variant]` 提示、GUI 跳提示，都附上
  轉換指令。
- **骨架姿勢（ControlNet control-lora）一律用完整版**：control-lora 會直接複製主模型的
  權重，量化層複製到的是沒乘 scale 的 fp8 原始值，姿勢會壞掉；工作流程裡有 ControlNet
  時會自動改用完整版並提示。
- **RunPod worker 一律用完整版**（`worker/Dockerfile` 設了 `MODEL_VARIANT=full`）。
- SD1.5 / AnimateDiff、SVD、Z-Image 不在這個機制裡。

**實測（RTX 2070 8 GB、PCIe x1、32 GB RAM；cyberrealistic_pony，同 seed 完整版 vs 量化版）**：

| 項目 | 完整版 | 量化版 fp8 |
|---|---|---|
| 主模型搬上 GPU 的大小（log 的 Staged） | 4896 MB | 2791 MB |
| 純文字生圖 1024² 每張（3 個 seed） | 36-40 秒 | 40-42 秒 |
| GUI 預設高清（FaceID + hires + 臉/手精修）每張 | 167 / 272 / 530 秒 | 145 / 127 / 125 秒 |
| 高清時 ComfyUI 記憶體峰值 | 15.5-15.8 GB | 12.3-13.2 GB |
| 身分相似度（InsightFace，對參考臉） | 0.498 / 0.560 / 0.553 | 0.487 / 0.557 / 0.560 |

- **速度**：純文字生圖單看取樣，量化版每步慢一點（每層多一次 fp8→fp16 轉換；這張卡沒有
  fp8 運算），而且量化版那幾張跑的時候 GPU 比較熱（74-78°C vs 53-70°C），數字不能直接比。
  高清流程完整版那幾張變慢，是因為記憶體吃緊（系統只剩約 4 GB 可用、開始用分頁檔），
  模型要反覆經過 x1 通道搬移；量化版少搬約 2 GB，所以反而快很多。
- **畫質**：同一個 seed 構圖、臉、場景一樣，放大看沒有雜點或色帶；但細節會小幅漂移
  （純文字生圖 SSIM 0.76-0.81，沒達到原本預設的 0.85），高清流程經過 hires 和精修會把差異
  放大，3 個 seed 裡有 2 個構圖和服裝不一樣（其中一張量化版的外套敞開、露出比較多皮膚）。
  身分相似度沒有變差。**同一個 seed 在兩個版本出來的圖不會一樣**，要重現舊圖請用原本的版本。
- **骨架姿勢**：強制讓量化版跑 control-lora，出來是全黑的圖，所以才一律改用完整版。

其他三個模型各跑一張純文字生圖（1024²，seed 7101，同 prompt）：

| 模型 | 完整版 | 量化版 | 取樣每步 完整 / 量化 | ComfyUI 記憶體 完整 / 量化 | SSIM |
|---|---|---|---|---|---|
| juggernaut | 36.4 秒 | 36.4 秒 | 0.60 / 0.69 秒 | 9.2 / 7.0 GB | 0.949 |
| pony | 40.3 秒 | 42.5 秒 | 0.7-0.8 / 1.05 秒 | 9.6 / 6.8 GB | 0.844 |
| pony_realism | 42.6 秒 | 46.5 秒 | 0.9 / 1.2 秒 | 9.2 / 7.0 GB | 0.827 |

三個都正常、肉眼看不出瑕疵。juggernaut 那組兩張跑的時候溫度差不多（57-67°C），最能看出
量化本身的代價：每步慢約 15%，整張時間一樣。

### 4. 啟動 ComfyUI server

```powershell
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe D:\AI-Image-Lab\ComfyUI\main.py --listen 127.0.0.1 --port 8188
```

`training/` 底下的 CLI 腳本（`generate_character.py` 等）都是透過 HTTP 呼叫
ComfyUI，不會自己啟動或關閉它，所以用 CLI 之前要先手動啟動、全程保持常駐。

> 網頁 GUI（`gui.py`）不在此限——它會在你按下「生成」時自動偵測 ComfyUI
> 有沒有在跑，沒有的話自動啟動，不用先手動執行這一步，見下面「網頁 GUI」章節。

### 快速測試安裝是否成功

```powershell
curl http://127.0.0.1:8188/system_stats
```

**ComfyUI 的埠被 Windows 保留（`PermissionError: [Errno 13]`／`ComfyUI process exited early`）**：Windows 重新開機後偶爾會把一整段埠（例如 8139～8338）保留給系統，8188 就綁不起來。專案的程式（GUI、`h3_local`、CLI）現在會**自動改用 18188**（再不行依序試 18288、28188），並且共用同一個選擇：已經有 ComfyUI 在 18188 跑著就沿用它。要手動指定埠，啟動前設環境變數 `COMFYUI_URL`（例如 `http://127.0.0.1:19188`）。自己手動開 ComfyUI 時，`--port` 要跟程式選的埠一樣；查程式選了哪個：`ComfyUI\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'training'); import comfyui_client as c; print(c.COMFYUI_URL)"`。

回傳 JSON（含 `devices` 底下的 GPU 資訊）代表 ComfyUI 正常運行。接著跑一次最小
的生圖測試，確認 checkpoint/IP-Adapter 都載得動、整條 pipeline 沒問題：

```powershell
cd D:\AI-Image-Lab\training
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe generate_character.py anchor --character mei --seeds 3001 --out ..\outputs\install_test
```

跑完會在 `outputs/install_test/anchor_seed3001.png` 產生一張圖（`--out` 讓它不要寫進角色的錨點資料夾），
用檔案總管打開確認畫面正常，就代表整個環境裝好了。之後可以直接跳到下面的
「網頁 GUI」用瀏覽器操作，或繼續看「怎麼生成角色」用 CLI 批次生成 dataset。

## ControlNet 骨架姿勢控制（選用安裝）

基礎安裝完成、確認可以正常生圖之後才需要裝這個——用 OpenPose 骨架精確控制生成
姿勢，解決純文字描述姿勢常常不準的問題。

> **效能取捨**:8GB VRAM 卡上，checkpoint(6.6GB)+ FaceID(1.49GB+ 372MB LoRA)+
> CLIP vision(2.5GB)+ ControlNet(774MB)+ OpenPose 偵測模型全部疊在一起會超過顯存，
> ComfyUI 得把模型搬進搬出。**那個 440 秒/張是舊的 legacy 單段式路徑（`submit_generation_with_pose`）
> 且掛 FaceID 的手估值**——瓶頸是 FaceID 的 VRAM 帳外佔用，不是 ControlNet。實務上
> 不掛 FaceID 走骨架庫（見下方「ControlNet 姿勢骨架庫」）單張約 60-90 秒。裝這個
> custom node 是為了 `--pose-reference`（上傳照片抽骨架）；預先畫好的骨架庫
> （`--pose`）連 preprocessor 都不用跑。

### 1. Clone 前處理 custom node

```powershell
cd D:\AI-Image-Lab\ComfyUI\custom_nodes
git clone https://github.com/Fannovel16/comfyui_controlnet_aux
```

這個 repo 支援十幾種 ControlNet 前處理器（深度圖/線稿/分割等），但只用得到
OpenPose 相關的部分，所以**不要**照著它自己的 `requirements.txt` 整包裝
（裡面的 `mediapipe`/`trimesh`/`albumentations` 這些是給其他前處理器用的，
`albumentations` 依賴的 `albucore`/`stringzilla` 在 Windows 上還會因為缺
Visual C++ Build Tools 編譯失敗）。只裝 OpenPose 骨架偵測實際用到的套件：

```powershell
cd D:\AI-Image-Lab\ComfyUI
uv pip install --python .venv\Scripts\python.exe importlib_metadata huggingface_hub scipy opencv-python filelock pyyaml scikit-image python-dateutil matplotlib onnxruntime-gpu
```

> 如果已經在上面「2b. 一鍵安裝網頁 GUI + 所有選用功能套件」裝過
> `comfyui-requirements-extra.lock.txt`，這幾個套件已經包含在裡面，這一步可以跳過。

### 2. 下載 ControlNet 模型

```powershell
New-Item -ItemType Directory -Force -Path "D:\AI-Image-Lab\models\controlnet"
curl.exe -L -o "D:\AI-Image-Lab\models\controlnet\control-lora-openposeXL2-rank256.safetensors" https://huggingface.co/thibaud/controlnet-openpose-sdxl-1.0/resolve/main/control-lora-openposeXL2-rank256.safetensors
New-Item -ItemType HardLink -Path "D:\AI-Image-Lab\ComfyUI\models\controlnet\control-lora-openposeXL2-rank256.safetensors" -Target "D:\AI-Image-Lab\models\controlnet\control-lora-openposeXL2-rank256.safetensors"
```

> 用的是 **Control-LoRA**（774MB，rank-decomposed 版本），不是同一個 repo 裡
> `OpenPoseXL2.safetensors` 那個完整版 ControlNet（5GB）——8GB VRAM 卡同時載
> Juggernaut(6.6GB) + IP-Adapter(848MB) + CLIP vision(2.5GB) 已經很緊，換成
> 完整版會直接爆顯存。ComfyUI 的 `ControlNetLoader`/`ControlNetApplyAdvanced`
> 這兩個核心節點原生支援 control-lora 格式，不需要額外的載入節點。

### 3. 重啟 ComfyUI

custom node 跟新模型都要重啟才會被 ComfyUI 掃描到：

```powershell
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe D:\AI-Image-Lab\ComfyUI\main.py --listen 127.0.0.1 --port 8188
```

啟動後可以確認節點有註冊成功：

```powershell
curl http://127.0.0.1:8188/object_info/ControlNetLoader
curl http://127.0.0.1:8188/object_info/OpenposePreprocessor
```

兩個都回傳 JSON（不是 404）就代表裝好了。

### 4. 第一次使用會下載額外模型（正常現象）

`OpenposePreprocessor` 節點第一次執行時，會自動從 `lllyasviel/Annotators`
下載身體/手部/臉部三個姿勢偵測模型（約 200MB 總計），存到
`ComfyUI/custom_nodes/comfyui_controlnet_aux/ckpts/` 底下。這是在 ComfyUI
process 裡面下載，不是額外的手動步驟，但視網路速度可能要花好幾分鐘，第一次
生成請求可能因此超過平常的 timeout（`comfyui_client.py` 的
`POLL_TIMEOUT_SECONDS` 已經統一調高到 900 秒，涵蓋這種第一次執行會額外下載
模型的生成模式——FaceID 的 `buffalo_l` 模型也是同樣的情況）。下載一次之後
就會快取在本機，之後的生成速度就跟平常一樣。

用法見下面「自由輸入 Prompt」章節的 `--pose-reference` 參數，或網頁 GUI 的
「骨架姿勢控制」摺疊區塊。

## WD14 Tagger 圖片轉標籤（選用安裝）

上傳一張參考圖，直接得到 booru 標籤（`1girl, solo, long hair, standing, jeans, ...`），
不用自己想 prompt。裝這個的理由是格式：預設的 `cyberrealistic_pony` 和其他 Pony 系
checkpoint **都是用 booru 標籤訓練的**，而 GUI 原本的「產生描述」用 BLIP 出自然語言句子，
那是 juggernaut 和 SD1.5 要的格式。兩個按鈕現在並存，依 checkpoint 選用即可。

### 1. Clone custom node

```powershell
cd D:\AI-Image-Lab\ComfyUI\custom_nodes
git clone https://github.com/pythongosssss/ComfyUI-WD14-Tagger.git
```

套件不用另外裝：它只需要 `onnxruntime`，基礎安裝已經有了。

### 2. 下載 tagger 模型

節點第一次被呼叫時會自己下載，但那是在 ComfyUI process 裡面下載、沒有進度可看，
所以建議先手動抓（放到節點自己的 `models/` 目錄）：

```powershell
$d = "D:\AI-Image-Lab\ComfyUI\custom_nodes\ComfyUI-WD14-Tagger\models"
New-Item -ItemType Directory -Force $d | Out-Null
curl.exe -L -o "$d\wd-swinv2-tagger-v3.onnx" https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3/resolve/main/model.onnx
curl.exe -L -o "$d\wd-swinv2-tagger-v3.csv" https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3/resolve/main/selected_tags.csv
```

| 模型 | 大小 | 備註 |
|---|---|---|
| `wd-swinv2-tagger-v3` | 446 MB | **本專案採用**，v3 中公認最準的中型模型 |
| `wd-vit-tagger-v3` | 361 MB | v3 世代最小 |
| `wd-convnext-tagger-v3` | 377 MB | v3 |
| `wd-eva02-large-tagger-v3` | 1.2 GB | 最準，但 CPU 上明顯慢 |
| `wd-v1-4-moat-tagger-v2` | 311 MB | 節點自己的預設值，v2 世代標籤集較舊 |

換模型就改下面的 `pysssss.user.json` 並抓對應的兩個檔案（檔名要跟模型名一致）。

### 3. 設定跑 CPU（重要）

節點預設 `ortProviders` 是 CUDA 優先，但本專案只裝 CPU 版 `onnxruntime`，而且**刻意**
不讓 tagger 上 GPU——理由跟 `caption_image.py` 的 BLIP 一樣：ComfyUI 已經把 checkpoint
放在這張 8 GB 卡上，再塞第二個模型會有打斷正在跑的生成的風險。

在 `ComfyUI\custom_nodes\ComfyUI-WD14-Tagger\` 建立 `pysssss.user.json`（它優先於節點
內建的 `pysssss.json`，所以之後 `git pull` 節點不會蓋掉你的設定）。內容就是把
`pysssss.json` 整份複製過來，改兩個欄位：

```json
"settings": {
    "model": "wd-swinv2-tagger-v3",
    "ortProviders": ["CPUExecutionProvider"]
}
```

注意那個檔案是**整份取代**而不是合併，所以 `models` 那個字典也要一起帶過去。

### 4. 重啟 ComfyUI

```powershell
powershell -ExecutionPolicy Bypass -File training\stop_comfyui.ps1
```

下次生成（或按 GUI 的「產生標籤」）時會自動重新啟動。啟動日誌裡會出現
`... ComfyUI-WD14-Tagger`。

### 用法

網頁 GUI 的「依圖片產生 Prompt」摺疊區塊裡有兩顆按鈕：

- **產生描述（自然語言）** — BLIP，在 GUI 自己的 process 跑，不需要 ComfyUI
- **產生標籤（WD14，Pony 系適用）** — 需要 ComfyUI（第一次按會自動啟動），單張約 3 秒

程式內用 `comfyui_client.tag_image(圖片路徑)`，回傳逗號分隔的標籤字串。它走節點的 HTTP
路由 `/pysssss/wd14tagger/tag`，不組 workflow，所以完全不經過 `_submit_and_wait` 的
佇列／量化變體／cfg 下限那套機制。

## 生成進度顯示

網頁 GUI 在生成時顯示的是 **ComfyUI 回報的真實步數**，例如 `生成 12/24 步`、
`第 2 段生成 8/20 步`、`臉部/手部精修 15/20 步`，而不是一個百分比。

原因是百分比在這條管線上沒有意義：一次完整 HQ 生成實測是
`生成 24 步 → 放大 6 步 → 第 2 段生成 20 步 → 臉部/手部精修 20 步` 四個階段，彼此的
解析度和單位成本都不同，FaceDetailer 的總步數還取決於它找到幾張臉和幾隻手。Gradio 內建
的進度條是用同一顆按鈕前幾次的耗時外推 ETA，而同一顆按鈕可能是 30 秒的純文字生圖、也可能
是 150 秒以上的 hires + 精修，所以那個百分比大半時間是錯的。進度條本身只綁在**當前階段**
（ComfyUI 有告訴我們該段的總步數），跨階段的整體進度不做假設。

## ADetailer 臉部/手部精修（選用安裝）

基礎安裝完成、確認可以正常生圖之後才需要裝這個——生成後自動偵測臉部/手部，
各自裁切放大重繪一次，修正 SDXL 常見的臉部細節模糊、手指變形等小瑕疵（原理
跟 A1111 的 ADetailer 擴充功能一樣，只是換成 ComfyUI 的節點實作）。

### 1. Clone Impact-Pack + Impact-Subpack

```powershell
cd D:\AI-Image-Lab\ComfyUI\custom_nodes
git clone https://github.com/ltdrdata/ComfyUI-Impact-Pack
git clone https://github.com/ltdrdata/ComfyUI-Impact-Subpack
```

`FaceDetailer` 節點（實際做裁切/重繪/貼回的邏輯）在 Impact-Pack，
`UltralyticsDetectorProvider`（載入 YOLO 偵測模型）在 Impact-Subpack，兩個都
要裝才會動。

```powershell
cd D:\AI-Image-Lab\ComfyUI
uv pip install --python .venv\Scripts\python.exe segment-anything piexif dill "ultralytics>=8.3.162"
```

> 如果已經裝過 `comfyui-requirements-extra.lock.txt`（見上面 2b），這幾個套件
> 已經包含在裡面，這一步可以跳過。

Impact-Pack 自己的 `requirements.txt` 還列了 `git+https://github.com/facebookresearch/sam2`，
但那個套件在這個 repo 裡沒有被直接 import 到（`segment_anything` 才是真的
會用到的），為了避免 git-based 套件安裝拖慢/搞複雜整個安裝流程，這裡跳過了；
如果之後真的遇到 `sam2` 相關的 ImportError 再另外裝。

### 2. 下載 YOLO 模型（自動檢查 + 一次性下載腳本）

```powershell
cd D:\AI-Image-Lab\training
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe check_adetailer_models.py
```

這個腳本是 idempotent 的——已經存在的模型不會重複下載，只補下載缺的，可以
放心重複執行來確認安裝完整。會下載三個模型到 `ComfyUI/models/ultralytics/`：

| 模型 | 用途 | 大小 | 來源 | 存放路徑 |
|---|---|---|---|---|
| `face_yolov8n.pt` | 臉部偵測 | ~6 MB | [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) | `ultralytics/bbox/` |
| `hand_yolov8n.pt` | 手部偵測 | ~6 MB | [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) | `ultralytics/bbox/` |
| `yolov8n-seg.pt` | 通用分割（COCO 80 類，非人物專用）| ~7 MB | [ultralytics/assets](https://github.com/ultralytics/assets/releases) | `ultralytics/segm/` |

> 都是 YOLOv8 的 "nano" 版本，檔案小、VRAM/運算負擔比 checkpoint/FaceID/
> ControlNet 這些主要模型輕很多，不是這個功能的效能瓶頸——真正花時間的是
> FaceDetailer 對偵測到的每個區域多跑一次採樣（見下方生成參數章節）。
> `yolov8n-seg.pt` 目前下載了但沒有接進預設的 workflow（現有的 FaceDetailer
> 用 bbox 偵測就夠用），留著是為了之後如果要做分割式遮罩會用到。

### 3. 重啟 ComfyUI

```powershell
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe D:\AI-Image-Lab\ComfyUI\main.py --listen 127.0.0.1 --port 8188
```

確認節點註冊成功：

```powershell
curl http://127.0.0.1:8188/object_info/FaceDetailer
curl http://127.0.0.1:8188/object_info/UltralyticsDetectorProvider
```

用法見下面「自由輸入 Prompt」章節的 `--use-facedetailer` 參數，或網頁 GUI 的
「臉部/手部精修」摺疊區塊。**目前跟 `--pose-reference`（ControlNet 骨架）不能
同時使用**——兩者是各自獨立的 workflow JSON 檔，還沒做合併版本。

### 4.（選用）MediaPipe 臉部網格 — 另一種臉部偵測方式

上面裝好的是 YOLO 矩形框偵測（`face_yolov8n.pt`），臉部偵測還有第二種選擇：
MediaPipe 的臉部網格（face mesh），遮罩會貼合實際臉型輪廓而不是矩形框，
下巴/髮際線這類非矩形邊界理論上比較不會把背景/頭髮一起裁進去重繪。手部
精修沒有對應的 MediaPipe 版本，一律用 YOLO。

```powershell
cd D:\AI-Image-Lab\ComfyUI
uv pip install --python .venv\Scripts\python.exe mediapipe
```

（跟其他套件一樣，如果 ComfyUI 正在跑，`cv2`/`opencv` 相關檔案會被鎖住導致
安裝失敗 `os error 5`——先關掉 ComfyUI process 再裝，裝完再重啟。）

> 如果已經裝過 `comfyui-requirements-extra.lock.txt`（見上面 2b），`mediapipe`
> 已經包含在裡面，這一步可以跳過。

用法：CLI 的 `custom` 指令加 `--facedetailer-backend mediapipe`（預設是
`yolo`），或網頁 GUI「臉部/手部精修」區塊裡的「臉部偵測方式」選單。

> 實測（同一張人物、同一個 prompt）：YOLO 矩形框版本跟 MediaPipe 版本兩次
> 生成結果都乾淨，沒有觀察到臉部失真、拼接痕跡——測試用的是正面、五官清楚
> 的構圖，還沒測過頭髮遮臉、側臉等比較容易讓矩形框誤裁的情境，MediaPipe
> 版本的優勢在那類情境下才比較看得出來，這點還沒驗證。

## AnimateDiff 動態影片（選用安裝）— 修正臉部變形

`video` 指令（SVD img2vid，見下面「幫已有的圖片配上動作」）沒辦法接
IP-Adapter：SVD 是完全不同的時序 U-Net 架構，ComfyUI 的 IPAdapter 節點沒辦法
patch 進去，所以生成過程中沒有任何機制鎖住臉部身分，動態幅度一大就容易變形/
融化（`comfyui_client.py` 的 `MOTION_BUCKET_ID` 註解本來就寫了這個限制）。

AnimateDiff 是把 motion module 插進一個**正常的 SD1.5 UNet**裡，而不是換一個
架構，所以現有的 `IPAdapterUnifiedLoaderFaceID`/`IPAdapterFaceID` 節點可以
原封不動用在它上面——同一組節點會自動偵測底模是 SD1.5（不是 SDXL），换用
對應的 `*_sd15.bin`/`*_sd15_lora.safetensors` 檔案，`CLIP-ViT-H` 跟
InsightFace `buffalo_l` 都直接沿用現有的，不用重下載。生成完再對每一幀跑一次
FaceDetailer（用同一個 AnimateDiff-patched 模型），臉部裁切區塊會被當成一小段
連續影格一起重新採樣，而不是逐幀獨立處理，這樣修出來的臉才不會一幀一個樣。

### 1. Clone AnimateDiff-Evolved custom node

```powershell
cd D:\AI-Image-Lab\ComfyUI
git clone https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved.git custom_nodes/ComfyUI-AnimateDiff-Evolved
```

沒有額外的 pip 套件需要裝。

### 2. 下載模型

AnimateDiff 成熟、社群支援完整的 motion module 是 SD1.5 系列（SDXL 版本還在
beta、VRAM 需求也重很多），所以這條路線用 SD1.5 checkpoint，不是目前生圖用的
Juggernaut SDXL。**預設 checkpoint 是 Realistic Vision V6**（SD1.5 靜態圖路線
本來就裝好的寫實 fine-tune，UNet 形狀跟官方 SD1.5 一模一樣，motion module 直接
套得上）——之前預設用官方 `v1-5-pruned-emaonly`、想靠 prompt 補寫實感，實際上
皮膚/臉部質感是整條影片 pipeline 最弱的一環，換 checkpoint 是零成本的畫質提升。

| 模型 | 用途 | 大小 | 來源 | 存放位置 |
|---|---|---|---|---|
| `Realistic_Vision_V6.0_NV_B1_fp16.safetensors` | SD1.5 底模（**預設**） | ~2.1 GB | 已跟 SD1.5 靜態圖路線共用 | `ComfyUI/models/checkpoints/` |
| `v1-5-pruned-emaonly.safetensors` | 官方 SD1.5 底模（選用，`--checkpoint sd15_base`） | ~4.3 GB | [stable-diffusion-v1-5/stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | `ComfyUI/models/checkpoints/` |
| `mm_sd_v15_v2.ckpt` | AnimateDiff motion module | ~1.8 GB | [guoyww/animatediff](https://huggingface.co/guoyww/animatediff) | `ComfyUI/models/animatediff_models/` |
| `ip-adapter-faceid-plusv2_sd15.bin` | FaceID（SD1.5 版） | ~150 MB | [h94/IP-Adapter-FaceID](https://huggingface.co/h94/IP-Adapter-FaceID) | `ComfyUI/models/ipadapter/` |
| `ip-adapter-faceid-plusv2_sd15_lora.safetensors` | FaceID 隨附 LoRA | ~40 MB | 同上 | `ComfyUI/models/loras/` |
| `4x-UltraSharp.pth` | 二段式高清 + 最終放大 | ~67 MB | 跟「HQ 兩段式生成」共用，見該章節 | `ComfyUI/models/upscale_models/` |

補幀（RIFE）跟 LCM 快速模式需要的檔案見下面 2c、2d，都是選用。

### 2b. AnimateDiff Motion LoRA（選用，鏡頭運動控制）

> **先弄清楚這個功能實際能做什麼**：官方 Motion LoRA 控制的是**整個畫面的
> 鏡頭運動**（縮放、平移、傾斜、旋轉），**不是特定身體部位的物理晃動效果**
> ——motion module 本身沒有「彈跳」「晃動」這類局部物理控制的機制，這不是
> 這個專案接線沒接好，是 AnimateDiff 這個技術目前的能力邊界。想要局部動作
> 效果，目前唯一能試的路是直接在 prompt 裡描述動作（例如 `walking, hips
> swaying`），讓 motion module 憑通用的動作理解去逼近，沒有專門的 LoRA 能
> 精確控制，效果不保證。

官方 [guoyww/animatediff](https://huggingface.co/guoyww/animatediff) 釋出了
8 個鏡頭運動 LoRA，每個 ~77.5MB，**只相容 v2 motion module**（也就是這個
專案已經在用的 `mm_sd_v15_v2.ckpt`）：

| 檔名 | 效果 |
|---|---|
| `v2_lora_ZoomIn.ckpt` | 鏡頭放大 |
| `v2_lora_ZoomOut.ckpt` | 鏡頭縮小 |
| `v2_lora_PanLeft.ckpt` | 鏡頭向左平移 |
| `v2_lora_PanRight.ckpt` | 鏡頭向右平移 |
| `v2_lora_TiltUp.ckpt` | 鏡頭向上傾斜 |
| `v2_lora_TiltDown.ckpt` | 鏡頭向下傾斜 |
| `v2_lora_RollingClockwise.ckpt` | 鏡頭順時針旋轉 |
| `v2_lora_RollingAnticlockwise.ckpt` | 鏡頭逆時針旋轉 |

下載需要的幾個（不用全部下載，GUI/CLI 只有選到對應的才會用到）：

```powershell
New-Item -ItemType Directory -Force -Path "D:\AI-Image-Lab\ComfyUI\models\animatediff_motion_lora"
curl.exe -L -o "D:\AI-Image-Lab\ComfyUI\models\animatediff_motion_lora\v2_lora_ZoomIn.ckpt" https://huggingface.co/guoyww/animatediff/resolve/main/v2_lora_ZoomIn.ckpt
```

其他 7 個把檔名換掉照樣下載即可。用法見下面「AnimateDiff 動態影片」GUI
說明的「Motion LoRA」摺疊區塊，或 CLI 的 `--motion-lora`/`--motion-lora-strength`
參數（`generate_character.py video-animatediff --help`）。沒下載就選的話，
ComfyUI 會在 `ADE_AnimateDiffLoRALoader` 節點報找不到檔案，生成直接失敗。

### 2c. RIFE 補幀節點（選用，讓影片更順/更長）

motion module 只能穩定生成 16 張影格（超過就要接 sliding context window，實測會在
第 16/17 幀出現服裝跳變、或整段構圖漂移，已放棄）。要更順或更長，改用
[ComfyUI-Frame-Interpolation](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation)
的 RIFE 在影格之間**插補**出中間幀：16 幀 ×2 = 31 幀、×4 = 61 幀（插在每兩張之間，所以是 15 × 倍數 + 1），不用重新採樣。
輸出 FPS 預設是 `8 × 倍數`（片長一樣約 2 秒、只是變順）；想拉長就把 FPS 調低，
例如 ×4 配 16fps = 約 3.8 秒的慢動作。這取代了以前手動用 ffmpeg `setpts` 放慢的做法
（那只會變長、不會變順）。

```powershell
cd D:\AI-Image-Lab\ComfyUI
git clone --depth 1 https://github.com/Fannovel16/ComfyUI-Frame-Interpolation.git custom_nodes\ComfyUI-Frame-Interpolation
```

> 用 `--depth 1`（只抓最新版本）：這個 repo 的完整歷史很大，實測完整 clone 在這台
> 機器上十分鐘還抓不完；ComfyUI 只需要目前的檔案，不需要歷史。

> **只 clone，不要跑它的 `install.py`**。`install.py` 會嘗試安裝 `cupy`，那只有
> GMFSS/STMFNet 這幾個模型用得到（而且是用到時才 import），RIFE 是純 PyTorch；
> 它 `requirements-no-cupy.txt` 列的套件（kornia、einops、opencv-contrib、scipy
> 等）在 ComfyUI 的 `.venv` 裡已經全部有了。cupy 要系統裝 CUDA toolkit 才載得起來，
> 硬裝還可能重新解析 torch 版本，弄壞整個環境。

`rife47.pth`（~20 MB）第一次使用時會自動下載到
`custom_nodes\ComfyUI-Frame-Interpolation\ckpts\rife\`。如果自動下載失敗，手動下載：

```powershell
New-Item -ItemType Directory -Force -Path "D:\AI-Image-Lab\ComfyUI\custom_nodes\ComfyUI-Frame-Interpolation\ckpts\rife"
curl.exe -L -o "D:\AI-Image-Lab\ComfyUI\custom_nodes\ComfyUI-Frame-Interpolation\ckpts\rife\rife47.pth" https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/releases/download/models/rife47.pth
```

沒裝這個節點就選補幀 ×2/×4 的話，CLI/GUI 會在送出前直接擋下並提示回來看這一節。

### 2d. AnimateLCM 快速模式（選用，8 步取代 20 步）

LCM（Latent Consistency Model）是蒸餾過的取樣方式，8 步就能出圖。預設 preset
`animatelcm` 用 [AnimateLCM](https://huggingface.co/wangfuyun/AnimateLCM) 自己的
motion module + UNet LoRA（兩者是一起蒸餾的，比拿通用 LCM LoRA 硬套 v2 motion module
閃爍少）；備援 preset `lcm_lora` 維持原本的 `mm_sd_v15_v2` + 通用 `lcm-lora-sdv1-5`。

```powershell
# animatelcm（預設 preset，1.81 GB + 135 MB）
curl.exe -L -o "D:\AI-Image-Lab\ComfyUI\models\animatediff_models\AnimateLCM_sd15_t2v.ckpt" https://huggingface.co/wangfuyun/AnimateLCM/resolve/main/AnimateLCM_sd15_t2v.ckpt
curl.exe -L -o "D:\AI-Image-Lab\ComfyUI\models\loras\AnimateLCM_sd15_t2v_lora.safetensors" https://huggingface.co/wangfuyun/AnimateLCM/resolve/main/AnimateLCM_sd15_t2v_lora.safetensors

# lcm_lora（備援 preset，135 MB，下載後改名）
curl.exe -L -o "D:\AI-Image-Lab\ComfyUI\models\loras\lcm-lora-sdv1-5.safetensors" https://huggingface.co/latent-consistency/lcm-lora-sdv1-5/resolve/main/pytorch_lora_weights.safetensors
```

| 設定 | 一般模式 | LCM 模式 |
|---|---|---|
| 步數（基礎 / 高清第二段 / 臉部精修） | 20 / 10 / 20 | 8 / 10 / 8 |
| CFG | 7.5 | 2.0 |
| sampler / scheduler | `dpmpp_2m` / `karras` | `lcm` / `sgm_uniform` |
| motion module beta_schedule | `autoselect` | `lcm` |

- 整張圖裡**三個 KSampler 會一起切換**——臉部精修節點也是透過同一個 LCM 化的模型
  重新採樣，留在 karras/20 步會把臉修成一團糊。
- **CFG 最低鎖在 1.5**（`LCM_MIN_CFG`）：CFG = 1.0 時 ComfyUI 會直接跳過 negative
  prompt，年齡保護/露骨內容封鎖這些強制負面詞就會失效。這條不能調低。
- 鏡頭 Motion LoRA 是對 `mm_sd_v15_v2` 訓練的，套在 AnimateLCM 的 motion module
  上不會報錯，但效果**還沒實測**，CLI 會印警告；要確保鏡頭運動有效，改用
  `--lcm-preset lcm_lora`。
- LCM 在 CFG 2 下 FaceID 的身分鎖可能變弱一點，覺得不像可以把 IP-Adapter 權重
  從 1.0 調到 1.2 左右。
- **實測**（預設流程全開，RTX 2070）：LCM 只從 526 秒降到 480 秒。省下的是步數：
  基礎採樣 8 步只要 22 秒，臉部精修從 20 步約 3.8 分鐘降到 8 步約 1.6 分鐘；但高清
  第二段本來就是 10 步（每步約 11 秒），VAE 編解碼跟 ESRGAN 放大的時間也不受 LCM
  影響，所以整體省得不多。同一個 seed 在 LCM 模式下構圖會跟一般模式不一樣（換了
  motion module），畫質跟臉部一致性肉眼看起來沒有變差。
- ComfyUI 載入時把 AnimateLCM 標成 v2 motion module，所以鏡頭 Motion LoRA 有機會
  照樣生效，但還沒實測。
- **同一個 ComfyUI session 裡混用 LCM 跟一般模式會產生雜訊（已自動處理）**：ComfyUI
  開機（或重置）後先跑的那個模式正常，之後另一個模式的輸出會變成純色雜訊，連 SD1.5
  靜態圖也會受影響。狀態殘留在 ComfyUI 快取住的節點輸出裡（兩種模式共用同一個
  checkpoint 模型物件），`POST /free` 清空快取就會恢復。`comfyui_client` 現在每次送出
  前都會比對 ComfyUI 上一個執行的工作，LCM 與否不同就先清快取再送，log 會印出
  `[comfyui] switching to ... sampling`；代價是切換那一次要多花幾秒重新載入模型，同
  模式連續生成不受影響。實測 LCM → 一般 → LCM → SD1.5 靜態圖 → 一般，全部正常。

### 3. 重啟 ComfyUI

```powershell
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe D:\AI-Image-Lab\ComfyUI\main.py --listen 127.0.0.1 --port 8188
```

用法見下面「動態影片、臉部不變形」CLI 指令，或網頁 GUI 的「AnimateDiff 動態影片」
區塊。**跟靜態圖那些選項是分開的獨立 workflow**（不同 checkpoint、不同 IP-Adapter
模型檔），第一次執行會比較慢（新的模型組合，ComfyUI 還沒快取過）。

### 影片 pipeline 節點鏈（`workflow_template_animatediff_facedetailer.json`）

```
1 checkpoint ─(61 LCM LoRA)─ 2 AnimateDiff motion module ─(60 鏡頭 Motion LoRA)
  └─ 11/12 FaceID 鎖臉 ─ 3 KSampler（16 張影格一起採樣，512²）─ 8 VAEDecode
  ─ [30-35 二段式高清：ESRGAN 4x → 縮到 1.5x → VAEEncode → 34 KSampler denoise 0.4 → VAEDecodeTiled]
  ─ [40/50/51/52 影片臉部精修]
  ─ [36/37 逐幀 ESRGAN 放大到長邊 1024]
  ─ [70 RIFE 補幀 ×2/×4]
  ─ 90 CreateVideo(fps) ─ 9 SaveVideo（mp4 / h264, crf 20）
```

中括號裡的都是可以關掉的階段，關掉時程式會把節點從 graph 拿掉、把下游接回上游
（跟 HQ 靜態圖路線同一套 `_rewire`/`_drop_nodes` 做法）；`60`/`61`/`70` 三個節點
依賴選用下載/安裝，所以不寫在模板裡，只在用到時由程式注入，沒裝的環境模板照樣能跑。

- **二段式高清**：第二段 KSampler 仍然經過 motion module（節點 12），所以重新採樣的
  影格之間還是有時序關聯，不會變成逐張獨立重畫。16 張影格是一次一起採樣的，面積
  上限鎖在 768×768（`ANIMATEDIFF_HIRES_MAX_PIXELS`）——直式 512×768 的底圖會自動
  縮成約 1.22x。ComfyUI 回報 VRAM 不足（`out of memory` / `Allocation on device`）
  時，會先釋放模型快取、**自動關掉高清再重跑一次**，最終 ESRGAN 放大照樣套用。
- **最終放大**：逐幀 ESRGAN 是確定性的放大，不會引入新的閃爍；
  `ImageUpscaleWithModel` 遇到 VRAM 不足會自己切小塊處理。放在補幀之前，所以
  ESRGAN 只處理 16 張，不是 31/61 張。
- **臉部精修放在高清之後、放大之前**：精修是生成式的，要在 motion module 能處理的
  尺寸跑（臉部裁切 1.5 倍、guide 512 / max 768，臉以約 512px 重繪）；放大後再精修只是多花時間。
- **輸出 mp4/h264**：以前是 vp9 `.webm`（crf 32），改用 ComfyUI 核心的
  `CreateVideo` + `SaveVideo`，任何瀏覽器/播放器/手機都能直接播，編碼也比 vp9 快。

**實測時間（RTX 2070 8GB，16 幀，同一個 seed/prompt）**：

| 設定 | 輸出 | 耗時 | VRAM 峰值 |
|---|---|---|---|
| 不高清、不精修、不放大 | 512²，16 幀 @8fps | 69 s | — |
| 不高清、有精修、不放大 | 512² | 224 s | — |
| 預設（高清第二段 20 步 + 精修 + 放大 1024） | 1024² | 693 s | — |
| **預設（高清第二段 10 步 + 精修 + 放大 1024）** | 1024² | **526 s** | 6.5 GB |
| 預設 + LCM（AnimateLCM；含第一次載入 1.8 GB motion module） | 1024² | 480 s | 6.7 GB |
| 預設 + RIFE ×4、16fps（含 ComfyUI 重啟後第一次載入模型） | 1024²，61 幀、3.8 秒 | 683 s | 6.8 GB |

高清第二段從 20 步降到 10 步，畫面肉眼看不出差異，所以預設是 10 步。時間大宗是
兩個 768² 的整批採樣：高清第二段（10 步約 1.5 分鐘）跟臉部精修（修正前是 20 步約 4 分鐘，
而且那時的裁切其實涵蓋整張影格，見下面「臉部變形排查」）。只是要
快速看動作對不對的話，用 `--no-hires --no-facedetailer --upscale-to 0`（約 1 分鐘）。

> **臉部精修是怎麼接的**（之前版本的 README 這段寫錯了，描述的是更早已經拿掉的
> 做法）：節點 `50`（`ImpactSimpleDetectorSEGS_for_AD`）一次在**所有影格**上偵測
> 臉部區域，節點 `52`（Impact Pack 的 `DetailerForEachPipeForAnimateDiff`）再把
> 整批臉部裁切**當成一小段連續影片**，透過同一個 AnimateDiff + FaceID 模型（節點
> `12`，經 `51 ToBasicPipe` 傳入）一起重新採樣。更早的版本用一般的 `FaceDetailer`
> 接在另一組沒掛 motion module 的 FaceID 分支上（當時的節點 `41`/`11b`/`12b`），
> 雖然避開了「單張圖餵進 motion module 會產生雜訊碎片」的問題，但每一幀的臉都是
> 各自獨立重畫，影格之間明顯閃爍，所以改成現在這個影片專用的 detailer。
> 只做臉部，沒有另外接手部精修。

### 臉部變形排查

把測試影片逐幀拆開比對後，找到兩個讓臉變形的原因，都已經修正：

1. **臉部精修從來沒有真的放大臉部。** 節點 `50` 的 `crop_factor` 原本是 3.0，裁切
   區塊比整張影格還大，`max_size` 768 又把放大倍率壓回 1.0。ComfyUI log 寫的是
   `crop region (768, 768) x 1.0006 -> (768, 768)`：等於拿整張影格用 denoise 0.5
   再跑 20 步，臉沒有多任何解析度，反而多一次整幅漂移。現在裁切是臉框的 1.5 倍、
   `guide_size` 512，臉以約 512px 重繪；精修改成 12 步、denoise 0.45，並補上原本
   漏傳的 `noise_mask_feather`（沒傳時實際是 0，精修邊緣是硬邊）。
2. **負面詞裡有 `symmetrical face`。** 共用的 `REALISTIC_NEGATIVE` 把「對稱的臉」
   列為不要的東西，等於把模型推向雙眼不對稱、下巴歪斜。靜態圖有真正放大重繪的
   ADetailer 可以蓋掉，影片裡臉只有約 180px 寬，就直接露出來。影片路線改用
   `VIDEO_REALISTIC_NEGATIVE`（同一串，拿掉這個詞），靜態圖不變。

**實測**（RTX 2070，seed 6001，512 基底 + 影片臉部精修，同一個 prompt。相似度是影片裡的
臉跟參考臉的 InsightFace cosine，動作量是相鄰影格的平均像素差）：

| 設定 | 平均相似度 | 最低影格 | 動作量 |
|---|---|---|---|
| 修正前（整幅精修） | 0.685 | 0.623 | 4.67 |
| 精修裁切修正 | 0.626 | 0.597 | 4.60 |
| **＋拿掉 `symmetrical face`（目前預設）** | **0.644** | **0.621** | **5.08** |
| ＋FaceID LoRA 0.75 | 0.644 | 0.628 | 2.89 |
| ＋FaceID LoRA 0.75、臉部結構權重 1.5 | 0.654 | 0.635 | 2.22 |
| ＋FaceID LoRA 0.75、臉部結構權重 2.0 | 0.638 | 0.627 | 1.87 |
| ＋上一列再加 motion scale 0.85 | 0.675 | 0.660 | 0.73 |
| 預設再加 motion scale 0.85 | 0.591 | 0.579 | 0.86 |

修正前的相似度反而最高，但逐幀拼圖看得出臉頰浮腫、油光很重、嘴唇被擠成嘟嘴。
InsightFace 量的是「是不是同一個人」，對這種形變不敏感，所以修好了沒要看拼圖，
分數只用來確認沒有換臉。兩項修正之後嘴型跟臉頰都正常，動作量也完全保留，所以這就
是預設。

完整流程（高清第二段 + 精修 + 放大到 1024）用預設跑一次：16 幀 1024²，相似度平均 0.639、
最低 0.611，動作量 5.90（完整保留），逐幀拼圖沒有浮腫或嘟嘴。這次耗時 700 秒，但同樣是在
過熱降頻下量的，不能跟上面「實測時間」表修正前的 526 秒直接比。

加強 FaceID 或調低 motion scale 都會讓臉更「定住」，但主要是因為畫面不動了：LoRA
0.75 就讓動作少了約 40%，相似度卻沒變；motion scale 0.85 單獨用就讓畫面幾乎靜止，
相似度還下降。這幾個參數保留成選項（`--faceid-v2-weight`、`--faceid-lora-strength`、
`--motion-scale`，GUI 也有滑桿），預設維持原值 1.0 / 0.6 / 1.0。motion scale 不是 1.0
時才會注入節點 `62`（`ADE_MultivalDynamic`，接到節點 `2` 的 `scale_multival`）。

> 實測時這張 2070 到了 84°C、觸發硬體過熱降頻，第二輪之後每一輪都比正常慢約一倍，
> 所以上表不列時間。第一輪還沒過熱：512 基底 + 精修 181 秒，修正前是 224 秒；精修從
> 20 步重畫整張 768² 改成 12 步只重畫臉部，是變快的主因。

#### 男性角色被畫成女生（SD1.5）

SD1.5 寫實模型（Realistic Vision）在角色外貌描述比較柔和時（例如 minjun 的「soft face」、
taeoh 的「soft permed hair, refined face」），常常把男性角色畫成女生——prompt 裡只有一個
「man」，壓不過這些在訓練資料裡多半跟女性一起出現的詞。實測（SD1.5 靜態圖、不接 FaceID、
5 個男性角色 × 4 個 seed，性別用 InsightFace 判定，這個判定器對全部 23 張參考照都判對）：

| 寫法 | 男性角色畫成男生 | 女性角色畫成女生 |
|---|---|---|
| 原本的 prompt | 10 / 20 | 20 / 20 |
| 負面詞加「woman, female」 | 10 / 20 | — |
| 正向加「male, man, masculine」 | 14 / 20 | 20 / 20 |
| **性別字加權重 `(man:1.3)`** | **19 / 20** | 20 / 20 |

所以 SD1.5 的路線（AnimateDiff 影片、`custom` 選 SD1.5 checkpoint）現在會把角色 prompt 裡
的性別寫成 `(man:1.3)` / `(woman:1.3)`（`SD15_GENDER_WEIGHT`）。負面詞那條路沒用：負面詞
本來就有 98 個 token，加上去的詞落在第二段 CLIP 的最後面，幾乎沒有作用。SDXL 的 anchor /
variations / 資料集 prompt 刻意不動，既有的 seed 產出不會改變。

影片也一起驗證過（AnimateDiff 一般模式、seed 6001，加權重前 → 後）：jungi 男性影格 7/16 →
16/16、跟參考臉的相似度 0.58 → 0.69；taeoh 16/16 → 16/16、0.62 → 0.63；女性的 yuqing 維持
女生、0.68 → 0.70。`custom` 選 SD1.5 產 minjun、taeoh 的靜態圖也都是男生。

> **AnimateLCM 救不回來**：LCM 的 CFG 只有 2，文字條件本來就很弱，jungi 的 LCM 影片不管
> 有沒有加權重都還是女生（16 格裡最多 2 格判成男生）。男性角色建議不要用 `--lcm`；jungi
> 的參考照頭轉了約 47 度，FaceID 也抓不太到，換一張正面的參考照會更穩。

**客觀檢查臉有沒有跑掉**：`training/face_similarity.py` 用跟 FaceID 同一個
InsightFace 模型（`buffalo_l`），逐幀算影片裡的臉跟參考臉的相似度（cosine，同一
個人通常 0.5 以上），並輸出一張標了分數的逐幀臉部拼圖。生成時加 `--face-report`
會自動跑，拼圖存成 `<檔名>_faces.png`；也可以對任何影片單獨跑（要用 ComfyUI 的
venv，那裡才有 insightface）：

```powershell
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe training\face_similarity.py --anchor <參考臉.png> --video <影片.mp4> --sheet faces.png
```

## 會講話的嘴型影片（SadTalker，選用安裝）

> **內容規則**：來源人像**僅限虛構/AI 生成的臉**（例如這個專案生成的 anchor），
> **禁止使用真人照片**——跟 FaceID 臉部參考圖的規則完全一樣。

上傳一張人像 + 一段語音，用 [SadTalker](https://github.com/OpenTalker/SadTalker)
產生嘴型跟著語音動的說話影片（mp4，含聲音）。這條路線**完全不經過 ComfyUI**：
SadTalker 有自己的 Python 3.10 / torch 2.5.1 環境，跟 ComfyUI 的 venv 版本衝突，
所以 `training/talking_head.py` 只是用 subprocess 呼叫 SadTalker 自己的
`inference.py`，不會 import 它。GUI 如果發現 ComfyUI 正開著，會先請它釋放顯存，
避免兩個 process 搶同一張 8GB 卡。

### 安裝

```powershell
cd D:\AI-Image-Lab
git clone https://github.com/OpenTalker/SadTalker.git
cd SadTalker
git checkout cd4c046                       # 本專案實測過的版本
uv venv .venv --python 3.10
uv pip install --python .venv\Scripts\python.exe torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

模型放到 `SadTalker\checkpoints\`（從 SadTalker 的 GitHub Releases 下載）：
`SadTalker_V0.0.2_256.safetensors`、`SadTalker_V0.0.2_512.safetensors`、
`mapping_00109-model.pth.tar`、`mapping_00229-model.pth.tar`；臉部偵測用的
`alignment_WFLW_4HG.pth`、`detection_Resnet50_Final.pth` 放到 `SadTalker\gfpgan\weights\`。

**ffmpeg**：這台機器的 PATH 上沒有 ffmpeg，所以把 `ffmpeg.exe`（gyan.dev 或 BtbN
的 Windows build）直接放在 `SadTalker\ffmpeg.exe`，或用環境變數 `SADTALKER_FFMPEG`
指到別的位置。`talking_head.py` 會把 SadTalker 資料夾加到子程序的 PATH 最前面，
所以原版 SadTalker 寫死呼叫 `ffmpeg` 也找得到。本機另外對
`SadTalker/src/utils/videoio.py` 做了一個小修補，讓它讀 `SADTALKER_FFMPEG`（SadTalker
資料夾不進 repo，重新 clone 的話這個修補會消失，但有上面的 PATH 處理，不重套也能跑）：

```diff
+FFMPEG_BIN = os.environ.get("SADTALKER_FFMPEG", "ffmpeg")
+
 def save_video_with_watermark(video, audio, save_path, watermark=False):
     temp_file = str(uuid.uuid4())+'.mp4'
-    cmd = r'ffmpeg -y -hide_banner -loglevel error -i "%s" -i "%s" -vcodec copy "%s"' % (video, audio, temp_file)
+    cmd = r'%s -y -hide_banner -loglevel error -i "%s" -i "%s" -vcodec copy "%s"' % (FFMPEG_BIN, video, audio, temp_file)
```

選用：臉部修復 `GFPGANv1.4.pth`（~348 MB），不先下載的話第一次選 gfpgan 時會自動抓：

```powershell
curl.exe -L -o "D:\AI-Image-Lab\SadTalker\gfpgan\weights\GFPGANv1.4.pth" https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth
```

### 參數怎麼選

| 參數 | 建議 |
|---|---|
| 尺寸 `--size` | 256 比較快、VRAM 約 2-3 GB；512 比較清楚、約 4-6 GB |
| 範圍 `--preprocess` | `crop`（預設）只輸出臉部裁切；`full`/`extfull` 把動起來的臉貼回整張原圖，半身/全身圖用這個 |
| `--still` | 頭部幾乎不動，搭配 `full` 使用，避免貼回原圖時頭部浮動錯位 |
| `--expression-scale` | 嘴型/表情幅度，1.0 預設，0.5-2.0 |
| `--enhancer` | `gfpgan` / `RestoreFormer` 每一幀做臉部修復，比較清楚但比較慢 |

SadTalker 用 `os.system` 組 ffmpeg 指令，中文路徑在 cp950 主控台下會壞掉，所以
`talking_head.py` 會先把圖跟音檔複製到純英文路徑的暫存資料夾
（`outputs\sadtalker\_raw\<隨機名>`）再跑；非 wav 的音檔會先轉成 16kHz 單聲道 wav。

> 另一個對嘴工具 [MuseTalk](https://github.com/TMElyralab/MuseTalk) 也 clone 在
> repo 根目錄、模型也下載了，但它的 `.venv` 目前沒有裝 torch、跑不起來，所以還
> 沒有接進 CLI/GUI。

## 網頁 GUI（本地生圖介面）

### 前置條件

- 已裝好 GUI 需要的套件（見上面「2b. 一鍵安裝網頁 GUI + 所有選用功能套件」）
- 開發者終端機或 PowerShell

不需要先手動啟動 ComfyUI server——`gui.py` 會在你第一次按下「生成」時自動
偵測、自動啟動，開著 GUI 但沒生圖不會多佔用 ComfyUI 那份記憶體（VRAM/RAM
各約 2GB）。CLI（`generate_character.py`）沒有這個自動啟動，仍需照上面
「啟動 ComfyUI server」章節手動先開。

### 啟動 GUI

#### 方式 1：終端機直接執行（推薦 — 可看實時日誌）

```powershell
cd D:\AI-Image-Lab\training
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe gui.py
```

執行後終端機會輸出類似：
```
* Running on http://127.0.0.1:7861
```

#### 方式 2：背景執行（不佔用終端機）

```powershell
cd D:\AI-Image-Lab\training
Start-Process powershell -ArgumentList '-NoExit','-Command','D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe gui.py'
```

### 使用網頁

GUI 啟動後，在瀏覽器打開：**http://127.0.0.1:7861**（不是 Gradio 預設的
7860——這個 port 被固定改掉是為了避開 kohya_ss 自己的訓練 GUI，見
`training/啟動GUI說明.md`）。

網頁會顯示生圖表單，填完後按「生成」。第一次按下去如果 ComfyUI 還沒啟動，
會先自動啟動它（多等幾秒），之後同一個 session 內都是熱的，通常 30 秒到
1 分鐘內圖片會出現在右側。

### 關閉 ComfyUI（用完釋放記憶體）

`gui.py` 退出時，如果 ComfyUI 是它自己自動啟動的，會一併關閉；如果 ComfyUI
是你自己另開終端機手動啟動的，`gui.py` 不會去動它。想在 GUI 還開著的情況下
單獨關掉 ComfyUI（例如要挪出 VRAM 給 kohya_ss 訓練），跑：

```powershell
powershell -ExecutionPolicy Bypass -File D:\AI-Image-Lab\training\stop_comfyui.ps1
```

下次按「生成」時 GUI 會自動重新啟動它。

### 「🎬 圖片→影片（本機）」分頁與「🎬 導演台」分頁

（「🎬 圖片→影片（本機）」和「🎯 圖片選擇生圖」在「🧰 其他分類」的最前面；「🎬 導演台」在「⭐ 常用」。）

全部在這台顯示卡上跑（`training/h3_local.py`、`training/director.py`），不花 Colab 運算單元。三個區塊：

- **① 生成圖片**：文字（中文會先自動翻成英文）→ 720×1280 首幀，Z-Image（可商用，約 30 秒）或 Qwen-Image 2.1（非商用，只做內部測試，約 2 分鐘），可選畫面人數與自己的負面詞。
- **② 生成影片**：首幀 → 5 秒帶配音的 MiniMax H3（畫面比例跟首幀一致、約 0.59 百萬像素：直式 576×1024、正方形 768×768、橫式 1024×576；本機約 8～10 分鐘）；可以用本機 Qwen3.5 把中文情境＋台詞寫成英文描述，台詞原樣放進 `<d>[Chinese] …</d>`。從 GUI 按「生成」時，可用記憶體低於 1 GB 會自動請**其他瀏覽器視窗**關閉、只留標題含「AI Image Lab」的視窗（你按生成時在最前面的視窗也不會關；跟 AI Image Lab 同一個視窗的其他分頁關不到；被關視窗裡沒存的內容會遺失）；門檻用環境變數 `BROWSER_GUARD_MB` 改，0 關閉；命令列跑影片不會關任何視窗。影片做到一半 GUI 被關掉或重啟也不會遺失：ComfyUI 會做完，下次 GUI 啟動時自動把沒複製的影片補回輸出資料夾並重建記錄（終端機會顯示 `[recover]`）。所以**生成途中盡量不要重啟 GUI**，但萬一發生，做好的影片找得回來。
- **③ 導演台**（現在是獨立的最後一個分頁「🎬 導演台」，素材來自上面的分頁與匯入）：把生成好的影片接成一支 1080×1920 成片（只用 ffmpeg，不用 GPU，3～4 支約 15～20 秒做完）。
  - 版面照專業剪輯軟體（深色）：上方標題、摘要、範本、「輸出成片」；左邊「鏡頭／素材／匯入」（鏡頭＝時間軸上的片段清單，點選、✕ 刪除、拖曳換順序；素材＝素材庫縮圖，點一下加入）；中間「來源／節目」監看視窗加控制列（頭尾、逐格、播放、時碼、入點／出點、循環）；右邊「片段／文字／疊圖／音效／字卡／音樂／Qwen」；下方**多軌時間軸**（V2 疊圖／V1 主影片／T 文字／A1 原聲／A2 音效／A3 配樂，有刻度尺和**播放頭**），即時顯示預估總長。播放頭跟著播放走，可在刻度尺上拖曳，「✂ 在播放頭分割」（S）從播放頭切開；空白鍵播放、←→逐格、Home／End 跳到片段頭尾。「Qwen」分頁看得到目前的片段、文字軌和字卡，幫你想字幕、片頭、片尾的字句，按「➡ 填入文字軌的文字／片頭／片尾」搬進欄位（它不會直接改時間軸；Enter 送出、Ctrl+Enter 換行）。② 生完的影片會自動出現在素材庫。
  - **素材庫是分頁顯示的**：預設一頁 10 個，可改成 20／30／50／100 個，標題顯示「共 N 個｜第 p / P 頁」，下面有 ⏮／上一頁／下一頁／⏭ 和頁碼；只有目前這頁會量影片長度、做縮圖，素材再多開分頁也一樣快。
  - **時間軸直接編輯（像 Premiere／剪映）**：主影片軌的片段可以**拖曳換順序**、**拉左右邊緣修剪**（影片改入點／出點，只用其中一段；圖片改秒數），工具列有 **▶ 選取（V）／✂ 分割（C）**、↶ 復原（Ctrl+Z）／↷ 重做（Ctrl+Shift+Z、Ctrl+Y）、⧉ 複製（Ctrl+D）、🗑 刪除（Delete）、縮放（＋／－、符合寬度）。片段滑過會出現 ✕ 可以直接刪；素材庫的縮圖可以**直接拖進時間軸**，放在哪兩支之間就插在那裡。選中影片時右邊「片段」分頁也能直接打入點／出點秒數。復原只記時間軸上做的動作（拖、修剪、分割、刪除、插入），右邊按鈕做的修改不在復原紀錄裡。
  - **匯入**：素材庫的「匯入」分頁可以把檔案拖進來（影片、圖片、音訊可多選），或貼上檔案／資料夾路徑（多個用 `;` 分開）；會複製到 `outputs/h3_local/imports/`，不動原檔。匯入的圖片可以當主軌的一格（預設 3 秒，可調，慢慢推近），也可以當疊圖；匯入的影片沒有聲音軌時自動補靜音；長度用 ffmpeg 量一次後快取，所以預估總長跟成片一致。
  - **範本**：工具列選一個範本再按「套用範本」——社群短影音（硬切＋大字標題＋導流片尾）、約會合輯（0.5 秒疊化＋片頭片尾＋底噪）、App 宣傳（片頭片尾＋AI 標示）、Vlog 日常（底噪＋日期字條）。範本會一次填好轉場、字卡、配樂音量與勾選項，並**取代**文字軌；主軌的片段、疊圖、音效不動，之後都能再改。
  - **多軌**：右邊「文字／疊圖／音效」三個分頁各自加一段並指定開始／結束秒（文字：上方／中間／下方、小／中／大；疊圖：五個位置、寬度 %；音效：音量 dB），時間軸上立刻出現對應的色塊；色塊可以直接拖曳移動、拉邊緣改開始／結束秒，✕ 刪掉任何一段（「↶ 移除最後一段」也還在）。
  - 片頭字卡（第一支片段首幀模糊當背景）、片尾字卡（最後一支末幀），秒數 0 = 不要。
  - 配樂：上傳音檔，「比人聲低幾 dB」（預設 18）、結尾淡出秒數；太短會自動循環。
  - 音量：每支片段自動對齊到 −23 LUFS，整支成片調到 −14 LUFS；可加極輕的環境底噪；可加「AI 生成影片｜MiniMax H3」標示。
  - 輸出到 `outputs/h3_local/cuts/cut_<時間>.mp4`，同名 `.json` 記錄用了哪些片段、轉場、字卡、配樂與量到的響度。

**輸出位置**：分頁最上面的「📁 輸出位置」可以改圖片、影片、匯入、縮圖、成片存放的資料夾（完整路徑，按「套用」或 Enter；不能放在模型資料夾裡，會先試著建立並寫入確認可用）。「↩ 恢復預設」回到 `outputs/h3_local`，「📂 開啟」用檔案總管打開。設定存在 `training/settings/output_dir.json`（每台機器各自的，不進版控），下一個工作就生效，不用重開 GUI；換位置不會搬舊檔案，素材庫只列目前這個資料夾裡的。**每次重啟 GUI 都會先回到預設位置**（不沿用上次的選擇，避免一開就去讀休眠的外接硬碟），要用別的資料夾請開啟後再套用。CLI 的 `h3_local.py --out-dir` 沒給就用同一個設定。

**執行指標（折線圖）**：生圖與生影片時每 5 秒記錄一次 GPU 溫度、使用率、功率、顯存、可用 RAM、分頁檔、ComfyUI 程序記憶體，存成同名的 `.metrics.json`（失敗或中途停止也會存，那時最需要）。分頁裡的「📈 執行指標」在每次生成結束後自動畫出最新一次，也可以下拉選過去的紀錄；圖上有 84°C 降頻線與顯存總量線，圖上方的文字會指出重點：有沒有碰到降頻、顯存是否幾乎滿、RAM 吃緊時的分頁檔、前面多少秒 GPU 還沒開始滿載（＝在載入或搬移模型，不是在算）。數字與判斷邏輯在 `training/run_metrics.py`。圖是生成結束後才畫，不是即時更新。

**執行過程**：三個區塊下方各有一個「執行過程（即時更新）」框，顯示每一步（內容檢查、翻譯成的英文、卸載聊天模型、等降溫、顯存卸載、每 10 秒一次 GPU 溫度／顯存／RAM 可用量、每個 ffmpeg 步驟、完成或錯誤原因）。出錯時原因會寫在框裡，不用回終端機找。

**限制**：本機影片（直式 576×1024）放大到 1080×1920 會偏軟；內附 ffmpeg 4.2 沒有 xfade，疊化最長 0.5 秒、片段要至少是轉場的兩倍長；配樂是固定音量＋淡出，人聲出現時不會自動壓低；ComfyUI 內部的取樣步數進度不會逐步顯示。

### GUI 功能

#### 依角色生圖（以角色身分條件化）

1. **角色**（選填）：下拉選單選一個預定義角色，系統會套用該角色的年齡/外貌/風格描述
2. **Anchor 圖**（選了角色後需填）：該角色的身分基準照，下拉選單會顯示已存檔的圖片，
   選擇後右側會即時預覽
3. **Prompt**：自訂描述（例如 `walking through a cozy library, warm afternoon light`），
   系統會自動接在角色身分描述後面。**建議用英文** — 因為 CLIP tokenizer 對中文
   支援不佳，中文 prompt 容易被模型忽略。習慣打中文（或其他語言）的話，欄位
   下方的「翻譯成英文」按鈕會呼叫 Google Translate 把目前內容轉成英文並直接
   寫回 Prompt 欄位，送出前還可以再自行微調（見下面「自動翻譯」說明）
4. **內容分級**：`safe`（預設，禁止露骨內容）或 `suggestive`（允許泳裝/藝術尺度，
   但露骨性器官/性行為依然封鎖）
5. **Seed**：同樣 seed + prompt 會重現同樣結果
6. **IP-Adapter 權重**：1.0（預設，FaceID 量表）調高會更像角色臉孔、更像 anchor
   圖；調低會更自由發揮。背面鏡頭會自動降權到 0.3
7. **畫布比例**：`自動`（預設，有姿勢參考圖時用直式全身，否則正方形）/
   `正方形 1024×1024` / `直式 832×1216`（全身、背面照建議）/
   `橫式 1216×832`（風景、多人、環境為主的畫面建議）——**實測橫式明顯比直式慢**
   （直式 41s、正方形 62s、橫式 66s，同一組 prompt/seed 條件下測的）。直式跟
   橫式總像素完全一樣（只是長寬對調），差異不是運算量問題，是這張 RTX 2070 對
   特定長寬形狀的 cuDNN/xformers kernel 選擇效率不同，沒有辦法在程式層面修，
   純粹是這張卡的特性，需要橫式構圖時本來就得接受比較慢
8. **風格正/負面詞**（進階，摺疊區塊）：預設值就是程式碼裡 `REALISTIC_STYLE`/
   `REALISTIC_NEGATIVE` 的內容，直接在網頁上編輯即可調整寫實感等風格用詞，
   不需要改程式碼再重啟 GUI。**年齡保護詞跟露骨內容封鎖詞不在這裡、也改不到**
   ——那些永遠固定套用，跟這兩個欄位完全獨立
9. **生成**：按此按鈕，幾秒到 1 分鐘內圖片會出現在右側

#### 純文字生圖（無角色條件化）

- 角色選「(無 - 純文字生圖)」，下面不用選 anchor 圖，直接輸入 prompt 生成

#### 依圖片產生 Prompt（自動描述用上傳圖片）

- 點開「依圖片產生 Prompt」摺疊區塊，上傳一張圖片，按「產生 Prompt」
- 系統會用 BLIP（`Salesforce/blip-image-captioning-base`，透過 `transformers`
  lazy-load）自動生成英文描述，直接填入下方 Prompt 欄位，結果可再自行編輯
- **第一次使用**會自動從 Hugging Face 下載模型（約 1GB），需要網路連線，之後
  就會快取在本機（`~/.cache/huggingface`）不用重新下載
- 刻意跑在 CPU 上，不佔用 GPU VRAM——避免跟 ComfyUI 常駐的 SDXL checkpoint
  搶顯存，導致生成中的圖片 OOM

#### Pony 關鍵字（點選代替打字）

- Prompt 欄位上方的「Pony 關鍵字」摺疊區，把 Pony 系 checkpoint 的標籤慣例做成勾選清單：
  **必備 4 類**（品質分數、來源風格 `source_*`、內容分級 `rating_*`、主體與人數 `1girl` / `solo`）
  ＋ **其他 9 類**（鏡頭、姿勢、表情、髮型體態、服裝、光線、場景、攝影風格、額外負面詞），
  共 137 個標籤，每個都附中文標籤和原始英文標籤
- 勾選時下方預覽會即時顯示「會被加進去的字」，按「加入 Prompt」才真的拼進 Prompt 欄位
  （「額外負面詞」那一類拼進負面欄位）。是**附加**不是覆蓋，已經打好的字不會被蓋掉，
  按兩次也不會重複
- **品質分數（`score_9, score_8_up, score_7_up`）不在勾選範圍**，它本來就會自動加在最前面，
  這裡只是顯示出來讓你知道；自己再打一次反而變成兩次
- 切到非 Pony 系 checkpoint（juggernaut / SD1.5 / Z-Image）時，`score_*`、`source_*`、
  `rating_*` 三類會自動收起來——那些模型沒有被這樣訓練過；描述性的字則全部保留
- 內容分級選 `safe` 時，泳裝／海灘這類 suggestive 選項不會出現；從 `suggestive` 切回
  `safe` 時，已經勾選的那些也會一起被清掉，不會隱形地被送出去
- 打自然語言本來就會由 `prompt_adapter` 自動補上推導出來的 booru 標籤（見 PROMPT_GUIDE 的 2a），
  這個摺疊區是想**明確指定**時用的——尤其 `rating_*` / `source_*` 是句子推不出來的
- 完整說明（含 booru 語法、`rating_explicit` 為什麼不提供、`1girl` 的年齡偏誤）在
  `training/PROMPT_GUIDE.md` 的 4h；清單本身在 `training/pony_tags.py`

#### 自動翻譯（多語言輸入）

- Prompt 欄位下方的「翻譯成英文」按鈕，呼叫 Google Translate 的公開端點把
  欄位目前內容翻成英文，結果直接寫回 Prompt 欄位（不是另外開一個顯示框），
  送出生成前還可以再自行編輯
- 自動偵測來源語言，不限中文——已經是英文的話按下去內容不變，其他語言
  （日文、韓文等）也可以直接翻
- **不需要 API key**，但 Google Translate 這個公開端點不是官方 Cloud
  Translation API，可能會被 rate-limit 或未來變動——**Google 失敗時會自動
  改用 MyMemory 的免費翻譯 API 當備援**，兩個都失敗才會跳出錯誤訊息（附上
  兩邊各自的失敗原因；不會靜默失敗、也不會誤導你以為送出的是翻好的英文），
  可以稍後重試或自己手動改打英文
- 選這兩個方案是實測過的結果：本地小型翻譯模型（`opus-mt-zh-en`、
  `NLLB-200-distilled-600M`）在這種逗號分隔短語（不是完整句子）的 prompt
  風格上表現很差——`opus-mt` 會翻錯個別詞彙（「蓬鬆的棉被」被翻成
  "loose tampons"），`NLLB` 則會自己腦補出原文沒有的敘事內容，兩個都不能用；
  Google Translate 跟 MyMemory 對這種短語輸入的處理都正確得多
- 靜態圖片區塊、AnimateDiff 動態影片區塊的 Prompt 欄位都各自有一個翻譯按鈕，
  互相獨立；額外負面詞欄位目前沒有這個功能

#### 自行上傳身分參考圖

- 「Anchor 圖預覽」下方的「或自行上傳身分參考圖」欄位
- 上傳後會優先用上傳的圖作為臉部條件化，覆蓋上面的下拉選單選擇
- **重要**：僅限虛構/AI 生成的角色照，禁止上傳真人照片

#### 骨架姿勢控制（ControlNet）

- 點開「骨架姿勢控制」摺疊區塊，上傳一張姿勢參考照片，需要搭配上面的 anchor 圖
  一起使用
- 系統會用 OpenPose 自動從照片抽取骨架（頭/身體/手部關節位置），再用這個骨架
  精確控制生成結果的姿勢，比純文字描述姿勢準確很多
- **這張照片跟 anchor 圖不一樣**：只會抽取關節骨架座標，不會保留臉部/身分/
  外觀資訊，所以**可以是任何照片**（不限虛構角色），例如網路上找的姿勢參考圖、
  自己拍的照片都可以
- 骨架控制強度預設 0.8（0 = 完全忽略骨架，1 = 嚴格鎖定姿勢、可能犧牲畫質）
- **第一次使用**會自動下載 OpenPose 偵測模型（約 200MB，含身體/手部/臉部三個
  子模型），存在 `ComfyUI/custom_nodes/comfyui_controlnet_aux/ckpts/` 底下，
  之後不用重新下載。下載+運算過程可能需要 5-10 分鐘（視網路速度），之後每次
  生成就跟平常一樣快

#### Pony × Z-Image 整合（「⭐ 常用」→「🧩 Pony × Z-Image 整合」）

- 兩段式：Realistic Pony 決定人是誰、姿勢、構圖（可選 Anchor 與骨架姿勢），Z-Image Turbo 再把那張圖重畫一次，只改皮膚、光影、布料的質感。
- 「Z-Image 重畫強度」是關鍵：預設 0.2（臉部相似度約 0.75，人臉特寫最認得出來），0.3 質感更明顯但臉會變老（約 0.62～0.65），0.4 以上開始換人；Z-Image 的臉會比 Pony 底圖老、皮膚較粗，人臉特寫要先看結果。可勾「只出 Pony 底圖」先確認構圖再重畫。
- 「進階：Steps／CFG」摺疊區可以調四個值：Pony 底圖的 Steps／CFG（預設 24／6.0）和 Z-Image 重畫的 Steps／CFG（預設 8／2.0）。預設就是原本用的值；CFG 最低 1.5（再低 ComfyUI 會跳過負面詞，連年齡安全詞一起失效，所以會拒絕）。Z-Image Turbo 是蒸餾模型，8 步就是設計值，加步數通常沒有幫助。
- 需要先裝好 Z-Image 模型檔（見「Z-Image Turbo（選用安裝）」）。底圖來自 Pony 系模型，成品不能直接商用。
- **批次比較**：Prompt 欄一行一個，展開「批次比較（每張各自隨機 seed）」設每個 prompt 生幾張，按「批次生成」。每張都抽自己的隨機 seed，所以可以比較不同 prompt，也可以只放一行比較不同 seed。顯卡一次只能跑一張，所以是排隊依序跑（每張之間等 GPU 降到 60°C），做完一張就出現在結果牆；「停止批次」會在目前這張跑完後停下。一批最多 10 行 prompt、總共 24 張（一行 prompt 也可以一次 24 張）；「每個 prompt 生幾張」下面有一行字即時顯示「目前會生 N 行 × M 個場景 × K 張 = X 張」，超過上限會變成警告，按之前就看得到；每批存在 `training/reference_candidates/ponyz_batch_<時間>/`，`manifest.json` 記每張的 seed 與實際送出的英文 prompt，要重現某一張就用它的 seed。
- **兩張顯卡**：GUI 標題會顯示分工，例如「圖片／影片 → RTX 5060 Ti；Qwen → RTX 2070」。有兩張卡時自動把 Qwen 放到另一張卡（用專屬的 Ollama 伺服器，埠 21435），Qwen 會一直留在那張卡上，聊天和生圖可以同時進行；只有一張卡或第二張卡不夠用就退回輪流使用。要手動指定：環境變數 `IMAGE_GPU`／`LLM_GPU`（卡的編號、UUID 或名稱片段），`GPU_SPLIT=off` 關掉分工。第一次載入 Qwen 到 2070 約 10～80 秒（要讀 5.6 GB 的檔案）。
- **Qwen 聊天**：分頁最上面「💬 先跟 Qwen 聊」摺疊區。用本機 Qwen 聊你想要的畫面或影片動作，它會追問細節，定稿放在一個區塊裡；「填入 Prompt 欄」「填入影片情境」把最後一個定稿搬到生成欄位，不用另外開 Open WebUI。輸入框 **Enter 直接送出，Ctrl+Enter（或 Shift+Enter）換行**，跟一般 AI 聊天一樣。每則回覆要載入模型約 7～12 秒、答完就卸載；生圖或批次進行中送出的訊息會排到它們後面（同一張卡）。
- **叫 Qwen 直接調設定**：同一個聊天裡可以說「臉想要更像底圖」「這張要直式」「質感更明顯」，Qwen 會回答並附上設定區塊，頁面驗證範圍後直接套到下面的控制項（氣泡底下會寫改了什麼：舊值 → 新值）。能調的只有重畫強度、Pony／Z-Image 的 Steps 和 CFG、畫布比例、只出 Pony 底圖、批次張數、用 Qwen 改寫；內容分級、seed、角色、負面詞和安全設定它改不了，超出範圍的值會被丟掉（CFG 不會低於 1.5）。「Qwen 建議的設定自動套用」預設開，關掉就要按「⚙️ 套用 Qwen 的設定建議」；「↩ 還原上次套用」回到套用前的設定。只有你的話裡提到設定（強度、Steps、CFG、比例、直式／橫式、張數…）時，才會把設定說明交給 Qwen；一般聊提示詞、改寫提示詞它不會去動設定。
- **影片**：頁面最下面的「🎬 用這張圖生成影片（本機 H3）」。生成的圖會自動放進首幀（也可改選 Pony 底圖），寫中文情境和台詞、按「用 Qwen 寫描述」、再按「生成影片（本機 H3）」，和「🎬 圖片→影片（本機）」分頁是同一套流程，5 秒帶聲音的影片本機約 8～10 分鐘；影片會自動加進「🎬 導演台」的素材庫。
- **場景**：「場景」下拉有 35 個（舊場景庫 15 個＋新增 20 個日常場景，例如夜市、雨天街道、圖書館、水族館），選一個就會和你寫的 prompt 結合（中文 prompt 也行）。批次區的「場景」可多選：每行 prompt 在每個選的場景各做一次，例如 2 行 × 5 個場景 × 每個 2 張 = 20 張。新場景在 `training/scenes/extra_scenes.json`（沒有縮圖，只出現在這個選單，不在「圖片選擇生圖」）。
- **圖庫**：「⭐ 常用」→「📚 圖庫（圖片＋prompt）」。整合分頁生成的每張圖都會自動記下 prompt 和設定（`outputs/gallery/records.json`），在圖庫點圖就看得到中文原句、Pony 標籤、Z-Image 句子；「載入到生成分頁」可微調，「⭐ 標記」選要訓練的圖，「匯出」把標記的圖複製成kohya 格式的資料夾（`<重複次數>_<名稱>/` 裡每張圖旁邊有同名 .txt 說明文字，輸出在 `outputs/lora_datasets/`）。訓練 Pony 系人物 LoRA 建議匯出「Pony 底圖」（Z-Image 成品的臉常比底圖老）；這些圖來自 Pony 系模型，授權不能商用。圖庫是分頁顯示的：預設一頁 10 張，可改成 20／30／50／100 張，上方有頁碼和總張數，圖再多也不會一次全載入。選一張圖後可按「📂 開啟這張圖的資料夾」（檔案總管會選取那個圖檔）或「📁 開啟圖片總資料夾」直接檢視檔案。

#### Colab 生成（「⭐ 常用」→「☁️ Colab 生成」）

在網頁直接叫 Colab 生圖（Z-Image）和生影片（MiniMax H3），不用 Claude。流程：填欄位 → 「預估」→ 勾「我了解會花 Colab 運算單位」→ 「開始」。頁面會顯示目前工作的狀態、進度、已跑多久、即時日誌；要你按 Google Drive 同意時出現橫幅，按完按「✅ 我按好了」；有「🛑 強制停止 Colab」避免繼續計費。**Docker Desktop 要開著**，第一次要登入 Google。影片首幀只能是作品牆上的圖（不能上傳）。開始前先按「🔍 檢查環境」：會列出 Docker／登入／別的 runtime，以及 Z-Image 佇列裡有沒有舊的待處理工作（有的話 worker 會一起跑）。

#### 人物產生器（「⭐ 常用」→「🧬 人物產生器」）

選常見的人物特徵（年齡層、長相風格、髮型髮色、眼睛、臉型、身材、特徵、穿搭、表情、場景、鏡頭），按「產生人物清單」隨機湊出一批不同的**虛構成人**（不用顯卡）；每個欄位沒選＝隨機，髮色、眼睛、膚色沒選時會配合長相風格。清單是每位一行的英文 prompt，可以改、刪行，再按「生成這些人物」（Pony 底圖＋Z-Image 重畫，每位一張，一次最多 10 位）。年齡從 20 出頭起，沒有姓名欄，不能指定真人。

**模板**：結果牆點一張滿意的圖 → 取名字 → 「💾 存成模板」（存名字、prompt、seed 和圖的副本，在 `outputs/persona_templates/`）。之後點模板縮圖 → 「➡️ 放進人物清單」把它的 prompt 加成清單的一行，或「➡️ 填入 🧩 整合分頁」帶 Prompt 和 Seed。`用本機 Qwen 改寫` 需要 `training/prompt_rewrite.py` 的 `SYSTEM` 有內容（空的時候 Qwen 回不出程式要的格式，會整批失敗）。

#### 換臉（「⭐ 常用」→「🔄 換臉（虛構角色）」）

把一張圖（例如 Pony 生成的）裡的臉，換成另一個**虛構成人角色**的臉；不使用真人。用 InsightFace 的 inswapper_128，在 CPU 上跑，約一兩秒。

- **用法**：圖庫選一張圖按「🔄 拿來換臉」（或自己上傳）→ 臉的來源選專案角色的 Anchor 圖（或上傳）→ 選換哪張臉 → 按「換臉」。換出來的臉只有 128 像素所以偏軟，可以勾「換完用 Z-Image 重畫」（強度 0.15）修一下質感，需要 ComfyUI。結果存在 `outputs/face_swap/`，旁邊有一份 `.json` 記錄。
- **臉的來源**：選角色會用它的 Anchor 圖；把圖上傳到「或上傳臉的來源圖」會自動改用上傳的圖（兩個都有時看「臉從哪裡來」的選項）。所有提示（沒勾聲明、沒模型…）也寫在按鈕下面。
- **修正變形（🩹 區）**：換臉後可修三件事：膚色校正（預設開，不影響像不像）、嘴（自動：嘴張很開時只把嘴裡面換回原圖；也可整個嘴換回或不處理）、眼睛（自動：閉眼或瞇眼時換回原圖眼睛）。換回原圖的部分不是換上的臉，所以相似度會低一點（嘴裡面約 0.02–0.05、眼睛約 0.05–0.07、整個嘴約 0.13–0.2）；結果的提醒會寫這次修了什麼。
- **臉的來源圖適不適合**：臉來源框下面會即時提示（✅／⚠️／⛔）。實驗顯示來源臉的角度、嘴型、大小對結果影響很小，所以只提醒真正會出問題的：圖裡有好幾張臉（只用最大的）、臉被擋住或太糊（偵測信心低）、幾乎全側臉（只剩半邊特徵，可能不像本人）、臉太小。沒有臉就不能當來源。
- **執行過程**：結果下面的「執行過程」會即時顯示每一步（檢查、載入模型、換第幾張臉、存檔、相似度；勾重畫時還有 ComfyUI 的步數條和每 10 秒的 GPU／RAM），終端機同步輸出。
- **不使用真人的規則**：程式分辨不出真人照片，所以兩張圖都必須是「本工具生成的」（在 `training/reference_candidates` 或 `outputs` 底下，例如圖庫的圖、角色 Anchor），或勾「這兩張圖都是虛構／AI 生成的成人角色，不是真人照片」。上傳的圖沒勾聲明會被擋；聲明是你的責任。記錄裡會寫兩張圖各自是不是本工具的、有沒有聲明。
- **要先下載模型**：`inswapper_128.onnx`（約 529 MiB）授權只限**非商用研究**，所以程式不會自己下載，成品也不能商用（跟 Pony 一樣）。放到 `ComfyUI\models\insightface\`：

```powershell
curl.exe -L -o ComfyUI\models\insightface\inswapper_128.onnx https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx
```

  下載完要 554,253,681 bytes；沒下載時分頁頂端會寫怎麼下載。
- **這張臉適不適合換**：目標圖下面會即時提示（✅ 適合、⚠️ 可能變形、⛔ 很容易變形），依頭轉的角度（≥25° 注意、≥40° 不建議）、低頭／仰、頭歪、嘴張多開（≥0.12 注意）和臉大小判斷，只提示不擋。實測同一張來源臉：頭轉 3° 相似度 0.81、24° 0.79、41° 0.75、54° 0.69；張大嘴即使正面也會變形，因為來源臉通常是閉嘴。「🔎 從圖庫挑適合換臉的圖」會掃圖庫最新幾張，把接近正面、嘴沒張很開、臉夠大的排前面，點一張就帶到上面（結果快取在 `outputs/face_swap/suitability.json`）。
- **想要更好的效果**：挑接近正面、嘴閉著或微張的臉；來源臉的角度盡量跟目標接近（側臉目標最好有側面的來源圖）；再勾「換完用 Z-Image 重畫」修臉偏軟。
- **限制**：偵測不到臉（背影、裁掉、臉太小）就換不了；一張圖裡有多張臉時要選換哪張；換臉不會改表情以外的東西，也不檢查年齡，所以兩張圖都要是成人角色。

#### 圖片選擇生圖（點縮圖組 prompt，不用自己打字）

- 分頁「🧰 其他分類」→「🎯 圖片選擇生圖」：人物、姿勢、場景三個縮圖庫各點一張，系統依照你選的
  checkpoint 組出它聽得懂的敘述，送出的完整 prompt 會即時顯示在右邊的預覽欄
- **每個模型的敘述方式不一樣，這個分頁替你處理掉**：Pony 系自動加
  `score_9, score_8_up, score_7_up` 品質標籤、SD1.5 自動把性別加權重（見「男性角色被
  畫成女生」），你不用記得哪個模型要加什麼
- **SDXL / Pony**：姿勢走 ControlNet 骨架、臉走 IP-Adapter FaceID，是真的鎖住，
  不是只在 prompt 裡描述
- **Z-Image / SD1.5**：這兩個沒有 ControlNet 也沒有 FaceID，選到時姿勢會自動改用該骨架
  的文字描述（`prompt_hint` + `camera`）、角色改用外貌文字描述，預覽欄下方會明講哪些
  被降級成文字了——不會安靜地少做事
- 人物縮圖是各角色的 anchor 圖（只認 `anchor_seed*.png`，不會誤用先前的生成結果）；
  還沒有 anchor 的角色不會出現在圖庫裡，下方會列出是哪些
- 場景庫在 `training/scenes/`（15 個，縮圖已 commit，開分頁不需要 GPU）。內容分級選
  `suggestive` 才會多出海灘/泳池等場景
- 「補充描述」欄選填，**可以打中文**，送出前會自動翻成英文接在最後面
- 其餘參數（HQ 兩段式、臉部/手部精修、畫布比例）走預設值，要細調請改用「自訂生圖」分頁

#### 臉部/手部精修（ADetailer）

- 點開「臉部/手部精修」摺疊區塊，勾選核取方塊即可，需要 anchor 圖
- 生成完成後會自動偵測臉部跟手部各自的區域，裁切出來放大重繪一次再貼回去，
  修正 SDXL 常見的臉部細節模糊、手指變形這類小瑕疵——偵測不到（例如手沒入鏡）
  就直接跳過那個步驟，不會報錯
- 精修強度預設 0.5（0 = 該區域完全不變，1 = 該區域從雜訊完全重新生成）
- 臉部偵測方式可選「YOLO 矩形框（預設）」或「MediaPipe 臉部網格」——後者遮罩
  貼合實際臉型輪廓，需要另外裝 `mediapipe` 套件（見上面 ADetailer 安裝章節）
- 會多跑兩次額外的採樣（臉部一次、手部一次），生成時間比平常長，模型本身
  （YOLOv8 nano / MediaPipe）很小，不是效能瓶頸，多花的時間主要來自額外的
  採樣步驟
- **目前不能跟「骨架姿勢控制」同時勾選**，兩者是各自獨立的 workflow，還沒有
  合併版本

#### 模型版本（完整版 / 量化版）

- 在「Checkpoint 模型」上方的摺疊區塊，四個 SDXL / Pony 模型各有一組「完整版 / 量化版
  fp8」選項，標籤會顯示兩個檔案的大小、量化檔轉出來了沒有；按「儲存模型版本設定」寫進
  設定檔，下一張開始生效，「重新檢查檔案」會重讀檔案狀態
- 這是全域設定：單張生圖、批次 GIF 跟 CLI 都套用
- 量化檔還沒轉出時儲存會跳警告並附上轉換指令；生成時如果會改用完整版（沒有量化檔、
  或用了骨架姿勢），也會跳提示
- 這裡不提供「立即轉換」按鈕：轉一個模型要讀約 7 GB、跑一分多鐘，請用 3c 的 CLI 指令

#### ☁️ 雲端影片（RunPod／Replicate）

- 在雲端 GPU 上生成影片，不佔用本機的 8GB 卡；設定步驟見下方「雲端影片（RunPod／Replicate）」
- **Wan 2.2 圖生影片**：一張角色圖當第一幀，生成最長 5 秒的 720p 影片。沒有 FaceID，身分只靠
  第一幀維持。Prompt 可以直接打中文（Wan 的文字編碼器看得懂）
- **AnimateDiff 雲端高畫質**：跟「AnimateDiff 動態影片」分頁同一套 FaceID 鎖臉流程，只是解除
  8GB 的二段高清上限；只能跑在 RunPod
- 第一幀來源：自己上傳、「用角色的 anchor」、或「用『圖片選擇生圖』的結果」
- **按 GPU 秒數計費，關掉瀏覽器不會停止雲端工作**——要中止請按「取消雲端工作」；超過
  「最長等待秒數」也會自動送出取消
- 狀態列會列出還沒完成的設定；endpoint ID／Replicate 模型可以在「雲端設定」摺疊區塊儲存，
  API 金鑰一律用環境變數，不會寫進任何檔案

#### AnimateDiff 動態影片

- 頁面最下方獨立區塊，跟上面的靜態圖生成完全分開（不同 checkpoint：SD1.5，
  不是 SDXL），需要先完成「AnimateDiff 動態影片」安裝章節的模型下載
- 上傳一張臉部參考圖（FaceID 用，僅限虛構/AI生成，禁止上傳真人照片），輸入
  prompt，按「生成影片」——輸出是一段 **`.mp4`**（h264），會鎖住整段影片的
  臉部身分，並把所有影格的臉部一起重新採樣精修，修正純 SVD img2vid 常見的
  臉部變形問題
- 「採樣影格數」預設 16（motion module 訓練時的上限，不建議調更高）
- **「畫質 / 流暢度 / 速度」**：
  - 二段式高清（預設開）：512² → 768²，VRAM 不足會自動退回不做高清
  - 最終放大（預設長邊 1024）：逐幀 ESRGAN，不會增加閃爍
  - RIFE 補幀倍數 1/2/4：2/4 要先完成「2c. RIFE 補幀節點」安裝
  - 臉部精修（預設開）：關掉比較快，但臉可能變糊/漂移
  - LCM 快速模式（預設關）：8 步取代 20 步，要先完成「2d. AnimateLCM」下載
- **「FaceID 臉部結構權重」**（預設 1.0）跟 **「動作幅度」**（預設 1.0）：調高權重或
  調低動作幅度都會讓臉更固定，但動作明顯變少，實測見「臉部變形排查」
- 「輸出 FPS」0 = 自動（8 × 補幀倍數，片長一樣約 2 秒、只是變順）；手動調低就
  變成更長的慢動作，例如補幀 ×4 + 16fps = 61 幀、約 3.8 秒
- 第一次執行會比較久：SD1.5 checkpoint、motion module、FaceID SD1.5 模型都是
  全新的模型組合，ComfyUI 還沒快取過
- 「Motion LoRA」摺疊區塊（選用）：控制整個畫面的鏡頭運動（縮放/平移/傾斜/
  旋轉），**不是身體部位的物理晃動效果**——選了要先完成「AnimateDiff Motion
  LoRA」安裝章節的模型下載，沒下載會直接生成失敗

#### 會講話的嘴型影片

- AnimateDiff 區塊下面，上傳人像（**僅限虛構/AI 生成**）+ 語音檔（wav/mp3），
  按「生成說話影片」——輸出含聲音的 `.mp4`
- **不需要 ComfyUI**，跑在 SadTalker 自己的環境；ComfyUI 如果開著會先釋放顯存
- 需要先完成「會講話的嘴型影片（SadTalker）」安裝章節；缺檔案時按下去會直接
  提示缺什麼

#### 批次生成 GIF

- 頁面最下方獨立區塊，跟「自訂生圖」共用同一套 checkpoint/角色/anchor 概念，
  但欄位是各自獨立的（不會互相帶值）
- 輸入 prompt、設定「張數」跟「起始 Seed」，按「生成 GIF」——**第一張是完整
  生成**（建立人物/姿勢/場景），**後面每一張都是拿第一張的圖用低 denoise 的
  img2img 去微調**（同一個 prompt，只有 seed 不同），生成完自動組成一個動態
  GIF。同一個人、同一個姿勢、同一個場景，只有畫面細節隨每張的 seed 有小幅
  變化——這是這個功能設計上要達到的效果：「同一個場景微幅晃動」，不是「每張
  都重新生成、換人換場景」
- **「動作幅度」滑桿**（即 img2img 的 denoise 強度）控制變化大小，**實測數據**
  （對同一張基準圖分別跑 0.3/0.5/0.7，逐像素比對差異）：0.3 幾乎看不出變化
  （只有皮膚/髮絲/布料紋理等級的抖動，19% 像素有輕微差異、幾乎 0% 有明顯
  差異）；0.7 姿勢已經明顯跑掉（差異圖呈現手部/頭部雙重曝光般的殘影，代表
  是兩個不同姿勢疊在一起，不是同一姿勢的小幅變化）。預設 0.45 是這兩個實測
  點之間、還沒驗證過的中間值——覺得太靜止就往上調（0.5-0.6 一帶），姿勢跑掉
  就往下調（0.3-0.4 一帶）。拉到 1 = 完全重新生成，等同這個功能修正前的
  行為（換人換場景），如果就是想要那種效果，把滑桿拉到 1 即可
- **這不是像 AnimateDiff 那樣有時序關聯的平滑動態**——沒有動作模組在張與張
  之間傳遞資訊，是同一張圖反覆用不同 seed 微調出來的效果，看起來比較像原地
  小幅度的浮動/晃動，不是有連貫進展的動作（例如走路的動作不會真的往前走）。
  想要真正平滑、有動作進展的動態，用上面的「AnimateDiff 動態影片」區塊
- 生成速度比 AnimateDiff 快很多——每張都是普通靜態圖生成，沒有 AnimateDiff
  那種多影格疊在一起採樣的額外負擔
- **必須用 SDXL 系列 checkpoint**（不能選 SD1.5）——後面每一張的微調都要靠
  IP-Adapter 鎖住同一張臉，這是 SDXL 專用的模型檔，SD1.5 沒有接這個功能；
  pony 系的品質 tag 前綴一樣會自動加
- 沒選角色/anchor 的話，會拿第一張自己生成出來的圖當作後面幾張 IP-Adapter
  的臉部參考（自己參照自己）——這假設第一張圖裡真的有一張臉，適合拿來生成
  角色，如果 prompt 是純物件/場景（沒有人臉），IP-Adapter 會找不到臉可以
  鎖，建議這種情況改用「自訂生圖」單張生成，不要用這個功能
- 沒有骨架姿勢控制、臉部/手部精修選項——這兩個都沒有接進 img2img 這條新
  workflow，需要這兩項的話請用「自訂生圖」單張生成

## 資源排程：什麼時候本地生圖／生影片、什麼時候改送雲端

這張 RTX 2070 8 GB（PCIe x1、約 80°C 就降頻）加 32 GB RAM 的極限，以前要靠人記：高清完整版會吃到
15.8 GB RAM 開始用分頁檔、影片一跑十分鐘 GPU 就燙、Wan 2.2 根本跑不動。現在 GUI 每個本地生成
按鈕和 `image_api.py` 的 `/generate`，送出前都會先問 `training/resource_policy.py`，依
**工作類型的成本**＋**當下狀態**＋**時段設定**決定四種結果之一：

| 結果 | 什麼時候 | 會發生什麼 |
|---|---|---|
| ✅ 本地執行 | 資源夠、在時段內、GPU 不燙 | 直接跑（有 RAM 警告時會跳提示，例如建議改量化版） |
| ⏳ 先等降溫 | GPU ≥ 開始門檻或正在降頻（門檻分兩種：批次／排程／API 預設 55°C；GUI 按一次一張的「自訂生圖」「圖片選擇生圖」預設 70°C，見下方說明）；或 ComfyUI 沒開卻有別的程式佔著 VRAM | 等它降下來再自動開始，最多等「降溫上限秒數」（預設 600 秒），超過就照樣跑 |
| 🕒 排到下個時段 | 不在你設定的影片／圖片時段 | 「自訂生圖」「AnimateDiff」會排進工作佇列，時段一到自動執行；其他分頁會請你勾「⚡ 忽略資源建議」 |
| ☁️ 建議改送雲端 | 這張卡跑不了（Wan）、RAM 連量化版都不夠、VRAM 超過顯卡、本地待完成的工作太久 | **不會自己送**。顯示原因和確認方式，由你決定 |

**判斷順序**（前面的條件優先）：本地跑不了 → RAM 不夠（高清完整版先建議量化版）→ VRAM 超過顯卡
→ 其他程式佔著顯卡 → 本地待完成的工作太久 → 不在時段內 → GPU 太熱 → 本地執行。
讀不到的數值（例如沒有 nvidia-smi）只會在提示裡註明，**不會因此擋下**。

**為什麼開始門檻有兩個**：這張卡跑一張 SDXL 約 40 秒就能從 68°C 衝過 80°C 的降頻點。連續生圖時要等到
55°C 以下才開始，才幾乎不降頻（2026-09-29 實測：≤ 68°C 開始仍有 36% 時間在降頻，≤ 55°C 是 2/963），
但每張要多等 1–2.5 分鐘冷卻。GUI 裡按一次只生一張時，就算從 70°C 開始，最多也只有最後幾秒降頻，
少等比較划算，所以單張用 70°C；GIF（多格）、影片、排程和 `image_api` 的請求都用 55°C。「正在降頻」
兩種都會等。程式上是 `resource_policy.decide(..., interactive=True)`，由呼叫的地方決定算不算單張。

各工作的預估成本（`resource_policy.JOB_COSTS`，來自本 README 與 CHANGELOG 的實測；SVD、SadTalker、
Z-Image、Wan 沒有用同一套方法量過，畫面上會標「未實測的估計」）：

| 工作 | 時間 | VRAM 峰值 | ComfyUI RAM 峰值 | 雲端路線 |
|---|---|---|---|---|
| 文字生圖 | 約 40 秒 | 4.5 GB | 8.4 GB | RunPod workflow |
| 高清生圖（完整版） | 約 272 秒 | 6.5 GB | 15.8 GB | RunPod workflow |
| 高清生圖（fp8 量化版） | 約 130 秒 | 5.5 GB | 13.2 GB | RunPod workflow |
| AnimateDiff 快速 / 預設高清 / + RIFE | 69 / 526 / 683 秒 | 6.6 / 6.5 / 6.8 GB | 7.1-9.5 GB | RunPod AnimateDiff |
| Wan 2.2 圖生影片 | — | 約 18 GB | — | 只能雲端 |

### 在 GUI 裡

- **🖥️ 資源排程**分頁：即時 GPU 溫度、VRAM、可用 RAM、ComfyUI 佔用、本地待完成秒數（每 15 秒更新）；
  可以調兩個開始門檻溫度（批次／單張；都不能高於降頻溫度）、降溫上限、保留給系統的 RAM、「本地待完成超過幾秒就建議雲端」，以及
  **影片時段／圖片時段**（例如 `23:00-08:00`，逗號分隔多段，留空 = 隨時）。設定存在
  `training/settings/hardware.json`（不進 repo）。下方表格列出排程中的工作，可「立即本地執行」或「取消」。
- 「自訂生圖」「AnimateDiff」分頁的按鈕上方會即時顯示這次會怎麼跑。
- 建議上雲時怎麼確認：圖片勾「用 RunPod 雲端 GPU 生成」再按一次；AnimateDiff 按「☁️ 改送雲端（RunPod）」；
  Wan 到「☁️ 雲端影片」分頁。雲端要先照「雲端影片」章節設定好 endpoint 和 `RUNPOD_API_KEY`。
- 每個分頁都有「⚡ 忽略資源建議」：跳過雲端建議、時段和 RAM 警告，但**不跳過降溫等待**。
- 排程中的工作要 GUI（或 image_api）開著才會跑；GPU 還在跑別的本地工作時會等下一輪（每 30 秒看一次）。
  上傳的臉部參考圖／anchor 會先複製到 `outputs/_jobs/_inputs/`，避免到時候暫存檔已被清掉。
  夜間排程的工作如果到時候被判成「建議上雲」（例如 RAM 被別的程式吃掉），會留在佇列裡等，不會自己送雲端。

### 在 image_api

- `POST /generate` 回應多一個 `route` 欄位（`local` / `wait` / `defer`）。
- 判成建議上雲時回 **409**，`detail` 裡有 `reasons`、`kind`、`cloud_target`，**不會建立工作**；
  要照樣本地跑就帶 `"force_local": true` 重送。API 不會替你把工作送到雲端。
- 不在圖片時段時工作會排程（回應帶 `not_before`），舊的 `GET /generate/{id}` 會一直回 `pending` 直到跑完。
- `GET /v2/route?hq=true` 可以先查這個請求現在會怎麼跑，不建立工作。
- image_api 重啟時，上一個 process 留下、還沒開始的工作會交給排程器接手，不會永遠卡在 queued。

## 怎麼生成角色（CLI 命令行模式）

### 列出目前定義的角色

```powershell
cd D:\AI-Image-Lab\training
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe generate_character.py list-characters
```

目前共 11 個虛構角色（`generate_character.py` 的 `CHARACTERS` dict），全部 18-25 歲（`mylora` 例外為 28）：

| trigger | 年齡 | 性別 | 風格 |
|---|---|---|---|
| `mylora` | 28 | 女 | 鄰家女孩、休閒穿搭 |
| `mei` | 19 | 女 | 文青休閒風 |
| `xinyi` | 21 | 女 | 現代極簡通勤 |
| `ruoxi` | 23 | 女 | 潮流街頭 |
| `yuqing` | 25 | 女 | 優雅辦公室穿搭 |
| `wanling` | 18 | 女 | Y2K 風格 |
| `minjun` | 18 | 男 | 台灣街頭風 |
| `junho` | 20 | 男 | 日本簡約風 |
| `taeoh` | 22 | 男 | 韓國都市冷淡風 |
| `hyunjun` | 24 | 男 | 日本極簡精英風 |
| `jungi` | 25 | 男 | 台灣潮牌街頭風 |

> `mylora` 是第一個測試角色，年齡設定較高（28）；其餘 5 女 + 5 男是隨後依需求
> 擴充、涵蓋 18-25 歲不同外觀/風格的獨立角色。

### Stage 1：Anchor（挑選身分基準照）

```powershell
python generate_character.py anchor --character mei --seeds 3001 3002 3003
```

用純 txt2img（無 IP-Adapter）生成幾張候選圖到 `reference_candidates/<character>/`，
人工挑一張最喜歡的長相/氣質當作該角色之後所有變化圖的身分基準（identity anchor）。

### Stage 2：Variations（IP-Adapter 生成完整 dataset）

```powershell
python generate_character.py variations --character mei --anchor "reference_candidates\mei\anchor_seed3101.png" --count 100
```

以 anchor 圖的臉部特徵透過 IP-Adapter 條件化，生成 `--count` 張不同角度/姿勢/
服裝/光線/背景的變化圖，輸出到 `datasets/<character>/`，每張圖同時輸出對應的
caption `.txt`（kohya_ss 訓練用）。可安全中斷後續傳：重跑同一條指令會從編號最大的那張往後接，
每張的角度、姿勢、服裝跟一次跑完的一樣，直到資料夾裡有 `--count` 張。挑圖時刪掉的不會補回來，也不會
被覆蓋。

### 加分測試：擦邊但非露骨內容（單張）

```powershell
python generate_character.py test-suggestive --character mei --anchor "reference_candidates\mei\anchor_seed3101.png"
```

用單獨的 `SUGGESTIVE_NEGATIVE`（只封鎖露骨性器官/性行為/色情字眼，允許泳裝/
若隱若現等藝術尺度），`AGE_SAFETY_NEGATIVE` 依然套用不放寬。單張快速測試用，
批次生成請用下面的 `variations-suggestive`。

### Stage 2b：擦邊內容批次（suggestive-tier dataset）

```powershell
python generate_character.py variations-suggestive --character mei --anchor "reference_candidates\mei\anchor_seed3101.png" --count 20
```

跟 `variations` 同一套續傳邏輯，但用泳裝/運動內衣等詞庫（`SUGGESTIVE_OUTFITS`/
`MALE_SUGGESTIVE_OUTFITS`）+ 海灘/泳池等背景（`SUGGESTIVE_BACKGROUNDS`），輸出
檔名前綴 `sugg_`（跟 `variations` 的 `var_` 前綴共用同一個 `datasets/<character>/`
資料夾不會衝突）。

### 自由輸入 Prompt（單張，CLI 版）

```powershell
python generate_character.py custom --prompt "sitting in a cozy library, reading a book" --character mei --anchor "reference_candidates\mei\anchor_seed3101.png" --tier safe
```

`--character`/`--anchor` 皆可省略（純文字生圖，不接 IP-Adapter）；兩者也可以
分開指定——`--anchor` 給臉部參考圖，`--character` 只是負責在 prompt 前面加上
該角色的身分描述文字，互相獨立。網頁 GUI 的「自訂生圖」用的就是這個函式
（`gen_custom`）。`--anchor` 圖片必須是虛構/AI 生成的角色照，不可以是真人照片。

加上 `--pose-reference` 可以額外用 ControlNet 骨架控制姿勢（需要 `--anchor`）：

```powershell
python generate_character.py custom --prompt "sitting on a park bench, reading a book, autumn leaves" --character xinyi --anchor "reference_candidates\xinyi\anchor_seed3101.png" --pose-reference "..\datasets\xinyi\var_0002_seed2002.png" --tier safe
```

`--pose-reference` 的圖片只會被拿去抽取關節骨架座標，不限定虛構角色（可以是
任何照片，包括既有 dataset 圖片、網路上的姿勢參考圖），跟 `--anchor` 的
「必須虛構角色」規則不同——兩者條件化的內容完全不一樣（骨架 vs 臉部特徵）。
可另外加 `--controlnet-strength`（預設 0.8）調整骨架控制的嚴格程度。

加上 `--use-facedetailer` 可以額外做 ADetailer 式的臉部+手部精修（需要
`--anchor`，不能跟 `--pose-reference` 同時用）：

```powershell
python generate_character.py custom --prompt "standing in a garden, warm afternoon light" --character xinyi --anchor "reference_candidates\xinyi\anchor_seed3101.png" --tier safe --use-facedetailer
```

可另外加 `--facedetailer-denoise`（預設 0.5）調整精修強度，`--facedetailer-backend`
選 `yolo`（預設，矩形框）或 `mediapipe`（臉部網格，需要另外裝 `mediapipe`
套件）。第一次用之前記得先跑過 `python check_adetailer_models.py` 確認三個
YOLO 模型都下載好了（見上面「ADetailer 臉部/手部精修」安裝章節）。

加上 `--style-positive`/`--style-negative` 可以覆蓋預設的 `REALISTIC_STYLE`/
`REALISTIC_NEGATIVE`（只影響這次呼叫，不改程式碼裡的預設值）：

```powershell
python generate_character.py custom --prompt "a cup of coffee on a wooden table" --tier safe --style-positive "shot on iPhone, amateur photo" --style-negative "professional photography, studio lighting"
```

年齡保護詞（`AGE_SAFETY_NEGATIVE`）跟露骨內容封鎖詞（`SAFE_SAFETY_NEGATIVE`/
`SUGGESTIVE_NEGATIVE`）不受這兩個參數影響，永遠固定套用——這兩個參數只調整
風格/寫實感相關的用詞，不是內容分級的開關。網頁 GUI 的「風格正/負面詞」摺疊
區塊做的就是同一件事，省去每次都要打 CLI 參數或改程式碼的麻煩。

### 場景庫縮圖（`scene_library.py`）

「圖片選擇生圖」分頁的場景縮圖是預先生成後 commit 的，所以開分頁不需要 GPU。加了新場景
（編輯 `training/scenes/scenes.json`）之後才需要重跑，需要 ComfyUI 開著：

```powershell
ComfyUI\.venv\Scripts\python.exe training\scene_library.py list
ComfyUI\.venv\Scripts\python.exe training\scene_library.py render-thumbs
ComfyUI\.venv\Scripts\python.exe training\scene_library.py render-thumbs --only cozy_cafe --force
```

已經有縮圖的場景會跳過（`--force` 重生）。用 juggernaut 以 768×768 生成後縮成 256px
JPEG，並套用「不要有人」的負面詞——不加的話「空的咖啡廳」還是常常會坐個人進去，縮圖裡有
陌生人會被誤讀成你選的角色。

**每張 render 前會先 `/free` 釋放 VRAM**：實測在這張 8 GB 卡上，同一個 ComfyUI session
連續生成會累積記憶體碎片，用 1024² 跑到第 7 張、用 768² 跑到第 10 張就會卡死在 VAEDecode
（GPU 100%、不拋 OOM，是靜默換頁到共享記憶體，PCIe x1 上等於停住）。每張多約 20 秒重載
checkpoint，換來整批能無人看顧跑完。細節見 `training/scenes/README.md`。

### 量化版模型（CLI）

`--variant` 要放在子指令**前面**，只影響這一次執行：

```powershell
python generate_character.py --variant quant custom --checkpoint cyberrealistic_pony --prompt "portrait photo" --seed 9000
```

長期設定用 `quantize_models.py set`（見「3c. 量化版模型」），或設環境變數
`MODEL_VARIANT=full|quant`。實際載入哪個檔案會印在 `[variant]` 那一行。

### Z-Image Turbo（選用安裝，純文字生圖）

[Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)（通義 Tongyi-MAI，6B，Apache 2.0）
是另一種架構的文字生圖模型：寫實度、手指跟畫面裡的文字都比這個專案的 SDXL 好，看得懂
中文 prompt，也寫得出中文字。這個專案**只接了純文字生圖**——它沒有 IP-Adapter / FaceID
版本，所以不能用 anchor 鎖臉，也沒有骨架姿勢控制、HQ 兩段式、臉部/手部精修跟批次 GIF，
選了這些會直接跳錯誤。`--character` 可以用，但只會加上角色的文字描述。

安裝：三個檔案共約 17.9 GB（8 GB 卡改用 int8 主模型 5.78 GB，共約 11.3 GB，見下），都在官方 [Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo)。

| 檔案 | 大小 | 放到 |
|---|---|---|
| `z_image_turbo_bf16.safetensors` | 12.31 GB | `ComfyUI/models/diffusion_models/` |
| `qwen_3_4b_fp8_mixed.safetensors` | 5.24 GB | `ComfyUI/models/text_encoders/` |
| `ae.safetensors` | 0.31 GB | `ComfyUI/models/vae/` |

```powershell
curl.exe -L -o "D:\AI-Image-Lab\ComfyUI\models\diffusion_models\z_image_turbo_bf16.safetensors" https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/diffusion_models/z_image_turbo_bf16.safetensors
curl.exe -L -o "D:\AI-Image-Lab\ComfyUI\models\text_encoders\qwen_3_4b_fp8_mixed.safetensors" https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors
curl.exe -L -o "D:\AI-Image-Lab\ComfyUI\models\vae\ae.safetensors" https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors
```

預設主模型是 bf16 完整版：16 GB 卡（RTX 5060 Ti）實測比 int8 快（720×1280、8 步、cfg 2.0，暖機每張 26.3 秒對 36.5 秒），畫質沒有看得出的差異，顯示卡峰值約 13.2 GB。文字編碼器仍是 fp8 版。8 GB 卡（RTX 2070）放不下 bf16，要把 `comfyui_client.ZIMAGE_MODELS` 的 `unet` 改回 `z_image_turbo_int8_convrot.safetensors`（5.78 GB，`resolve/main/split_files/diffusion_models/` 下同名檔案）。RTX 2070
沒有原生 bf16，ComfyUI 會自動改用 fp16 運算，不會退回很慢的 fp32；int8 權重在 Windows 上
走 comfy_kitchen 的 eager（純 PyTorch）路徑，比理想值慢，但可以用。

使用：

```powershell
python generate_character.py custom --checkpoint z_image_turbo --character ruoxi --prompt "sitting by a window in a cafe, soft natural smile, natural daylight" --tier safe
python generate_character.py custom --checkpoint z_image_turbo --prompt "一位25歲的台灣成年女性坐在咖啡店窗邊，手捧寫著「早安」的白色馬克杯，寫實攝影" --tier safe
```

GUI：「Checkpoint 模型」選 `z_image_turbo`。可以選角色（只用文字描述，自動選到的 anchor 圖
會被忽略），但不能自行上傳 anchor、不能選姿勢；四種畫布比例都能用，預設 1024×1024。

取樣照官方範本（8 步、`res_multistep`、`simple`、shift 3），**但 CFG 固定 2**（`ZIMAGE_CFG`，
下限 `ZIMAGE_MIN_CFG` 1.5）：官方範本是 CFG 1，而 CFG 1 時 ComfyUI 會直接略過負面 prompt，
這個專案一律要套的年齡保護負面詞就會失效。並排實測 CFG 2 的畫面跟 CFG 1 幾乎一樣，代價是
每步時間變兩倍。

實測（RTX 2070 8 GB，1024×1024）：

| 情況 | 耗時 | VRAM 峰值 |
|---|---|---|
| ComfyUI 啟動後第一張（載入約 11 GB 模型） | 約 5-7 分鐘 | 7.9 GB |
| 同一個 prompt 再生一張，CFG 1 | 約 75 秒（每步約 9 秒） | 7.7 GB |
| 同一個 prompt 再生一張，CFG 2（預設） | 約 155-195 秒 | 7.7 GB |
| 換 prompt（文字編碼器要重新載入） | 再多 2-4 分鐘 | — |

文字編碼器（5.4 GB）跟主模型（5.9 GB）一起放不進 8 GB，換 prompt 時要來回搬，時間大多花在
搬模型而不是取樣。同一個 prompt 換 seed 時構圖跟長相變化很小，要多樣性請改 prompt，不要只換
seed。同一個測試裡男性角色 taeoh 的 4 張都是男生，沒有 SD1.5 那種男變女的問題。

### 批次生成 GIF（快速預覽，CLI 版）

```powershell
python generate_character.py gif --prompt "standing in a park, looking at the camera" --character mei --anchor "reference_candidates\mei\anchor_seed3101.png" --frames 8 --seed 9000
```

**第一張是完整生成**（建立人物/姿勢/場景），**後面 `--frames`-1 張都是拿
第一張的圖用低 denoise 的 img2img 微調**（同一個 prompt，只有 seed 不同），
組成一個 `.gif`——同一個人、同一個姿勢、同一個場景，只有細節隨每張的 seed
有小幅變化。`--denoise`（預設 0.45，實測 0.3 幾乎靜止、0.7 姿勢已明顯跑掉，
見下面「批次生成 GIF」GUI 說明的實測數據）控制變化幅度：0=完全跟第一張一樣，
1=等於每張都獨立重新生成（換人換場景，這是這個功能修正前的行為）。跟
`custom` 一樣可以省略 `--character`/`--anchor`（這時第一張生出來的圖會自己
當自己的 IP-Adapter 臉部參考），`--style-positive`/`--style-negative`/
`--checkpoint`/`--lora-strength` 的用法也完全一樣，但 **`--checkpoint` 只能
選 SDXL 系列**（不支援 SD1.5，img2img 微調同樣要靠 IP-Adapter 鎖臉）。
**沒有** `--pose-reference`/`--use-facedetailer` 選項——沒有接進這條 img2img
workflow，需要的話用 `custom` 單張生成。

**這不是平滑動態影片**——沒有像 AnimateDiff 那樣在張與張之間傳遞資訊的
動作模組，是同一張圖反覆用不同 seed 微調出來的效果，看起來比較像原地小幅度
的浮動/晃動，不是有連貫進展的動作；想要真正平滑、有動作進展的動態，用下面
的 `video-animatediff`。`--duration-ms`（預設 300）調整 GIF 每張的顯示時間。

### 幫已有的圖片配上動作（SVD img2vid）

```powershell
python generate_character.py video --character mei --init-image "datasets\mei\var_0000_seed2000.png"
```

拿一張既有的 anchor 或 dataset 圖片，用 Stable Video Diffusion 生成短動態影片
（低解析度/低影格數，`svd.safetensors`，只是「動起來測試」用途，非最終畫質）。
**這條路線沒辦法接 FaceID，動態幅度大時臉容易變形/融化**——需要穩住臉部身分
的話用下面的 `video-animatediff`。

### 動態影片、臉部不變形（AnimateDiff + FaceID + 影片臉部精修）

```powershell
python generate_character.py video-animatediff --character mei --face-ref "reference_candidates\mei\anchor_0001.png" --prompt "sitting by a window, gentle breeze, turning head slightly"
```

見上面「AnimateDiff 動態影片」安裝章節。跟 `video` 不同，這是 txt2vid（不是
img2vid）：`--face-ref` 只用來鎖臉部身分（IP-Adapter FaceID），畫面內容完全
由 `--prompt` 決定。加 `--style-positive`/`--style-negative` 可以覆蓋預設的
寫實化用詞（影片預設的負面寫實詞不含 `symmetrical face`，見「臉部變形排查」），
用法跟 `custom` 指令一樣；`--tier`/`--negative-prompt` 的安全詞
保證（年齡保護、露骨內容封鎖）也完全一致，不受這兩個參數影響。輸出是
`animatediff_seed<seed>.mp4`。

畫質/流暢度/速度相關參數：

| 參數 | 預設 | 作用 |
|---|---|---|
| `--no-hires` | （高清開） | 關掉二段式高清 |
| `--hires-scale` / `--hires-denoise` | 1.5 / 0.4 | 高清倍率（面積上限 768²）/ 第二段重繪強度 |
| `--upscale-to {0,768,1024}` | 1024 | 最終逐幀 ESRGAN 放大的長邊，0 = 不放大 |
| `--interp {1,2,4}` | 1 | RIFE 補幀倍數（需要 2c 的節點） |
| `--fps` | 8 × `--interp` | **輸出** fps；調低就變長 |
| `--no-facedetailer` | （精修開） | 跳過影片臉部精修 |
| `--facedetailer-steps` / `--facedetailer-denoise` | 12 / 0.45 | 影片臉部精修的步數 / 重繪強度 |
| `--faceid-v2-weight` / `--faceid-lora-strength` | 1.0 / 0.6 | FaceID 臉部結構權重 / FaceID LoRA 強度；調高臉更固定但動作變少 |
| `--motion-scale` | 1.0 | motion module 強度，1.0 = 完整動作；0.85 就幾乎靜止 |
| `--face-report` | 關 | 生成後逐幀算臉部相似度，並存 `<檔名>_faces.png` 臉部拼圖 |
| `--lcm` / `--lcm-preset` | 關 / `animatelcm` | LCM 8 步快速模式（需要 2d 的模型） |
| `--checkpoint` | `realistic_vision` | 換 SD1.5 checkpoint（`sd15_base`、`cyberrealistic`） |

```powershell
# 最順：補幀 ×2（31 幀 @16fps），1024 輸出
python generate_character.py video-animatediff --face-ref "reference_candidates\mei\anchor_0001.png" --prompt "..." --interp 2
# 約 3.8 秒慢動作：補幀 ×4、16fps（61 幀）
python generate_character.py video-animatediff --face-ref "reference_candidates\mei\anchor_0001.png" --prompt "..." --interp 4 --fps 16
# 最快的預覽：LCM、不高清、不精修、不放大
python generate_character.py video-animatediff --face-ref "reference_candidates\mei\anchor_0001.png" --prompt "..." --lcm --no-hires --no-facedetailer --upscale-to 0
```

### 會講話的嘴型影片（SadTalker）

```powershell
python generate_character.py talk --image "reference_candidates\mei\anchor_seed3101.png" --audio "D:\voice\hello.wav"
```

來源人像**僅限虛構/AI 生成的臉**，禁止真人照片。輸出
`reference_candidates\videos\talk_<圖檔名>_<音檔名>.mp4`（含聲音）。不需要
ComfyUI。常用參數：`--size 256|512`、`--preprocess crop|full|extfull`、`--still`、
`--expression-scale`、`--enhancer gfpgan`，說明見上面「會講話的嘴型影片」安裝章節。

### 加入新角色

編輯 `generate_character.py` 的 `CHARACTERS` dict：

```python
"newname": {
    "age": 20,             # 硬性下限 18（MINIMUM_AGE），低於此值 import 時直接報錯
    "gender": "woman",     # 或 "man" —— 決定用 OUTFITS 還是 MALE_OUTFITS 詞庫、
                            # bikini/swim trunks 等性別相應措辭
    "appearance": "...",   # 髮型、眼睛、臉型、體型
    "style": "...",        # 服裝/整體風格（民族/地域風格描述放這裡）
},
```

dict 的 key（例如 `"newname"`）就是 LoRA 訓練用的 trigger word，會自動出現在
每張圖的 prompt 開頭。不需要改其他程式碼，`anchor` / `variations` /
`test-suggestive` / `variations-suggestive` / `custom` / `video` 這幾個 CLI
子指令、以及網頁 GUI 的角色下拉選單，都用 `--character newname`（或選
`newname`）直接可用。

## Prompt 結構

> 各模型的關鍵字總表、全部詞庫、以及每個家族「實際送給 ComfyUI 的完整字串」範例，見 [training/PROMPT_GUIDE.md](training/PROMPT_GUIDE.md)（由 `tests/test_prompt_guide.py` 釘住，不會過期）。這一節只講資料集流程（anchor/variations）怎麼組。
>
> Pony 系吃 booru 標籤，所以自訂生圖時你照打自然語言，`prompt_adapter` 會保留原句再附加推出來的 booru 標籤（`PROMPT_ADAPTER=off` 可關），細節見 PROMPT_GUIDE 的 2a。

positive prompt 組成順序：

```
{trigger}, {age} year old adult {gender}, east asian, {appearance}, {style},
{angle}, {pose}, wearing {outfit}, {lighting}, {background}, {REALISTIC_STYLE}
```

- `REALISTIC_STYLE = "shot on DSLR, natural skin texture, visible pores, film photo, candid photograph, slight film grain"`
  —— 拉走 SDXL 預設偏「精緻插畫/3D 渲染」的觀感，往真實相機質感靠。原本
  「photorealistic, high detail」這類詞對 SDXL 來說常常只換來更光滑的
  「數位藝術感」，效果不如具體的相機/皮膚質感詞。`candid photograph`/
  `film grain` 是後來加的——光靠 DSLR/毛孔這幾個詞，輸出還是常常帶一點
  過度光滑、對稱、打光均勻的「渲染感」，這兩個詞加上下面 negative 的補強
  才更明顯往生活隨拍的方向拉
- `pose` / `outfit` / `lighting` / `background` 各自從
  `POSES` / `OUTFITS`（或 `MALE_OUTFITS`）/ `LIGHTINGS` / `BACKGROUNDS`
  詞庫隨機抽（`random.Random(base_seed)`，seed 固定則結果可重現）
- `POSES` 除了基本站/坐/走之外，也涵蓋躺姿（仰躺屈膝、側躺託腮、趴著撐肘看書、
  趴著托腮翹腳）、瑜珈（坐姿伸展、樹式）、運動（伸展、慢跑）等姿勢多樣性

`angle` 則是從三個獨立詞庫按機率抽（`pick_angle()`），不是單一扁平清單：

| 詞庫 | 內容 | 機率 | 解析度 | IP-Adapter 權重 |
|---|---|---|---|---|
| `BACK_VIEW_ANGLES` | 背面、回望鏡頭、後腦勺+肩膀 | 30% | 832×1216（直式）| 0.3（覆蓋預設值） |
| `FULL_BODY_ANGLES` | 全身照（站姿/走動/遠景/從頭到腳）| 35% | 832×1216（直式）| 沿用呼叫端設定 |
| `CLOSE_ANGLES` | 正面/3-4側/側面/回眸/俯視/仰視/特寫等 | 剩餘部分 | 1024×1024（方形）| 沿用呼叫端設定 |

> 背面鏡頭額外把 IP-Adapter 權重降低——因為背面看不到臉，權重太高的話
> IP-Adapter 為了「保持認得出臉」會硬拗回正面構圖，效果上跟之前 `VIT-G`
> preset 用整張圖（含構圖）做臉部條件化、蓋掉 prompt 想要的姿勢是同一種問題
> 的變形。這個值調過兩次：一開始降到 0.5（跟 PLUS FACE 時代的折半比例一樣），
> 實測發現背面照比例還是偏低、大部分還是正面——FaceID 的身分鎖定比舊版更強，
> 0.5 的降幅不夠壓過臉部條件化的拉力，所以再降到 0.3，機率也從 20% 提高到
> 30%。全身/背面照額外用 832×1216 直式畫布而不是原本的 1024×1024 正方形，
> 是因為正方形畫布沒有足夠垂直空間放下整個身體，會被裁回上半身。

negative prompt（`NEGATIVE_PROMPT`，anchor/variations 都用這個）：

```
nsfw, nude, naked, explicit, sexual content, {AGE_SAFETY_NEGATIVE},
{QUALITY_NEGATIVE}, {REALISTIC_NEGATIVE}
```

- `AGE_SAFETY_NEGATIVE = "child, children, kid, minor, teen, teenager, underage, young girl"`
  —— 任何內容分級都不會移除這段
- `QUALITY_NEGATIVE = "lowres, blurry, deformed, extra limbs, bad anatomy, watermark, text, multiple people, two people, duplicate, twins, extra person, crowd"`
  —— 畫質詞加重複人物詞。後半段（multiple people 之後）是後來補的：ControlNet 骨架
  在畫布留白處常常補出第二個人（跪姿骨架最明顯，1/3 的 seed 會發生），只靠
  `bad anatomy` 擋不掉
- `REALISTIC_NEGATIVE = "3d render, cgi, illustration, airbrushed, plastic skin, doll-like, smooth skin, perfect skin, symmetrical face, digital art, render, unreal engine"`
  —— 跟 `REALISTIC_STYLE` 互補，一起把畫風往真實相機拉；後半段（smooth/perfect
  skin、symmetrical face、digital art/render/unreal engine）是後來補的，
  直接點名「3D 渲染感」實際上長什麼樣子，比只寫 `3d render, cgi` 更有效

`test-suggestive` 用的是 `SUGGESTIVE_NEGATIVE`（見上），只封鎖露骨部分，
`AGE_SAFETY_NEGATIVE` 一樣不變。

風格 LoRA 目前透過 `LoraLoader` 節點固定套用（所有 `workflow_template*.json`
的 node `"13"`），強度 `strength_model` / `strength_clip` 都是 2.5（該 LoRA
文件標示的建議範圍是 0-5.0；從 2.0 調到 2.5 是為了加強寫實感，見上方
`REALISTIC_STYLE` 的說明）。

### 各 checkpoint 的 prompt 語法差異（實測記錄）

`training/model_prompt_test.py` 用同一句自然語言 prompt，對六個已安裝 checkpoint
各跑一次（Pony 系額外測「有無 `score_9` 標籤」對照），純 txt2img（不掛 FaceID），
用來隔離「checkpoint 本身 + prompt 語法」的差異，排除 FaceID VRAM 換入換出的干擾。
測試圖存在 `training/reference_candidates/model_test/`，完整表格見同目錄
`REPORT.md`；對照合成圖見 `contact_sheet.png`。

測試 prompt（三種家族共用同一句，只有 Pony 多加/不加標籤）：

```
a 25 year old woman with long brown wavy hair, sitting at a wooden cafe table,
holding a ceramic coffee cup, soft window light, cozy interior background,
shot on DSLR, natural skin texture, candid photograph
```

實測結果（RTX 2070 8GB，各 checkpoint 當次是冷載入，含讀檔時間）：

| Checkpoint | 架構 | Prompt 寫法 | 解析度 | 耗時 |
|---|---|---|---|---|
| `juggernaut` | SDXL | 純自然語言 | 1024×1024 | 40.3s |
| `pony` | Pony | 無 `score_9` 標籤 | 1024×1024 | 40.3s |
| `pony` | Pony | 有 `score_9, score_8_up, score_7_up` 前綴 | 1024×1024 | 30.3s |
| `cyberrealistic_pony` | Pony | 無標籤 | 1024×1024 | 38.3s |
| `cyberrealistic_pony` | Pony | 有標籤 | 1024×1024 | 28.2s |
| `pony_realism` | Pony | 無標籤 | 1024×1024 | 42.3s |
| `pony_realism` | Pony | 有標籤 | 1024×1024 | 36.2s |
| `realistic_vision` | SD1.5 | 純自然語言 | 512×768 | 14.1s |
| `cyberrealistic` | SD1.5 | 純自然語言 | 512×768 | 14.2s |

觀察：

- **SDXL（`juggernaut`）與 SD1.5（`realistic_vision`/`cyberrealistic`）**：純自然
  語言直接可用，不需要任何特殊標籤語法。
- **Pony 系（`pony`/`cyberrealistic_pony`/`pony_realism`）**：沒加
  `score_9, score_8_up, score_7_up` 標籤時肉眼可見偏插畫/CG 感；加了之後寫實度
  明顯提升——這正是 `PONY_QUALITY_TAGS` 存在的理由（見上方「Pony-family
  checkpoints」說明），`gen_custom()` 已自動處理，一般呼叫端不用手動加。
- **加標籤反而更快**：三個 Pony checkpoint 加標籤後都省了 8-10 秒，推測是有
  品質標籤時取樣器更早收斂到清晰結構，不用繞路。這是附帶觀察，不是選擇加標籤
  的主要理由（主要理由是畫質）。
- **SD1.5 因為原生解析度只有 SDXL/Pony 的一半（512×768 vs 1024×1024）**，耗時
  只有前者的三分之一左右，跟前面 Benchmark 章節的既有認知一致。
- 這次每個 checkpoint 都是當次第一次載入（要從硬碟讀 6.5-7GB 檔案），
  `juggernaut`/`pony_realism` 沒加標籤那兩筆耗時偏長可能部分反映讀檔時間，
  不完全是純運算差異——同一 checkpoint 內「有無標籤」的相對差距（而非跨
  checkpoint 的絕對耗時）才是這次測試真正想驗證的東西。

### 姿勢/角度標籤實測（整合包）

`training/pose_pack.py` 生成了一份視覺參考包：39 個標籤（20 個 POSES + 19 個角度變體）的實際
產圖示例。所有圖用同一 seed/角色/checkpoint（xinyi × cyberrealistic_pony × seed 88001），
只變標籤，方便逐個對照「這個標籤標籤實際長什麼樣」。

有兩個版本：
- `pose_pack/`：純 txt2img 路徑（~22s/張），速度最快但在全身構圖下臉部無法精修，眼睛出現不對稱
- `pose_pack_facedetailer/`：HQ 路徑只開 FaceDetailer（hires 關掉，~72s/張），臉修乾淨；
  關鍵發現是 FaceDetailer 的實際成本約 **+50s**（比單張 A/B 測的 +14s 高一倍），因為有手入鏡
  時要多跑一次手部重繪

實測發現的限制：
- 5 個 `lying on ...` 標籤在**兩個版本都失敗**，全部塌成「坐著或半躺」，無法真正躺平。這不是
  臉部精修或解析度問題，而是 cyberrealistic_pony 對「躺」這個姿勢的先驗太弱——需要 ControlNet
  給骨架才能壓住，不是調參數能救的
- FULL_BODY_ANGLES 那 5 個標籤在純版幾乎全部失敗（都被裁到腰部），在 FaceDetailer 版大幅改善
- 解析度落差：請求的 832×1216（portrait）實際產出 704×1024（submit_generation_hq 的實際行為和
  docstring 不符；見源碼註解）
- 紅色愛心圖案會無故出現在白 T 上，不是 prompt 要求的——checkpoint 自身的傾向

完整對照表和 contact sheet 見各版本目錄下的 `INDEX.md` 與 `.png` 檔。

## HQ 兩段式生成（預設路徑）

自訂生圖（GUI / `image_api.py` / CLI `custom`）預設走 `submit_generation_hq`
（`workflow_template_hq.json`），一套 workflow 把 FaceID、角色 LoRA、ControlNet、
臉部/手部精修全部合併，並在中間插入 hires 放大。這是「5 分鐘內、不失真」的主路徑。

節點流程：

```
checkpoint → 風格 LoRA(node13, Pony 預設 0.0) → 角色 LoRA(node14, 選填)
  → FaceID(node10/11/12, 選填) → ControlNet(node20-23, 選填, 預設關)
  → KSampler 第一段(node3, 較低解析度, 24 步)
  → VAE decode(node8) → 4x-UltraSharp 放大(node31) → 縮到 1.5x(node32) → VAE encode(node33)
  → KSampler 第二段 hires(node34, denoise 0.4, 20 步) → VAE decode(node35)
  → FaceDetailer 臉(node41, denoise 0.4) → FaceDetailer 手(node43, denoise 0.35)
  → SaveImage(node9)
```

用不到的選填節點會被「改線＋刪節點」繞過（不是設強度 0——LoraLoader 找不到檔會
驗證失敗），所以同一套模板能服務純文字、FaceID、角色 LoRA、ControlNet 的任意組合。

### 為什麼選 ESRGAN 放大，而不是 latent upscale

latent upscale 要 denoise ≥0.55 才蓋得掉插值糊，那正是 FaceID 身分飄移、手被重畫
的區間；ESRGAN 提供真實像素細節，第二段 denoise 只要 0.4 就夠，臉不飄、手不壞。
`4x-UltraSharp` 選用而非 `RealESRGAN_x4plus`，因為後者會把皮膚過度平滑，正是我們要
消除的「塑膠感／3D render」來源。

### 下載 upscale 模型

`4x-UltraSharp.pth`（約 67 MB，[Kim2091/UltraSharp](https://huggingface.co/Kim2091/UltraSharp)），
放到 `models/upscale/`，再依本 repo 慣例用 NTFS hardlink 接進 ComfyUI：

```powershell
New-Item -ItemType HardLink -Path "ComfyUI\models\upscale_models\4x-UltraSharp.pth" -Target "models\upscale\4x-UltraSharp.pth"
```

### 時間預算（RTX 2070 8GB，直式 1056×1536）

| 階段 | 估時 |
|---|---|
| 第一段 base（0.72 MP × 24 步） | ~95 s |
| ESRGAN + VAE encode/decode | ~15 s |
| 第二段 hires（1.62 MP × 8 有效步） | ~70 s |
| FaceDetailer 臉 | ~30 s |
| FaceDetailer 手 | ~30 s |
| 存檔 | ~5 s |
| **合計** | **~245 s（<300 s）** |

> 以上用目前「換入換出」狀態的實測速率估算；`INSIGHTFACE_PROVIDER=CPU`（HQ 預設）
> 消除 FaceID 的 VRAM 帳外佔用後，預期整體降到 ~90 秒。實際數字用
> `python benchmark.py --hq --anchor <臉圖>` 量測（見下方 Benchmark）。

### ControlNet 姿勢骨架庫（修正 checkpoint 壓不住的姿勢）

`training/pose_skeletons.py` + `training/poses/` 提供一組預先畫好的 OpenPose 骨架，
對應 `POSES` 標籤，餵給 HQ 模板既有的 ControlNet（節點 20-23）來鎖定身體姿勢。動機：
上面「姿勢/角度標籤實測」證明 Pony 系 checkpoint 對 5 個 `lying on ...` 標籤完全不聽
文字（都塌成坐姿），只有骨架壓得住。

- 骨架庫 31 個姿勢：15 個從既有 `pose_pack_facedetailer` 產圖用 OpenposePreprocessor
  擷取，5 個躺姿手工重寫關鍵點（擷取出來的是坐姿失敗版），另外 14 個手工新增
  （跪、蹲、盤腿、斜倚、跳躍、揮手、背面回頭等）。`<slug>.json` 是關鍵點來源，
  `<slug>.png` 是 commit 進版控的骨架，產圖時不需要 torch。
- 後面 14 個是**只存在於骨架庫**、刻意不加進 `generate_character.POSES`：資料集
  variations 流程會從 POSES 隨機抽，而那條路徑不掛 ControlNet，把「非骨架不可」的
  姿勢丟進去只會增加失敗圖。它們照樣能用 `--pose`、GUI 下拉、`pose_pack --controlnet`。
- 骨架是**預先畫好的**，直接餵 ControlNet（`pose_is_skeleton=True` 跳過 preprocessor）；
  上傳照片走 `--pose-reference` 才會跑 preprocessor 抽骨架。
- 用法：CLI `--pose <名稱>`、GUI ControlNet accordion 的「姿勢骨架庫」下拉、
  `pose_pack.py --controlnet`（產全套對照）、`benchmark.py --hq --pose <名稱>`。
- **畫布比例必須跟骨架一致**。ControlNet 不會加黑邊，`common_upscale(..., "center")`
  是先把骨架 center-crop 成目標比例再縮放，所以直式骨架配正方形畫布會被裁掉 32% 的
  高度（頭跟腳直接消失，模型自己補），這是這條路徑最容易踩到的失真來源。不指定尺寸
  時會自動採用骨架自己的畫布；明確指定不相容的尺寸會被擋下來而不是靜默裁切
  （CLI/`gen_custom` 拋錯並附上裁切百分比、GUI 跳 `gr.Error`、`benchmark --pose`
  跳過不相容畫布、`pose_pack --controlnet` 退回純文字並印出原因）。容許值是
  `pose_skeletons.CANVAS_CROP_TOLERANCE`（5%）：實際的 832×1216→704×1024 只掉 0.5%，
  正方形掉 32%、橫式掉 53%。

**重複人物**：某些姿勢會生出第二個人。實測 `kneeling_sitting_back_on_heels` 在
cyberrealistic_pony 上三個 seed 中有一個變成兩個人，而且是**第一段**就產生的（把 hires
也接上 ControlNet 不能修，已驗證無效並回退）。負面提示原本完全沒有「只要一個人」的詞，
補上 `multiple people, two people, duplicate, twins, extra person, crowd`（見
`generate_character.QUALITY_NEGATIVE`，safe/suggestive 兩個 tier 都 always-on，
`style_negative` 覆寫不到）後，原本失敗的那個 seed 就正常了。

但**這組負面詞並沒有根除問題**：後續的 checkpoint 矩陣測試（負面詞已生效）裡，pony 與
pony_realism 在同一個跪姿的**純文字**條件下仍然各生出兩個人。同時要更正一個先前的錯誤
推論——我一度把重複歸因於「壓縮骨架留下大片空白」，矩陣結果不支持這個說法：12 個有骨架
的格子全是單人，2 次重複反而都發生在沒有骨架的純文字組。**骨架是抑制重複的，不是造成
重複的。** 重複比較像是特定 checkpoint 加特定姿勢描述的傾向，seed 相關。

註：加了那組負面詞之後產生的圖，跟先前 commit 的 checkpoint 對照表／姿勢整合包不再嚴格
可比，要對照請重跑。

### 骨架庫在各 checkpoint 的實測（4 × 3 × 2 矩陣）

4 個 SDXL 系 checkpoint × 3 個姿勢 × 純文字/骨架，seed 88001，**兩種條件 prompt 完全
相同**（骨架的 `prompt_hint` 在純文字組也照加），唯一變數是 ControlNet。兩個 SD1.5
checkpoint 不列入，control-lora 是 SDXL 形狀接不上。

| 姿勢 | juggernaut | pony | pony_realism | cyberrealistic_pony |
|---|---|---|---|---|
| lying on side（純文字） | 靠牆半坐 | 大致躺著 | 側坐 | 側坐 |
| lying on side（骨架） | 躺 | 躺 | 躺 | 躺 |
| kneeling（純文字） | 蹲非跪 | **兩個人** | **兩個人** | 跪 |
| kneeling（骨架） | 跪 | 跪 | 跪 | 跪 |
| squatting（純文字） | 坐在箱子上 | 蹲 | 蹲 | 蹲 |
| squatting（骨架） | 低蹲（仍最弱） | 蹲 | 蹲 | 蹲 |

結論：

- **沒有任何一個 checkpoint 靠純文字是可靠的**，只是各自壞在不同姿勢。12 個純文字格子
  有 6 個明顯失敗，12 個骨架格子全部正確且單人。骨架庫對四個 checkpoint 都有用，不是
  只有 cyberrealistic_pony 需要。
- **失敗模式因 checkpoint 而異**：juggernaut 傾向替換成「比較安全」的姿勢（把蹲畫成坐在
  箱子上），Pony 系則傾向多生一個人。
- **骨架的成本與 checkpoint 無關**，四個都一致增加約 20-30 秒。
- pony（base）即使給寫實 prompt 仍偏插畫風，這是它本來的特性，與骨架無關。

**耗時修正（實測完成）**：舊版這裡寫「單張約 390 秒、預設關閉」，那是掛 FaceID + 舊
`INSIGHTFACE_PROVIDER=CUDA` 換入換出時代的手估值，從未實測。`pose_pack --controlnet`
實測完整 20 pose 套件（HQ + FaceDetailer + 骨架庫，不掛 FaceID）：冷啟 84.5s（含
control-lora 載入）、中位數 102.5s（其餘 19 張）、平均 100.6s。遠低於 300 秒目標——
ControlNet 本身不是瓶頸。強度掃描（0.6/0.8/1.0）三個值都能讓躺姿正確躺下，預設沿用
`CONTROLNET_STRENGTH=0.8`。

## 生成參數

`comfyui_client.py` 頂部的集中設定：

| 參數 | 值 |
|---|---|
| CHECKPOINT（資料集流程） | `juggernaut_xl_v9_photo.safetensors`（`gen_anchors`/`gen_variations` 用） |
| 自訂生圖/GUI 預設 checkpoint | `CyberRealisticPony_V18.0_F16.safetensors`（`DEFAULT_CUSTOM_CHECKPOINT`，Pony 系寫實） |
| WIDTH × HEIGHT | 1024 × 1024（可調，見 `benchmark.py` 的 768 測試） |
| BATCH_SIZE | 1（8GB VRAM 卡死限制，不做多圖 batch） |
| STEPS | 30 |
| CFG | 6.0 |
| SAMPLER | `dpmpp_2m` |
| SCHEDULER | `karras` |
| IP_ADAPTER_PRESET | `FACEID PLUS V2` |
| IP_ADAPTER_WEIGHT | 1.0（FaceID 自己的權重量表，背面鏡頭自動降為 0.3） |
| 風格 LoRA 強度 | 2.5（`sdxl_photorealistic_slider_v1-0`，建議範圍 0-5.0） |
| FACEDETAILER_DENOISE | 0.5（ADetailer 臉部/手部精修，選用功能才會用到） |
| **HQ 路徑（`submit_generation_hq`，預設）** | 兩段式 base→ESRGAN hires→臉/手精修 |
| UPSCALE_MODEL | `4x-UltraSharp.pth`（4x ESRGAN，皮膚細節優於 RealESRGAN） |
| HIRES_SCALE / HIRES_DENOISE / HIRES_STEPS | 1.5 / 0.4 / 20 |
| HQ_BASE_STEPS | 24（第一段），第一段解析度＝最終÷1.5 |
| 最終解析度 | 正方 1248×1248、直式 1056×1536、橫式 1536×1056 |
| FACEDETAILER_FACE / HAND_DENOISE | 0.4 / 0.35 |
| CHARACTER_LORA_STRENGTH | 0.8（角色 LoRA，node 14，與 FaceID 並用） |
| INSIGHTFACE_PROVIDER | `CPU`（避開 onnxruntime 佔用 torch 帳外 VRAM 造成的換入換出，可用環境變數覆蓋） |
| ANIMATEDIFF_CHECKPOINT | `Realistic_Vision_V6.0_NV_B1_fp16.safetensors`（SD1.5，跟上面 SDXL 的 CHECKPOINT 分開） |
| ANIMATEDIFF_MOTION_MODULE | `mm_sd_v15_v2.ckpt` |
| ANIMATEDIFF_WIDTH × HEIGHT | 512 × 512（SD1.5 原生解析度，第一段採樣尺寸） |
| ANIMATEDIFF_FRAMES / FPS | 16（motion module 訓練上限）/ 8（採樣影格的 fps；補幀時輸出 fps 預設 8 × 倍數） |
| ANIMATEDIFF_STEPS / CFG | 20 / 7.5（SD1.5 慣用範圍，比 SDXL 的 30 步/6.0 少/高） |
| ANIMATEDIFF_HIRES_SCALE / DENOISE / STEPS | 1.5 / 0.4 / 10（面積上限 `ANIMATEDIFF_HIRES_MAX_PIXELS` = 768²） |
| ANIMATEDIFF_UPSCALE_TO | 1024（最終逐幀 ESRGAN 的長邊，0 = 不放大） |
| RIFE_NODE / RIFE_CKPT | `RIFE VFI` / `rife47.pth`（補幀倍數 1/2/4） |
| ANIMATEDIFF_VIDEO_CRF | 20（mp4/h264，數字越小畫質越好、檔案越大） |
| ANIMATEDIFF_LCM_PRESETS | `animatelcm`（預設）/ `lcm_lora`：8 步、CFG 2.0、`lcm`/`sgm_uniform` |
| LCM_MIN_CFG | 1.5（CFG = 1 時 ComfyUI 會跳過 negative，安全負面詞會失效，不能再低） |
| ANIMATEDIFF_FACEID_V2_WEIGHT / FACEID_LORA_STRENGTH | 1.0 / 0.6（調高會讓動作明顯變少，見「臉部變形排查」） |
| ANIMATEDIFF_MOTION_SCALE | 1.0（motion module 時序注意力強度；不是 1.0 時才注入節點 `62`） |
| SD15_GENDER_WEIGHT | 1.3（`generate_character.py`；SD1.5 路線的角色性別字寫成 `(man:1.3)`，見「男性角色被畫成女生」） |
| PROMPT_ADAPTER | `lexicon`（預設）／`off`（環境變數；Pony 系把自然語言 prompt 額外附加 booru 標籤，詞表 `training/booru_lexicon.json`，見 PROMPT_GUIDE 2a） |
| QUANT_MODEL_KEYS / QUANT_SUFFIX | juggernaut、pony、cyberrealistic_pony、pony_realism / `.fp8q.safetensors`（`comfyui_client.py`；設定檔 `training/settings/model_variants.json`，環境變數 `MODEL_VARIANT`，見「3c. 量化版模型」） |
| ANIMATEDIFF_FACE_CROP_FACTOR / FACE_GUIDE_SIZE | 1.5 / 512（影片臉部精修的裁切倍數 / 臉部重繪尺寸） |
| ANIMATEDIFF_FACEDETAILER_STEPS / DENOISE | 12 / 0.45（影片專用；靜態圖仍用 FACEDETAILER_DENOISE 0.5） |

> - `FACEID PLUS V2`：用 `IPAdapterUnifiedLoaderFaceID` + `IPAdapterFaceID` 這組
>   節點（不是舊版的 `IPAdapterUnifiedLoader` + `IPAdapterAdvanced`），身分條件化
>   靠 InsightFace 的人臉辨識嵌入，而不是 CLIP-vision 影像相似度——同一個角色
>   跨圖的臉孔一致性明顯更好（實測：兩張不同姿勢/背景/服裝的生成圖，臉孔可以
>   清楚辨識是同一個人；換成舊版 PLUS FACE 常常變成兩個不同人）
> - 權重量表跟舊版不一樣：FaceID 的 `weight` 範圍是 -1~3（預設 1.0），舊版
>   PLUS FACE 的量表大概是 0~1.5。背面鏡頭因為看不到臉，權重過高一樣會拉回
>   正面，本來降到 0.5（50% 折半）還是不夠，實測背面照比例還是偏低，後來
>   再降到 0.3——FaceID 的身分鎖定比舊版更強，需要更大的降幅才壓得住
> - `IPAdapterUnifiedLoaderFaceID` 額外需要 `lora_strength`（固定 0.6，寫死在
>   workflow JSON 裡，跟隨 LoRA 一起載入不需要另外用 `LoraLoader` 節點）跟
>   `provider`（固定 `CUDA`）兩個欄位，`IPAdapterFaceID` 節點也多一個
>   `weight_faceidv2` 參數（固定 1.0；AnimateDiff 影片路線可以用 `--faceid-v2-weight`、
>   `--faceid-lora-strength` 調整，見「臉部變形排查」）
> - 需要 `ip-adapter-faceid-plusv2_sdxl.bin` + 對應 LoRA + InsightFace 套件
>   （見上面安裝章節）；`CLIP Vision (ViT-H)` 檔名規則沒變，還是同一份
> - 風格 LoRA 強度從 2.0 調到 2.5，是為了讓輸出更往「相機拍出來的照片」的
>   方向拉，減少 SDXL 預設偏向的光滑「渲染感」——同時 `REALISTIC_STYLE`/
>   `REALISTIC_NEGATIVE`（見上面 Prompt 結構章節）也補了更明確的詞彙
>   （candid photograph、film grain、smooth/perfect skin、symmetrical face 等）

## Benchmark

```powershell
python benchmark.py
```

背景 thread 每 0.3 秒輪詢 `/system_stats` 抓 VRAM/RAM 峰值（單次前後快照會漏掉
生成過程中的瞬間峰值），比較第 1/5/10 張圖的 VRAM 判斷有無 leak。

已測結果（RTX 2070 8GB）：

| 測試 | 解析度 | VRAM | 平均耗時 | Leak |
|---|---|---|---|---|
| Test A | 768×768 ×10 張 | 5192 → 6280 MB，穩定 | 20.4 s/張 | 無（+0 MB） |
| Test B | 1024×1024 ×10 張 | 6280 → 5192 MB，穩定 | 36.5 s/張 | 無（+0 MB） |

HQ 兩段式（`benchmark.py --hq --anchor <臉圖>`，逐階段計時 + 300 秒 pass/fail）：

| 測試 | 最終解析度 | VRAM 峰值 | 平均耗時 | <300s |
|---|---|---|---|---|
| hq_square | 1248×1248 | 待測 | 待測 | 待測 |
| hq_portrait | 1056×1536 | 待測 | 待測 | 待測 |

> 加 `--insightface-provider CUDA` 與預設的 CPU 對照，可量出 FaceID 的 VRAM
> 換入換出對耗時的影響。ControlNet 骨架庫版本用 `--pose <名稱>` 量（不掛 FaceID
> 時實測約 60-90 秒，見上方「ControlNet 姿勢骨架庫」）。

## 本地顯卡不夠力時：雲端 GPU

文字生圖/圖生圖本地這張卡吃得消，影片生成（`video`/`video-animatediff`）和
kohya_ss LoRA 訓練還撐不住——什麼時候該搬去 Replicate、什麼時候該搬去
RunPod、怎麼接上現有的 `comfyui_client.py`，見 [CLOUD_GPU.md](CLOUD_GPU.md)。

要把網頁部署到 AWS Amplify、GPU 運算外包給 Replicate/RunPod 的架構規劃
（`gui.py`/`image_api.py` 哪些能重用、哪些要重寫），見
[WEB_DEPLOYMENT.md](WEB_DEPLOYMENT.md)——目前只是規劃文件，還沒有對應實作。

### 雲端影片（RunPod／Replicate）

本機這張 8GB 卡把影片品質卡在兩個地方：AnimateDiff 的二段高清上限 768²、而且新一代圖生影片
模型根本跑不動。這個專案接了兩個雲端平台，**刻意不對等**：

| | RunPod Serverless | Replicate |
|---|---|---|
| 跑什麼 | 本專案自己的 worker（`worker/`） | 別人託管的模型 |
| 工作類型 | Wan 2.2 圖生影片、AnimateDiff 雲端高畫質 | 只有 Wan 類圖生影片 |
| 安全負面詞 | 由 worker 用跟本機同一套 `_build_prompt_and_negative` 組，cfg 下限一樣生效 | 本機組好再送；**模型必須通過安全檢查才准用**（見下） |
| 設定成本 | 要建 endpoint、Network Volume、放模型 | 只要 token 跟模型名稱 |

**Replicate 的安全檢查**：使用前會讀模型的輸入格式，必須同時有「負面詞」「圖片」「guidance／cfg
（上限至少 1.5）」三個欄位才准用，否則直接拒絕。cfg 欄位不是可有可無：沒有 cfg 控制的模型
常常是 cfg 1 的蒸餾模型，cfg 1 時負面詞（含年齡保護詞）根本不會生效。**預期很多託管的「快速版」
影片模型會被拒絕，這是設計結果，不是 bug**。欄位名稱不同時可以在 `training/settings/cloud.json`
的 `replicate.fields` 對應。

**Wan 2.2 設定**（照 Comfy-Org 官方 `video_wan2_2_5B_ti2v` 範本，2026-09-17 讀取）：TI2V-5B、
shift 8、20 步、cfg 5、uni_pc／simple、預設 1280×704、121 幀（5 秒）、24 fps。**刻意不用 cfg 1
的 lightning／蒸餾 LoRA**——速度會快好幾倍，但 cfg 1 時負面詞失效。雲端實際耗時與每支成本
尚未實測。

#### 設定步驟（需要自己操作）

1. **RunPod 帳號**：註冊、儲值、建立 API key，設成環境變數：

   ```powershell
   setx RUNPOD_API_KEY "你的 key"
   ```

2. **Network Volume**：在有 24GB GPU 的區域建立，約 60GB（Wan 模型 18.1GB＋AnimateDiff 2.0GB＋
   既有圖片流程的模型）
3. **放模型**：開一台便宜的暫時 pod 掛上這個 volume，在 pod 裡執行（**會下載約 20GB**）：

   ```bash
   bash worker/download_models.sh
   bash worker/download_video_models.sh
   ```

   `Realistic_Vision_V6.0_NV_B1_fp16.safetensors` 跟 `anchors/<角色>/anchor_*.png` 要從本機
   自己傳上去（腳本最後會列出來）
4. **Worker image**：`.github/workflows/worker-image.yml` 在 push 後自動 build 並推到 GHCR。
   基底是 `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`，ComfyUI 與六個節點包
   都鎖在跟本機相同的 commit
5. **建立 Serverless endpoint**：
   - image：`ghcr.io/<repo>-worker:<commit sha>`（GHCR package 設公開，或在 RunPod 加 registry 憑證）
   - GPU：24GB 等級，**限定支援 CUDA 12.8 的主機**
   - Max workers `1`、Active workers `0`（沒工作時不計費）、Execution timeout `1800` 秒
   - 掛上步驟 2 的 volume
   - 環境變數：`S3_BUCKET`、`AWS_ACCESS_KEY_ID`、`AWS_SECRET_ACCESS_KEY`、`AWS_REGION`；
     用 Cloudflare R2 的話再加 `S3_ENDPOINT_URL=https://<account>.r2.cloudflarestorage.com`、
     `AWS_REGION=auto`。可選 `PRESIGN_SECONDS`（下載連結有效秒數，預設 3600）、
     `WORKER_AD_HIRES_MAX_PIXELS`（AnimateDiff 雲端高清上限，預設 1024²）
6. **儲存桶**：設生命週期規則讓 `generated/` 1–7 天後自動刪除（影片是伺服器端下載，不需要 CORS）
7. **Replicate（選用）**：建 token → `setx REPLICATE_API_TOKEN "r8_..."`，選一個模型
8. **本機設定**：開新的終端機讓環境變數生效，在 GUI「☁️ 雲端影片」→「雲端設定」填 endpoint ID
   ／Replicate 模型，或用 CLI 確認：

   ```powershell
   ComfyUI\.venv\Scripts\python.exe training\cloud_video.py status
   ```

#### CLI

```powershell
ComfyUI\.venv\Scripts\python.exe training\cloud_video.py run --provider runpod --job wan-i2v --image training\reference_candidates\mei\anchor_seed3101.png --character mei --prompt "她轉頭看向鏡頭微笑" --frames 81
ComfyUI\.venv\Scripts\python.exe training\cloud_video.py cancel --provider runpod --job-id <工作 ID>
# 先出三個便宜的預覽（480×832、49 幀、12 步，約正式版的十分之一），一次送出
ComfyUI\.venv\Scripts\python.exe training\cloud_video.py run --provider runpod --job wan-i2v --image training\reference_candidates\mei\anchor_seed3101.png --character mei --prompt "她轉頭看向鏡頭微笑" --preview --count 3
```

- 結果存到 `training/reference_candidates/videos/`，檔名含雲端工作 ID（不會跟別的工作撞名）
- `--preview`：先用便宜的草稿判斷動作和構圖，滿意再出正式版。解析度和長度不同，同一個 seed
  **不會**得到縮小版的正式影片，只能看方向。GUI 的解析度選項也有「預覽・直式／橫式」
- `--count N`：用 seed、seed+1……一次送出 N 支。先全部排進佇列再一起等，暖著的 worker 會接著做，
  只有第一支付冷啟動；一次送一支、等完再送下一支，中間 worker 閒置超過 5 秒就會關機，下一支又要
  重新載入 18 GB 的模型。整批的等待上限是「每支上限 × 支數」
- 逾時、Ctrl-C、GUI 取消都會先送出遠端取消——**放著不管的雲端工作會一直計費**
- 送出工作的請求**不會自動重試**：回應遺失時重送會變成兩個計費工作，所以連線失敗時會請你先到
  後台確認

#### 修改 workflow 模板後的結構檢查

雲端 worker 跟本機鎖在同一個 ComfyUI commit，所以可以在本機（不需要雲端 GPU、不載入任何模型）
檢查每個模板的節點類別與輸入名稱都存在：

```powershell
ComfyUI\.venv\Scripts\python.exe training\validate_workflow_nodes.py
```

需要本機 ComfyUI 在執行。

### 雲端生圖（同一套 workflow 送到 RunPod）

「自訂生圖」分頁與 CLI 的靜態圖流程也能改在 RunPod 上跑。做法跟雲端影片不同：本機**照常把完整的
workflow 組好**（prompt、安全負面詞、FaceID、姿勢骨架、精修、Pony 標籤全部在本機處理），再整包送到
worker 的 `workflow` 工作執行。所以骨架、Z-Image、SD1.5、GIF 都不需要各自寫一份雲端版本；只要
worker 映像檔有對應節點、volume 上有對應模型就能跑。

**開啟方式**（設定跟雲端影片共用：環境變數 `RUNPOD_API_KEY` ＋ `training/settings/cloud.json` 的
endpoint ID）：

- GUI：「自訂生圖」勾選「用 RunPod 雲端 GPU 生成」
- CLI：`--backend runpod` 放在子指令**前面**
- 環境變數：`GENERATION_BACKEND=runpod`（優先序：GUI 勾選 > `--backend` > 環境變數 > 預設本機）

```powershell
ComfyUI\.venv\Scripts\python.exe training\generate_character.py --backend runpod custom --prompt "portrait photo" --character mei --anchor training\reference_candidates\mei\anchor_seed3101.png --pose standing_straight
```

**安全檢查在兩邊各做一次**（`training/workflow_safety.py`）：本機送出前先檢查，不合格的圖不會送出、
也不會計費；worker 執行前再檢查一次，所以拿到 endpoint 金鑰的人也無法自己送一份 JSON 繞過。

- 節點類別只能是本 repo 模板裡用到的（再加上程式會注入的幾個），擋掉可能跳過負面詞的取樣器
- 每個負面條件都**沿著節點連線往回追**，源頭必須是含年齡保護詞的文字；不是靠固定節點編號，
  所以模板重新匯出、節點重編號也不會失效
- cfg 下限 1.5 由 worker 自己的 `_submit_and_wait` 再套一次

**參考圖**：雲端 worker 跟本機沒有共用硬碟，anchor 與骨架圖會以內容雜湊命名、跟著工作一起送出。
整個請求要小於 RunPod `/run` 的約 10 MB 上限，超過會在送出前就擋下。

**模型要自己放上 volume**：workflow 用到的每個檔案（checkpoint、角色 LoRA、ControlNet、Z-Image 三個檔…）
都必須在 worker 的 volume 上；本機有、雲端沒有時，會把 ComfyUI 的原文錯誤傳回來。本機「模型版本」
（量化版）的設定不影響雲端，雲端一律用完整版。

**目前的限制**：

- **還沒在真正的雲端 GPU 上跑過**，冷啟動、每張耗時與成本都沒有實測。已做的驗證是在本機把要送出的
  請求經過 JSON 序列化，再原封不動交給 worker 程式碼在本機 ComfyUI 上執行（HQ + FaceID + 姿勢骨架，
  請求 2.15 MB，成功產出 704×1024 的圖）
- 雲端生圖跟本機生成共用同一條排隊（`concurrency_id="gpu"`），雲端工作進行中本機其他生成要等
- 進度只顯示雲端狀態文字（排隊中／冷啟動／雲端步數），沒有本機那種逐步進度條
- 本機 8GB 卡的限制常數（例如高清 1.5 倍）仍然照樣套用，大卡目前沒有自動放寬

### Colab 上的 Z-Image 常駐 worker（Claude Code skill）

不想用本機顯卡、或一次要很多張的時候：`.claude/skills/z-image-colab/` 把文字生圖排成佇列，開**一個** Colab L4
session 用 Z-Image Turbo（官方 bf16 權重）全部跑完，閒置一段時間後自動關機。ComfyUI、pip 套件與模型存在你的
Google Drive，之後的 session 只解壓和複製，不重裝、不重新下載。

```powershell
$py = "ComfyUI\.venv\Scripts\python.exe"; $s = ".claude\skills\z-image-colab\scripts"
& $py $s\setup_colab.py preflight          # 不花 CU：Docker、登入、帳號上有沒有別的 runtime
& $py $s\submit.py --prompt "A white ceramic mug on a plain white background, centered." --aspect 16:9 --count 3
& $py $s\worker.py up                      # 花 CU：開一個 session 跑完佇列
& $py $s\status.py
```

- 在 Claude Code 裡直接說「用 Z Image 生 3 張…」就會走這個 skill。
- prompt 原樣送出，程式只加安全負面詞（年齡安全詞一定在，cfg 下限 1.5，跟本機同一條組裝路徑）。
- 圖在 `output\zimage\<job_id>\result.png`，旁邊有 `metadata.json` 和可重現的 `workflow.json`。
- **每台新 VM 開頭要你在瀏覽器按一次 Google Drive 同意**；沒按的話那個 session 會整個重新下載（約 20 GB）。
- 與 MiniMax H3 skill 共用 Docker 映像檔 `h3-colab-cli:0.7.4` 和 Google 登入。
- **還沒在真的 Colab GPU 上跑過**，每張耗時與 CU 都沒有實測；離線測試 210 個通過。

完整說明（Drive 目錄結構、版本升級、設定、錯誤碼）：[.claude/skills/z-image-colab/README.md](.claude/skills/z-image-colab/README.md)。

### AI Workflow 平台（Google Drive ＋ Colab notebook，不綁 AI 供應商）

`ai_workflow/` 是一套獨立的工作流平台：Google Drive 是持久工作區，Colab 是運算，ComfyUI 是生成引擎。
有兩個入口、共用同一套 Core：

- **不用 AI**：在 Google Drive 開 `AI-Workflow/notebooks/02_image_generation.ipynb` 或 `03_video_generation.ipynb`
  → 用 Colab 開啟 → 全部執行。表單分 Simple／Advanced。
- **AI Agent**：任何能執行指令的 Agent 用六個工具（`ai_workflow/scripts/aiwf.py`）建立 job、查狀態、取結果；
  你開著 `01_comfyui.ipynb` 讓它執行佇列。說明在 `ai_workflow/AGENTS.md`，對每一種 Agent 都一樣。

```powershell
$py = "ComfyUI\.venv\Scripts\python.exe"
& $py ai_workflow\scripts\deploy.py --dry-run     # 看會複製什麼到 Drive 同步資料夾
& $py ai_workflow\scripts\deploy.py               # 部署（需要先設定 ai_workflow\configs\local.json）
& $py ai_workflow\scripts\aiwf.py list-workflows
& $py ai_workflow\scripts\aiwf.py create-job z-image-basic --prompt "A white ceramic mug on a white background" --set aspect=16:9
& $py ai_workflow\scripts\aiwf.py result JOB_ID --wait 600
```

- 需要 Google Drive 電腦版（串流模式）和 Colab 運算單元；不需要 Docker，也不需要任何 AI API key。
- 目前三個 workflow：`z-image-basic`、`minimax-h3-basic`（prompt → Z-Image 首幀 → H3 影片）、`test-generation`。
  新增模型＝一個 ComfyUI API 格式的 JSON＋`workflows/registry.json` 的一筆，不改 Core。
- ComfyUI、pip 套件、模型（約 64 GB）第一次安裝後存在 Drive，之後的 session 只解壓和複製。
- 儲存規則：下載的模型和生成的檔案都在 Google Drive，Colab 上只有運算過程的暫存。notebook 的最後一格
  「儲存並結束」會等模型存完、flush Drive 再釋放 runtime；`00_setup` 可以預先把模型下載到 Drive。
  MiniMax H3 skill 也照這個規則，而且跟平台共用同一份模型（`AI-Workflow/models/minimax-h3/`）。
- 安全負面詞、cfg 下限 1.5、H3 的 prompt 過濾與首幀來源限制都在 Core 裡，表單和工具都關不掉。
- **還沒有在真的 Colab 上跑過**，時間與 CU 都沒有數字。

完整說明（工作區結構、job 格式、新增 workflow、實機驗收清單）在 [ai_workflow/README.md](ai_workflow/README.md)。

## AI 短劇（分鏡表 → 9:16 成片）

一集短劇寫成一個分鏡表（JSON），`training/drama.py` 依序產生關鍵幀、配音、動態鏡頭，再組成一支
1080×1920 的直式影片。分工照成本報告：關鍵幀和配音在本機免費做，只有動態鏡頭送 RunPod 的 Wan 2.2，
而且先出便宜的預覽再出正式版。這一版**還沒有對嘴**（下一階段），對話鏡頭是 Wan 的動作加上配音和字幕。

範例：
- `training/episodes/example_cafe_reunion.json`：劇情短劇（8 個鏡頭約 25 秒，角色 xinyi、taeoh，一般級）
- JV Tutor Corner 系列：一集對應平台上一門語言課，片尾字卡導向那門課。每集都是外語對白加中文翻譯的雙語
  字幕、3 張「今日句型」字卡用慢速朗讀，全部標示 commercial

| 分鏡表（`training/episodes/`） | 內容 | 片尾導向 |
|---|---|---|
| `jv_en_ep01_cafe_order.json` | 咖啡廳點餐（12 個鏡頭約 39 秒） | 找老師一對一練口說 |
| `jv_en_ep02_gept_speaking.json` | 英檢中級口說回答題不冷場（14 個鏡頭約 53 秒） | 英檢中級衝刺班 |
| `jv_en_ep03_business_meeting.json` | 英文會議插話、反對、總結（14 個鏡頭約 50 秒） | 商用英語會議表達技巧 |
| `jv_ja_ep01_ramen_order.json` | 旅遊日文：拉麵店點餐（14 個鏡頭約 46 秒） | 旅遊日文：跟團自助都好用 |

### 流程

```powershell
# 1. 檢查分鏡表，列出鏡頭和雲端費用估計（不花錢、不用顯卡）
ComfyUI\.venv\Scripts\python.exe training\drama.py plan training\episodes\example_cafe_reunion.json

# 2. 關鍵幀：每個鏡頭一張 9:16 圖（本機 ComfyUI，要先啟動）
ComfyUI\.venv\Scripts\python.exe training\drama.py keyframes training\episodes\example_cafe_reunion.json

# 3. 配音：Kokoro 內建聲音在 CPU 上跑，ComfyUI 可以開著；CosyVoice3 複製聲音才要先關掉 ComfyUI 讓出顯卡
powershell -ExecutionPolicy Bypass -File training\stop_comfyui.ps1
ComfyUI\.venv\Scripts\python.exe training\drama.py voice training\episodes\example_cafe_reunion.json

# 4. 動態鏡頭：先預覽，滿意再出正式版（RunPod，會計費；送出前顯示估計並要求確認）
ComfyUI\.venv\Scripts\python.exe training\drama.py motion training\episodes\example_cafe_reunion.json --preview
ComfyUI\.venv\Scripts\python.exe training\drama.py motion training\episodes\example_cafe_reunion.json --final

# 5. 組裝：運鏡、字幕、配音、配樂、音量標準化 → outputs\drama\example_cafe_reunion\example_cafe_reunion.mp4
ComfyUI\.venv\Scripts\python.exe training\drama.py assemble training\episodes\example_cafe_reunion.json

# 隨時看每個鏡頭做到哪
ComfyUI\.venv\Scripts\python.exe training\drama.py status training\episodes\example_cafe_reunion.json
```

- 每個步驟都能用 `--shots s02,s04` 只做部分鏡頭；已經有的檔案會略過，`--force` 重做
- 某個鏡頭不滿意（例如沒有鎖臉時長相跟其他鏡頭不像），用 `keyframes --shots s03 --candidates 6` 一次生 6 個
  seed 的候選到 `keyframes\candidates\`，看過後用 `pick --shot s03 --seed 9326` 選定，seed 會寫回分鏡表。
  同一個 seed 只在同一尺寸下會得到同一張圖，草稿選好的 seed 換成正式尺寸會是新的一張
- 還沒出正式版時，`assemble --allow-preview` 先用預覽片段組一版粗剪
- `motion` 在非互動環境（例如排程）需要加 `--yes` 才會送出，避免意外計費
- 工作檔都在 `outputs/drama/<集名>/`：`keyframes/`、`voice/`、`motion/`、`segments/`

### 只用可營利的元件（`"commercial": true`）

分鏡表加上 `"commercial": true` 後，驗證會擋掉授權不允許營利的東西：

| 環節 | 用什麼 | 授權 |
|---|---|---|
| 關鍵幀 | Z-Image Turbo（`"checkpoint": "z_image_turbo"`，含文字編碼器與 VAE） | Apache-2.0 |
| 動態鏡頭 | Wan 2.2（RunPod） | Apache-2.0 |
| 補幀 | RIFE（`interpolate`，本機 ComfyUI） | MIT（程式與權重） |
| 配音 | Kokoro-82M 內建聲音，或 CosyVoice3 複製**有授權紀錄的聲音** | Apache-2.0（兩者） |
| 放大、字幕、組裝 | ffmpeg（lanczos） | — |

- Pony 衍生模型、FaceID／InsightFace、OpenPose ControlNet、UltraSharp 都限制營利，commercial 集數不能用
- **代價**：Z-Image 沒有 FaceID 鎖臉和姿勢骨架，角色只靠文字描述，長相會在鏡頭之間漂移；之後可以在
  Z-Image-Base 上訓練角色 LoRA 改善
- Z-Image 每換一次 prompt 都會重置模型快取再重新載入。實測（2026-09-27，冷機起跑）：7 張 576×1024 草稿
  關鍵幀共 8 分 5 秒，第一張 62 秒（含載入），之後每張 58–79 秒；GPU 從 45°C 升到 83°C（離降頻門檻 84°C
  只差 1 度），VRAM 峰值 7754 MiB，ComfyUI 佔用 13.7 GB 記憶體
- 同樣的 7 張重跑一次花了 16 分 27 秒（開跑前有其他 GPU 負載、溫度碰到 84°C），計時會隨溫度和背景負載變動
- **Z-Image 會把提示詞裡的字畫出來**，所以 Z-Image（和 Wan）的提示詞不放角色代號，只放外貌描述
- **服裝要跟角色一致時用 `cast`**：分鏡表的 `"cast": {"taeoh": {"style": "white shirt under a barista apron"}}`
  覆蓋這集的外貌（`appearance`）或服裝（`style`），年齡和性別不能覆蓋。不覆蓋時，角色預設服裝會跟鏡頭要求的
  服裝打架（實測圍裙跑到背景的人身上）。沒有鎖臉，臉還是會在鏡頭之間有差異
- 字型：微軟正黑體隨 Windows 授權；要更保險可以用 `DRAMA_FONT` 改指向 Noto Sans TC（OFL）
- JV 系列都是 commercial：關鍵幀用 Z-Image，英文集用 Kokoro 內建聲音。日文集的聲音還沒決定，
  `jv_ja_traveler`、`jv_ja_staff` 是預留的 CosyVoice 聲音 id（要日文母語者本人同意的錄音）

### 先做低解析度，之後再交給外部工具加強

```powershell
# 草稿關鍵幀：576×1024（有姿勢的是骨架尺寸的 0.75 倍），關掉臉部精修，比較快
ComfyUI\.venv\Scripts\python.exe training\drama.py keyframes training\episodes\jv_en_ep01_cafe_order.json --draft

# 低解析度完整版動態鏡頭：480×832、完整長度和步數，估計約正式版的 44% 費用
ComfyUI\.venv\Scripts\python.exe training\drama.py motion training\episodes\jv_en_ep01_cafe_order.json --draft

# 把要加強的素材複製到 enhance\in\（動態鏡頭 .mp4、靜態鏡頭 .png），附說明和清單
ComfyUI\.venv\Scripts\python.exe training\drama.py export training\episodes\jv_en_ep01_cafe_order.json

# 用補幀／放大工具處理後，以「相同檔名」放進 enhance\out\，再組裝（補幀到 48 fps 時加 --fps 48）
ComfyUI\.venv\Scripts\python.exe training\drama.py assemble training\episodes\jv_en_ep01_cafe_order.json --fps 48

# 或直接用本機的 RIFE（MIT）把動態鏡頭從 24 補到 48 fps，結果寫進 enhance\out\
ComfyUI\.venv\Scripts\python.exe training\drama.py interpolate training\episodes\jv_en_ep01_cafe_order.json
```

- 組裝時每個鏡頭依序用：`enhance\out\` 的加強版 → 正式版 → 低解析度版（→ 加 `--allow-preview` 時的預覽）
- 草稿關鍵幀在 `status` 顯示為 △；之後跑一次不加 `--draft` 的 `keyframes` 會自動重生成正式品質
- 成片影格率可以是 24／25／30／48／50／60（分鏡表的 `"fps"` 或 `assemble --fps`）。補幀後沒有提高
  影格率，組裝時會被降回原本的影格率，補幀就白做了
- 加強工具的授權要自己確認；要營利時必須是允許商業使用的工具

### 分鏡表格式

| 欄位 | 說明 |
|---|---|
| `version` | 固定 `1` |
| `title` | 標題，只用來顯示 |
| `checkpoint` | 生關鍵幀的模型，預設 `cyberrealistic_pony`。SDXL／Pony 才會鎖臉、吃姿勢骨架 |
| `tier` | `safe` 或 `suggestive`，跟其他流程同一套安全負面詞 |
| `seed` | 起始 seed，第 n 個鏡頭用 seed + 10n（鏡頭也能自己指定 `seed`） |
| `voices` | `{角色: 聲音}`：Kokoro 內建聲音 `{"engine": "kokoro", "voice": "af_heart"}`，或 CosyVoice 聲音 id，見下方「角色聲音」 |
| `bgm`、`bgm_volume` | 配樂檔（路徑相對於分鏡表）與音量（預設 0.18）；要用有授權的音樂 |
| `shots` | 鏡頭清單，欄位如下 |

| 鏡頭欄位 | 說明 |
|---|---|
| `id` | 小寫英數字和 `_`，會變成檔名 |
| `type` | `still`（靜態圖＋推拉運鏡）、`motion`（Wan 動作）、`dialogue`（Wan 動作＋台詞） |
| `character` | 角色 id，要有 anchor 圖 |
| `scene` | 場景庫的 slug（`training/scenes/scenes.json`），等級不能高於這集的 `tier` |
| `pose` | 姿勢庫的骨架名稱（`training/poses/`）；骨架是全身的，搭 `wide` 最穩 |
| `framing` | `close`、`medium`、`wide` |
| `prompt` | 關鍵幀的畫面描述；英文最好，中文會自動翻譯 |
| `motion` | 動態鏡頭要發生的動作（Wan 中英文都可以） |
| `line`、`emotion` | 台詞（字幕＋配音）與語氣（例如「驚訝」，交給 CosyVoice3 的語氣控制；Kokoro 沒有語氣控制，會略過） |
| `camera` | 靜態鏡頭的運鏡：`push_in`、`pull_out`、`pan_left`、`pan_right`、`static` |
| `duration` | 秒數 1.5–5（Wan 最長約 5 秒）；配音比較長時會自動延長 |
| `translation` | 翻譯字幕，顯示在台詞下方、字比較小（語言學習用） |
| `speed` | 配音語速 0.6–1.4，預設 1.0；句型示範可以用 0.85 |

`type` 也可以是 `card`（字卡），用在「今日句型」和片尾導流。字卡由 ffmpeg 直接畫，不用生關鍵幀也不用
顯卡：

| 字卡欄位 | 說明 |
|---|---|
| `label` | 上方小標，例如「今日句型 1」「JV Tutor Corner」 |
| `phrase` | 主要文字（大字） |
| `translation`、`note` | 翻譯與補充說明 |
| `background` | 另一個非字卡鏡頭的 id，用它的關鍵幀模糊、壓暗後當背景；不填就是純色 |
| `line`、`character`、`speed` | 選填：朗讀這句（例如慢速唸一次句型），聲音跟著角色 |

### 角色聲音

聲音有兩種，可以在同一集混用（`voices` 對應角色，鏡頭也能用自己的 `voice` 換掉）：

**Kokoro 內建聲音（不用錄音）**：[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) 的權重和聲音包都是
Apache-2.0，可以營利，也不涉及真人授權。分鏡表直接寫 `{"engine": "kokoro", "voice": "af_heart"}`。目前只裝了
美式（`af_`／`am_` 開頭）和英式（`bf_`／`bm_`）英文共 28 個聲音；品質較好的是 `af_heart`（女）和
`am_michael`、`am_fenrir`、`am_puck`（男）。在 CPU 上跑，不佔顯卡。一次性安裝（獨立 venv，不進版控）：

```powershell
uv venv Kokoro\.venv --python 3.11
uv pip install --python Kokoro\.venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python Kokoro\.venv\Scripts\python.exe kokoro soundfile "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
```

- venv 約 970 MB；模型第一次配音時自動下載約 314 MB 到 `Kokoro\hf_home`
- `en_core_web_sm` 要先裝：少了它 Kokoro 會在執行時用 pip 下載，但 uv 建的 venv 沒有 pip
- Kokoro 沒有語氣控制，`emotion` 會被略過；`speed` 有效
- 模型卡寫明部分訓練資料是大廠封閉 TTS 產生的合成語音。權重本身是 Apache-2.0，但那些資料的使用條款我們
  無法查證，這是剩下的一點風險

**CosyVoice3 複製聲音（要本人同意的錄音）**：`training/voices/<聲音 id>/voice.json`（整個 `training/voices/` 已 gitignore，錄音不會進版控）：

```json
{
  "prompt_wav": "prompt.wav",
  "prompt_text": "這段錄音的逐字稿",
  "consent": {"speaker": "錄音者本人姓名", "date": "2026-09-27", "scope": "JV Tutor Corner 教學影片配音"}
}
```

`prompt.wav` 放 5–15 秒清楚的人聲，`prompt_text` 必須跟錄音逐字一致。**錄音要經過本人同意才能拿來
複製聲音**，`consent` 就是這份同意的紀錄：少了 `speaker` 或 `date` 的聲音會被拒用。書面同意書請另外
保存。

沒設定聲音的角色預設**不會**配音；只是內部測試時才加 `voice --allow-demo` 改用 CosyVoice 內建的示範
聲音（中國口音女聲）。標示 `commercial` 的集數加了也不能用示範聲音。

**成片音量**：`assemble` 最後會量整集的響度（ebur128），用一個固定增益加限幅器調到 −14 LUFS（短影音平台
播放的音量），只在最後一次編碼時做。Kokoro 的原始輸出約 −26 LUFS，不調的話會比別人的影片小聲約 12 dB。

**每句配音先對齊**：不同聲音的原始音量差很多（`am_fenrir` 約 −21 LUFS、`af_heart` 約 −26），所以切每個
鏡頭時會先量那一句，把它調到 −23 LUFS 再混進去，同一場戲的角色才不會一大聲一小聲。增益不會讓峰值超過
−1 dBFS；組裝時每個有配音的鏡頭後面會印出這句調了幾 dB。

**英文台詞**：台詞跟參考錄音語言不同時（英文台詞、中文錄音），會自動改用 CosyVoice 的跨語言模式，
保留音色但**會帶口音**，而且 `emotion` 不會套用。做語言教學時，英文角色請用一段**母語者本人同意**的
英文錄音（逐字稿也是英文），發音才會標準。

### 注意

- **9:16 與姿勢骨架**：骨架是 832×1216，直接生 9:16 會被 ControlNet 裁掉約 18%，觸發保護錯誤。
  所以有姿勢的鏡頭照骨架尺寸生、沒姿勢的用 768×1344，最後統一置中裁成 1080×1920——左右會被裁掉
  一些，主體請放畫面中間
- **費用數字是估計**：`plan` 和 `motion` 用成本報告的模型（4090 每小時 $1.10、Wan 官方 5 秒 720p
  不到 9 分鐘、冷啟動估 2 分鐘）。每次送出的工作和「執行秒數 × 單價」的費用下限記在
  `motion/jobs.json`，冷啟動和閒置秒數也會計費，所以實際會更高
- **字幕位置**：字幕底緣在 y=1440，直式平台底部約 450 像素會被標題和按鈕蓋住
- **ffmpeg 與字型**：ffmpeg 用 `SadTalker/ffmpeg.exe`（或 PATH、`DRAMA_FFMPEG`）；字型用微軟正黑體
  （或 `DRAMA_FONT`）
- **授權**：關鍵幀用的 Pony 衍生模型、FaceID 等元件限制營利使用，這條流程目前只適合試做和非營利用途

### 驗證狀態

- 離線測試涵蓋分鏡表驗證、各步驟的參數與指令組成（`tests/test_drama.py`）
- `assemble` 在本機實跑過：用 anchor 圖當關鍵幀、假配音和一段假影片，8 個鏡頭組成 25.4 秒、
  1080×1920、24 fps 的影片，字幕、運鏡、影片補格都正常
- 英文情境短劇也用假素材實跑過組裝：12 個鏡頭 39.2 秒，字卡（標籤／句型／翻譯／說明逐行置中）、
  雙語字幕、中英混排斷行都正常
- **配音實跑過（Kokoro）**：JV 第一集 8 句在 CPU 上配好，組成 38.8 秒的有聲粗剪，逐句量在 −13.0～−14.2 LUFS，
  整集 −14.2 LUFS
- **雲端動態鏡頭還沒實跑**：要 RunPod 帳號

## 資料夾結構

```
AI-Image-Lab/
├── ComfyUI/                  # 第三方安裝，不進 repo（見安裝章節）
├── SadTalker/                # 第三方安裝（對嘴影片），不進 repo（見「會講話的嘴型影片」章節）
├── MuseTalk/                 # 第三方安裝（對嘴，尚未接進 CLI/GUI），不進 repo
├── models/                   # SDXL/IP-Adapter/CLIP 權重，不進 repo（見模型章節）
├── ai_workflow/              # Drive＋Colab＋ComfyUI 工作流平台（Core、notebooks、workflows；見上面「AI Workflow 平台」）
├── training/
│   ├── generate_character.py # CLI 入口：角色定義 + prompt 組裝
│   ├── comfyui_client.py     # ComfyUI HTTP client（不 import torch）
│   ├── gui.py                # Gradio 本地網頁 GUI（localhost:7861，會自動啟動/關閉 ComfyUI）
│   ├── stop_comfyui.ps1      # 手動關閉 ComfyUI server，釋放 VRAM/RAM
│   ├── caption_image.py      # BLIP 圖像描述模型（用於自動產生 prompt）
│   ├── translate_prompt.py   # Prompt 自動翻譯成英文（Google Translate 公開端點）
│   ├── check_adetailer_models.py # ADetailer YOLO 模型自動檢查/下載腳本
│   ├── benchmark.py          # VRAM/RAM 記憶體洩漏測試
│   ├── quantize_models.py    # 把 SDXL/Pony checkpoint 轉成 fp8 量化版 + 版本設定 CLI（用 ComfyUI 的 venv 跑）
│   ├── pose_skeletons.py     # OpenPose 骨架庫（poses/ 裡的 json/png）
│   ├── scene_library.py      # 場景庫（scenes/ 裡的 json + 縮圖）+ 縮圖生成 CLI
│   ├── pose_pack.py          # 姿勢/角度標籤參考包產生器（每個標籤一張圖）
│   ├── model_prompt_test.py  # 各 checkpoint 的 prompt 語法探索腳本（手動跑，不在流程裡）
│   ├── PROMPT_GUIDE.md       # 各模型關鍵字總表 + 各家族 Prompt 範例（tests/test_prompt_guide.py 釘住）
│   ├── image_api.py          # FastAPI 包裝 gen_custom()，給外部專案用 HTTP 呼叫
│   ├── runpod_bundle.py      # RunPod LoRA 訓練的 Windows 端打包/安裝工具
│   ├── runpod_train.sh       # 在 RunPod pod 上跑的訓練腳本
│   ├── workflow_template.json             # IP-Adapter workflow（variations 用）
│   ├── workflow_template_hq.json          # HQ 兩段式 workflow（含 ControlNet 節點 20-23）
│   ├── workflow_template_txt2img_sd15.json   # SD1.5 純 txt2img workflow
│   ├── workflow_template_txt2img_zimage.json # Z-Image Turbo workflow（三個模型檔）
│   ├── workflow_template_txt2img.json     # 純 txt2img workflow（anchor 用）
│   ├── workflow_template_img2img.json     # IP-Adapter + img2img workflow（gif 指令的 wiggle 幀用）
│   ├── workflow_template_controlnet.json  # IP-Adapter + ControlNet 骨架 workflow
│   ├── workflow_template_facedetailer.json # IP-Adapter + ADetailer 臉部/手部精修 workflow（YOLO）
│   ├── workflow_template_mediapipe_facedetailer.json # 同上，臉部偵測改用 MediaPipe 網格
│   ├── workflow_template_img2vid.json     # SVD img2vid workflow（video 指令用）
│   ├── workflow_template_animatediff_facedetailer.json # SD1.5 AnimateDiff + FaceID + 影片臉部精修 + 高清/放大/補幀/mp4（video-animatediff 用）
│   ├── talking_head.py       # SadTalker 對嘴影片包裝（subprocess 呼叫 SadTalker 自己的 venv，talk 指令/GUI 用）
│   ├── face_similarity.py    # 影片逐幀臉部相似度 + 臉部拼圖（InsightFace，用 ComfyUI 的 venv 跑）
│   ├── config/               # kohya_ss 訓練設定（mylora.toml 等，本地那次的產物）
│   ├── logs/                 # kohya_ss 訓練 log（train_mylora.*.log）
│   ├── poses/                # 骨架庫的 json + 預覽圖 + contact sheet
│   ├── scenes/               # 場景庫 scenes.json + thumbs/（圖片選擇生圖分頁用，有進 repo）
│   ├── settings/             # 本機設定（model_variants.json），不進 repo
│   └── reference_candidates/ # anchor 候選圖，不進 repo
├── datasets/<character>/     # 生成的訓練圖 + caption，不進 repo
├── outputs/_comfyui_raw/     # ComfyUI 原始輸出暫存，不進 repo
├── outputs/sadtalker/_raw/   # SadTalker 每次執行的暫存資料夾（跑完自動刪除），不進 repo
├── captions/ evaluation/ samples/  # 保留給 kohya_ss LoRA 訓練階段用，目前都是空的
├── web/amplify/              # AWS Amplify Gen 2 後端實作（Lambda + DynamoDB + Replicate/RunPod），從未部署過；沒有前端（見 web/README.md）
├── worker/                   # RunPod serverless worker（Dockerfile + handler）
├── comfyui-requirements.lock.txt   # ComfyUI 本體套件凍結版本清單
├── comfyui-requirements-extra.lock.txt   # 網頁 GUI + 所有選用功能（ControlNet/ADetailer/mediapipe）套件凍結版本清單
├── CHANGELOG.md               # 每次改動的結論與實測數字
├── CLAUDE.md                  # 給 Claude Code 的專案速覽（硬體限制、常用指令、慣例）
├── CLOUD_GPU.md               # 本地顯卡不夠力時的雲端 GPU 參考（Replicate/RunPod）
├── tests/                     # 離線測試（不需要 GPU / ComfyUI / 模型權重），用 check.ps1 跑
├── check.ps1                  # 提交前的一鍵檢查：ruff + pytest + 換行稽核
├── pyproject.toml             # 只有 pytest / ruff 設定（這個 repo 不是 python 套件）
├── requirements-dev.txt       # dev 工具，裝在獨立的 .venv-dev，不進 ComfyUI\.venv
└── WEB_DEPLOYMENT.md          # 早期的網頁部署規劃（實際進度以 web/README.md 為準）
```

## 改程式之前：跑一次檢查

測試不需要 GPU、不需要 ComfyUI、不需要模型權重，整套跑完約 45 秒。它們守著幾件以前只能靠
人眼複查的事：GUI 每個按鈕的參數數量、workflow JSON 的 node id、年齡／內容安全負面詞、
fp8 變體的選擇規則、CLI 的子指令與旗標。

第一次要先建 dev 環境（**刻意跟 `ComfyUI\.venv` 分開**：`worker/Dockerfile` 是從
`comfyui-requirements.lock.txt` 安裝的，而那個 lock 是 `uv pip freeze` 產生的，dev 工具
裝進去遲早會被 freeze 進 worker image）：

```powershell
uv venv .venv-dev --python 3.11
uv pip install --python .venv-dev\Scripts\python.exe -r requirements-dev.txt
```

之後每次改完程式：

```powershell
powershell -ExecutionPolicy Bypass -File check.ps1
```

`-Fix` 會先讓 ruff 自動修可以修的東西，`-Live` 會額外跑需要 ComfyUI 在線的測試。
同一套檢查也在 GitHub Actions 上跑（ubuntu + windows），worker image 的 build 要等它綠燈。

## 疑難排解

### ComfyUI 跟 kohya_ss LoRA 訓練不能同時執行

**症狀**：網頁 GUI 突然生不出圖片、連線錯誤，但 GUI process 本身還在跑
（`localhost:7861` 打得開），問題出在 ComfyUI（`localhost:8188`）連不上。

**原因**：這兩個都要用同一張 8GB VRAM 的 RTX 2070。ComfyUI 常駐時已經佔用
checkpoint(6.6GB)+ FaceID(1.49GB+372MB LoRA)+ CLIP vision(2.5GB) 等模型；
kohya_ss 的 `sdxl_train_network.py` 訓練 LoRA 時，載入 SDXL checkpoint + VAE +
optimizer state 也需要接近滿版的 VRAM。兩個 process 同時搶同一張卡，輕則其中一個
OOM 崩潰，重則兩個都跑不動或系統整個卡住。**這是本專案這次疊代時實際發生過的
狀況**：為了跑 kohya_ss 訓練測試，手動把 ComfyUI process 關掉讓訓練獨佔顯存，
這段時間網頁 GUI 自然連不上、生不出圖——不是 bug，是預期行為。

**處理方式**：兩邊只能擇一運行，需要切換時：

```powershell
# 停止 ComfyUI（訓練前）
powershell -ExecutionPolicy Bypass -File D:\AI-Image-Lab\training\stop_comfyui.ps1
```

訓練跑完/中斷後要恢復生圖：如果是用網頁 GUI，直接按「生成」就會自動重新
啟動 ComfyUI；如果是用 CLI，要手動重啟：

```powershell
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe D:\AI-Image-Lab\ComfyUI\main.py --listen 127.0.0.1 --port 8188
```

**如何快速判斷是不是這個問題**：`curl http://127.0.0.1:8188/system_stats` 打
不通（connection refused / timeout）就是 ComfyUI 沒在跑，不是生成邏輯出錯。

### kohya_ss 訓練：RTX 2070 不支援 bf16

`sdxl_train_network.py` 用 `--mixed_precision bf16` 會在 VAE encode 階段丟出
`xformers` 的 `NotImplementedError`（`bf16 is only supported on A100+ GPUs`）。
RTX 2070 是 Turing 架構（compute capability 7.5），bf16 tensor core 要 Ampere
（8.0）以上才有。**改用 `--mixed_precision fp16` + `--save_precision fp16`**。

> 换成 fp16 後又發現另一個問題：訓練 loss 從第一步開始就一直是 `NaN`，這是
> SDXL 在 fp16 下的已知問題（VAE 數值容易溢位），已知的標準解法是加
> `--no_half_vae`（VAE 維持 fp32，UNet/text encoder 照常用 fp16），但**這個
> 修正還沒有實際跑過驗證**，只是根據症狀對照到已知問題模式判斷出來的，下次
> 繼續訓練測試時要先確認這個 flag 真的解決了 NaN 的問題。
>
> **現在的做法**：不在本地用 fp16 硬撐，改到 RunPod 用 bf16 + `--no_half_vae`
> 訓練（見下方「在 RunPod 訓練角色 LoRA」），bf16 本身就避開了 fp16 VAE 溢位。

### 在 RunPod 訓練角色 LoRA（bf16 解決 NaN）

本地 RTX 2070 不支援 bf16、fp16 又會讓 loss 從第一步就變成 NaN，所以角色 LoRA
一律搬到 RunPod 用有 bf16 的卡（RTX 4090 / A100）訓練，訓好把 `.safetensors`
拉回本地，和 IP-Adapter FaceID **並用**（LoRA 扛身分、FaceID 只修飄移）。

**目前狀態**：還沒有訓練出可用的角色 LoRA。11 個角色的 `lora` 欄位全部是 `None`，
身分完全靠 IP-Adapter FaceID。`models/lora/` 現有兩個檔案，都沒有登記給任何角色、
生圖流程不會用到：

| 檔案 | 來源 | 內容 |
|---|---|---|
| `mylora-000001.safetensors` | 2026-08-15 本地那次失敗的訓練 | SDXL base 1.0、dim 32 / alpha 16、`datasets/character` 100 張、預定 10 epoch / 1000 步。只跑到 100 步（10 分 5 秒、6.05 秒/步）就中止，而且**整段 `avr_loss=nan`**，這個檔案是在 NaN 狀態下存的第 1 個 epoch 快照，不能用 |
| `dsfutaba_pd6.safetensors` | 外部下載 | Pony V6 底模的風格 LoRA（2024-02-15、dim 16 / alpha 8、trigger `dsfutaba`），放著參考用 |

那次的設定在 `training/config/`（`mylora.toml`、`dataset_mylora.toml`），log 在
`training/logs/train_mylora.{out,err}.log`——`out.log` 可以看到當時是 fp16 mixed
precision 再加 `enable fp8 training for U-Net / Text Encoder`。RunPod 上 bf16 +
`--no_half_vae` 的組合到目前為止還沒有實際跑過，`models/lora/` 裡也沒有任何來自 RunPod
的產出，所以下面的步驟是照 kohya 的已知解法寫的，第一次跑要照步驟 4 盯住前 20 步的
`avr_loss`。

底模用 **Pony V6 base**（`ponyDiffusionV6XL_v6StartWithThisOne.safetensors`），
因為推論用的是 cyberrealistic_pony / pony_realism 等 Pony 系；Pony V6 重訓過
text encoder，用 SDXL base 訓的 LoRA 套到 Pony 上會弱或變形。要給 Juggernaut 用
就以 `--base sdxl` 再訓一次（不到 $1）。

步驟：

1. **補資料集（若太少）**：目前 `wanling` 60 張、`xinyi` 9 張、`yuqing` 9 張、
   `ruoxi` 4 張（`datasets/character` 另有 100 張，是 `mylora` 那次用的）。
   `wanling` 的 60 張是 2026-09-28／29 用新錨點 `anchor_seed3104.png` 生成的（第 0–19 張完整版、
   第 20–59 張 fp8 量化版 juggernaut，還沒挑圖）；舊臉的 10 張收在 `datasets/wanling_old_anchor/`，
   不要拿來訓練。其他角色先在本地補到 40-60 張：
   ```powershell
   python generate_character.py variations --character xinyi --anchor <anchor.png> --count 60
   ```
2. **打包**（自動排除本地 fp16 產生的 `.npz` 快取，並依資料集張數算好 num_repeats）：
   ```powershell
   python runpod_bundle.py pack --character xinyi --base pony
   ```
3. **開 pod**：RunPod 控制台開一台 RTX 4090（Community，約 $0.34/hr），選官方
   PyTorch template，掛一個 30GB Network Volume（模型與輸出持久化）。先把 Pony V6
   base 下載到 `/workspace/models/`（一次即可）。
4. **上傳並訓練**：
   ```
   # Windows：runpodctl send 印出一次性代碼
   runpodctl send training\runpod_bundle\xinyi.zip
   # Pod：
   cd /workspace && runpodctl receive <代碼> && unzip -o xinyi.zip
   bash runpod_train.sh xinyi pony
   ```
   約 1000 步、4090 上 ~30 分鐘、不到 $1。**前 20 步先確認 `avr_loss` 是有限值
   （0.05-0.25）不是 NaN**；bf16 + `--no_half_vae` 正是修 NaN 的關鍵。
5. **挑 epoch**：看 `output/xinyi/` 每個 epoch 的 sample 圖，通常第 6-8 個 epoch
   在身分穩定與過擬合之間最平衡；`runpodctl send` 把該檔傳回。
6. **安裝並註冊**：
   ```powershell
   python runpod_bundle.py install --file xinyi_pony_v1-000007.safetensors --character xinyi --base pony
   ```
   會複製到 `models/lora/` 並 hardlink 進 `ComfyUI/models/loras/`，再把印出來的
   `lora` 欄位貼進 `generate_character.py` 的 `CHARACTERS["xinyi"]`。之後 HQ 生圖
   選這個角色就會自動套 LoRA，並把 FaceID 權重降到 0.7。
7. **用完務必停止 pod**（只留 Network Volume），否則按小時持續計費。

> 本地 `datasets/character` 裡的 `.npz`（latent / text-encoder 快取）是舊 fp16
> 那次 NaN 產生的，kohya 只驗 shape 不驗內容，且對 Pony 的 CLIP 也無效——打包時
> 已自動排除，pod 上會乾淨重算。

### 生成中途卡住 / VRAM、RAM 用量偏低導致崩潰

這台機器現在有 32GB 系統 RAM。早期只有 17GB，Chrome（多分頁）+ VS Code 背景就可能吃掉
8GB+，曾經兩次在批次生成到一半時因為系統記憶體被榨乾而讓 ComfyUI process 直接崩潰（不是
單一個生成請求逾時，是整個 server process 消失，`curl /system_stats` 連不上）。加到 32GB
之後沒再崩潰過，但還是會吃緊：跑 GUI 預設高清時完整版 checkpoint 就佔 15.5-15.8GB，系統
只剩約 4GB 可用、開始用分頁檔，同一批的第三張因此從 167 秒變成 530 秒（量化版可以省下約
3GB，見「3c. 量化版模型」）。
`gen_variations`/`gen_suggestive_variations` 都是續傳邏輯（從已存在的最大編號
往後接），崩潰後不會遺失進度，重啟 ComfyUI 後重新執行同一條指令即可從中斷點
繼續，不會重跑已完成的部分。長時間批次生成前，建議先關閉不必要的背景程式騰出
系統 RAM。

### 批次生成卡在 VAE 解碼（VRAM 停在 7.8 GB、利用率 100%、溫度往下掉）

ComfyUI 終端機的取樣進度條已經跑完（30/30），印出 `Model AutoencoderKL prepared for dynamic VRAM loading` 和
`0 models unloaded.` 之後就停住好幾分鐘，這是 VAE 解碼落到了共享記憶體。現在的 ComfyUI 預設開 DynamicVRAM，它不會
為了載入 VAE 而卸下 UNet；8 GB 的卡放不下 UNet 加上解碼要的記憶體，驅動就把多的部分放到系統記憶體，經過 PCIe x1
存取，一張圖會多花 2 分鐘到 13 分鐘以上。不是每張都會發生：2026-09-28 宛伶的資料集前 3 張正常，第 4 張卡住。

批次生成（`variations`、一次好幾個 seed 的 `anchor`）前，用這個旗標啟動 ComfyUI：

```powershell
D:\AI-Image-Lab\ComfyUI\.venv\Scripts\python.exe D:\AI-Image-Lab\ComfyUI\main.py --listen 127.0.0.1 --port 8188 --disable-smart-memory
```

每次載入模型前，它會先把其他模型卸到系統 RAM，VAE 解碼就有足夠的顯存。代價是每張都要重新搬 UNet：那次加旗標後
每張 50–67 秒，預設設定沒卡住時是 45–49 秒（ComfyUI 記錄的執行時間，都不含第一張的載入）。GUI 自動啟動的 ComfyUI 沒有加這個旗標；先用上面的
指令手動啟動，GUI 會直接沿用。已經卡住的話，用 `training\stop_comfyui.ps1` 關掉 ComfyUI，加旗標重開後再接著跑。

再加上 `--variant quant`（fp8 量化版）顯存更寬裕：主模型上 GPU 從 4896 MB 降到 2791 MB，整批顯存峰值約
6.0 GB（完整版 7.4–7.9 GB），每張反而更快（取樣 30 步 25 秒對 34 秒）。同一個 seed 兩版的圖不會一模一樣。

### 批次生成時溫度降頻（`hw_thermal_slowdown` Active）

用 `nvidia-smi --query-gpu=temperature.gpu,clocks_throttle_reasons.hw_thermal_slowdown --format=csv` 看：這張卡
約 80°C 就開始硬體降頻。2026-09-29 量化版連續生圖，7 張有 28% 的時間在降頻、10 張有 63%（最高 85°C）；
每張之間先等溫度降到 68°C 仍有 36%，因為一張圖大約 40 秒就能從 68°C 衝過 80°C。改成**每張開始前等到
55°C 以下**，15 張只有 2/963 個取樣點在降頻（最高 79°C），代價是每張多等 1–2.5 分鐘冷卻（一張約 2 分鐘）。
降頻不影響畫質、只影響速度；要又快又不降頻，得從散熱或功率上限（例如 MSI Afterburner 調 Power Limit）下手。

### 影片生成：高清階段 VRAM 不足

終端機出現 `[warn] hires pass ran out of VRAM - ... retrying once without hires`
代表 768² 的第二段採樣在這張卡上塞不下（通常是別的程式也在用顯存，或底圖不是
正方形），程式已經自動改成不做高清、只做最終 ESRGAN 放大。想保留高清的話用
`--hires-scale 1.25`（約 640²），或先關掉其他佔顯存的程式。

### 影片生成：找不到 `RIFE VFI` 節點

選了補幀 ×2/×4 但 ComfyUI 沒有這個節點：照「2c. RIFE 補幀節點」clone 之後**要
重啟 ComfyUI** 才會載入。如果節點有了但生成時卡在下載 `rife47.pth`，用 2c 裡的
curl 指令手動下載。

### 對嘴影片：SadTalker 失敗

- `找不到 ffmpeg`：把 `ffmpeg.exe` 放到 `SadTalker\ffmpeg.exe`，或設定 `SADTALKER_FFMPEG`
- 選 gfpgan 後卡住很久：第一次會下載 `GFPGANv1.4.pth`（~348 MB），可以先照安裝
  章節手動下載
- 完整錯誤訊息會印在啟動 GUI/CLI 的終端機裡（GUI 只顯示最後一段）

## Roadmap（尚未完成）

- **kohya_ss LoRA 訓練階段**：本地 fp16 會 NaN，已改為在 RunPod 用 bf16 +
  `--no_half_vae` 訓練（見「在 RunPod 訓練角色 LoRA」章節，`runpod_bundle.py` +
  `runpod_train.sh`）。訓好的 LoRA 與 FaceID 並用，`CHARACTERS` 的 `lora` 欄位
  預設為 `None`，安裝後填入——目前 11 個角色全部還是 `None`，也還沒有成功的訓練產出
  （見「在 RunPod 訓練角色 LoRA」的目前狀態）。`captions/` / `evaluation/`（下有
  epoch01-10 空資料夾）/ `samples/` 仍是預留空資料夾
- 早期用 `diffusers` 直接載入模型時曾發生過一次無 traceback 的批次崩潰
  （生成到第 37 張左右 exit code 1）。改用本 repo 現在的 ComfyUI + API 架構後
  未再重現（100+ 張連續生成、benchmark 皆無異常），但當時沒有做根因診斷，
  記錄在此供之後參考

## 短劇概念片與 Open WebUI

五個短劇故事的候選圖、審核、H3 影片與成片流程在 `projects/ai_short_drama/`（說明見該資料夾的 `README.md`）。
要從 Open WebUI 的聊天直接操作，啟動工具伺服器後照 `projects/ai_short_drama/OPEN_WEBUI.md` 註冊：

```powershell
ComfyUI\.venv\Scripts\python.exe training\concept_api.py
```
