# CLAUDE.md

給 Claude Code 的專案速覽。安裝與使用細節在 [README.md](README.md)（繁體中文、CRLF），
每次改動的結論與實測數字在 [CHANGELOG.md](CHANGELOG.md)。

## 這個專案在做什麼

本地用 ComfyUI + SDXL / Pony / SD1.5 生成虛構角色的圖片和影片。四個入口都會經過
`training/comfyui_client.py`，由它把 workflow JSON 送給 ComfyUI 的 HTTP API：

- `training/generate_character.py`：CLI，角色定義與 prompt 組裝也在這裡
  （各模型關鍵字總表與 Prompt 範例：[training/PROMPT_GUIDE.md](training/PROMPT_GUIDE.md)）
- `training/gui.py`：Gradio 本地網頁（127.0.0.1:**7861**，需要時會自動啟動 ComfyUI）
- `training/image_api.py`：FastAPI 包裝，給外部專案用 HTTP 呼叫
- `worker/`：RunPod serverless worker（雲端 GPU）

另外有一個獨立的子系統 `ai_workflow/`（Google Drive＋Colab＋ComfyUI 的工作流平台，見「現況」最後一項與
[ai_workflow/README.md](ai_workflow/README.md)）：它不經過 `comfyui_client`，Core 是純 stdlib、整包部署到
Google Drive 後在 Colab 上執行。

還有一個獨立的小工具 `caption_editor/`（SDXL LoRA 訓練集的人工 Caption 編輯器，Next.js 靜態匯出＋FastAPI，`127.0.0.1:7865`，
見 [caption_editor/README.md](caption_editor/README.md)）：不碰 GPU、不 import `training/`，有自己的 `backend\.venv`，
檢查用 `caption_editor\check.ps1`（根目錄 `check.ps1` 只對它跑 ruff）。

## 硬體與環境（左右了大部分技術決定）

- **RTX 2070 8 GB、Turing sm_75**：沒有 bf16、沒有 fp8 運算（fp8 只能拿來存，算的時候
  會轉回 fp16）
- **PCIe gen3 x1**：模型載入／搬移才是瓶頸，不是取樣本身
- **32 GB 系統 RAM**：高清流程單張就可能吃到 15 GB+，會開始用分頁檔
- **過熱降頻**：GPU 到 84°C 會硬體降頻，同一個 session 裡後面的計時不能直接跟前面比；
  做效能比較一定要一起記溫度、註明是不是冷機
- **執行環境只有一個**：`ComfyUI\.venv`（Python 3.11.15）。所有會碰到模型的 python 指令
  都用 `ComfyUI\.venv\Scripts\python.exe` 跑，torch / safetensors / insightface 只裝在
  那裡。`comfyui_client.py` 刻意只用 `requests`、不 import torch，這樣才能在沒有 GPU 環境
  的地方跑。
  其他 venv（別把 dev 工具裝進 ComfyUI\.venv）：
  - `.venv-dev`：只有 pytest / ruff / requests / fastapi（無 torch），給 `check.ps1` 和 CI 用。
    刻意分開是因為 `worker/Dockerfile` 從 `comfyui-requirements.lock.txt` 安裝，而那個 lock 是
    `uv pip freeze` 產生的——dev 工具裝進去遲早會被 freeze 進 worker image。
  - `Kokoro/.venv`：短劇配音用的 Kokoro-82M（CPU 版 torch，約 1 GB），由 `training/kokoro_runner.py` 使用。
  - `SadTalker/.venv`、`MuseTalk/.venv`：第三方 clone 各自的 Python 3.10 環境（共約 13 GB），
    跟上面兩個互不相容。

## 常用指令

```powershell
# GUI（會自動啟動 ComfyUI）
ComfyUI\.venv\Scripts\python.exe training\gui.py

# 單張生圖
ComfyUI\.venv\Scripts\python.exe training\generate_character.py custom --checkpoint cyberrealistic_pony --prompt "portrait photo" --seed 9000

# 關掉 ComfyUI 釋放 VRAM/RAM（訓練前一定要做）
powershell -ExecutionPolicy Bypass -File training\stop_comfyui.ps1

# 量化版模型狀態／切換
ComfyUI\.venv\Scripts\python.exe training\quantize_models.py status
```

## 程式碼慣例

- **換行**：`.py` 和 `CHANGELOG.md` / `CLAUDE.md` / `CLOUD_GPU.md` 是 LF，**`README.md`
  是 CRLF**。用腳本改檔案時 `open(..., newline="")` 讀寫，改完用 `git ls-files --eol`
  確認沒有把整個檔案換行改掉。
- **語言**：程式碼註解、commit 訊息用英文；使用者看得到的字串（GUI 標籤、CLI 提示、
  README）用繁體中文。`training/quantize_models.py` 全檔 ASCII。
- **單一改寫點**：所有流程都經過 `comfyui_client._submit_and_wait`（workflow 圖層級的改寫，
  例如模型版本切換、LCM 模式切換重置）與 `generate_character._build_prompt_and_negative`
  （prompt 字串層級的組裝：score 標籤、安全負面詞、依模型的自然語言適配 `prompt_adapter.adapt`）。
  要對每條流程都生效的改寫放在這兩個點，不要散在各個 caller。
- **workflow**：`training/workflow_template*.json`，程式用 node id 改參數。功能關掉時要
  把節點從 dict 移除，不是留著把權重設成 0。
- **年齡安全**：`MINIMUM_AGE` 在 import 時檢查，不符合會直接 `raise`；
  `AGE_SAFETY_NEGATIVE` 一定要留在負面詞裡。**cfg 1.0 時 ComfyUI 會跳過負面詞**，所以有
  `comfyui_client.SAFETY_MIN_CFG = 1.5` 這個下限（`ZIMAGE_MIN_CFG` / `LCM_MIN_CFG` 都是它的
  別名），並由 `enforce_min_cfg()` 在 `_submit_and_wait` 統一套用，不要為了省時間降到 1.0。
  **唯一的例外是 MiniMax H3**（`.claude/skills/minimax-h3-colab/`，跑在 Colab）：它的 turbo 節點圖是
  BasicGuider，沒有負面詞也沒有 cfg，照 `cloud_video.replicate_safety_gate` 的規則本來應該拒用。使用者
  同意改用兩道補償控管：首幀只能是本專案生成的虛構成人角色或沒有人物的圖（不能用真人照片；使用者 2026-10-04 另外同意活動宣傳片的首幀可以是他在 ChatGPT
  生成的虛構成人角色圖，同樣不能是真人照片、同樣過 `screen_prompt`），以及
  `h3_colab.screen_prompt` 對完整 prompt 做正向詞過濾、沒有繞過的參數（測試釘住詞表，而且要涵蓋
  `AGE_SAFETY_NEGATIVE` 的每個詞）。其他模型不要比照這個例外。
  **另一個獨立的決定（2026-10-16，使用者批准）：`D:\ai-creative-studio`（商用 Web 影像導演台，Next.js）有自己的全站閘門**，
  不是這個例外的延伸：所有生成輸入（含 AI Director 產生的 prompt）都過 `src/lib/safety` 的 `screenPrompt`（沒有繞過參數；
  詞表是 `h3_colab.BLOCKED_TERMS`／`BLOCKED_TERMS_CJK` 的釘選複本，那邊改了這邊要同步），`MINIMUM_AGE` 在載入時檢查，
  上傳參考圖要使用者自己選聲明。走本專案 `image_api` 的路徑仍由這邊加負面詞與 cfg 下限。該產品只准用可營利模型，
  `image_api.py` 的 `/generate` 綁 Pony checkpoint，所以不能直接給它用（Phase 2 要在這邊新增 Z-Image 端點）。
  `ai_workflow/` 平台的 `minimax-h3-basic` 是同一張節點圖、同一個例外：`controller/safety.py` 的
  `SCREENED_PROMPT_WORKFLOWS` 只列它一個，registry 不能替別的 workflow 宣告這個 profile；首幀來源是
  `generate`／`job`（worker 核對 sha256）或 `file`（`inputs/` 的圖，程式驗不了來源，所以一定要有使用者的
  聲明：notebook 的核取方塊或 `--attest`，Agent 不能自己代勾）。平台的 Core 在 Colab 上沒有 repo 可 import，
  安全常數是釘選的複本，`tests/test_aiwf_safety.py` 斷言它們等於本專案的常數與 H3 skill 的詞表。
- **錯誤型別**：library 層用 `generate_character.UsageError` 表示呼叫端參數錯誤，**不要用
  `SystemExit`**（它是 `BaseException`，`except Exception` 接不到，這正是 image_api 和 GUI
  兩個邊界 bug 的成因）。只有 CLI 的 `__main__` 把它轉回 `SystemExit`。

## 驗證慣例

- **離線檢查就是一行**：`powershell -ExecutionPolicy Bypass -File check.ps1`
  （ruff → `ruff format --check tests` → pytest → 換行稽核，約 70 秒，不需要 GPU 也不需要
  ComfyUI）。改完先跑它再實機跑。這些以前要人眼複查的事現在都有測試守著：
  - GUI 每個 handler 的參數數量 vs 按鈕 `inputs` 長度（用 AST，不 import `gui.py`）
  - workflow JSON 的 node id ↔ class_type 契約（`training/workflow_contracts.py` 是單一真相，
    `_load_template` 也會檢查，模板被重新匯出會立刻報錯）
  - 年齡／內容安全負面詞在每條組裝路徑上都存活，**而且常數本身的內容也被釘住**
    （只檢查「有沒有傳下去」是自我指涉的：把常數清空，所有斷言都會變成恆真）
  - fp8 變體選擇優先序，以及 ControlNet control-lora 一律強制完整版的規則
  - CLI 子指令與旗標（`tests/test_cli_surface.py` 的 `FROZEN_CLI` 就是簽核點）
  - `training/PROMPT_GUIDE.md` 引用的常數、模型 key／檔名、詞庫、角色、場景、骨架與 8 組
    Prompt 範例跟程式一致（`tests/test_prompt_guide.py` 會重新呼叫組裝函式比對，失敗訊息
    直接印出可貼回的字串）
  - `training/booru_lexicon.json` 涵蓋專案自己的所有詞彙（角色外觀／詞庫／場景／骨架），
    而且推導出的標籤不含任何年齡／露骨詞（`tests/test_prompt_adapter.py`）
  - `ai_workflow/` 平台（`tests/test_aiwf_*.py`）：兩個 workflow 綁定出來的節點圖等於
    `build_zimage_txt2img_workflow` 與 H3 skill 的 `build_graph`；工具只新增檔案、不改既有檔；第二個 session
    零下載；notebook 等於 `build_notebooks.py` 的輸出而且不含邏輯；程式裡不出現任何 AI 供應商或 API key 字樣
- CI（`.github/workflows/checks.yml`）在 ubuntu 與 windows 兩個 runner 上跑同一套，
  worker image 的 build 有 `needs: checks` 擋著。
- 臉／身分比較用 `training/face_similarity.py`（InsightFace `buffalo_l`，跟 FaceID 同一個
  模型）。它只判「是不是同一個人」，**對臉部形變不敏感**——形變問題要看逐幀拼圖，分數
  只能用來確認沒有換臉。
- 效能數字要附 GPU 溫度、VRAM 峰值和 ComfyUI 的 RSS；`nvidia-smi` + `psutil` 取樣。

## 不要做的事

- **不要改動 `models/` 和 `ComfyUI/models/` 裡的原始權重檔**：部分是 NTFS hardlink（改一
  邊會動到另一邊）。要產生衍生檔就寫成新檔名，並確認 `st_nlink == 1`。
- **不要自己下載模型**：動輒好幾 GB，先問使用者。
- **ComfyUI 跟 kohya_ss 訓練不能同時跑**（同一張 8 GB 卡），訓練前先跑 `stop_comfyui.ps1`。
- **有 ControlNet control-lora 的流程不能用量化版 checkpoint**（會出全黑圖），這個判斷已經
  在 client 裡，不要繞過。

## Git

- 改動先開分支 commit，再 fast-forward 回 `main`；**不要 push，除非使用者明確要求**。
- commit 訊息寫「為什麼這樣改」和實測數字，不只寫改了什麼。

## 現況（2026-09-12）

- 還沒有訓練出可用的角色 LoRA：11 個角色的 `lora` 欄位都是 `None`，身分完全靠 IP-Adapter
  FaceID。本地 fp16 訓練會 NaN，RunPod bf16 路線還沒實際跑過（見 README「在 RunPod 訓練
  角色 LoRA」）。
- 4 個 SDXL / Pony checkpoint 都有 fp8 量化版可選，預設仍是完整版。
- Z-Image Turbo 只支援純文字生圖，沒有 FaceID / ControlNet / 精修版本。
- 雲端影片（2026-09-17）：`worker/`（RunPod Serverless，`jobs.py` 支援 `image_hq`／`video_wan_i2v`／
  `video_animatediff`）＋ `training/cloud_video.py`（本機客戶端，RunPod 與 Replicate）＋ GUI「☁️ 雲端影片」
  分頁。Replicate 模型沒有負面詞＋cfg 欄位就拒用。**程式碼與離線測試完成，但從未在真的雲端 GPU 上跑過**
  （沒有帳號），worker image 也還沒 build 過。改 workflow 模板後可用
  `training/validate_workflow_nodes.py` 對本機 ComfyUI 做結構檢查。
- AI 短劇（2026-09-27）：`training/drama.py`（分鏡表 → 關鍵幀 → 配音 → 雲端動態 → 9:16 成片）＋
  `drama_compose.py`（ffmpeg 指令）＋`kokoro_runner.py`／`cosyvoice_runner.py`（各在自己的 venv 跑）。分鏡表在
  `training/episodes/`，工作檔在 `outputs/drama/`。JV 第一集的 Z-Image 草稿關鍵幀和 Kokoro 配音實跑過，
  組成 39 秒有聲粗剪；雲端動態還沒實跑，也還沒有對嘴。`assemble` 先把每句配音對齊到 −23 LUFS，
  成片再整體調到 −14 LUFS。
  「一次送多支」只有 `cloud_video.run_cloud_batch` 一個實作。
  語言學習短劇（JV Tutor Corner）用 `translation`／`speed` 欄位和 `card` 字卡鏡頭，平台每門語言課一集：
  `jv_en_ep01`～`ep03`、`jv_ja_ep01`（日文集的聲音還沒定）；英文台詞配中文參考錄音會走跨語言模式（帶口音）。
  低解析度優先：`keyframes --draft`、`motion --draft`、`export`（enhance/in → 外部工具 → enhance/out）、
  `assemble --fps 48`。
  `"commercial": true` 的集數只准用可營利元件（Z-Image 關鍵幀、Wan、RIFE、Kokoro 內建聲音或有 consent
  紀錄的 CosyVoice 聲音），
  示範聲音要 `--allow-demo` 才能用。
- GUI 有 8 個分頁，其中「🎯 圖片選擇生圖」是點縮圖（人物／姿勢／場景）取代打 prompt：
  `gc.plan_picker()` 依 checkpoint 決定姿勢和臉是走 ControlNet/FaceID（SDXL、Pony）還是
  降級成文字（Z-Image、SD1.5），降級時 GUI 會明講。場景庫在 `training/scenes/`（縮圖已
  commit，`scene_library.py render-thumbs` 重生）。
- 資源排程（2026-09-27）：GUI 本地分頁與 image_api `/generate` 送出前都經過 `resource_policy.decide()`
  （成本表＋nvidia-smi／psutil 即時狀態＋時段），結果是本地／等降溫／排時段／**建議**上雲——雲端一律要人確認，
  image_api 回 409。延後的工作是 job store 的 `queued`＋`not_before`，由 `job_scheduler` 執行（GUI 在
  `__main__`、image_api 在 lifespan 啟動）。CLI 刻意不經過這層。設定在 `training/settings/hardware.json`。
  測試裡 image_api 的 probe 固定成全 None 的 Snapshot，別讓真機器狀態漏進測試。
  開始門檻：批次／排程／API 55°C、GUI 按一次只生一張 70°C；實測 `hw_thermal_slowdown` 約 80°C 就 Active。
- `web/amplify/` 有 **737 行實際的 TypeScript 後端**（DynamoDB + API Gateway + 3 個 Lambda +
  Replicate/RunPod provider + 兩個 webhook），不是骨架——但**從來沒有部署過、沒有整合測試過**
  （這個環境沒有 AWS 帳號），而且**完全沒有前端程式碼**。`web/README.md` 是最準確的說明，
  `WEB_DEPLOYMENT.md` 是更早的規劃文件。
- MiniMax H3（2026-09-30）：Claude Code skill `.claude/skills/minimax-h3-colab/`，一張圖 → Colab A100 上的
  H3 首幀模式（影片＋音訊）→ `output/*.mp4`，ffprobe 驗證，成本記在 `output/h3_jobs.jsonl`。google-colab-cli
  不支援 Windows，所以跑在 Docker 映像檔 `h3-colab-cli:0.7.4` 裡，OAuth token 放在 volume `h3-colab-config`。
  多支影片用 `--manifest`／`--segments` 共用一個 session（約 40 GB 模型只下載一次，實測三支 5 秒 1.51 CU，分開跑約
  2.55 CU）。Colab 帳號是幾個 Claude 工作階段共用的：開跑前會檢查帳號上有沒有別的 runtime（`COLAB_BUSY`），成本只看
  整批 settle 後的餘額差。實測數字見 CHANGELOG。
  **儲存規則（2026-10-02，使用者定的）：下載的模型與生成的檔案都存 Google Drive，Colab 只放中間過程。**
  skill 因此改成掛 Drive（`drive.mode: consent`，每台新 VM 要使用者按一次同意，按完跑 `scripts/consent_done.py`）：
  模型 Drive 上有就複製到 VM、沒有才從釘選 revision 下載並背景存回 Drive，MP4 另存 `AI-Workflow/outputs/videos/`，
  `colab stop` 之前多一次 exec 等複製完成並 flush。Drive 佈局與 manifest 跟 `ai_workflow/` 平台共用（43 GB 只有一份）。
  存檔失敗或 kernel 卡住時**照樣關機**，只在記錄寫 warning。沒按同意＝`ephemeral`（跟以前一樣重抓、不存）。
  **這條 Drive 路線的第一個 session 在 2026-10-03 實機跑過一次**（5 秒單支：VM 上 440 秒、finalize 存 Drive 253 秒、
  整個 session 857 秒、1.13 CU；模型與影片都存進 Drive，數字見 skill README「Drive 路線實測」）。**第二個 session
  從 Drive 複製、不重抓還沒測**；更早的 CU 數字是改之前量的。
- Z-Image Colab worker（2026-10-02）：Claude Code skill `.claude/skills/z-image-colab/`，文字 → Z-Image Turbo（官方
  bf16 權重）→ `output/zimage/<job_id>/result.png`。job 是本機檔案佇列（`submit.py`），`worker.py up` 開**一個**
  Colab L4 session 跑完整個佇列，閒置 `worker.idle_timeout_seconds` 後自動關。ComfyUI 原始碼、pip 套件、模型存在
  Google Drive，之後的 session 只解壓和複製、不重裝不重抓（`environment.json`＋模型 manifest 比對版本）；但 Colab
  每台新 VM 都要使用者按一次 Drive 同意，沒按就整個重新下載。與 H3 skill 共用 Docker 映像檔與登入。圖用的是
  `training/workflow_template_txt2img_zimage.json`（`comfyui_client.build_zimage_txt2img_workflow`），負面詞走
  `_build_prompt_and_negative`，所以年齡安全詞與 cfg 下限跟本機一樣，VM 上的 worker 會再檢查一次。
  **2026-10-06 實機跑過一次**（L4、8 個 job 一個 session）：首次安裝約 4 分 20 秒、每張 720×1280 約 18 秒、VRAM 峰值
  約 22 GB（L4 幾乎滿）、整個 session 649 秒、**0.24 CU**，閒置關機正常、帳號上沒有殘留 runtime；
  第二個 session（驗收 B）同日跑過：確實不重裝不重抓，但模型從 Drive 取要 606 秒、直接下載只要 92 秒（慢 6.6 倍），
  session 1,099 秒、0.40 CU；現在有 `ZIMG_MODEL_SOURCE=download` 選項（離線測試過，未實機）。概念片用 `training/concept_colab.py` 接這個 worker，
  Colab 與本機的權重不同，同一個 seed 的圖不一樣。
- 短劇概念片（2026-10-03）：`projects/ai_short_drama/`（五個故事的規格）＋`training/concept_stills.py`（Z-Image 候選
  A/B → 人工審核 → `master.png`）＋`concept_cut.py`（接片與音量調平）＋`concept_api.py`（給 Open WebUI 的 OpenAPI
  工具伺服器，`127.0.0.1:7863`，說明在 `projects/ai_short_drama/OPEN_WEBUI.md`）。規則：工具不選圖；H3 只吃
  `APPROVED` 的 Scene；花 GPU／CU 的工具要 `confirm=true`。`gpu_guard.py` 在生圖前卸載 Ollama 的聊天模型（同一張 8 GB 卡）。
  故事 1 生圖、H3、成片都實跑過（報告在 `outputs/reports/`）；故事 2 只有候選圖；故事 3–5 還沒生。
  **Open WebUI 這條路只有離線測試與連線測試，聊天端還沒實機驗收。**
- 活動宣傳短片（2026-10-05）：`projects/activity_promo/`（9 支故事的 `story.json`、`STORYBOARDS.md`＝16 個約會情境 × 6 鏡頭）＋`training/activity_promo.py`
  （`check`／`manifest`／`cut`／`boundaries`／`gpt-prompts`／`adopt-stills`）：第一人稱、只有若曦入鏡、她用中文說 app 裡的原句，首幀由使用者在 ChatGPT 或 Colab Z-Image
  生成並自己審核，H3 變 5 秒片段，`cut` 剪成約 32 秒（成片不含字幕、AI 標示、選項按鈕；發布時由平台標示機器生成）。5 支有成片（遊樂園、下廚、咖啡、娃娃機、貓咖），
  H3 合計 17.02 CU；**批次 id 必須帶故事名**（共用 id 時一次 `--dry-run` 會刪掉另一批的首幀資料夾，程式拒絕、測試釘住）。實測與數字見 CHANGELOG 2026-10-05。
- 一站式圖片→影片頁（2026-10-11）：`training/studio_api.py`＋`training/studio/index.html`（`127.0.0.1:7864`，
  `ComfyUI\.venv\Scripts\python.exe training\studio_api.py`）。prompt → 候選圖（本機 Z-Image 或 Colab Z-Image）→ 在圖卡上按「生成影片」→
  MiniMax H3（Colab）→ 作品牆（`outputs/studio/`）。重用 `concept_api` 的 JobStore／Runner／H3 session 與成本常數。
  規則與 concept_api 相同：花 GPU／CU 的端點沒有 `confirm=true` 只回預估；H3 首幀只收作品牆圖片 id 並核對 sha256（**沒有上傳端點**）；
  圖片 prompt 與 H3 描述都過 `h3_colab.screen_prompt`。**離線測試與瀏覽器版面檢查完成，還沒實機跑過生圖或 H3。**
- Z-Image Colab 批次與素材庫（2026-10-09）：skill 可以一個 job 出 N 張（`--batch-size`，上限 8）、`bench.py` 量速度與成本、`concept_colab.py export --style/--identity`；
  `training/asset_library.py` 用它生 212 張人物與場景素材（`projects/asset_library/`，圖不追蹤）。**A100 5.3 CU/小時、每張 5.4 秒、固定成本約 0.54 CU；L4 18 秒、固定約 0.2；
  200 張以內 L4 較省**；人物年齡要寫「early twenties」之類的明確措辭（寫「aged 23」會生出 30～45 歲的臉）；空景要用眼睛複查（臉部偵測抓不到小人影和手腳）。數字見 skill README
  「批次與 GPU 實測」「素材庫」與 CHANGELOG 2026-10-08、10-09。
- AI Workflow 平台（2026-10-02）：`ai_workflow/`，不綁 AI 供應商的 Drive＋Colab＋ComfyUI 工作流。兩個入口共用一套
  Core（`controller/`，純 stdlib）：notebook（`notebooks/00–03、99`，由 `scripts/build_notebooks.py` 從 registry 產生，
  不要手改）和六個工具（`scripts/aiwf.py`：list-workflows／create-job／status／list-jobs／cancel／result，給任何
  Agent 用，說明在 `AGENTS.md`；Claude 這邊只有一個指過去的薄 skill `.claude/skills/ai-workflow/`）。workflow 是
  `workflows/` 裡的 JSON＋`registry.json`（參數綁定、模型釘選 revision／size／sha256、GPU 下限），目前三個：
  `z-image-basic`、`minimax-h3-basic`（prompt → Z-Image 首幀 → H3）、`test-generation`（不需要模型）。job 是 Drive 上
  `jobs/<狀態>/` 的 JSON；**單一寫入者規則**：建立之後只有 Colab 上的 worker 搬動 job 檔，本機只新增 pending 和
  cancel request（Drive 同步會把兩邊同時改的檔變成「(1)」複本）。Colab runtime 由使用者開 notebook 啟動，Agent 不會
  自己開、不花 CU。`scripts/deploy.py` 把程式部署到 Drive 電腦版的同步資料夾（路徑在已 gitignore 的
  `configs/local.json`）。與兩個舊的 Colab skill 並存（H3 skill 現在共用同一個 Drive 模型資料夾）。
  儲存規則同上：模型與輸出在 Drive，VM 只有暫存。模型第一次下載後由背景複製到 Drive，所以 02／03 的最後一格是
  「儲存並結束」（`nb.finish`：等複製完成 → flush Drive → 預設釋放 runtime），生成格會明講還有幾個檔沒存完；
  `00_setup` 可以預先把模型下載到 Drive（一次一個檔，不需要 GPU）。job 結束後 VM 上不留它的檔案。
  **離線測試 177 個通過，但從未在真的 Colab 上跑過**，Google Drive 電腦版也還沒裝、還沒 deploy 過；實機驗收
  （Phase 3–6、Test A／B／C／D、Session Restart）全部未做，時間／VRAM／CU／Drive 同步延遲都沒有數字。
- Qwen Agent（2026-11-01）：浮動 Qwen 面板的 Agent 模式（預設開）。`training/qwen_agent.py`（迴圈，無 gradio）＋`agent_tools.py`（工具白名單 `ALL_TOOLS`，測試釘住，要加能力就改這裡）＋`agent_code.py`（程式沙箱）＋`error_log.py`（`outputs/agent/errors.jsonl`）；host 是 `gui._AgentHost`。額度內全自動是使用者決定的，但只限本機顯卡：**雲端、Colab、H3 不要加進工具**，seed／角色／分級／負面詞也不要。內容規則用 `qwen_agent.AGENT_TERMS` 這份釘選的完整詞表，不是只靠 `content_gate`；每張圖先過看圖檢查，失敗就停（fail closed）。模型改的程式只進沙箱，**只有「✅ 套用修補」按鈕寫回**（`gui.py` 裡 `agent_code.apply` 只能有一處呼叫，測試釘住）；新增含安全規則的模組要加進 `agent_code.PROTECTED`。`finish` 是工具而不是另一種 JSON，因為模型不會用第二種形狀收尾。實測數字與沒驗到的項目見 CHANGELOG 2026-11-01（真實模組 bug 2/3，n 很小）。面板對話每回合存到 `outputs/agent/chats/`（`training/chat_store.py`，2026-11-08），重整或重開 GUI 由 `demo.load` 接回；會改 `pz_chat` 的新事件要接 `.then(pz_chat_save, …)`，不然那一步重整就丟了。
- 自動挑模型（2026-11-01，對照 2026-11-02）：`training/model_picker.py`＋Agent 工具 `best_picture`、`pick_model`。流程是判斷題材 → 依表與 `outputs/agent/model_record.jsonl` 排序 → 第一順位沒過才用草稿比下一個 → 逐項核對 → 改提示詞／局部修手／換模型，過了就停。結論文字由程式寫，不靠模型複述。要判斷手腳有沒有壞用 `model_picker.BODY_ITEMS`，**不要用 `auto_inpaint.ask_qwen`**（15 張正常圖 15 張都列出部位）。`model_picker` 在 `agent_code.PROTECTED` 裡。6 題對照人工複查：舊流程 2/6 題用 11 張，`best_picture` 6/6 題用 7 張，差距大多來自改走 Z-Image。**鎖臉的圖沒有幫助**：5 題舊流程 0/5 用 10 張、`best_picture` 0/5 用 20 張，全身題要 ControlNet 骨架，草稿比較又把臉較不像的 Pony Realism 選上來。Juggernaut、實機修手也還沒跑過，見 CHANGELOG 2026-11-02。判定不要全信：手部動作這種小項目 Qwen 會放過。
- Qwen 量化版（2026-11-01）：Q4／Q6／Q8 都在本機，`gpu_topology.LLM_BUILDS` 記每版要多大的卡。8 GB 卡只放得下 Q4；Q6、Q8 留在 2070 會有一部分跑 CPU（慢 4～9 倍），所以自動搬到 5060 Ti，用釘卡的 Ollama（埠 21436）和圖片輪流用。預設 Q4：`training/qwen_bench.py` 用專案自己的 13 組功能實測，只有修難 bug 時 Q8 比較好（14/22 對 Q4 的 10/22），Q6 沒有勝出。所以 Agent 修程式時自動改用 Q8（`qwen_agent.CODE`，只換這條執行緒的版本，`gpu_topology.use_build`）；16k 上下文試過，沒有多修好一題（13/20 對 13/20），不要再假設「看更多就修得好」。公開測試集（`training/public_bench.py`：TMMLU+、GSM8K、IFEval、BFCL、OCRBench）結論相同，三版差距都在雜訊內；看原始回覆再信分數，GSM8K 一開始就因為 token 上限太短少算了 10 題。換模型或量化版要重跑它，別只跑一輪：第二輪 Q6 看似勝出，重複後就消失了。**要用 Qwen 的函式不要寫 `model=h3_idea.DEFAULT_MODEL` 當預設參數**（import 時就固定，選單傳不到），用 `model=None` 配 `h3_idea.current_model()`。
  上下文（2026-11-09，`training/qwen_context.py` 實測）：所有 Qwen 呼叫都用 `gpu_topology.llm_num_ctx()`（8192），**不要在呼叫端寫數字**（換數字 Ollama 會重載，測試會擋）；本工具開的 Ollama 帶 `LLM_SERVER_ENV`（flash attention＋q8 KV），2070 少了它 8192 就放不下。聊天由 `prompt_chat.fit_history` 依 token 裁切、帶著最後的 ```prompt 區塊；16384 以上區塊常變英文、等更久，所以沒開更大。使用建議在 `training/PROMPT_TOOLS.md`。
