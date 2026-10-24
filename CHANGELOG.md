# 變更記錄

每次疊代改了什麼、為什麼這樣改、實測數字如何。安裝步驟和用法在
[README.md](README.md)，這裡只放結論和對應章節連結。倒序排列，`xxxxxxx` 是 commit。

## 2026-10-10

### 本機 H3 一行指令與 Qwen 想法轉描述（`training/h3_local.py`、`training/h3_idea.py`）

- **為什麼**：本機 5060 Ti 已能跑 GGUF 版 MiniMax H3（先前以暫存腳本測過），使用者要不經過 Claude、用一行指令跑，而且不去動他調好的 ComfyUI 工作流。
  所以做成獨立的 CLI：圖由程式用 API 送出，不改任何已存的工作流、GUI 或 `comfyui_client`。
- **`h3_local.py`**：首幀 → 5 秒帶聲音的 mp4（`outputs/h3_local/`，附 json 記錄）。描述一律走 `h3_colab.build_prompt`／`screen_prompt`（有禁字就拒絕，沒有繞過）；
  跑之前卸載 Ollama、等 GPU 降到 60°C、檢查顯存剩 14 GB 以上；ComfyUI 是它開的就在跑完後關掉；超過 5 秒要 `--allow-long`（本機沒量過）。
  **實測（4 個場景、都是 5 秒 576×1024）**：下廚 597 與 559 秒（Qwen 首幀、Z-Image 首幀）、貓咪咖啡廳 550、看夜景 504、野餐 530 秒，VRAM 峰值 15.6～15.7 GB，GPU 75°C，沒有失敗或變形；
  ComfyUI 的 Python 承諾約 43 GB（RAM 32 GB），分頁檔用 8～19 GB、SSD 接近 100%，是慢不是壞。新指令的邏輯有離線測試，**整條指令本身還沒實跑**。
- **`h3_idea.py`**：`--idea "中文情境" --line "台詞"` 讓本機 Qwen3.5 9B（Ollama 的 HauhauCS GGUF Q4_K_M）只寫台詞前後兩段英文動作，台詞由程式放進 `<d>[Chinese] …</d>`；
  模型輸出要是英文、沒有標記與引號才收。呼叫用 `keep_alive 0`，答完就卸載；Ollama 上沒有這個模型時（`OLLAMA_MODELS` 指到空資料夾），改用自己開的 `ollama serve`（埠 21434，資料夾自動找）並在答完後關掉。
  真的呼叫過一次：「她笑著指向冒煙的鍋子」＋「快！關小火！」約 94 秒（含載入）得到合理的描述。**注意這個模型是 Uncensored 版**：它只寫兩段動作句，輸出仍要通過同一個 `screen_prompt`，但本身沒有內容過濾。
- **GUI（`training/gui.py` 新分頁「🎤 H3 影片（本機）」）**：上傳首幀 → 填中文情境與台詞 → 「用 Qwen 寫描述」（結果可直接改）→ 勾首幀確認（本專案生成的虛構成人／無人物、非真人照片）→ 生成。
  分頁有自己的兩個 handler，不改其他分頁、已存的 ComfyUI 工作流與 `resource_policy`；兩個按鈕都在 Gradio 的 `gpu` 佇列，不會和其他本地生成同時跑；
  ComfyUI 沿用 GUI 自己的 `_ensure_comfyui`（GUI 結束時才關），跑完呼叫 `free_vram` 還顯存。固定 5 秒（更長沒在本機量過）。
  瀏覽器實測：分頁正常顯示，「用 Qwen 寫描述」從按鈕到文字框完整跑通（私有 Ollama 自動開、答完自動關）；**生成影片那顆按鈕沒有在 GUI 裡實跑**。
- **GUI 改成兩個區塊與自動翻譯**：分頁「🎬 圖片→影片（本機）」分成「① 生成圖片」（文字 → 首幀，Z-Image 可商用約 30 秒／Qwen-Image 2.1 非商用約 2 分鐘，`h3_local.generate_still`）與「② 生成影片」，
  ①的「➡️ 用這張當首幀」把圖和首幀確認一起帶到②（自己上傳的圖會把確認清掉，要重勾）。**中文描述會在生成前自動翻成英文**（沿用其他分頁用的 `translate_prompt`：Google 公開端點，失敗改 MyMemory，兩個都失敗就不送出），
  翻好的英文會填回描述框；影片描述裡 `<d>[Chinese] …</d>` 的台詞不翻；內容過濾先對中文原文跑一次、翻完再對英文跑一次。CLI 的 `--description` 含中文也一樣自動翻。
  瀏覽器實測：中文圖片描述（seed 8202）→ 描述框自動變英文 → 生成成功（`still_z_image_8202.*` 的 json 記錄原文與英文）。**影片按鈕的翻譯只有離線測試，沒有在 GUI 裡實跑。**
  看圖發現一件事：描述沒指定上衣時，Z-Image 給了細肩帶背心配圍裙（露肩），`PERSON_NEGATIVE` 的 bare shoulders 擋不住，要自己在描述裡寫明衣服。
- **修：圖片之後接影片會中途報「顯示卡只剩 … MiB」**：生圖後 Z-Image 留在 ComfyUI 顯存（實測只剩 3.2 GB），H3 要 14 GB 以上；而且這個檢查排在卸載聊天模型、等降溫之後，看起來像生到一半出錯。現在顯存不夠時先請 ComfyUI 卸載模型（卸載後實測 15 GB 可用）、最多等 10 秒再重檢查，還是不夠才報錯（`h3_local.generate`，+2 測試）。
- **GUI 每次重啟都先用預設輸出位置（2026-10-18，使用者說「還是一樣，重啟先維持預設值，避免遇到硬碟休眠」）**：`gui.py` 當腳本執行時，在建頁面之前先 `od.reset()`（import 時不動，所以測試與暫存啟動器不受影響）；建頁面時會列素材庫，原本設在外接硬碟就會在啟動時讀它。要用別的資料夾，開啟後再套用（只在這次執行有效）。驗證：離線測試 +1（重設在 `with gr.Blocks` 之前、且在 `__main__` 保護下）；實際執行 `python gui.py` 時設定檔被清掉、`current()` 回到預設（那次因為 7861 已有 GUI 在跑而沒啟動成功，沒有動到它）。
- **修正：Qwen 聊天一直回「設定建議」、產不出提示詞；輸入框改成 Enter 送出（2026-10-24，使用者回報）**：前一版把「可以調哪些設定」的說明每次都接在系統提示詞後面，而這台的 `prompt_chat.SYSTEM` 是空的（使用者本機未 commit 的修改），所以那段說明成了 Qwen 唯一的指示，它就把自己當成設定建議員：請它改寫提示詞，它回「以下是修改後的設定建議」還順手改了重畫強度，也沒有把提示詞放進 ```prompt 區塊（「填入 Prompt 欄」就抓不到）。實測也證明光寫「沒被要求就忽略」這個 9B 模型不聽，所以改成結構性的做法：只有使用者這句話在講設定（強度、Steps、CFG、比例、直式／橫式、張數、重畫、底圖、調高／調低…，`chat_settings.WANTS`）時才把設定說明交給 Qwen，聊提示詞時它根本看不到設定這回事。另外：(1) 系統提示詞沒有描述 ```prompt／```motion 區塊時，自動補一段格式說明（`prompt_chat.BLOCK_FORMAT`，只有格式、沒有任何內容規則；SYSTEM 已經寫了就不重複）；(2) 歷史裡我接在回覆後面的「⚙️ 已調整…」和舊的 ```settings 區塊不再送回給模型（會越學越偏）；(3) 設定說明開頭改成「SETTINGS (secondary…)」，並明講改寫、延伸、縮短提示詞不是設定請求。輸入框：**Enter 直接送出，Ctrl+Enter 或 Shift+Enter 換行**（Gradio 的多行框預設相反）；用中文輸入法選字按 Enter 不會誤送（跳過 composition 的按鍵），空白不會送。做法：`gr.HTML(js_on_load=…)` 在 capture 階段攔截 Enter。測試 +9（含 WANTS 的會觸發／不會觸發兩組句子）。實機（GUI，真的 Qwen）：Ctrl+Enter、Shift+Enter 換行且沒有送出，Enter 送出並清空；同一句「請幫我強化特寫…改好的提示詞給我」現在重畫強度維持 0.2、回覆有 ```prompt 與 ```motion 區塊，按「填入 Prompt 欄」填入正確。還沒驗證：用真的中文輸入法選字後按 Enter（測試工具打不了中文輸入法）。
- **頁面裡的 Qwen 可以直接幫忙調設定（2026-10-24，使用者要求）**：聊天時直接說「臉想要更像底圖」「這張要直式」「質感更明顯」，Qwen 會用幾句中文回答，並附一個 ```settings 區塊（例如 `{"denoise": 0.3, "resolution": "portrait"}`），頁面驗證後套到控制項上，氣泡底下寫「⚙️ 已調整：Z-Image 重畫強度 0.2 → 0.3；畫布比例 自動 → 直向」。可以調的只有白名單九項：重畫強度、Pony／Z-Image 的 Steps 和 CFG、畫布比例、只出 Pony 底圖、批次每個 prompt 的張數、用 Qwen 改寫；內容分級、seed、角色、負面詞、安全設定不在名單裡，寫了也會被忽略（`chat_settings.SETTINGS` 是唯一來源，滑桿的範圍也從同一張表取，兩邊不會各改各的）。超出範圍的值整個丟掉並說明，**不是**墊到邊界（CFG 1.4 不會變成 1.5；CFG 下限仍是 `SAFETY_MIN_CFG`）；數字會對齊到滑桿的刻度（0.33 → 0.35）。每次送訊息時，Qwen 會被告知有哪些設定、各自的範圍、意義（含實測：0.2 臉最像、0.3 質感強但變老、0.4 以上換人）和**目前的值**，所以能說「已經是 0.2 了」。新增「Qwen 建議的設定自動套用」核取方塊（預設開）：關掉的話建議只顯示，要按「⚙️ 套用 Qwen 的設定建議」才生效；「↩ 還原上次套用」回到套用前的所有設定。做法：`training/chat_settings.py`（純函式、不用 gradio：白名單、驗證、說明文字）、`prompt_chat.chat(system_extra=…)` 把說明接在系統提示詞後面（不給就跟以前一樣）、`gui.pz_chat_send` 多吃九個控制項的值、多輸出九個控制項。抓到一個 bug：先對齊刻度再檢查範圍，會把 CFG 1.4 悄悄墊成 1.5，改成先檢查原始值。測試 +14。實機（GUI，真的跟 Qwen 聊）：「重畫強度調低一點」→ 它建議 0.2，已經是 0.2 所以顯示沒有變動；「質感更明顯、全身站姿直向」→ 重畫強度 0.2→0.3、畫布 自動→直向，控制項同步變了；還原、手動套用、再還原、沒有東西可還原時的提示都正確。注意：目前工作目錄的 `prompt_chat.SYSTEM` 被清空（使用者本機未 commit 的修改），這次沒有動它，也沒有把它 commit 進去。
- **批次區即時顯示「目前會生幾張」（2026-10-24，使用者：按批次生成才跳出「一批最多 24 張」）**：那個提示不是新改動造成的，而是 `plan_jobs` 原本就有的上限檢查（prompt 行數 × 選的場景數 × 每個 prompt 的張數 > 24），最常見的原因是場景多選還留著 15 個（1 行 × 15 場景 × 2 張 = 30 張），而且要按下去才知道。現在滑桿下面有一行字跟著 Prompt 欄、場景、每個 prompt 的張數即時更新：「目前會生 2 行 × 5 個場景 × 2 張 = 20 張（一批上限 24 張）」，超過時變成 ⚠ 並說多幾張、該減什麼（prompt 超過 10 行也會警告）。算式在 `pony_zimage_batch.count_summary`（不用 gradio、不丟例外，所以能跟著每個按鍵），上限仍然只有 `plan_jobs`／`parse_prompts` 一個來源，測試釘住兩邊在同一點拒絕。上限本身沒有改。測試 +2。實機（GUI）：0 行、2 行、11 行、1 行、場景 1／5／12／13／15 個、張數 1／4 都正確，12 場景 × 2 張 = 24 張不警告、13 個就警告。
- **Pony × Z-Image 分頁可以調 Steps 和 CFG Scale（2026-10-24，使用者要求）**：「進階：Steps／CFG」摺疊區有四個滑桿——Pony 底圖的 Steps（10～50，預設 24）和 CFG（1.5～12，預設 6.0）、Z-Image 重畫的 Steps（4～30，預設 8）和 CFG（1.5～6，預設 2.0）。預設值就是原本實際用的值（`HQ_BASE_STEPS`、`CFG`、`ZIMAGE_STEPS`、`ZIMAGE_CFG`），所以不動它們結果跟以前一樣。單張和批次都吃這四個值，批次的 `manifest.json` 也會記。CFG 下限是 `SAFETY_MIN_CFG`（1.5）：低於它 ComfyUI 會跳過負面詞、年齡安全詞一起失效，所以 `generate_character.sampling_kwargs` 是拒絕而不是悄悄墊高（跟 Wan 的檢查同一個規則）；兩個階段的值都在 Pony 開始跑之前就檢查，不會跑了幾分鐘 Pony 才發現第二階段打錯。`gen_custom` 多了 `steps`／`cfg`（只給 SDXL／Pony；Z-Image 和 SD1.5 路徑用了會報錯，不會悄悄忽略），`gen_pony_zimage` 多了 `pony_steps`／`pony_cfg`／`zimage_steps`／`zimage_cfg`。圖庫的紀錄還沒有存這四個值（「載入到生成分頁」只帶 prompt、seed、重畫強度）。測試 +3。實機：GUI 四個滑桿的範圍和預設值正確；沒有實際生圖驗證。
- **導演台時間軸改成直接編輯（2026-10-23，使用者：不直觀、不能拖曳和改長度、新增刪除只能在素材庫）**：照 Premiere／剪映的操作重做時間軸。主影片軌的片段可以拖曳換順序、拉左右邊緣修剪（影片改入點／出點，`trim_in`／`trim_out`；圖片改秒數），工具列有選取（V）／✂ 分割（C）、復原（Ctrl+Z）／重做（Ctrl+Shift+Z、Ctrl+Y）、複製（Ctrl+D）、刪除（Delete）、縮放（＋／－／符合寬度）；滑過片段有 ✕；素材庫縮圖可以直接拖進時間軸、插在放下的位置。文字／疊圖／音效色塊也能拖曳移動、拉邊緣改時間、✕ 刪掉任何一段（以前只能「移除最後一段」）。原本時間軸下面那排編號縮圖卡拿掉了（跟 V1 軌重複）。做法：`director.timeline_html` 在每個可編輯色塊上帶 `data-track／index／start／end`，位置寫成「秒數 × CSS 變數 `--pps`」，縮放只改這個變數、不用回伺服器；頁面腳本（`gr.HTML(js_on_load=…)`）把拖曳和按鍵變成一個 JSON 指令寫進隱藏的 `#desk-cmd` 文字框，它的 change 事件跑 `desk_command`，實際的編輯都在 `director.*` 的純函式裡（`timeline_move_to`／`timeline_trim`／`timeline_set_trim`／`timeline_split`／`timeline_duplicate`／`track_set_span`／`track_remove`，拖曳對齊到 0.1 秒，每段至少留 0.5 秒）。兩個坑：腳本設定的值不會觸發 Gradio 文字框的 `.input`，要用 `.change`（每個指令帶亂數，值一定會變）；測試工具的滑鼠拖曳可能不送中間的 pointermove，所以放開時也重算距離（真人很快一甩也可能這樣）。輸出成片：修剪過的片段用輸入端 `-ss`／`-t` 只讀那一段（量響度、放大、片頭首幀、片尾末幀都一樣），成片 json 多一欄 `trims`。復原紀錄只記時間軸上的動作，右邊按鈕的修改不另外記。測試 +6。實機（GUI，滑鼠操作）：三支片段拖曳重排、右邊緣拖短 2 秒（5.2→3.2 秒、後面自動往前接）、C 分割、Delete、Ctrl+Z 還原、文字色塊拖到 3.0～5.5 秒再拉長到 6.5 秒、✕ 刪除、縮放都正確；素材庫拖進時間軸用頁面內的 DragEvent 驗證（測試工具的滑鼠不會啟動原生拖放），插在放下的位置。輸出 5 段（含 3 段修剪）的成片：預估 16.6 秒、報告 16.62 秒、檔案 16.65 秒。
- **導演台素材庫也分頁：預設 10 個，可調整，顯示頁碼與總數（2026-10-23，使用者要求跟圖庫一樣）**：素材庫（生成的片段＋匯入的影片與圖片）以前一次列出全部，並替每支影片做縮圖。現在只取目前這一頁：每頁 10／20／30／50／100 個（預設 10），有「⏮、上一頁、下一頁、⏭」和頁碼輸入，素材庫的標題顯示「共 N 個｜第 p / P 頁（每頁 S 個）」。只有那一頁才量影片長度（`director.list_media(measure=False)`＋`director.fill_seconds`）和做縮圖，素材再多開分頁也一樣快。換頁不動疊圖和音效的下拉；匯入後、換輸出資料夾後回到第 1 頁；生成新片段後的重新整理留在目前這頁。點素材加進時間軸用的是目前這頁的清單，所以第 2 頁的第一張加進去的就是它自己（實測加進的是 h3_local_t4.mp4）。頁面狀態放在模組變數（一個 GUI、一個人用），讓原本十幾處重新整理素材庫的地方不用改。測試 +1。實機（GUI）：11 個素材，第 1 頁 10 個、第 2 頁 1 個，上一頁／下一頁／最後一頁／第一頁正確，每頁改 20 個變 1 頁。
- **圖庫分頁：預設一頁 10 張，可調整，顯示頁碼與總數（2026-10-23，使用者說「圖庫越來越大，不要一次載入全部」）**：之前每次開圖庫分頁都載入全部圖、並逐一檢查圖檔是否存在。現在 `gallery_log.paginate` 只切出要顯示的那一頁，圖檔是否存在也只檢查那一頁；每頁顯示 10／20／30／50／100 張（預設 10，上限 200），有「第一頁、上一頁、頁碼、下一頁、最後一頁」，狀態列寫「共 N 張符合｜第 p / P 頁（每頁 S 張，本頁 K 張）｜已標記訓練用 M 張」。換搜尋、篩選或每頁張數會回到第 1 頁；標記後留在目前這頁；頁碼超出範圍（例如篩選後變少）會自動夾回最後一頁；本頁有圖檔不見了會註明張數。測試 +3。實機（GUI）：58 筆紀錄，第 1/6 頁 10 張、最後一頁 8 張、上一頁／下一頁正確；每頁改 30 張變 2 頁；搜尋「test tags 1」變 24 張 1 頁。
- **修：Qwen 改寫太長就整批失敗（2026-10-23，使用者貼了批次的錯誤紀錄「zimage 是空的或太長（762 字元）」，4 張全失敗）**：`prompt_rewrite.parse_reply` 對超過 600 字元的 pony／zimage 一律拒絕，Qwen 偶爾寫長一點，整批就在準備階段全軍覆沒。改成 `shorten`：超過就從最後一個句號、逗號或分號（找不到就空白）處截短，只有空白才拒絕；較短的 prompt 一定安全，所以截短比拒絕合理。測試 +2。用同一類輸入（「xxx」、咖啡廳看書）實跑，回覆 159／312 字元，沒有超長。
- **兩張顯卡自動分工：Qwen 用 RTX 2070、圖片／影片用 RTX 5060 Ti（2026-10-23，使用者要求智能切換）**：`training/gpu_topology.py`（不 import gradio）用 nvidia-smi 偵測，預設把記憶體最大的卡給 ComfyUI、另一張夠放 Qwen（總量 ≥ 7.5 GB，啟動 pinned 伺服器時要有 7 GB 空位）的卡給 Qwen；只有一張卡、第二張太小、或被別的程式佔滿就退回原本的單卡行為（Qwen 用完卸載、生圖前先釋放 ComfyUI 模型）。可用環境變數 `IMAGE_GPU`／`LLM_GPU`（編號、UUID 或名稱片段）覆寫，`GPU_SPLIT=off` 整個關掉。用 UUID＋`CUDA_DEVICE_ORDER=PCI_BUS_ID` 釘卡，不靠驅動的排序。分卡時：ComfyUI 啟動時只看得到圖片卡（`start_server`）；Qwen 走專屬的 Ollama 伺服器（埠 21435、只看得到 2070，`h3_idea.start_own_ollama` 啟動並常駐，GUI 結束時才關），共用的 21434／11434 不會用到（它可能把模型載到圖片卡）；Qwen 的 `keep_alive` 改 10 分鐘（單卡仍是 0），所以第二則起不用重新載入；生圖前不再卸載 Ollama、聊天前不再釋放 ComfyUI 模型，聊天有自己的佇列（`llm`），可以和生圖同時進行；溫度、顯存、功率的取樣與開始門檻都改看圖片卡（`nvidia-smi -i`），狀態行多印 Qwen 卡。GUI 標題顯示目前分工。**實測發現的坑**：Ollama 0.40 預設還用 Vulkan 列舉顯卡，而 Vulkan 不理 `CUDA_VISIBLE_DEVICES`，圖片卡因為剩餘記憶體較多反而被選中（第一次實測 Qwen 載到 5060 Ti、2070 是 0 MiB），所以 pinned 伺服器要 `OLLAMA_VULKAN=0`。修正後：2070 用了 6.3 GB 放 Qwen、5060 Ti 的用量不變；暖機回覆 0.9 秒、56 tok/s（5060 Ti 上約 65）；生圖進行中（5060 Ti 99%）送出聊天，2.0 秒就回覆；第一次載入（檔案不在快取）曾要 81 秒，之後約 12 秒。測試 +21（`tests/test_gpu_topology.py`），`conftest.py` 加 autouse 讓整個測試套件固定 `GPU_SPLIT=off`、不碰 nvidia-smi。
- **Qwen 聊天等待時顯示「思考中」動畫（2026-10-22，使用者要求，參考其他聊天 AI 的做法）**：送出後先出現使用者的訊息，接著一則會動的泡泡「💭 Qwen 思考中...（N 秒）」，點的數量循環、秒數跳動，等回覆出來就被換掉；原本 10～20 秒（載入模型＋回答）畫面像沒反應。回覆工作放到背景執行緒，主迴圈每 0.45 秒更新泡泡；出錯或被擋時先把泡泡拿掉再顯示原因，避免它卡在畫面上。💭 泡泡不會被送給模型（`prompt_chat.clean_history`）。測試 +1。實機（GUI）：9 次取樣看到點數與秒數變化，回覆出現後沒有殘留泡泡。
- **Qwen 聊天被內容過濾擋下時，原因直接寫在對話裡（2026-10-22，使用者說「看不出來被擋下的原因」）**：之前擋下你的訊息只跳一個很快消失的提示，擋下 Qwen 的回覆則只換成一句沒有說原因的固定文字。現在兩種都用一則 ⛔ 開頭的對話泡泡說明：「你的訊息沒有送出：…（命中詞）」或「Qwen 的回覆含有被內容過濾擋下的字（命中詞），這則回覆已丟掉」。`prompt_chat.ChatBlocked` 帶著原因；⛔ 泡泡和它擋下的那句使用者訊息不會被送回給模型（`clean_history`）。測試 +2。實機（GUI）：送「幫我想一個幼齒的畫面」，對話裡出現 ⛔ 與命中詞「幼齒」。**目前工作目錄的 `content_gate.py` 只擋「jailbait」和「幼齒」兩個詞**（你本機縮減過，沒有提交），所以大多數內容不會被擋。
- **整合分頁內嵌 Qwen 聊天：先聊定 prompt 再填入，不用另外開 Open WebUI（2026-10-22，使用者要求）**：分頁最上面的「💬 先跟 Qwen 聊」摺疊區，用本機 qwen3.5:9b（Ollama，同 `h3_idea`／`prompt_rewrite` 的連線與自動啟動）聊想要的畫面或影片動作：它會追問（人物年齡、光線、構圖…），想好了把定稿放在 ```prompt（畫面，1～3 句中文）或 ```motion（影片動作）區塊；「填入 Prompt 欄」「填入影片情境」把**最後一個**對應區塊搬到生成用的欄位，之後照常走翻譯／Qwen 改寫、安全負面詞與 `content_gate`。`training/prompt_chat.py`（不 import gradio）：系統提示要求成人（early twenties 以上）、不寫未成年／制服／裸露／性內容、不寫真人；去審查版模型，所以使用者訊息送出前、回覆回來後各過一次 `content_gate`，被擋的回覆換成固定提示、不進對話；歷史只送最近 12 則、每則 1500 字內；每次回覆後立刻卸載（`keep_alive 0`），回覆前先請沒有排隊工作的 ComfyUI 釋放快取模型，所以每則多約 7～12 秒載入，聊天走同一個 `gpu` 佇列、不和生圖同時跑（生圖中送出的訊息會排到它後面）。測試 +9（`tests/test_prompt_chat.py`）。實機（GUI）：問「女生在咖啡廳窗邊看書」，Qwen 先追問年齡與光線；回答「二十三歲、柔和陰天光」並要定稿後，回了一段畫面敘述和一段影片動作，按兩個「填入」鈕分別進了 Prompt 欄與影片區的中文情境。送出時剛好有一個批次在跑，這則聊天等批次做完才回，符合上述佇列行為。
- **整合分頁加「🎬 用這張圖生成影片（本機 H3）」（2026-10-22，使用者要求整合分頁也要有本機生成影片）**：生成的圖（單張完成後自動，也可按「取用上面的圖當首幀」改選 Pony 底圖或 Z-Image 成品）放進首幀，確認框自動勾上（圖是本專案生成的，同「圖片→影片（本機）」分頁的「用這張當首幀」規則；失敗或還沒生圖時不動這一區）。下面的流程沿用同一組 handler：中文情境＋台詞 →「用 Qwen 寫描述」→ 描述／環境聲／靜止／seed →「生成影片（本機 H3）」，紀錄串流到頁面與終端機，影片自動加進導演台素材庫並更新執行指標。沒有複製 H3 邏輯：用的就是 `generate_h3_local_ui`與 `write_h3_description_ui`。`pz_base_out`／`pz_final_out` 改成 `type="filepath"` 讓影片區拿到檔案路徑。實機（GUI）：Pony 底圖生成後自動進首幀且確認框已勾；填「她笑著轉頭看向鏡頭／你終於來了」按「用 Qwen 寫描述」，約 12 秒得到英文描述（台詞原樣放進 `<d>[Chinese] 你終於來了</d>`），紀錄在影片區的執行過程。**影片本身這次沒有實機生成**（本機 H3 約 8～10 分鐘，ComfyUI 曾有一次凍結），按鈕接的是已驗證過的同一個 handler。
- **場景庫擴充：20 個新場景接進整合分頁，可和 prompt 結合、批次每個場景各生一次（2026-10-22，使用者要求）**：`training/scenes/extra_scenes.json` 新增 20 個日常場景（火車站月台、捷運車廂、夜市、便利商店、辦公室、圖書館、家中廚房、客廳沙發、陽台、山間步道、海邊步道、雨天街道、雪景街道、秋天公園、花田、遊樂園、水族館、美術館、餐廳晚餐、健身房；各有中文名、英文描述、光線，全是 safe 級、只描述地點不含人物）。放在獨立檔案是因為舊場景庫每個場景都要一張 GPU 渲染並提交的縮圖（測試強制），選單不需要圖；`list_scenes()` 與「🎯 圖片選擇生圖」完全不受影響。`scene_library.py` 新增 `load_extras`／`list_all`／`get_any`／`combine_scene`：英文 prompt 直接接上場景英文，中文 prompt 變成「…，場景：夜市（英文描述, 光線）」，讓 Qwen 或翻譯保留固定的場景與光線。整合分頁多一個「場景」下拉（單張），批次區多一個可多選的場景（每行 prompt × 每個場景，再乘張數，一批仍最多 24 張）；選到 suggestive 級場景而分級是 safe 會擋下。圖庫紀錄存的是結合後的 prompt。測試 +12（`tests/test_scene_library.py`）。實機（GUI）：35 個場景可選；「一位二十多歲的亞洲女性在微笑，半身照」× 夜市＋雪景街道，2 張都成功（各約 88 秒），Qwen 把場景寫進英文標籤（night market street, food stalls, warm string lights／snowy town street, cool soft winter light），圖也對得上場景。
- **「📚 圖庫（圖片＋prompt）」分頁：生成的圖自動記下 prompt，可挑圖微調或匯出成訓練資料夾（2026-10-22，使用者要求）**：「🧩 Pony × Z-Image 整合」的單張與批次每出一張，就寫一筆紀錄到 `outputs/gallery/records.json`（中文原句、Pony 標籤、Z-Image 句子、額外負面詞、seed、denoise、模型、分級、角色、是不是 Qwen 改寫、兩張圖的路徑；圖檔留在原處，紀錄只指向它）。圖庫分頁用 `gr.Gallery` 顯示（可搜尋 prompt／seed、只看已標記、切換顯示成品或 Pony 底圖），點一張圖就顯示它的 prompt 與設定；「載入到生成分頁」把原句、seed、denoise 填回去（Qwen 溫度 0，同 prompt 同 seed 可重現）；「⭐ 標記／取消標記」選訓練用；「匯出」把有 ★ 的圖複製成 kohya 格式`<重複次數>_<名稱>/<id>.png + <id>.txt`（說明文字可選 Pony 標籤／Z-Image 句子／中文原句，可加觸發詞，圖可選成品或底圖），另寫 `export.json`記來源與 seed；沒有可匯出的圖時不留空資料夾。「補進舊批次的圖」把先前批次的 `manifest.json` 補成紀錄（單張舊圖當時沒存 prompt，補不進來）。`training/gallery_log.py` 不 import gradio，測試 +13（`tests/test_gallery_log.py`）。實機（GUI）：補進舊批次 4 張、點圖顯示三種 prompt、標記、匯出 1 張（圖＋說明文字＋export.json 都對）；之後單張生成的新圖也自動進紀錄（中文原句、英文、seed 都在）。**沒有做訓練本身**，也沒有判斷圖片適不適合訓練。
- **整合分頁的生圖過程跟「圖片→影片（本機）」一樣顯示，終端機也看得到（2026-10-22，使用者要求）**：單張與批次都多了「執行過程」文字框（每一步有時間戳：Qwen 改寫與英文結果、① Pony 底圖／② Z-Image 重畫開始與完成、ComfyUI 階段與步數、每 10 秒一行 GPU 溫度／顯存／可用 RAM、批次每張的 seed、耗時、等降溫秒數）；同一份紀錄也印在跑 `start_gui.bat` 的終端機，ComfyUI 的步數用原地重畫的進度條（`階段 [████░░░░] 9/20 步 45%`，`pony_zimage_batch.format_bar`）。沿用 `_live`（工作放在背景執行緒、紀錄串流到頁面），`_live` 現在也把每行紀錄印到終端機，所以「圖片→影片（本機）」分頁同樣會印。`gen_pony_zimage` 新增 `log=` 參數回報階段。實測（GUI 單張、中文 prompt）：頁面 22 行紀錄、終端機同樣的步驟與進度條（Pony 第 1 段、放大、第 2 段、Z-Image 8 步），約 110 秒。
- **整合分頁加「批次比較」：多行 prompt × 每個 N 張，每張各自隨機 seed（2026-10-22，使用者要「用 worker 方式生多張、不同 worker 隨機 seed 來比較」）**：本機一張卡、`comfyui_client` 一次只送一張（鎖），所以「worker」做成分頁內排隊的工作，依序跑、做完一張就上結果牆（`gr.Gallery`，標題有 prompt 編號與 seed）。`training/pony_zimage_batch.py`：Prompt 欄一行一個（最多 10 行、每行 1～8 張、一批最多 24 張），每張用 `SystemRandom` 抽自己的 seed（0～2³¹−1、批內不重複）；每個不同的 prompt 只改寫一次，而且全部在第一張圖之前做完（Qwen 與 ComfyUI 不搶顯存；Qwen 溫度 0，同句同結果）。GPU 保護照 studio_api／concept_api：開跑前 `before_batch` 一次，每張前 `before_image` ＋ `wait_until_cool`（60°C）；單張失敗記下錯誤、其餘照跑；「停止批次」讓目前這張跑完再停。每批一個資料夾 `training/reference_candidates/ponyz_batch_<時間>/`，檔名 `p<行>_s<seed>`，`manifest.json` 每張完成就更新（中文 prompt、送出的英文、seed、denoise、兩張圖路徑、耗時、等降溫秒數、錯誤）。順手修一個 bug：`_show_usage_errors` 把串流（generator）handler 包成一般函式，Gradio 收到的是 generator 物件而報「didn't return enough output values」，現在 generator 會保持 generator。驗證：測試 +15（`tests/test_pony_zimage_batch.py`），`generate_pony_zimage`／批次 handler 加進 `GENERATION_HANDLERS`。實機（GUI、2 行 × 2 張）：4 張都成功，seed 各不相同，每個 prompt 只改寫一次，每張約 93 秒（第一張 119 秒含載入），第 2 到 4 張前的等降溫約 0.1 秒（GPU 49～53°C，本來就低於 60°C）。
- **新：「🧩 Pony × Z-Image 整合」分頁（2026-10-21，使用者要把 Realistic Pony 和 Z-Image 結合，由模型分工解決「長什麼樣／質感如何」）**：放在「⭐ 常用」，導演台之前。兩段式：Pony（`gen_custom` 的 HQ 路徑，可接 Anchor 鎖臉、骨架姿勢）出底圖，Z-Image Turbo 再用低 denoise（預設 0.2，滑桿 0.1～0.8；一度是 0.3，使用者看過結果後要求人臉特寫降到 0.2）重畫質感；實測同一 seed、臉部相似度（InsightFace，底圖=1）0.2→0.75、0.3→0.62～0.65、0.4→0.48、0.5→0.38，Z-Image 的臉看起來比 Pony 底圖老、皮膚較粗，換掉風格詞（拿掉 pores/film grain）幾乎沒有差別，所以主因是 Z-Image 本身；兩張都顯示方便對照，可勾「只出 Pony 底圖」先確認構圖。新增 `workflow_template_img2img_zimage.json`（LoadImage → 縮放到 16 的倍數 → Z-Image 的 VAE 編碼 → KSampler）、`comfyui_client.build_zimage_img2img_workflow`／`submit_img2img_refine_zimage`、`generate_character.gen_pony_zimage`。Z-Image 這段的 prompt 走同一個 `_build_prompt_and_negative`，年齡安全負面詞與 cfg 下限（1.5）照舊。驗證：測試 +9（`tests/test_pony_zimage.py`），節點圖契約與 `WORKFLOW_COMPARISON.md` 已補。**還沒實機跑過**：denoise 0.3／0.4／0.5 對臉部相似度（`face_similarity.py`）與質感的影響沒有數字，預設已改 0.3。底圖來自 Pony 系模型，授權不能商用，成品也不能直接商用。
- **整合分頁加「用 Qwen 改寫」勾選項（2026-10-21，**預設勾選**，取消勾選就用一般翻譯）**：`training/prompt_rewrite.py` 用本機 Ollama 的 qwen3.5:9b（同 `h3_idea`）把中文想法寫成兩份英文：給 Pony 的 booru 標籤、給 Z-Image 的自然語言句子；`gen_pony_zimage` 新增 `refine_prompt`，Z-Image 那段用它。品質標籤、年齡安全負面詞、cfg 下限、風格詞仍由 `_build_prompt_and_negative` 事後加，模型關不掉；這個是去審查版模型，所以想法送出前和兩份回覆回來後都過 `content_gate`，system prompt 要求成人（未指定年齡寫 early twenties）。`keep_alive 0` 用完即卸載，改寫前先請沒有排隊工作的 ComfyUI 釋放快取模型。測試 +10（`tests/test_prompt_rewrite.py`，不啟動 Ollama）。實測（3 場景×2 seed，同中文想法）：Qwen 在構圖與動作上較符合（全身照不會變特寫、「切菜」不會變吃飯、不誤譯），臉部相似度兩邊相近；Z-Image 讓臉變老在兩邊都有。Qwen 一度自己加 `realistic texture, high detail` 讓皮膚更粗，system prompt 已加禁寫質感詞；咖啡廳 seed 1234 重跑相似度 0.594→0.627、看圖較不疲憊（底圖也隨提示詞改變，不是嚴格對照）。耗時每組約 95 秒，改寫多 8～15 秒。
- **修：ComfyUI 起不來（`PermissionError: [Errno 13]`、`ComfyUI process exited early`）（2026-10-21，使用者貼了 GUI 的錯誤）**：GUI 生圖時 ComfyUI 一啟動就退出。原因：Windows 動態保留埠範圍把 **8139～8238（`netsh interface ipv4 show excludedportrange`）**整段保留，8188 落在裡面，連 8189、8190 都綁不起來；沒有任何程式占著它。10-04 也發生過（8181～8280），當時只能手動設 `COMFYUI_URL`。改成自動：`comfyui_client.default_comfyui_url()` 在沒設 `COMFYUI_URL` 時，依序探測 8188、18188、18288、28188，選第一個「已有 ComfyUI 在聽」或「可以綁」的埠（`probe_port`）；每個程序用同一個順序，所以 GUI 在 18188 開著 ComfyUI 時，之後的 CLI 會沿用而不是另選一個。不改系統設定（改保留範圍要系統管理員權限）。GUI 標題的埠號也改成讀這個值。驗證：測試 +6（`tests/test_comfyui_port.py`）；實際用 `start_server()` 啟動 ComfyUI，14 秒內在 18188 回應 HTTP 200，之後關掉。**要重啟 GUI 才會生效**（舊的 GUI 程序已載入 8188）。
- **輸出資料夾在外接硬碟上變慢的處理（2026-10-18，使用者問「輸出資料夾怎麼跑那麼久」）**：輸出位置設在 E 槽（USB 外接 HDD）。實測 E 槽寫 50 MB 0.55 秒（91 MB/s，D 槽 NVMe 0.09 秒）、小檔 3 ms、套用約 0.5 秒，資料夾內容少、列表與縮圖都是毫秒級，所以平常不慢；懷疑是硬碟休眠後第一次存取要等轉起來（數秒）。調整：套用「目前正在用的同一個資料夾」不再建立／刪除測試檔（`output_dir.set_dir`，只有換新資料夾才檢查）；頁面載入（F5）只讀設定檔、不再列輸出資料夾與指標檔，素材庫改成點開「導演台」分頁時才讀（`desk_tab.select`），執行指標靠生成後自動更新或按🔄。沒有重現幾十秒的延遲，所以硬碟休眠仍是推測；測試 +2。
- **分頁分類（2026-10-18，使用者要求）**：頂層改成兩個分類：「⭐ 常用」（圖片→影片（本機）、圖片選擇生圖、導演台）與「🧰 其他分類」（自訂生圖、AnimateDiff、SadTalker、SVD、批次 GIF、雲端影片、資源排程）。`gui.py` 把各分頁程式區塊整體右移一層放進兩個群組分頁，接線與參數不變；`test_gui_arity` 與建置通過，測試埠 7862 上兩層分頁都能切換。
- **分頁重排（2026-10-18，使用者要求）**：「🎬 圖片→影片（本機）」放最左邊、「🎯 圖片選擇生圖」第二，導演台拆成獨立的最後一個分頁「🎬 導演台」。實作是在 `gui.py` 把程式區塊依標記切開重排（導演台的版面與接線搬到最後）；圖片→影片分頁的「生成影片」完成後仍會自動更新素材庫與指標（`_h3_run.then`）。驗證：建置、ruff、`test_gui_arity` 通過，測試埠 7862 上分頁順序正確，導演台點素材能加進時間軸。
- **輸出位置可設定、有恢復預設（2026-10-18，使用者要求）**：圖片、影片、匯入、縮圖、成片原本寫死在 `outputs/h3_local`。新模組 `training/output_dir.py` 存設定（`training/settings/output_dir.json`，本來就在 `.gitignore`），`director` 與 `h3_local` 改成用到時才問資料夾（不再有 import 時算好的常數），分頁頂端「📁 輸出位置」有路徑欄、套用、↩ 恢復預設、📂 開啟。套用前會真的建立資料夾並寫一個暫存檔確認可寫，拒絕相對路徑、檔案、`models/` 與 `ComfyUI/models/`（模型檔是硬連結，不能混進輸出）；Gradio 只送出允許的資料夾，所以新資料夾會即時加進 `demo.allowed_paths`。一個工作開始時就固定資料夾，中途改設定不影響它。
- **執行指標折線圖（2026-10-18，使用者要求「執行過程畫成折線圖看圖分析」）**：`training/run_metrics.py` 取樣 GPU 溫度／使用率／功率、顯存、可用 RAM、分頁檔、ComfyUI 程序記憶體（nvidia-smi＋psutil），`h3_local.generate`／`generate_still` 每 5 秒記一筆、存 `.metrics.json`（失敗也存），GUI「📈 執行指標」畫純 SVG 折線（84°C 降頻線、顯存總量線）並寫出判斷：降頻、顯存幾乎滿、RAM 吃緊時的分頁檔、載入佔幾成（GPU 使用率第一次連兩筆 ≥50% 之前算載入）。測試中發現閒置時分頁檔殘留 1.3 GB 會被寫成「RAM 不夠」，現在要可用 RAM 也低於 4 GB 才警告；ComfyUI 的記憶體一開始讀到 0.0 GB，因為 venv 的 python.exe 是啟動器、跟真正的程序命令列相同，改成取符合者中最大的（實測 0.98 GB）。測試 +7（`tests/test_run_metrics.py`）。只在瀏覽器看過取樣 60 秒的待機紀錄與一次 3 秒就中止的真實紀錄，**還沒用完整的 H3 或圖片生成跑過**；圖是結束後才畫，不是即時。
- **導演台：匯入、範本、多軌，以及② 可直接用上傳的圖（2026-10-18，使用者要求）**：
  ① **修**：②上傳圖片後仍被要求先在①生圖——原因是①的「用這張當首幀」才會帶確認，自己上傳的圖會把勾選清掉。現在確認框就放在首幀圖正下方、上傳不再重設，錯誤訊息也講清楚「自己上傳的圖也可以用，只要是虛構成人角色或沒有人物的圖、不是真人照片」（仍然一定要使用者自己勾，程式不代勾）。
  ② **匯入**：素材庫多一個「匯入」分頁，拖檔案（影片／圖片／音訊）或貼路徑／資料夾，複製到 `outputs/h3_local/imports/`；圖片可當主軌一格（預設 3 秒）或疊圖，無聲影片補靜音（`director.import_media`／`as_item`）。
  ③ **範本**：4 個（社群短影音／約會合輯／App 宣傳／Vlog 日常），一次填轉場、字卡、配樂音量、底噪、AI 標示、文字軌。
  ④ **多軌**：V2 疊圖、T 文字、A2 音效三條外加既有主軌與配樂，每段有開始／結束秒；疊圖與文字用一次 overlay＋drawtext 的 pass（`enable='between(t,s,e)'`），音效用 adelay＋amix＋`volume=n`（內附 ffmpeg 4.2.2 的 amix 沒有 `normalize`，而且影像與音訊濾鏡不能放同一張圖，否則會 segfault）。
  ⑤ **測試時抓到並修的錯**：匯入的影片長度沒量，預估一律當 5.17 秒——3 秒的片段讓畫面預估 25.6 秒、實際成片 23.38 秒，差 2.2 秒；現在用 ffmpeg 量一次、以（路徑，修改時間）快取（`director.video_seconds`），修完預估 23.4、成片 23.38。屬性面板六個分頁在窄欄會把「字卡」「音樂」擠進「…」選單，縮小分頁間距後全部顯示。
  實測（瀏覽器，測試埠 7862）：加入 5 支（含匯入的無聲影片與圖片）、改轉場、前移後移、文字／疊圖／音效各加一段、文字結束秒小於開始秒時顯示中文錯誤、4 個範本逐一套用、輸出 23.38 秒 1080×1920 −14.0 LUFS、紀錄 29 行沒有 ✖；另用 Python 跑一次含配樂＋AI 標示＋三軌的成片，19.67 秒、−14.1 LUFS（配樂量到 −22.0 LUFS，增益 −17 dB），抽四格確認片頭字卡、字幕、疊圖與標示都在。測試 +7（`tests/test_director.py` 共 21 個）。**還沒做**：拖放排時間、拖動調整色塊長度、片段分割／裁切、上傳音檔當配樂的瀏覽器實測。
- **導演台改版（參考剪映／CapCut、Premiere Rush 的版面）**：可編輯表格改成「素材庫縮圖 → 深色播放器 → 屬性面板 → 時間軸縮圖卡」，轉場用下拉選單、排序用前移／後移、字卡配樂收進可收合區塊、一個大的輸出按鈕；時間軸狀態放在 `gr.State`，增刪移動與預估總長是 `director.timeline_*`／`timeline_seconds` 純函式（+3 測試，預估長度與實際輸出差 0.02 秒內），縮圖用 ffmpeg 取第 1 秒、快取在 `outputs/h3_local/thumbs/`；樣式只作用在導演台自己的 class（`DIRECTOR_CSS`，從 `launch(css=)` 帶入）。瀏覽器實測：加入 4 支、改轉場、後移、移除、加片尾都正常，頁面上按輸出得到 17.58 秒成片（畫面上預估 17.6 秒）。
- **即時執行紀錄＋③ 導演台**（使用者要求把過程放在網頁上，並在同一分頁剪接後製）：① ② ③ 下方各有「執行過程」框，handler 改成串流（`gui._live` 在背景執行緒跑、每秒把紀錄推到頁面，例外寫進紀錄並以原因顯示）；`h3_local.generate`／`generate_still` 加 `log`，每 10 秒一行 GPU 溫度／顯存／RAM。新模組 `training/director.py`：排順序、每個接點硬切或疊化、片頭／片尾字卡、配樂（4.2 相容的 amix＋volume=2，因為 `drama_compose.bgm_command` 的 `normalize=0` 在內附 ffmpeg 4.2.2 不存在）、環境底噪、AI 標示、每支 −23 LUFS、整支 −14 LUFS，重用 `activity_promo` 與 `drama_compose` 已測過的指令。實測：3 支片段＋片頭片尾＋配樂＋底噪 15 秒做完（19.5 秒、1080×1920、−13.9 LUFS）；經 GUI 的 4 支片段成片 24.25 秒、−14.0 LUFS，紀錄框更新 11 次；① 的 Z-Image 31 秒、每 10 秒一行狀態。測試 +12（`tests/test_director.py` 含真 ffmpeg 煙霧測試、`test_h3_local.py` 紀錄）。
- **修：從 `training/` 啟動 GUI 時，圖片生成成功卻在最後輸出失敗**（`InvalidPathError`：Gradio 不肯顯示工作目錄與暫存資料夾以外的檔案，而圖存在 `outputs/h3_local/`）。`demo.launch` 加 `allowed_paths`，只開放 `outputs/h3_local` 這一個資料夾。
- **可以有多個人（2026-10-17，使用者說「人物為何只有一個」）**：原本只有一人是因為促銷片「角色一人入鏡」的設計寫進了負面詞（solo 項）和描述寫手（"nobody else appears"），不是模型限制。
  圖片區塊加「畫面人數」（1／2／3～4 人）：2 人以上不加 solo 負面詞、描述前面補「Exactly two adult people…」，年齡安全負面詞與 cfg 下限照舊；`people` 也接受 "single"／"multi"。
  影片區塊加「一男一女」（女 S1、男 S2，可填男生的回答，台詞由程式放進 `<d>` 不改寫）與「畫面裡可以有其他成年人（只有主角說話）」。**兩個人都出聲的配音沒有驗證過。**
  實測：中文描述「一男一女兩位台灣年輕人在咖啡廳的窗邊桌子旁面對面聊天…」（seed 8301，2 人）→ 自動翻成英文 → 兩位成年人、沒有多餘的人。
  看圖前先發現翻譯把「女生／男生」翻成 girl／boy（會把臉往年輕拉），所以翻出來的英文一律改成 woman／man（`adultize`）；
  同時發現 `h3_colab` 的禁字表有 "schoolgirl" 沒有複數 "schoolgirls"（skill 的表沒動，`h3_local.screen` 補了複數）。
- **內容閘門（`training/content_gate.py`，另一個工作階段做的）**：使用者實測時有一段中文露骨描述通過了這個新分頁並生出圖（只靠負面詞擋不住正向描述）。現在 `h3_local`／`h3_idea` 在翻譯、模型、GPU 之前先用這個閘門拒絕露骨與未成年字眼（中英文），
  翻譯結果與 Uncensored Qwen 寫出來的句子也再檢查一次，沒有繞過參數；這是字詞表不是分類器，擋不住所有說法。
- 測試 +24（`tests/test_h3_local.py`、`tests/test_h3_idea.py`），`check.ps1` 3279 passed，另有 9 個 `tests/test_drama.py` 的 JV unit04 失敗，不是這次改的。

### 宣傳受眾研究與廣告主視覺目錄（還沒生圖，0 CU）

- **為什麼**：ai-companion 還沒有用戶資料，先前說的「18～34 歲」只是推測；要鎖定「AI 陪伴類 app 的使用者」來推廣，並生一批廣告主視覺讓使用者挑。
- **受眾**：`projects/activity_promo/AUDIENCE.md`，網路搜尋、逐條標一手／二手／推論／查不到。查得到的：Elon／YouGov 2026-05（美國成人 27% 有情感或社交用途、集中在 18～49 歲）、
  台灣 Instagram 以 25～34 歲最多；**查不到**台灣 AI 陪伴 app 的年齡分布、男女比例，也沒有 AI 陪伴 app 廣告的官方條文，所以男女角都做、投放時用數據判斷。PDF 報告加了第 7 節。
- **主視覺目錄**：`training/ad_keyvisuals.py`（check／export／import／measure／picks）。7 個 21 歲以上的角色（欣怡、若曦、雨晴、思穎、泰宇、賢哲、駿祺）× 16 個約會情境 × 2 個取景 = 224，
  6 個優先情境每角色多 2 張 = 84，合計 308 張；不用小美 19、宛伶 18、旻俊 18、峻浩 20。把前幾輪的教訓寫成預設（電影不拍銀幕、演唱會與夜市不寫人群、自拍手臂與露肩的負面詞、不可讀文字）。
  `index.html` 可篩選、點圖勾選、複製 JSON；選圖是使用者的決定，`picks` 只歸檔。
- 測試 +19（`tests/test_ad_keyvisuals.py`），`check.ps1` 3161 passed。
- **試跑 28 張**（L4，7 角色 × 下廚／看夜景／貓咪咖啡廳／野餐）：**0.33 CU**、session 903 秒；全部偵測得到臉、沒有第二張臉、估計年齡沒有低於 20。看圖發現三件事，修正後才跑全量：
  思穎（28 歲）四張都像 40～50 歲（InsightFace 平均 41.8，其他角色 23～26），原因是 `generate_character.CHARACTERS` 的外觀寫了 "mature adult features"，改成七個角色同樣的年輕措辭；
  野餐女角抱膝時裙子往上縮，改穿長褲；多數臉沒表情，兩種取景都加 "soft warm smile"。使用者選擇試跑那 28 張不重做，直接把修正套到全量，所以那 28 張是舊措辭。
- **全量 280 張**（A100，持久儲存，Drive 同意頁點完才送 consent-done）：**2.64 CU**（預估 2.9）、session 1,970 秒、每張約 6 秒、0 失敗，餘額 196.13 → 193.49，帳號沒有殘留 runtime。
  308 張全部匯入；沒有臉偵測失敗、沒有第二張臉、沒有估計年齡低於 20（最低 21），41 張估計 33 以上（最高 58，是旅行的草帽陰影）。同一角色跨情境相似度 0.43～0.54，不是同一張臉。
- **看圖發現的問題**（約 0.2 CU 可補生）：旅行的男角 6 張有自拍手臂（坐姿讓「自拍手臂」負面詞失效）；演唱會、遊樂園背景有糊掉的人群；展覽 2 張有第二隻手；試跑的思穎 4 張偏老。咖啡、貓咪咖啡廳、下廚、遊戲、電影、水族館整體乾淨。


## 2026-10-09

### 素材庫 `training/asset_library.py`：212 張人物與場景素材，3.04 CU

- **為什麼**：要一批男女老少、不同年代、不同服裝的人物圖和場景圖（定裝照和場景內畫面兩種都要），並看 Z-Image 在 Colab 上一次生很多張的成本。
- **做法**：64 個成年人物（2 性別 × 4 年齡層 × 4 年代 × 2，分到東亞、東南亞、南亞、中東北非、撒哈拉以南非洲、歐洲、拉丁美洲）× 定裝照和場景內各一張，
  加 4 個年代 × 21 個空景，共 212 張 720×1280。`check` 寫 `projects/asset_library/CATALOG.md`、`export` 寫 skill 的 manifest、`import` 歸檔並產生
  `index.html`、`measure` 用 InsightFace（CPU）量年齡層、定裝照對場景內的相似度、空景有沒有臉。服裝 53 種不重複；安全路徑照舊（年齡安全負面詞、
  cfg 1.5），測試釘住每筆都能通過 skill 的 `build_job`、沒有未成年字眼、沒有品牌或可讀文字。
- **實測**（L4／A100，`ZIMG_MODEL_SOURCE=download`）：試跑 16 張 0.18 CU、年齡驗證 8 張 0.19、**全量 196 張（A100）2.19 CU、1549 秒**、補生 20／7／5 張
  0.21／0.16／0.11；餘額 199.50 → 196.46（合計 3.04 CU）。全量那次 Drive 同意晚了，是臨時儲存（重裝套件，圖不受影響）。
- **發現**：(1) 年齡措辭：「late thirties／mature adult face」被畫成 55～65 歲、五六十歲被畫成 65～75 歲，改成「mid-thirties, fresh smooth complexion」
  和「early fifties」後三四十歲對了、五六十歲男性對了、女性還略偏老；估計年齡由小到大：女 26／38／58／76、男 30／46／68／75。
  (2) 定裝照和場景內同一人的相似度平均 0.55（64 對，最低 0.21）。(3) **空景用臉部偵測複查不夠**：偵測只抓到 4 張，看圖總覽有約 12 張有人、手、腳，
  其中一張是一群只穿內褲的人，還有 NOEW／NSSW／TEVY／TELEPHONE 等文字。加負面詞（nude、legs、feet、hand、letters…）補生後一半修好；
  地鐵、網咖、露天電影院、電話亭、洞穴蘑菇林這類本身暗示「有人」或「有標誌」的場所加負面詞也擋不住，要換場所（換了 4 個成功）。
  (4) 端莊：肯特布洋裝無肩帶、披肩露半邊胸、1970 年代西裝開領露胸，改寫後修好。
- **還沒做**：最後 1 張空景（未來洞穴蘑菇林，有兩個人）待換場所。
- **測試**：+21 個測試函式（張數與分布、年齡與地區、服裝隨年代、無未成年字眼、無品牌文字、空景無人、每筆能通過 `build_job`、試跑／驗證／補生三組 id 與 seed、
  匯入與索引、量測）。

## 2026-10-08

### Z-Image Colab skill：一個 job 出 N 張、`bench.py`、風格與人物寫法；A100 與 L4 實測

- **為什麼**：使用者要在 Colab 上用 Z-Image 生更像真人的首幀，並量出「一次幾張、哪種 GPU 最省」。原本一個 job 只出一張（`BATCH_SIZE = 1`）。
- **做法**：`build_zimage_txt2img_workflow(batch_size=…)`（預設 1，本機不變）；skill 的 `build_job`／`submit.py --batch-size`／manifest `batch_size`、`tag`
  （上限 `limits.max_batch_size` 8）；worker 逐張存檔、逐張驗證，張數不符 `INVALID_OUTPUT`，graph 與 job 的 batch_size 不一致拒絕；controller 下載
  `result_02.png`… 並記 `outputs`。`scripts/bench.py` 的 `plan`／`report`／`faces`。`concept_colab.py export --style`（`visual_bible.json` 的
  `style_variants`：documentary、phone）與 `--identity`（`identity_variants.v1`）。
- **實測 A100**（36 個 job、51 張，692 秒，**0.98 CU**，費率 5.3 CU/小時而非 H3 的 6.77）：每張 5.4 秒（批次 1）、4.7（2）、4.5（4）、4.3（8，VRAM 39.0 GB
  共 40 GB）；固定成本約 0.54 CU，邊際約 0.0087 CU/張；模型直接下載 92～97 秒（Drive 複製 606 秒）。一次多張只快 16～21%。**A100 對 L4**：每張 CU 差不多，
  200 張以內 L4 較省（固定成本 0.2），A100 快 3～4 倍。
- **第二輪：年齡與一致性**（A100，52 張，1.15 CU）：「aged 23」寫法生出 30～45 歲的臉（估計 30.5）；「young adult in her early twenties, youthful fresh face」
  到 24.2（23–25），六個鏡頭相似度 0.51（最低 0.46）；固定五官、固定 seed 沒有明顯加分；documentary 風格更老、相似度更低。採用 v1＋bible，並加
  `outstretched arm, selfie` 負面詞。
- **四支新故事生圖**（L4，48 張，**0.46 CU**，1237 秒）：估計年齡 27～32、相似度 0.39～0.49（日本旅行最低 0.21），不如貓咖那一輪；問題：看電影的銀幕入鏡、
  首爾夜景出現像首爾塔的高塔、巴黎野餐躺姿構圖怪。
- **測試**：+23 個測試函式（batch 上下限與 graph、逐張驗證與張數不符、舊 job 相容、controller 下載整批、bench 矩陣與報告算式、style／identity 只換風格文字且保留安全詞）。

## 2026-10-05

### 活動宣傳短片管線（`training/activity_promo.py`）：9 支故事、5 支成片，H3 17.02 CU

- **為什麼**：把 ai-companion 的約會情境做成 30 秒社群廣告：第一人稱、只有角色（若曦）入鏡、她用中文說 app 裡的原句。首幀由使用者在 ChatGPT 生成（`adopt-stills` 登記、
  審核由人決定），H3 變 5 秒帶聲音的影片，`cut` 剪成約 32 秒（逐鏡頭疊化或硬切、−48 LUFS 環境底噪、−14 LUFS、結尾字卡）。
- **做法**：`projects/activity_promo/`（`visual_bible.json`、9 支 `story.json`、`STORYBOARDS.md`＝16 個情境 × 6 鏡頭、每支 `GPT_PROMPTS_<id>.md`），
  `activity_promo.py` 的 `check`／`manifest`／`cut`／`boundaries`／`gpt-prompts`／`adopt-stills`；`continuity_check` 讓連貫規則（時間只往後、道具不中斷、
  地標在右邊）由測試守著；`concept_stills.validate_story` 認 `scene_count`。
- **H3 實測**（`output/h3_jobs.jsonl`，餘額 51.43 → 34.41）：遊樂園 2.60＋1.11＋2.51、咖啡 1.12＋1.82、下廚＋咖啡鏡頭 1 重做 3.05、貓咖 2.34、娃娃機＋貓咖鏡頭 3 補跑 2.47，
  合計 **17.02 CU**；實測費率 6.77 CU/小時，比估算常數 5.2 高約三成，一個 session 的 6～7 支 5 秒片段約 2.3～3 CU。成片：遊樂園、下廚、咖啡、娃娃機、貓咖。
- **發現**：(1) H3 會讓人物在 5 秒裡走開或轉身，下一鏡的首幀又是正面：姿勢差大的接點用硬切，站著不動的鏡頭加 `static-subject`。(2) 貓只能趴著或睡著；
  夾娃娃的娃娃「掉進娃娃堆」會被換成別的娃娃。(3) **我的失誤**：兩支故事共用批次 id `v1`，下廚的 `--dry-run` 刪掉咖啡正在跑的 `output/.work/v1-sc04..06`，
  3 支上傳失敗（1.12 CU 只有 2 支可用）；現在批次 id 必須帶故事名（程式拒絕、測試釘住）。(4) Drive 同意頁沒點到時程式不等，改臨時儲存並重抓約 40 GB 模型。
  (5) 成片不含字幕、AI 標示、選項按鈕（使用者決定）；MiniMax H3 授權要求公開發布時標示機器生成，要在平台的 AI 內容開關和貼文文字標示。
- **測試**：`tests/test_activity_promo.py` 47 個測試函式（連貫規則、剪輯用真的 ffmpeg 驗證疊化與底噪音量、重複圖攔截、批次 id 規則、逐接點轉場）。
- **PDF 報告**：`outputs/reports/活動宣傳短片_分鏡與運算單元彙整_2026-10.pdf`（不在 git 裡）。

## 2026-10-06

### Open WebUI 一鍵啟動（`start_concept_webui.bat`）

- **為什麼**：每次都要手動開 Docker、容器、工具伺服器，而且上個 session 結束時背景啟動的工具伺服器會被一起停掉。
- **做法**：`training/start_concept_webui.ps1`（Docker → open-webui 容器 → 背景獨立的 concept_api → 容器連線檢查 → Ollama → 瀏覽器）
  與 `stop_concept_webui.ps1`（有工作沒做完就拒絕）；不碰 ComfyUI 與顯示卡。Open WebUI 的工具註冊存在容器 volume，只需註冊一次。
- **實測**：關閉再啟動都通過，容器連得到工具伺服器（200）。**發現**：Windows 目前保留了 11362–11461，Ollama 的 11434 在裡面，
  `ollama serve` 綁不上（和 ComfyUI 的 8188 同一類問題）。**處理**：腳本改成固定把 Ollama 開在 21434（行程內設 `OLLAMA_HOST`，
  不動系統環境變數），工具伺服器的 `OLLAMA_URL` 跟著指過去；`OLLAMA_MODELS` 指向的 `D:\AI\Models\Ollama` 是空的，
  `qwen3.5:9b` 在 `D:\Ollama\Models`，腳本自動挑有模型的資料夾。實測 qwen3.5:9b 列得出來、容器連得到 Ollama；
  Open WebUI 的 Ollama 連線 URL 要由管理員改一次，尚未改。

### Z-Image Colab skill 加「模型直接下載」選項（`models.source`／`ZIMG_MODEL_SOURCE`；離線完成，未實機）

- **為什麼**：驗收 B 量到從 Drive 複製模型 606 秒、直接下載 92 秒（慢 6.6 倍），多花 10 分鐘與約 67% 的 CU。H3 skill 已經有
  同樣的選項，這個 skill 沒有。
- **做法**：`models.source` 是 `drive`（預設，行為不變）或 `download`。`download` 時 worker 對所有模型都從釘選 revision 下載並驗
  sha256；ComfyUI 與套件仍從 Drive 解壓。**Drive 已有的模型不會再上傳**（上傳只給 Drive 缺的），所以 Drive 的檔案和 manifest
  不被動到。環境變數 `ZIMG_MODEL_SOURCE`，設定值檢查只允許這兩個。
- **測試**：+3（下載且不重傳、Drive 缺的檔仍會存回去、設定值與環境變數）。
- **還沒驗證**：實機跑一次，確認第二個 session 的 MODELS 階段回到約 90 秒。

### Z-Image Colab worker 第二個 session（驗收 B）：不重抓是真的，但從 Drive 取模型慢 6.6 倍

- **做了什麼**：用 Colab 補故事 4 的 Scene 2、5、6 的第二張（3 張，故事 4 本機生的第一張不動）；這是同一個 skill 的第二個 session。
- **結果**：3 個 job 都完成；`setup_actions` 是 comfyui／deps `extracted`、模型 `staged`，沒有 HF 下載、沒有 pip install。
- **數字**：MODELS 階段 **606.6 秒**（第一個 session 直接下載是 92.4 秒）；到 READY 約 14 分（第一次約 4 分 20 秒）；
  每張仍是 18 秒（第一張含暖機 66 秒）；整個 session 1,098.8 秒；**0.40 CU**（34.17 → 33.77，預估 0.47）；
  閒置關機正常，帳號上沒有殘留 runtime。
- **意義**：「不重裝、不重抓」成立，但時間上是負的：多 10 分鐘、CU 多約 67%。和 H3 的結論一致（Drive 複製比下載慢）。
  H3 skill 因此加了 `drive.model_source: download`，這個 skill **還沒有**，是下一個可以做的改動。

### Z-Image Colab worker 第一次實機跑通：故事 5 的 7 張，0.24 CU（驗收 A、C、D 通過，B 未做）

- **為什麼**：使用者要避開本機顯示卡的高溫，直接用 Colab 生圖。新增 `training/concept_colab.py`（把概念片的 prompt、seed、尺寸與
  安全負面詞原樣交給 z-image-colab 的佇列，跑完把 PNG 與記錄放回 `images/scene_NN/`）；測試比對了 Colab skill 組出來的 prompt 與
  負面詞和本機的完全一致（35 個 Scene）。
- **結果**：8 個 job（故事 5 的 7 張＋10-02 排的馬克杯測試）全部 COMPLETED，同一個 L4 session。
- **數字**：首次安裝（ComfyUI、套件、約 20 GB 模型存進 Drive）從啟動到 READY 約 4 分 20 秒；每張 720×1280 **18 秒**
  （本機約 100–140 秒，加上降溫等待更久）；VRAM 峰值 20.4–22.3 GB（L4 共 22.5 GB）；整個 session 649 秒；
  **CU 34.41 → 34.17，用掉 0.24**；結束原因 `worker_idle_timeout`，之後帳號上沒有殘留 runtime。
- **沒驗證的**：第二個 session 從 Drive 複製、不重抓（驗收 B），以及 H3 經驗（Drive 複製比下載慢）是否也適用這裡。
- **要知道的**：Colab 的官方 bf16 權重與本機量化版不同，同一個 seed 出不同的圖，每張圖的記錄標了 `backend`。

## 2026-10-04

### 故事 4《這次，我不救你》第一批（每個 Scene 一張）：第一次實測「每張先降溫」與卡死自動重啟

- **結果**：7 張完成，11:39–12:19 共 40 分鐘（預估 40 分鐘），全部在待審核。經工具伺服器 API 排入，沒有人盯著跑完。
- **溫度**（`outputs/thermal/images-20261004-113903-0a5825.csv`，474 筆樣本，功耗上限 185 W）：最高 83°C、平均 69.8°C、
  在 83°C 以上共 35 秒、等降溫共 525 秒。每張開始時的溫度是 49、59、60、60、60、60、60°C（第一張是冷機，後面都是閘門的 60°C），
  **單張內部仍然升到 82–83°C**（第 1 張 74°C）。也就是閘門做到的是「不連續待在降頻點」，壓不住一張圖裡面的峰值，
  跟我們預期的一樣。
- **卡死**：第 7 張（scene_07）卡住 831 秒，工作自己重啟了它開的 ComfyUI（`comfyui_restarts: 1`）後 99 秒完成。
  這是自動重啟第一次在真的卡死時被用到，**有效**（之前只有離線測試）。另外第 4 張花了 413 秒（單張異常，和故事 1、3 的 308、328 秒同類）。
- **逐張秒數**：95、102、108、413、114、110、102（扣掉卡死那次的重做，其餘約 100–115 秒，比故事 3 後段穩定）。
- **每張的降溫等待**：平均約 75 秒（525 秒 ÷ 7），比預估的 200 秒短很多，因為 60°C 的門檻下，降溫通常在 1 分鐘多內就到。
  工具伺服器的預估仍用 200 秒，偏保守。
- **內容觀察**（只描述；縮圖看不清的細節沒有判斷）：Scene 1 雨夜街道、男主跪著抱女主，符合；Scene 2 男主是**躺在床上**、手按胸口，
  不是劇本的「突然坐起」；Scene 5 的牆上時鐘看不出 21:29；Scene 6 女主**人在房間裡**面對男主，劇本是她只出現在手機照片裡；
  Scene 7 手機畫面裡有女主、她身後的男人，下方還有第三個人，意思不清楚。

### 生圖改成「每張開始前先等顯示卡降溫」，並留下溫度曲線（離線完成，尚未實測）

- **為什麼**：使用者的優先順序是顯示卡的壽命，不是速度（「時間長沒關係，要讓顯示卡可以用更久」）。連續跑的批次從第 3 張起
  就停在 83–84°C（硬體降頻點）；而且這張卡升溫很快，故事 3 的記錄是從 53°C 開始、生一張（約 100 秒）就到 80°C，
  所以光靠「一批幾張」壓不住溫度。
- **做法**：
  - `gpu_guard.wait_until_cool`：每張圖開始前，GPU 要降到 `GPU_IMAGE_START_MAX_C`（預設 60°C）以下才開始；等超過 20 分鐘
    還降不下來就停掉這批並說明原因（有別的程式在用，或散熱有問題）。CLI 用 `generate --start-temp N` 調整，0 = 不等。
  - `gpu_guard.ThermalLog`：生圖期間每 5 秒記一次溫度與 VRAM，寫到 `outputs/thermal/*.csv`，檔頭記當時的功耗上限，
    每張圖開始時加一筆標記。批次結束印出最高溫、平均溫、在 83°C 以上的秒數、等降溫的總秒數。
  - CLI 的 `generate` 現在也會先請 Ollama 卸載聊天模型（之前只有工具伺服器會）。
  - 工具伺服器的預估時間加上每張約 200 秒的降溫等待（這是估計值，還沒量過）。
- **這個做法管不到的**：一張圖內部的峰值（約 80°C）。能壓低峰值的只有降低功耗上限（`nvidia-smi -pl`，需要系統管理員，
  重開機後還原）；目前是 185 W，這是使用者的設定，程式不會去改，只會把當下的值記進溫度記錄。
- **要誠實說的取捨**：每張都等降溫，顯示卡會在約 60°C 和約 80°C 之間反覆升降；待在降頻點的時間會趨近於零，但溫度循環的
  次數變多。哪一種對壽命比較好我沒有這張卡的資料，降低功耗上限則兩者都改善。
- **測試**：+4（等降溫與逾時、溫度摘要、溫度記錄檔、預估含等待）。整套通過。**還沒有實際跑過加了這個規則的批次**，
  7 張大約要多久、峰值多少都還沒有數字。

### 概念片的圖片與短片分開放：每個故事 `images/` 與 `videos/`

- **為什麼**：使用者要把 Z-Image 的圖和 Scene 的短片分開。原本圖在 `story_*/scene_NN/`，短片攤平堆在 `output/story01/`
  （片段、記錄、最後一格、成片混在一起），Scene 1 的那支還在 `output/` 最上層，兩邊結構不一致。
- **新結構**（使用者選的）：`story_*/images/scene_NN/`（候選圖＋metadata＋節點圖＋`review.json`＋`master.png`，記錄跟著圖）、
  `story_*/videos/scene_NN/clip_vN.mp4`、`story_*/videos/cut/<故事>_cut_vN.mp4`、`story_*/videos/_batches/`（送給 H3 的清單）。
- **程式**：`Story.scene_dir` 指到 `images/`，新增 `clip_dir`／`cut_dir`；`concept_api` 的短片與成片用 `next_version`
  取下一個版本號，**不覆蓋舊檔**；`.gitignore` 加上專案資料夾裡的 `*.mp4`。
- **搬動**：三個故事 35 個 Scene 資料夾搬進 `images/`；故事 1 的 9 支片段改名成 `clip_v1`／`clip_v2`（Scene 5、7 有兩版），
  兩支成片改名成 `_cut_v1`／`_cut_v2`，`clips.json` 指到新位置。刪掉兩個我自己做的重複檔（Scene 1 片段的複本，比對過內容相同；
  剪接測試輸出）。`clip_vN.job.json` 是 H3 當時的記錄，裡面的 `output` 欄位仍是舊路徑，沒有改寫。
- **驗證**：審核頁 43 張圖都連得到，`clips.json` 的 7 支都存在；+1 個測試（圖與短片分開、重做是新版本）。

### 生圖改成「每個 Scene 先一張」，看過再補第二張

- **為什麼**：三個故事的逐張秒數顯示，顯示卡大約第 3 張之後就在 83–84°C，之後每張慢約 30 秒
  （故事 1：103、100、122 → 約 130–141；故事 2：103、100、118 → 約 130–140；故事 3：一路 134 → 201）。
  停下來等降溫（80°C → 55°C 約 5 分鐘）只換到接下來 2–3 張各快 30 秒，划不來；真正省時間的是少生，而且舊的順序
  （1A、1B、2A、2B…）在批次中途死掉時，後面的 Scene 一張都沒有。
- **做法**：
  - `concept_stills.pending` 的順序改成候選優先：所有 Scene 的 A，再所有 Scene 的 B。
  - CLI `generate --candidates` 的預設從 `A,B` 改成 `A`；工具伺服器的 `generate_candidates` 改用 `candidates: [1]`
    （取代 `extra_candidates`），預設一批 7 張。
  - 只有一張候選的 Scene 就進入待審核（之前要 A、B 都有）。
  - 已核准的 Scene 不再補候選，也不會被重新打開成待審核。
- **預估**（沒有實際跑過 7＋7 這個切法）：14 張一批約 31–33 分鐘；7＋7 中間停 5 分鐘約 34–35 分鐘，多 2–3 分鐘換到
  中途可以看圖、可以少生。
- **不確定**：故事 3 的「愈跑愈慢」在故事 1、2 沒有出現，重啟 ComfyUI 後回到 101 秒；分不出是溫度還是 ComfyUI 跑久了。
- **測試**：+3（順序、一張就能審、已核准不再補），既有測試改成明確要求兩張候選。

### 故事 3 候選圖（14 張，透過工具伺服器的 API 生成）：三次卡死、埠被保留、狀態沒更新

- **結果**：14 張完成，每張 101–327 秒、平均 175 秒（故事 1：141、故事 2：131），逐張時間隨批次拉長
  （105→134→150→154→162→170→182→201，之後重啟的程序又從 101 開始）。這次是透過 `concept_api.py` 的 HTTP API 排入，
  不是從 Open WebUI 聊天（Docker 重開機後沒起來，工具也還沒註冊）。
- **卡死**：取樣停在 0/8「Model Initializing」，VRAM 釘在 7.7–7.8 GB、共享 GPU 記憶體 6 GB、ComfyUI 的 HTTP 不回應。
  這次批次內發生 2 次（第 10 張、之後重啟的程序的第 2 張），加上昨天的第一次嘗試共 3 次。聊天模型不是原因（每次 Ollama 都沒載入
  模型），確切原因不明；只有重啟 ComfyUI 能解。
  - 對策：`concept_api` 的生圖工作把單張逾時從 20 分鐘降到 600 秒（正常 100–330 秒），逾時或 ComfyUI 無回應就重啟
    **這個工作自己啟動的** ComfyUI（最多 3 次，不碰別人開的），已完成的圖不重做。+2 個測試。
- **埠**：重開機後 Windows 保留了 8181–8280，ComfyUI 的 8188 綁不上（`PermissionError`，工作乾淨失敗、沒花任何東西）。
  `comfyui_client.start_server` 現在聽 `COMFYUI_URL` 的埠；這次用 `COMFYUI_URL=http://127.0.0.1:9188`。
  `stop_comfyui.ps1` 仍然寫死 8188，尚未改。
- **Bug 修正**：`concept_stills.generate` 只在整個呼叫正常結束時才把 Scene 交給審核，中途死掉的批次留下完成的圖卻停在
  `NO_CANDIDATES`。改成在 `finally` 依硬碟上的圖標記，並提供 `mark_ready_scenes`。+1 個測試。

## 2026-10-03

### 短劇概念片流程可以從 Open WebUI 操作（工具伺服器 `training/concept_api.py`；離線測試完成，聊天端尚未實機驗收）

- **為什麼**：使用者要在本機的 Open WebUI（0.11.4，Docker，聊天模型是主機 Ollama 的 `qwen3.5:9b`）裡直接做完全流程：
  候選圖 → 審核 → H3 影片 → 成片。之前只能由 Claude Code 在終端機操作。
- **做法**：FastAPI 的 OpenAPI 工具伺服器（`127.0.0.1:7863`），11 個工具：`list_stories`、`list_scenes`、
  `generate_candidates`、`review_scene`、`set_video_prompt`、`make_videos`、`make_cut`、`get_job`、`list_jobs`、
  `cancel_job`、`consent_done`；`/files/...` 只讀地提供專案圖片與 `output/story*/` 的影片給聊天顯示。
  長工作都是排入佇列的 job（`outputs/concept_jobs/`），一次只跑一個，重啟後不自動重跑。
- **沒有放寬的規則**：
  - 動 GPU 或花 CU 的兩個工具不帶 `confirm=true` 只回預估。
  - H3 只接受 `APPROVED` 的 Scene（首幀 `master.png`），prompt 過濾仍是 `run.py` 的，模型固定用下載，每個 session 最多 4 支。
  - 審核只記錄使用者的決定，`review.json` 記 `decided_via: open-webui`。**伺服器驗不了是誰決定的**，這點寫在文件裡。
- **故事 3 這次 0 張的原因與對策**：第一張卡在 0/8「Model Initializing」到 1200 秒逾時，是已知的 VRAM 溢出症狀。
  事後 Ollama 沒有載入模型，所以**不能證明**是聊天模型造成的；但聊天模型與 ComfyUI 共用 8 GB 是確定的風險。
  新增 `training/gpu_guard.py`：整批開始前與每張圖之前請 Ollama 卸載模型（`keep_alive: 0`）並等到 `/api/ps` 清空；
  開始前另外等 VRAM ≤ 2.5 GB、溫度低於批次門檻（55°C）。等不到就讓那個工作失敗並說明原因，不硬跑。
  溫度門檻只在整批開始前檢查：批次中顯示卡長時間在 83–84°C，每張都等降到 55°C 會讓 30 分鐘的批次變成數小時。
- **順手收進程式的兩件事**：
  - `training/concept_cut.py`：把《23:47》手動做的剪接做法變成函式。用同一批片段重跑，成片 −14.2 LUFS，與手動版一致
    （各段 −20.1／−14.6／−17.7／−15.2／−24.2／−10.7／−35.2 LUFS，混音 −24.1）。
  - `story.json` 的 Scene 多一個選填的 `video` 區塊（H3 鏡頭描述、音效、長度、鏡頭限制、是否只有環境聲）；
    故事 1 放進這次實際用過的描述（Scene 5、7 是修正版）。`concept_stills.pending()` 從 `generate` 抽出來給預估用。
- **實測**：伺服器啟動後 `openapi.json` 有 11 個工具；從 Open WebUI 容器 `curl http://host.docker.internal:7863/stories`
  回 200；圖片路由回 `image/png`。
- **測試**：`tests/test_concept_api.py` 27 個（確認閘門、H3 規則、4＋3 分批、檔案路由不出界、重啟不重跑、GPU 守門、剪接指令）。
- **還沒做**：在 Open WebUI 註冊工具要用管理員帳號，由使用者操作（步驟在 `projects/ai_short_drama/OPEN_WEBUI.md`）；
  9B 模型呼叫這 11 個工具的成功率、從聊天觸發的生圖與 H3 都還沒實機跑過。0.11.4 的選單名稱沒有在畫面上核對。

### H3：`colab exec` 一印出 `Connection was lost` 就直接結束並關機

- **為什麼**：《23:47》Scene 2–7 那批在第 4 支做完後掉線，程式看到 `RuntimeError: Connection was lost.` 之後仍空等滿 900 秒
  靜默限制才判 `TIMEOUT`，多花約 1.7 CU，而且那 15 分鐘什麼也沒做；10-01 那次更是白白空轉一小時、6.6 CU。
- **做法**：`run_streaming` 在有靜默限制的呼叫（也就是長的 `exec`）上，一看到 `CONNECTION_LOST_MARKERS`（目前只有
  `Connection was lost`）就拋 `ColabTimeout`，沿用原本的逾時處理：該支 `TIMEOUT`、session 關掉、批次的下一支用新 session。
  那一行照樣寫進記錄。沒有靜默限制的短呼叫（upload、usage）不受影響，印出同樣字樣也不會被切掉。
- **沒變**：沒印任何東西的卡死仍然是 900 秒靜默限制；掉線的那支不會自動重試。
- **測試**：+2（遇到該行 10 秒內結束且行有被記錄；沒有靜默限制時忽略）。這是離線測試，沒有在真的掉線時驗證過。
- 順手：`ruff format` 把另一個工作階段尚未 commit 的 `tests/test_job_webhook.py` 排版了一次（只有格式，20 個測試仍通過）。

### 《23:47》Scene 2–7 的 H3 影片，以及「從 Drive 複製比下載慢」→ 新增 `drive.model_source`

- **第一批**（Scene 2–7、候選 B、各 8 秒、Scene 2/4/6 帶中文台詞，一個 manifest）：5 支完成、Scene 6 `TIMEOUT`。
  Scene 5 做完後 `colab exec` 回 `Connection was lost`（10-01 那種失敗），等滿 900 秒才判逾時並關掉 session（約 1.7 CU），
  再自動開第二個 session 做 Scene 7。整批 59.12 → 52.58 = **6.54 CU**（預估 3–4）。同 session 內每支推論約 315 秒、
  約 0.56 CU、VRAM 峰值 47,690 MiB。
- **Drive 路線第二個 session 的實測（之前欠的數字）**：五個模型全是 `staged`，但**從 Drive 複製花了 535.5 秒和 371.3 秒**，
  10-03 第一次直接下載是 171.9 秒。也就是說把模型放 Drive 在時間與 CU 上不划算，好處只剩不依賴 HuggingFace。
  第二個 session 的 Drive 同意沒有人按，90 秒後自動繼續，掛載仍然成功（同一天稍早按過）。
- **所以加了 `drive.model_source`**（`drive` 預設／`download`，環境變數 `H3_MODEL_SOURCE`）：Drive 照掛、影片照存 Drive，
  模型改從釘選 revision 下載並驗 sha256，Drive 已有的檔不再存一次。`drive.mode: off` 做不到這件事，因為它連影片都不存 Drive。
  測試 +2，整套 2967 passed。
- **第二批用 `H3_MODEL_SOURCE=download`**（Scene 6 重跑、Scene 5 v2、Scene 7 v2，各 8 秒）：3/3 完成，下載 176.1 秒，
  session 1345.2 秒，52.58 → 51.43 = **1.15 CU**（settle 120 秒後的讀數；照費率估是 2.53，可能還有延遲扣款）。
  finalize 只花 8.2 秒（Drive 已有模型，沒有東西要複製）。
- **兩個修正的結果**（只描述抽格看到的）：Scene 7 v2 每 1/3 秒抽一格共 24 格，23:46 維持到約 6.7 秒，之後是 23:47，
  沒看到別的數字（v1 是 46 → 44 → 42 → 47）。Scene 5 v2 改成兩人原地轉頭對視、周圍的人留在原位；每秒一格的 9 格裡
  沒有人從兩人中間橫越，中間背景的路人是背對鏡頭走遠。逐格的人物外觀有沒有變，要看影片確認。
  Scene 6 鏡頭有往臉推近（prompt 寫的是鏡頭不動），而且首幀裡本來就沒有「另一個自己」，所以消失那一下沒有做出來。
- 台詞語音沒有做自動檢查。

### H3 的 Drive 儲存路線：第一個 session 實機跑通（1 支 5 秒，1.13 CU）

- **為什麼**：「模型與生成結果存 Drive」這條路之前只有離線測試。《23:47》1-01 的試影片（`projects/ai_short_drama`，
  候選 B 當首幀）順便成了第一次實機驗證。
- **結果**：COMPLETED，768×1376、24 fps、124 幀、5.17 秒、H.264＋AAC；`persistence: drive`，五個模型（約 40 GB）全是
  `downloaded` 並背景複製進 Drive，影片存 `outputs/videos/`，`drive_saved.flushed: true`，session 正常 `stopped`，
  事後帳號上沒有 runtime。
- **時間**（A100-SXM4-80GB）：setup 28.7 秒、下載 171.9 秒、ComfyUI 啟動 64.1 秒、推論 170.6 秒，VM 上合計 440.1 秒；
  存 Drive 的 finalize 另外 253.2 秒（flush 238.2）；整個 session 857.5 秒；VRAM 峰值 42,106 MiB。
- **CU：60.25 → 59.12，用掉 1.13**。預估（6.77 CU/小時 × 857.5 秒）是 1.61，實測約 70%，跟 09-30 那支 5 秒的比例
  （約 68%）一致。比同樣 5 秒單支的 0.85 多的 0.28 CU 大致就是 finalize；這是第一次存 Drive 才有的成本。
- **還沒驗證**：第二個 session 從 Drive 複製模型、不重抓（這條路的主要賣點）要多久；沒按同意（`ephemeral`）的實際
  行為。已在 skill README「Drive 路線實測」與 CLAUDE.md 標明。
- **畫面**（只描述）：6 格抽樣裡臉、髮型、夾克、房間光線一致，手機螢幕第 3 格起由亮藍變暗色來電畫面，鬧鐘維持 23:46，
  鏡頭固定；人物動作很小。「ME」字樣首幀就讀不出來，影片裡也一樣。

## 2026-10-02

### AI 短劇概念片：五個故事的 Z-Image 候選圖流程（《23:47》已試跑 14 張，等人工審核）

- **為什麼**：要先驗證「這五個故事視覺化之後值不值得繼續做」，所以只做劇本 → Scene → Z-Image 候選 → **人工審核** →
  Approved Master Image，到這裡停；不碰 H3、影片、FFmpeg。AI 不挑「最好的一張」，只做技術執行與記錄，挑圖是人的事。
- **資料不是程式**：`projects/ai_short_drama/visual_bible.json`（風格、9:16 720×1280、steps 8／cfg 2.0、A/B/C/D 構圖規則、
  審核清單）與 `story_*/story.json`（Character Bible、7 個 Scene：劇情、台詞、字幕、畫面文字、光線、A/B 兩種構圖）。
  五個故事 × 7 Scene = 35 Scene，第一輪 A/B 兩張 = 70 條 prompt，已展開在各故事的 `prompts.json`，**生圖前就能讀、能改**。
- **`training/concept_stills.py`**（`init`／`prompts`／`generate`／`index`／`sheet`／`review`／`status`）：prompt 走
  `_build_prompt_and_negative`、圖走固定的 `build_zimage_txt2img_workflow`，所以年齡安全負面詞與 cfg 下限 1.5 跟其他路徑
  一樣、關不掉。每張圖旁邊存 `candidate_NN.json`（story/scene/candidate id、prompt、negative、seed、寬高、steps、cfg、
  model、workflow 樣板 sha256、時間）與 `candidate_NN.workflow.json`（填好的節點圖），可以重生同一張。
  seed = `seed_base + scene×10 + 候選編號`，A/B 只差構圖。
- **狀態機**：`NO_CANDIDATES → CANDIDATES_READY → HUMAN_REVIEW → APPROVED | REGENERATE`。C/D 只有在該 Scene 被判
  `REGENERATE` 之後才允許生成；`APPROVED` 的 Scene 不能 `--force` 覆蓋；`review --approve` 才會複製出 `master.png`。
  `sheet` 產生 `review_sheet.html`（候選並排、畫面文字要核對的字、審核清單、Image→Video 風險問題）。
- **刻意的取捨**：
  - 使用者的「no illustration / no anime / no cartoon」放在**負面詞**，不放正面詞（Z-Image 會把正面詞裡的字畫出來，
    之前 `taeoh` 被畫成咖啡機上的字樣就是這個原因）。
  - 夜景不寫 extremely dark，每個 Scene 的 `lighting` 都指定一個合理光源與看得清楚的背景。
  - 群像／雙胞胎／空月台的 Scene 會關掉單人負面詞（`solo`／`negative_extra`），有畫面文字的 Scene 關掉 `text` 負面詞。
  - 劇本沒給外觀的角色（《不要回答》的陳先生、《第七個人》六人與第七人、《這次，我不救你》的兇手、《另一個我》的服裝）
    是我補的設定，已在 story.json 標明「請確認」。
- **測試**：`tests/test_concept_stills.py` 23 個，涵蓋 5×7 結構、70 張第一輪、seed 規則、每張候選都帶年齡安全負面詞、
  Character Bible 原文進每個 Scene、雙胞胎描述一致、狀態機與 metadata 可重建。整套 2965 passed。
  測試中抓到一個真的 bug：`"" in "ABCD"` 為真，`--approve 9` 會被當成合法候選。
- **《23:47》試跑實測**（本機 RTX 2070、ComfyUI `--disable-smart-memory`、720×1280、8 步、cfg 2.0；使用者核准只跑故事 1）：
  14 張共 32.9 分鐘，每張 100.1–307.7 秒、平均 141 秒（每換一次 prompt 就重載模型，所以沒有「暖機後變快」）；
  GPU 溫度 66°C 起跳、約 10 分鐘後就在 83–84°C（降頻邊緣），VRAM 峰值 7769 MiB。跑完用 `stop_comfyui.ps1` 關掉。
  推算其餘四個故事 56 張約 2.2 小時。
  技術觀察（不是挑圖）：同一個角色在 7 個 Scene 和 A/B 之間看起來是同一個人；手機上的「ME」只有 4B 讀得出來，
  1A/1B 的手機畫面看不清；2A 有兩支手機的疑似瑕疵；5A/5B 的雙人不是完全相同；7B 偏紅、較暗。這些都留給人工審核。
- **還沒做**：故事 2–5 還沒生；人工審核（`review_sheet.html`）還沒做。

### 儲存規則：模型與生成結果存 Google Drive，Colab 只放中間過程（離線完成，尚未實機驗證）

- **為什麼**：你定的規則——下載的模型存 Drive、生成的檔案存 Drive、Colab 上只有運算過程。平台本來就朝這個方向做，
  但沒有保證到；H3 skill 則完全不符合（每個 session 重抓 43 GB，MP4 只回本機）。
- **平台 `ai_workflow/` 補了三個洞**：
  - 模型第一次下載是先落在 VM、再背景複製到 Drive，人工模式下沒有人等它、也不 flush。現在生成格會寫
    「還有 N 個檔正在存入 Google Drive，請勿刪除 runtime」，02／03 的最後一格改成「儲存並結束」
    （等複製完成 → flush → 預設釋放 runtime）；`serve()` 不釋放 runtime 時也會 flush。
  - 複製到 Drive 失敗的檔以前在同一個 session 不會重試，現在下一個 job 會用 VM 上那份再存一次，不重新下載。
  - ComfyUI 在 VM 上的輸出暫存與 `ComfyUI/input/` 的首幀以前不清，現在 job 結束（成功或失敗）就刪。
  - 新增：`00_setup` 的「預先下載模型到 Google Drive」——一次一個檔（下載 → 驗 sha256 → 存 Drive → 刪 VM 副本），
    不需要 GPU，磁碟只要放得下最大的單檔。
  - `logs/worker_state.json` 多了 `model_sync`，工具的 `status` 也看得到還有哪些檔沒存完。
- **H3 skill 改成存 Drive**，而且跟平台共用同一個資料夾（`AI-Workflow/models/minimax-h3/`、`loras/`、
  `models/manifest.json`、`outputs/videos/`），43 GB 只有一份：
  - 模型現在**釘選 revision 並驗 sha256**（以前抓的是當下的 main、不驗）。五個檔的釘選與平台 registry 相同，
    另加 CUDA 13 用的 int8 版（20,970,379,616 bytes）。
  - VM 上每個檔三選一：已經有（`cached`）／從 Drive 複製（`staged`）／下載後背景存回 Drive（`downloaded`）。
  - `colab new` 之後掛 Drive（需要你按同意；`scripts/consent_done.py` 讓它不用等滿 90 秒）；`colab stop` 之前多一次
    `colab exec` 等複製完成並 flush。
  - **存檔永遠不會擋住關機**：finalize 失敗、逾時、或 kernel 卡住時都照樣 `colab stop`，只在記錄寫明哪些可能沒存到
    （10-01 那次 exec 掛住空轉 6.6 CU 的教訓）。
  - 本機 `output/` 仍然下載一份 MP4（ffprobe 驗證與看畫面要用）。
  - 沒按同意或 `H3_DRIVE=off`：跟以前一樣，重新下載、不存。
- **離線測試**：平台 177 個（新增 10）、H3 225 個（新增 36）。其中一條是交叉驗證：H3 skill 寫的 manifest 通過平台的
  `model_status` 檢查，平台存的模型會被 H3 skill 判成 `staged`。
- **還不知道的**：43 GB 寫進 Drive 與 `flush_and_unmount()` 各要多久；從 Drive 複製回 VM 比 HuggingFace 下載
  （實測 5–6 分鐘）快還是慢；`colab exec` 結束後 kernel 裡的背景 thread 是否如預期繼續跑（H3 skill 靠這個邊算下一支
  邊存模型，不行的話要退回「每支影片結束前等複製完成」）。模型放 Drive 已經定案，這些數字只影響每個 session 開頭要等多久。

### AI Workflow 平台：不綁 AI 供應商的 Drive＋Colab＋ComfyUI 工作流（離線完成，尚未實機驗證）

- **為什麼**：兩個 Colab skill（Z-Image worker、MiniMax H3）都只有 Claude 能用、佇列在本機、workflow 寫死在程式裡，
  也沒有不靠 AI 的入口。要的是：任何訂閱制 AI Agent 都能控制，沒有 AI 也能在 Google Drive 開 notebook 按「全部執行」，
  而且兩條路是同一套程式；系統不需要任何 AI API key。
- **做了什麼**（`ai_workflow/`，說明見該資料夾的 README；兩個舊 skill 沒有動）：
  - `controller/`：純 stdlib 的 Core，本機與 Colab 跑同一份。`storage`（介面＋資料夾實作）、`registry`／`params`
    （workflow JSON＋registry 的參數綁定）、`safety`、`jobs`、`tools`（六個工具）、`environment`（ComfyUI／套件／模型
    「有就用、沒有才裝」）、`comfy`、`validate`、`worker`、`notebook`、`compute`（介面＋Colab notebook 實作）。
  - `scripts/aiwf.py`：六個工具的 CLI，輸出 JSON。`scripts/deploy.py`：部署到 Drive 同步資料夾（registry 用合併的，
    不覆蓋工作區自己加的 workflow；不碰 models／jobs／outputs）。`scripts/build_notebooks.py`：從 registry 產生 5 本 notebook。
  - `workflows/`：`z-image-basic`（就是 `training/workflow_template_txt2img_zimage.json`）、`minimax-h3-basic`
    （H3 skill 的 `build_graph` 匯出成 JSON）、`test-generation`（EmptyImage → SaveImage，不需要模型，用來做 API 測試）。
  - `AGENTS.md`：給任何 Agent 的工具說明，不含供應商專屬內容。
- **幾個刻意的設計**：
  - **單一寫入者**：Drive 同步遇到兩邊同時改同一個檔會留下「檔名 (1).json」，所以 job 建立後只有 worker 搬動它；
    工具只新增 `jobs/pending/*.json` 和 `jobs/cancel/*.request`（測試比對呼叫前後的整棵目錄）。
  - **job 不存節點圖**，只存 workflow 名稱和參數；worker 綁定前重新驗證一次（job 檔可能被手改），實際送出的圖寫到
    `logs/jobs/<id>/workflow.json`。
  - **「輸入 prompt → H3 影片」不放寬安全規則**：預設先用 Z-Image（帶安全負面詞）生首幀，再交給 H3；也可以指定已完成的
    圖片 job（worker 核對 sha256）或 `inputs/` 的圖（要勾選來源聲明）。沒有負面詞的 profile 寫死只給
    `minimax-h3-basic`，registry 不能替別的 workflow 宣告。
  - GPU 不夠的 job 留在 pending 並寫明原因，不標失敗；ComfyUI 的啟動參數只增不減（40 GB 的 A100 上 H3 需要
    `--lowvram`，圖片與影片 job 交錯時不會每個 job 重啟一次）。
- **已核對的版本釘選**（2026-10-02 查 HuggingFace／GitHub API）：ComfyUI `2d6b7328`（`output/h3_jobs.jsonl` 裡 8 次 H3
  成功用的 commit）；VideoHelperSuite `4d907bee`（2026-09-02，H3 實跑當時的 HEAD）；`Comfy-Org/MiniMax-H3@e5eb578a` 的
  `fl2va_pruned_fp8_scaled` 20,958,205,608 bytes、`qwen3vl_32b…nvfp4_awq` 15,687,142,551、video VAE 5,207,808,496、
  audio VAE 605,254,808；`drbaph/MiniMax-H3-Turbo-Lora-ComfyUI@bb2bc497` 的 turbo LoRA 620,285,592。H3 合計約 43 GB，
  加 Z-Image 20.7 GB，Drive 上約 64 GB。sha256 取自 HuggingFace 的 LFS oid。
- **離線測試**：`tests/test_aiwf_*.py` 167 個、約 21 秒（整套 pytest 因此從約 44 秒變成約 65 秒）。兩個 workflow 綁定出來的節點圖與專案既有的圖逐欄位相等；
  安全常數釘在專案常數與 H3 skill 的詞表上；第二個 session（新的 VM 磁碟、同一個工作區）網路呼叫次數為 0。
  寫測試時抓到的問題：
  - `present`（本機碟已經有）會蓋掉同一個 session 稍早的 `downloaded`／`installed`，session 記錄因此看不出這次到底
    有沒有下載。改成 `present` 不覆蓋既有記錄。
  - worker 關機後在同一個 kernel 再跑一次生成，心跳 thread 不會重新啟動。
  - Windows 上對已關閉的 localhost 埠連線要約 2 秒才失敗，測試裡把假 ComfyUI 太早關掉會讓下一個 runtime 等滿 600 次
    啟動輪詢，看起來就是卡死。測試改成同一個測試內共用一個假 ComfyUI。
- **還沒做、也沒有數字的**：Google Drive 電腦版還沒裝，`deploy.py` 只對暫存資料夾跑過；實機驗收全部未做。
  特別不確定的幾件事——從 Drive 掛載複製 43 GB 到 VM 要多久（H3 從 HuggingFace 直接抓實測約 5–6 分鐘，Drive 較慢的話
  「模型放 Drive」對 H3 是負優化）；Drive 電腦版的同步延遲；`runtime.unassign()` 在 notebook 裡是否如預期釋放；
  ComfyUI 以 `HF_HUB_OFFLINE=1` 啟動時 H3 的節點會不會想連外（H3 skill 沒有設這個變數）；ComfyUI `2d6b7328` 跑
  Z-Image 模板（之前釘的是 `v0.38.0`）。

### Z-Image 在 Colab 上的常駐 worker：一個 session 跑完整個佇列（離線完成，尚未實機驗證）

- **為什麼**：本機 RTX 2070 跑 Z-Image 要用量化版而且慢；在 Colab 上「一張圖開一個 session」又每次都要裝
  ComfyUI、下載 20.7 GB 模型。要的是：job 排進佇列，一個 GPU session 把它們全部跑完，閒置一段時間自己關，
  而且下一個 session 不重裝、不重抓。
- **做了什麼**（`.claude/skills/z-image-colab/`，說明見該資料夾的 README）：
  - `scripts/submit.py`：把需求變成 job 寫進本機佇列（`output/zimage/jobs/`），不花 CU。`--count`／`--manifest`
    一次排多張。
  - `scripts/worker.py up`：controller。開一個 L4 session、掛 Drive、把 `remote/zimage_worker.py` 送上去跑，之後
    只用 `colab upload/download` 推 job、收 PNG、讀狀態；結束（或失聯、逾時、出錯）一定 `colab stop`。
  - `remote/zimage_worker.py`（在 VM 上）：GPU 檢查 → 讀 `environment.json` → ComfyUI 原始碼／pip 套件／模型各自
    判斷「已在本機碟／從 Drive 解壓或複製／第一次安裝」→ 起 ComfyUI → 用 `/object_info` 核對節點與模型檔 →
    job 迴圈（`POST /prompt`、`GET /history`、`GET /view`）→ 閒置逾時 → flush Drive。
  - 每個 job 驗證兩次（VM 上、下載回本機後）：PNG 簽章、IHDR、每個 chunk 的 CRC、IEND、寬高；有 Pillow 再解碼。
  - 記錄：`zimage_jobs.jsonl`（每張的 GPU、VRAM 峰值、秒數、seed）、`zimage_sessions.jsonl`（各階段秒數、
    安裝動作、CU 前後餘額）。
- **沿用而不是重寫的部分**：節點圖是 `training/workflow_template_txt2img_zimage.json`，從
  `submit_txt2img_generation_zimage` 抽出 `build_zimage_txt2img_workflow()` 給兩邊共用；負面詞走
  `_build_prompt_and_negative`，新增的 `solo`／`allow_text` 只調畫質段（產品圖、多人、畫面要有字時用），預設值
  組出來的字串跟原本逐位元組相同，年齡與露骨詞那一半任何組合都拿不掉（測試釘住）。Docker 映像檔與 OAuth
  volume 跟 H3 skill 共用。
- **已核對的版本釘選**：ComfyUI `v0.38.0`（2026-09-29 發布，`6b747c04`）；`Comfy-Org/z_image_turbo@6fc90a3b` 的
  `z_image_turbo_bf16.safetensors` 12,309,866,400 bytes、`qwen_3_4b.safetensors` 8,044,982,048 bytes、
  `ae.safetensors` 335,304,388 bytes，sha256 與 Hugging Face 的 LFS oid 一致。
- **已知限制**：Colab 每台新 VM 都要重新按一次 Google Drive 同意（10-01 實測，`drive.mount` 只等 120 秒），所以
  不是完全無人值守。沒按的話該 session 改成全部重新下載、結束後不留東西，log 會寫明。
- **離線測試**：`tests/test_zimage_colab_*.py` 210 個、約 22 秒（整套 `check.ps1` 的 pytest 從約 22 秒變成約 44 秒）。
  寫測試時抓到三個問題：
  - Windows 上 `state.json` 的改名跟讀取撞在一起會丟 `PermissionError`，測試裡的 worker thread 因此無聲死掉，
    controller 接著等滿 300 秒 heartbeat 逾時，看起來就是測試卡死。VM 是 Linux 不會發生，但改名加了重試，
    兩個用 thread 的測試檔也加了 120 秒的 `faulthandler` 看門狗（卡住會印出所有 thread 的堆疊後結束）。
  - controller 下載圖片後固定把狀態寫成 `VALIDATING`，但 worker 自己的 `VALID` 可能已經先同步過來，於是
    `BAD_TRANSITION`、整個 session 提早結束。改成只往前推進。
  - 一個併發寫入測試在檔案第一次寫入前就去讀。
- **還沒做**：實機驗收四項（首次安裝、重啟不重裝、同一個 session 連續 3 張、閒置關機）。10-02 的 preflight 通過
  （已登入、餘額 60.25 CU、帳號上沒有別的 runtime），使用者決定晚點再跑。在那之前每張耗時、VRAM、每個 session
  的 CU 都沒有數字。

## 2026-10-01

### H3 一批多支共用一個 Colab session：三支 5 秒影片 1.51 CU，分開跑約 2.55 CU

- **為什麼**：之前每支影片都開新的 session，每次都要裝 ComfyUI、下載約 40 GB 模型、啟動 ComfyUI，合計 6–7 分鐘、
  約 0.75 CU，大約佔每支成本的一半。教師短片拆成兩段，這段開銷就付了兩次。遠端腳本本來就會沿用同一台 VM 上
  已裝好的環境、已下載的模型和還在跑的 ComfyUI，缺的只是本機每支都 `colab new` → `colab stop`。
- **改了什麼**（`.claude/skills/minimax-h3-colab/`）：
  - `run_batch()`：所有 job 先在本機檢查（不花 CU），再開一個 session 依序跑。`run_job()` 改成一支的批次。
    CLI 加 `--manifest batch.json` 和 `--segments N`（N 段接續，第 2 段起用上一段留在 VM 上的最後一格，不必上傳）。
  - 失敗照使用者指定的「跳過，繼續下一支」。exec 逾時，或 exec 失敗又沒有任何標記時，不重試：先關掉這個 session，
    下一支開新的。開 session 就失敗（未登入、沒有 GPU、帳號忙碌）時，剩下的 job 全部以同一個錯誤碼結束。
    接在失敗那支後面的接續 job 標 `CHAIN_SOURCE_FAILED`。
  - 遠端 5 個模型檔改成平行下載，並設定 `HF_XET_HIGH_PERFORMANCE=1`。每個檔印一行 `H3_MODEL`，所以從記錄就看得出
    哪些是沿用的。
  - **帳號忙碌檢查**：開 session 前讀 `colab usage`，帳號上已有 runtime（例如另一個 Claude 工作階段的）就回
    `COLAB_BUSY`，`--ignore-busy` 才繼續。實測真的擋到一次。
  - **exec 閒置逾時**（預設 900 秒）：另一個工作階段的 session 在 `RuntimeError: Connection was lost.` 之後，
    `colab exec` 一直掛著不結束，到被發現為止約多花了 6.6 CU。現在 exec 連續 15 分鐘沒有任何輸出就當作逾時，
    並關掉 session。
  - 關掉 session 後等 `cu_settle_seconds`（預設 120 秒）再讀一次餘額，記成 `cu_used_settled`。這段時間 session
    已經關了，不花 CU。整批摘要寫在 `output/batches/<id>.json` 和 `output/h3_batches.jsonl`。
- **實測**（batch `realistic-3`，A100-SXM4-80GB、高 RAM）：三張 Z-Image 生成的虛構成人首幀（廣告 v2 的老師、
  JV 第一集的咖啡店店員和喝咖啡的女生），各 5 秒、鏡頭固定、彼此獨立。
  - **1 個 session，1.51 CU**（63.46 → 61.95，等 120 秒後重讀仍是 61.95），平均每支 0.50 CU。照之前 5 秒那支的
    0.85 CU，分開跑三支約 2.55 CU，**省了 41%**。session 共 1,023 秒，約 5.3 CU/小時。
    從開始到 session 關閉 17 分鐘，加上等 120 秒重讀共 19 分鐘。
  - 第 1 支：開 session 66 秒、裝 ComfyUI 31 秒、下載 284 秒、啟動 24 秒、推論 190 秒。
    第 2、3 支：5 個模型檔都標 `cached`，安裝、下載、啟動都是 0 秒，從輪到它到開始推論只要 6 秒。
    推論都是 190 秒，每支佔 204／211 秒的 session 時間。
  - **平行下載幾乎沒有幫助**：284 秒落在之前 254–367 秒的範圍內。19.5 GiB 的主模型單檔就要 283 秒（約 70 MB/s），
    另外 4 個檔（14.6 GiB 花 92 秒、4.9 GiB 花 42 秒）在它下載完之前就都好了。瓶頸是單檔速度，省下的時間全靠
    session 沿用。平行下載還是留著，因為不會更慢。
  - **模型留在 GPU 上，推論也沒有變快**（190 秒，之前單獨跑是 195 秒），時間花在取樣本身。
  - **批次裡單支的 CU 讀數不可靠**：分別讀到 0.95／0.00／0.56，第 2 支的扣款延遲到第 3 支才出現。報成本只看整批。
  - 品質：三支都是鏡頭固定，背景和服裝沒變，動作照描述做。每支 124 格都偵測得到臉，對首幀平均 0.803／0.733／0.687。
    最低兩格是 0.48，分別是店員低頭看櫃台、杯子擋住嘴。成片在 `output/realistic3/`。
  - 這次也抓到一個記錄錯誤：每支的 `elapsed_seconds` 都寫成整批的 1150.7 秒，第 2 支的 PREPARING 也算進了等前面兩支
    的 613 秒。已修正：等待改記在 `stage_seconds.QUEUED`，每支在自己結束時收尾（有測試釘住）。
    `realistic-3` 的記錄檔是修正前寫的，所以還是舊值。
- **跨工作階段協調**：這次開跑前，帳號上先後有另外兩個工作階段的 H3 session。一個是上面提到掛住的 session，
  傳訊息請對方關掉；另一個是正在跑的 job，等它結束後才開始。三方都用訊息協調，沒有同時跑。
- 測試：H3 共 189 條（新增 `tests/test_minimax_h3_batch.py` 24 條），全套 2,503 條通過。

### 教師短片的人物從 yuqing 換成 ruoxi：前一版妝感太重，使用者覺得不像真人

- **為什麼**：yuqing 版（對錨點平均 0.646）的首幀有紅唇和厚妝，使用者看了說「不像真人」。原因是 yuqing 的錨點本身就是紅唇、
  妝感重的棚拍人像，FaceID 把這些一起帶進了首幀。這次不再追求跟 yuqing 像，改選別的人物。
- **選人**：把三種候選放在一起給使用者挑：廣告 v2 用過的 Z-Image 老師（`ad_z_teacher2_*`，已經是 1344×768 網路攝影機構圖）、
  xinyi、ruoxi 的錨點。使用者選 ruoxi，並先試 9 秒一段，滿意後才接第二段。
- **首幀**（本機 RTX 2070）：`generate_character.py custom --character ruoxi --anchor .../anchor_seed3001.png
  --checkpoint juggernaut --width 1344 --height 768`。這次在負面詞加了 `heavy makeup, red lipstick, airbrushed skin,
  plastic skin, smooth waxy skin, over-sharpened, beauty filter, cgi, 3d render`，正面加了 `natural skin texture with
  visible pores, light natural makeup, candid photo`。兩個 seed：9201 花 121 秒、對錨點 0.674；9202 花 97 秒、0.658；
  峰值 67°C。選 9201，因為正對鏡頭；9202 歪頭又手摸頭髮，不適合固定機位。ComfyUI 跑完就關。
- **H3**（Colab A100-SXM4-80GB）：兩段各 9 秒（226 幀），加 `--constraint locked-camera`，第 2 段從第 1 段最後一格開始，
  接法和語音處理跟 yuqing 版完全一樣（丟掉第 2 段第一格、拿掉 H3 音訊、疊回原本的曉臻語音、裁到 18.3 秒）。
- **結果**：`outputs/teacher_h3/AI教師_ruoxi_online_h3.mp4`，1344×768、24 fps、18.3 秒、7.2 MB。
  - 440 格都偵測得到臉，對 ruoxi 錨點平均 0.592、最低 0.504（第 415 格，約 17 秒）。最低值剛好貼著 0.5 的門檻，肉眼看不出換人。
    平均比 yuqing 版的 0.646 低，但兩者的錨點和首幀不同，不能直接比。
  - 接點前後兩格的 SSIM 是 0.97–0.99，全片相鄰格的中位數是 0.932，看不出接縫。相鄰兩格最低的是 0.83（第 375 格），
    看過是講話時嘴形從微笑變成「喔」，不是畫面故障。
  - 畫面：鏡頭固定，人物、毛衣、書架、桌面都沒變，從平靜變成自然微笑。嘴型沒有對上台詞（使用者選擇保留原語音）。
- **成本**：本機 GPU 218 秒。Colab 第 1 段 1.36 CU（74.63 → 73.27），第 2 段 1.55 CU（73.27 → 71.72），共 2.91 CU。
  下載模型 303.7／342.1 秒，推論 450.2／445.2 秒，VRAM 峰值 46,670／45,894 MiB。第 1 段 16 分鐘後重讀仍是 73.27，沒有延遲扣款。
  到目前 6 支影片共 8.04 CU（79.76 → 71.72），平均每支 1.34 CU，session 合計 4,936 秒，約 5.9 CU/小時。
- **同一個 Colab 帳號被兩個 Claude 工作階段使用**：第 2 段結束約 1 分鐘後，另一個工作階段開了自己的 8 秒 H3 job
  （遊樂園短片），讀到 0.79 CU（71.72 → 70.93，它的估算是 1.07）。10 分鐘後餘額仍是 70.93，所以三支合計 3.70 CU 是確定的，
  但 ruoxi 第 2 段和對方那支之間怎麼分，沒辦法驗證。兩邊事先用訊息協調，沒有同時跑。教訓：SKILL.md 的「一次只跑一個 job」
  要延伸到跨工作階段；開始前先看 `colab sessions` 有沒有別人的 session，成本只看整批的餘額差。

## 2026-09-30

### 教師短片用 H3 重做，臉部相似度從 0.26 提高到 0.65；Colab 的 CU 餘額會延遲扣款

- **為什麼**：AnimateDiff 版的線上教學教師短片（`outputs/animatediff/AI_teacher_online_preview.mp4`）臉跟 yuqing 不像。
  用 InsightFace buffalo_l 對 `reference_candidates/yuqing/anchor_seed3001.png` 比對，平均只有 0.26（範圍 0.17–0.31）；
  SadTalker 版是 0.54。9/28 測過把 AnimateDiff 的 FaceID 權重拉到 2.0，身分也沒有改善，所以改走別的路線。
- **怎麼做**：
  1. **首幀**：`generate_character.py custom --character yuqing --anchor .../anchor_seed3001.png --checkpoint juggernaut
     --width 1344 --height 768 --seed 9101`，走 HQ 路徑（FaceID＋FaceDetailer）。RTX 2070 花 131 秒，峰值 73°C、5.7 GB。
     ComfyUI 用 `--disable-smart-memory` 啟動，跑完就關。首幀對錨點的相似度是 0.748。
  2. **H3**（Colab A100-SXM4-80GB）：兩段各 9 秒（226 幀），加 `--constraint locked-camera`。第 2 段的首幀是第 1 段的最後一格。
  3. **合併**：丟掉第 2 段的第一格（和第 1 段最後一格重複），拿掉 H3 的音訊，疊回原本 18.12 秒的 edge-tts 曉臻語音。
     裁到 18.3 秒，輸出 H.264 crf 18＋AAC 48 kHz。
- **結果**：`outputs/teacher_h3/AI教師_yuqing_online_h3.mp4`，1344×768、24 fps、18.3 秒、4.6 MB。
  - 440 格都偵測得到臉，對錨點平均 0.646、最低 0.527。
  - 接點前後兩格的 SSIM 是 0.985，比全片相鄰格的中位數 0.958 還高，看不出接縫。
  - 嘴型沒有對上台詞，因為使用者選擇保留原本的語音。畫面從舊版的正方形改成 16:9。
- **成本**：本機 GPU 131 秒。Colab 兩段共 1.44＋1.35 = 2.79 CU（77.42 → 74.63）。推論分別花 440.5 秒和 445.5 秒，
  VRAM 峰值 46,670 MiB。
- **Colab 的餘額會延遲扣款**：
  - 第 1 段結束時 `colab usage` 只少了 0.87 CU。約 1.5 分鐘後、第 2 段開始前，又少了 0.57。
    實際是 1.44，和估算（6.77/hr × session 時間）的 1.46 一致。
  - 反過來，5 秒那支（實測 0.85，估算 1.24）和第 2 段（實測 1.35，估算 1.85）在之後 10 分鐘到 1 小時內都沒有再扣，
    所以估算也可能高估。第 2 段有 94 秒在等 A100 分配，這段可能不計費。
  - 最可靠的是看整批的餘額差：4 支共 5.13 CU，session 共 3,231 秒，約 5.7 CU/hr（面板顯示 6.77/hr）。
    平均每支 1.28 CU，每秒影片 0.16 CU。
  - `h3_jobs.jsonl` 裡的 `cu_used_measured` 是 job 結束當下的讀數，可能偏低。要報單支成本，就隔幾分鐘再讀一次餘額。

### MiniMax H3 × Colab：Claude Code skill，一張圖 → A100 上的 H3 → 驗證過的 MP4

- **做了什麼**：新增 `.claude/skills/minimax-h3-colab/`（SKILL.md、`scripts/run.py`／`check.py`／`upload.py`／
  `download.py`、Colab 端 `remote/h3_colab_job.py`、Dockerfile、prompt 指南、README）。在 Claude Code 說「用這張圖生成
  8 秒 H3 影片」，就會組 prompt → 在 Colab 開 A100 → 用 ComfyUI 跑 H3 首幀模式（I2VA，影片＋音訊）→ 下載 → ffprobe
  驗證 → 記錄 CU。流程參考 kocpc 教學與 killkli/minimax-h3-colab-skill，但那個 repo 沒有授權條款，所以只沿用可以查證
  的事實（CLI 指令、HF 檔名、節點圖），程式全部重寫。
- **為什麼用 Docker**：google-colab-cli 0.7.4 官方只支援 Linux／macOS，`execution.py` 一 import 就連帶
  `import termios`，Windows 上連 `colab version` 都起不來。映像檔 `h3-colab-cli:0.7.4` 只裝 CLI；OAuth token 放在
  volume `h3-colab-config`，不在 repo 裡。這台機器從 PyPI 裝套件很慢，pip 那一步花了 1,182 秒。
- **實測確認的設計前提**：
  - CPU runtime 整合測試（`tests/test_minimax_h3_live.py`，21 秒）證實 **`colab exec` 在遠端程式丟例外時仍然回傳
    exit 0**，所以成敗一律看遠端印出的 `H3_*` marker，沒有 `H3_OUTPUT` 就算失敗。
  - `--env` 在 `.py` 上有效。marker 能邊跑邊回傳，前提是容器裡設了 `PYTHONUNBUFFERED=1`，否則要等整個 exec 結束才看得到。
- **實測（兩支都是 Colab 分配的 NVIDIA A100-SXM4-80GB、高 RAM、CUDA 12.8、torch 2.11；fp8_scaled 首幀模型＋turbo v4
  LoRA、8 步、沒有 `--lowvram`）**：

  | | 5 秒（124 幀） | 8 秒（192 幀） |
  | --- | ---: | ---: |
  | 解析度（依 9:16 圖自動選） | 768×1376 | 768×1376 |
  | ffprobe | h264／yuv420p／24 fps／5.167 秒／aac 32 kHz 立體聲 | h264／yuv420p／24 fps／8.000 秒／aac 32 kHz 立體聲 |
  | 裝 ComfyUI | 29.3 秒 | 27.9 秒 |
  | 從 HF 下載約 40 GB 模型 | 367.1 秒 | 360.7 秒 |
  | 啟動 ComfyUI | 26.0 秒 | 24.0 秒 |
  | 推論 | **195.1 秒** | **365.1 秒** |
  | VRAM 峰值 | 43,214 MiB | 45,598 MiB |
  | session 開啟時間／整個 job | 657 秒／663 秒 | 812 秒／818 秒 |
  | CU：實測（餘額差）／估算（6.77/hr × session） | **0.85**／1.24 | **1.49**／1.53 |

  - 兩支加上 CPU 測試共用 2.34 CU（79.76 → 77.42）。文章說「一支約 1 CU」只對了一半：每個新 session 都有約 7 分鐘
    的固定開銷（安裝＋下載，約 0.8 CU）。用同一個 session 連跑的話，照 6.77/hr 估算，推論本身 5 秒約 0.37 CU、
    8 秒約 0.69 CU（估算，還沒實測）。
  - 5 秒那支實測比估算低 0.4 CU，原因不明（可能是 Colab 的計費粒度或餘額更新延遲），不要只拿單次數字當單價。
- **畫面品質（逐幀拼圖）**：8 秒「人物走向鏡頭」完全照指令，一鏡到底，人物、服裝、菜單板、吊燈都維持得住。
  5 秒「轉頭看窗外＋小幅推近」前 2 秒正確；2–4 秒鏡頭連續繞到她的側面、背景換成窗邊，幅度遠超過「small amplitude」。
  用 ffmpeg 場景偵測（scene > 0.25）檢查過，沒有偵測到硬切，所以是連續的大幅運鏡，不是切鏡。
  所以第 2 支的 prompt 加了「in one continuous shot」。ffprobe 看不出這種問題，一定要看拼圖。
- **遇到的問題**：
  - 第 2 支第一次 `colab new` 被 assign 端點回 503 Service Unavailable（上一台 A100 釋放後約 1 分鐘，A100＋高 RAM
    暫時沒有容量）。沒有建立 session，花了 0 CU，1 分鐘後重試就成功。這個 503 原本被歸類成 `COLAB_CONNECTION_FAILED`，
    已改成 `GPU_UNAVAILABLE`，並補了一條測試。
  - Colab 上的 `huggingface_hub` 會去 Colab secret store 找 `HF_TOKEN`，那只在 Colab 網頁版才會回應，所以每次白等
    10 秒。改成 `token=False` 之後第 2 支就沒有這段等待（模型都是公開的）。
- **安全例外**：H3 的 turbo 節點圖沒有負面詞也沒有 cfg，照 `replicate_safety_gate` 的規則本來應該拒用。使用者同意改用
  補償控管：首幀只能是本專案生成的虛構成人角色或沒有人物的圖，加上 `screen_prompt` 對完整 prompt 做不可繞過的正向詞
  過濾（測試釘住詞表，而且要涵蓋 `AGE_SAFETY_NEGATIVE`）。寫進 CLAUDE.md「年齡安全」。
- **授權**：MiniMax H3 Community License 不涵蓋美國、歐盟、英國、韓國；年營收超過 2,000 萬美元要另外授權；商用介面要標示
  「MiniMax H3」；**H3 的輸出不能用來改進其他模型**（例如拿來訓練 SDXL 角色 LoRA）。詳見 skill README。
- **測試**：新增 156 條離線測試（`tests/test_minimax_h3_*.py`），外加 2 條 live 測試（`H3_LIVE_COLAB=1`）。
  `check.ps1` 和 CI 的 ruff 範圍加上 `.claude/skills`。

### 旻俊用新錨點重畫：舊臉跟泰宇太像

- **為什麼**：隨機挑角色測試時，順手把 5 位男性角色的錨點兩兩比對（InsightFace buffalo_l）：minjun 對 taeoh 0.64、
  對 hyunjun 0.59，其他組合 0.38–0.56。同一個角色的測試圖對自己的錨點是 0.67–0.78，所以 minjun 和 taeoh 在
  app 裡並排時幾乎是同一張臉。描述本身不像（髮型、眼神、臉型都不同），是舊錨點剛好畫得接近。taeoh 用在 JV 劇集，
  所以改 minjun。
- **怎麼畫**：`main` 的 `anchor` 流程（`--variant full`，juggernaut，1024²，`NEGATIVE_PROMPT` 含年齡安全負面詞），
  描述沒改，seed 4101–4106 六張候選。每張對其他 4 位男性最像的一位是 0.36–0.50（舊的 0.64），使用者選了最好分辨
  的 4105（最高 0.36，對 junho）；對 app 實際用的 jungi／junho 4002 錨點也只有 0.41、0.39。
  - 新錨點 `reference_candidates/minjun/anchor_seed4105.png`，`picker_anchor_path("minjun")` 現在拿到的就是它。
  - 舊的 4001、4002 搬到 `minjun/retired_2026-09-30/`，其他 5 張候選在 `candidates_2026-09-30/`，都在 git 忽略的
    資料夾。minjun 沒有資料集，不用重做。
  - ai-companion 的形象照與頭像跟著換（`feat/character-art-scenes` `18c400c`）。
- **實測（RTX 2070）**：ComfyUI 加 `--disable-smart-memory`，每張開始前等到 55°C 以下：每張 31–41 秒、等冷卻
  0–40 秒，峰值 77°C、VRAM 6,105 MiB，降頻 0/140 個取樣點。

## 2026-09-29

### 單張生圖和批次分開設開始門檻（70°C／55°C），降頻溫度改成實測的 80°C

- **為什麼**：開始門檻降到 55°C 之後，連續生圖不再降頻，但 GUI 裡按一次只生一張也要先等 1–2.5 分鐘冷卻。
  單張從 70°C 開始，最多最後幾秒碰到降頻，少等比較划算。另外設定裡寫的降頻溫度 84°C 跟實測不符：
  `hw_thermal_slowdown` 約 80°C 就 Active。
- **改了什麼**：
  - `DEFAULT_SETTINGS` 新增 `interactive_start_temp_c: 70`；`throttle_temp_c` 84 → 80。兩個開始門檻都不能高於
    降頻溫度（`_clean_settings` 驗證，錯誤訊息說是哪一個）。
  - `decide()`／`wait_until_ready()` 多一個 `interactive=False` 參數，只換掉降溫門檻（`start_temp_c()`），
    「正在降頻」照樣要等。算不算單張由呼叫端決定：GUI 的 `_generate`（「自訂生圖」和走同一條路的
    「🎯 圖片選擇生圖」）和它的預覽傳 `True`；GIF（多格）、AnimateDiff、SVD、SadTalker、`image_api`、排程器
    維持 55°C。被排到時段後執行的自訂生圖由排程器跑，用 55°C。
  - GUI「資源排程」分頁多一個「單張生圖的開始門檻」滑桿；兩個滑桿上限跟著降頻溫度。狀態面板顯示兩個門檻。
- **測試**：新增 6 條（預設值、65／70°C 在單張和批次的分界、降頻旗標照樣擋單張、`start_temp_c`、兩個門檻都不能
  高於降頻溫度、`wait_until_ready` 重新判斷時沿用單張門檻）；`test_gui_arity` 確認儲存按鈕 7 個輸入對 7 個參數。

### 資源排程的開始門檻從 78°C 降到 55°C

- **為什麼**：78°C 對這張 RTX 2070 太高。2026-09-29 補宛伶資料集時加記 `hw_thermal_slowdown`（約 80°C 就 Active），
  fp8 juggernaut＋FaceID：連跑 7 張 28% 的取樣在降頻、10 張 63%（最高 85°C）；每張開始前等到 ≤ 68°C 仍有 36%，
  因為一張圖約 40 秒就從 68°C 衝過 80°C；等到 ≤ 55°C 則是 2/963（最高 79°C）。詳細數字在 main 的 CHANGELOG
  （`b45995a`）。
- **改了什麼**：`DEFAULT_SETTINGS["max_start_temp_c"]` 78 → 55。規則是「溫度 ≥ 門檻就等」，所以 54°C 才開始。
  `cooldown_timeout_s` 維持 600 秒：從 80 幾度降到 55°C 實測 1–2.5 分鐘，等不到就照舊開始。GUI「資源排程」分頁
  可以調回來（`training/settings/hardware.json` 的設定優先於預設；這台機器目前沒有這個檔）。
- **代價**：GUI／image_api 每個工作開始前多等約 1–2.5 分鐘（卡已經熱的時候）；畫質不受影響。只擋在「工作開始前」，
  一個工作內的多張（例如 GIF 的影格）不會逐張等。
- **測試**：`test_default_start_threshold_is_55c` 釘住預設值與 55／54°C 的邊界；降溫等待和「降頻旗標在門檻下也要等」
  兩條測試的溫度改到新門檻兩側。

### 宛伶的資料集補到 60 張；fp8 量化版＋依溫度排程，不溢出也不降頻

- **結果**：`datasets/wanling` 60 張，編號 0–59、seed 2000–2059 連續，60 個 caption 沒有重複（`3a04a68` 的續傳
  修正在實際資料上成立：分成 7 次執行，結果跟一次跑完一樣）。臉部相似度（InsightFace buffalo_l，對
  `anchor_seed3104.png`）平均 0.78、最低 0.67；完整版的 0–19 張平均 0.77，量化版的 20–59 張 0.78。還沒挑圖。
- **第 10–19 張（2026-09-28 晚上，完整版）**：跟另一個 session 撞在同一個 ComfyUI 上。
  - 對方（jvtutorcorner）的 Z-Image 工作送進了這邊開的 ComfyUI；SDXL＋Z-Image 模型一起放在記憶體，32 GB 開始用
    分頁檔，ComfyUI 的 HTTP 不回應，兩邊的 CLI 都讀取逾時退出。
  - 處理方式：確認沒有 client 在等之後才關掉自己開的 ComfyUI，暫停批次，用 `SendMessage` 跟對方協調輪流用顯卡。
    對方單獨跑 Z-Image 也卡在同樣的溢出（0/8 步），由它的使用者決定關掉。
- **第 20–59 張改用 fp8 量化版**（`--variant quant`，ComfyUI 仍加 `--disable-smart-memory`）：
  - 主模型上 GPU 4896 → 2791 MB，整批顯存峰值 5,961–6,048 MiB（完整版 7.4–7.9 GB），ComfyUI RSS 7.4–7.6 GB
    （完整版 9.8–12.8 GB）；沒有再出現溢出。
  - 取樣 30 步 25 秒（完整版 34 秒），每張 39–43 秒（完整版 50–67 秒）。
  - 取捨：同一個 seed 兩版的圖不一樣，所以這份資料集是 0–19 完整版、20–59 量化版混合；臉和 caption 規則相同。
- **溫度降頻**（取樣加了 `clocks_throttle_reasons.hw_thermal_slowdown`，這張卡約 80°C 就 Active）：

  | 排法 | 張數 | 最高溫 | 降頻取樣比例 |
  |---|---|---|---|
  | 連跑 3 張 | 3 | 76°C | 0% |
  | 連跑 7 張 | 7 | 84°C | 28% |
  | 連跑 10 張 | 10 | 85°C | 63% |
  | 每張開始前等到 ≤ 68°C | 5 | 83°C | 36% |
  | 每張開始前等到 ≤ 55°C | 15 | 79°C | 0%（2/963） |

  - 一張圖約 40 秒就能從 68°C 衝過 80°C；關掉負載後冷卻很快（78 → 61°C 約 20 秒），但從 60 幾度降到 55°C 要
    1–2.5 分鐘，所以「不降頻」的代價是每張約 2 分鐘。降頻不影響畫質，只影響速度。
  - 量化版比完整版更容易熱：完整版連跑 10 張最高 77°C，因為它有更多時間在等資料搬移、GPU 沒有一直滿載。
  - README「疑難排解」加了一節；排程腳本是 scratch 的一次性工具，沒有進 repo（要常用的話可以把「開始前等到
    幾度」接到 `resource_policy` 的 `max_start_temp_c`，目前預設 78°C 對這張卡太高）。

### JV 系列：平台上的三門語言課各寫一集分鏡

- **為什麼**：JV Tutor Corner 的課程（`jvtutorcorner-rwd/data/courses.ts`）有 4 門：英檢中級衝刺班、國三會考數學、
  商用英語會議表達技巧、旅遊日文。數學不是語言課，不適合情境對白，先跳過；其他三門各一集，片尾字卡導向那門課。
- **格式跟 EP1 一樣**：開場提問字卡、對白（外語加中文翻譯字幕）、3 張「今日句型」慢速朗讀、片尾字卡。
  - **EP2 英檢中級口說**（14 個鏡頭約 53 秒）：線上課練回答題，從冷場到講完整。句型：Well, let me think… /
    I …, because … / For example, …
  - **EP3 商用英語會議**（約 50 秒）：對應課程描述裡的「意見表達、反對與折衷、結論收斂」。句型：Can I jump in here? /
    I see your point, but … / So, to sum up, …
  - **旅遊日文 EP1 拉麵店**（約 46 秒）：おすすめは何ですか？／〜をひとつください／お会計お願いします，字卡附羅馬拼音。
    片頭借用課程文案「去日本只會說すみません」。
- **角色與聲音**：xinyi 當主角貫穿系列；老師與主管是 yuqing（af_bella，評分 A−），同事 hyunjun（am_michael），
  拉麵店員 junho。同一個角色在同一語言的每一集都用同一個聲音，每集的 seed 也不重複（都有測試守著）。片尾字卡
  不寫「一對一」和點數價格：英檢班和會議班有名額限制，可能是小班。
- **日文集的聲音還沒定**：Kokoro 日文最好的 jf_alpha 只有 C+，唯一的男聲 jm_kumo 是 C−，其餘日文聲音標 CC BY
  （要標出處），而且要另外安裝日文 G2P。先放兩個預留的 CosyVoice 聲音 id，`plan` 會照實顯示「找不到聲音設定」。
- **修正**：只有假名的台詞（例如「いらっしゃいませ！」）不被當成中日文，會照英文的方式斷行，整句跑出畫面。
  `is_cjk_text` 加上平假名、片假名與半形片假名。字型（微軟正黑體）實測畫得出假名和「醤」。
- **驗證（離線）**：三集都通過 `plan`；1958 passed（原 1948，新增 10 例）。只寫分鏡，沒有用顯卡。

## 2026-09-28

### `variations` 續跑時接著原本的順序抽，挑圖刪掉的也不會被覆蓋

- **為什麼**：`gen_variations`／`gen_suggestive_variations` 續跑時有兩個問題。
  - 每次都重新從 `random.Random(base_seed)` 的第一次抽起，續跑的第一張拿到第 0 張的角度、姿勢、服裝和 caption，後面依序
    重複。既有的資料集已經有這個痕跡：`datasets/character`（mylora 用的 100 張）在第 21、37 張各重來一次，37 個 caption
    跟前面重複；`ruoxi_old_plusface` 從第 60 張、`xinyi_old_plusface` 從第 3 張重來。現在用的 wanling、xinyi、yuqing、
    ruoxi 沒有。
  - 從哪一張接是用「檔案數」算的。挑圖時刪掉一張，下次就會從編號範圍裡面開始，覆蓋掉最後一張。
- **怎麼改**：
  - 新的 `_resume_point()` 從已存在的最大編號往後接，一直補到資料夾裡有 `--count` 張；刪掉的空號不補，也不覆蓋。
  - 生成前先用同一個 prompt 函式把前面的編號「抽過」一遍，第 i 張永遠是第 i 次抽到的組合。不能直接跳過固定次數：
    `rng.choice` 每次用掉的亂數量不固定。
  - 沒有空號的資料夾（目前 `datasets/` 底下全部都是）續跑的起點跟以前一樣；已經生成的檔案一律不動，CLI 參數也沒變。
- **測試**：新增 `tests/test_variations_resume.py`（7 項，不需要 GPU）。
  - 一次跑 6 張，跟先跑 3 張再續到 6 張，檔名、prompt、caption 完全一樣。
  - 刪掉一張後續跑，只新增下一個編號，內容跟一次跑完的那張相同，其他檔案不變。
  - 張數夠了就不生成；`var_` 和 `sugg_` 共用資料夾時各自續跑。
  - 舊程式碼會在其中 4 項失敗。

### 宛伶的 LoRA 資料集用新錨點重做

- **為什麼**：`datasets/wanling` 的 10 張（2026-08-16）是用舊錨點生成的。錨點換成 `anchor_seed3104.png` 之後，拿這批
  訓練的 LoRA 會把舊臉帶回來。
- **怎麼做**：`main` 的 `variations` 流程（`--variant full`，juggernaut，FaceID Plus V2 權重 1.0、背面構圖自動降到 0.3，
  `NEGATIVE_PROMPT` 含年齡安全負面詞），參數跟上次一樣：`--count 10 --seed 2000`。
  - 同一個 seed 抽出同樣的角度、姿勢、服裝、光線和背景，10 個 caption 跟舊的逐字相同；差別只在臉（新錨點）和 prompt
    裡的外觀描述（`e5b0e1c` 的寫法）。
  - 舊的 10 張搬到 `datasets/wanling_old_anchor/`（照 `xinyi_old_plusface` 的命名），留著對照，不要拿來訓練。
    `runpod_bundle.py pack` 只讀 `datasets/<角色>/`，不會打包到它。
- **臉部比對**（`face_similarity` 的 InsightFace buffalo_l，CPU）：
  - 新的 10 張對新錨點平均 0.77（0.69–0.82）；舊的 10 張對同一張新錨點平均 0.56，對兩張舊錨點也只有 0.44、0.55。
  - 對照：新舊三張錨點兩兩之間（明顯是不同的臉）是 0.46–0.58，舊資料集落在這個範圍裡。
  - 背面構圖的 4 張照樣畫成正臉或側臉，跟舊資料集一樣（見 `BACK_VIEW_PICK_RATE` 的註解）。
- **第 4 張卡在 VAE 解碼**：
  - 取樣 30 步正常（每步 1.12 秒），印出 `0 models unloaded.` 之後卡了 13 分鐘：VRAM 7.9／8 GB、利用率 100%，溫度
    從 71°C 降到 60°C。
  - 原因：現在的 ComfyUI 預設開 DynamicVRAM，載入 VAE 時不會卸下同樣是 dynamic 的 UNet（`comfy/model_management.py`
    的 `free_memory`："don't actually unload dynamic models for the sake of other dynamic models"）。8 GB 放不下 UNet
    加上解碼要的記憶體，驅動就把多的部分放到系統記憶體，經過 PCIe x1 存取。
  - 下面那則重畫錨點時慢的兩張（307、176 秒）原本歸因於換角色。查 log 更正：那兩張取樣也正常（30 步約 19 秒），多出來
    的時間都在 VAE 解碼，是同一件事，同一個角色的批次裡也會發生。
  - 關掉 ComfyUI、加 `--disable-smart-memory` 重開（每次載入前先把其他模型卸到系統 RAM），剩下 7 張沒再卡住。
    ComfyUI 記錄的執行時間：第一張 71 秒（含載入模型），之後 50–67 秒；預設設定下沒卡住的 3 張是 78、49、45 秒。
    README「疑難排解」加了一節。
  - 補跑用的是 scratch 腳本：先依序抽完 10 組 prompt，再只生成缺的。CLI 的續傳會從 `random.Random(2000)` 重新抽，
    第 4 張會拿到第 1 張的組合（上面那則已修好）。
- **實測（RTX 2070）**：ComfyUI 啟動 10–12 秒。峰值溫度 77°C；VRAM 7,948 MiB（卡住時）、加旗標後 7,351 MiB；ComfyUI RSS
  12.8 GB、加旗標後 9.75 GB（nvidia-smi＋psutil 每 2 秒取樣）。跑完用 `stop_comfyui.ps1` 關掉，VRAM 回到 516 MiB。
- **還沒處理**：README 建議訓練前補到 40–60 張，這次只照原本的 10 張重做。

### 小美、宛伶用新描述重畫錨點圖

- **為什麼**：描述改成成人寫法（`e5b0e1c`）之後，錨點圖還是舊描述畫的，FaceID 鎖住的仍是那張臉；ai-companion 的
  形象照也是從錨點圖裁的。
- **怎麼畫**：用 `main` 的 `anchor` 流程（`--variant full`，juggernaut，1024²，`NEGATIVE_PROMPT` 含年齡安全負面詞），
  每人 seed 3101–3104 四張候選，由使用者挑選：小美 3101、宛伶 3104。
  - 新錨點：`reference_candidates/mei/anchor_seed3101.png`、`reference_candidates/wanling/anchor_seed3104.png`，
    `picker_anchor_path()` 現在拿到的就是這兩張。
  - 舊的 3001、3002 搬到各自的 `retired_2026-09-28/`，沒選上的候選留在 `candidates_2026-09-28/`，都在 git 忽略的
    資料夾裡。
  - README 範例指令裡的 `mei\anchor_seed3001.png` 改成 `anchor_seed3101.png`。
  - README「快速測試安裝是否成功」的 `anchor --character mei --seeds 3001` 加上 `--out ..\outputs\install_test`。以前
    那張 3001 就在錨點資料夾裡，測試會直接跳過；搬走之後，照舊指令會畫出一張新的 3001，排序在 3101 前面，
    `picker_anchor_path()` 就會悄悄改用它。
- **實測（RTX 2070，ComfyUI 啟動 12 秒）**：
  - 小美 4 張共 124 秒：第一張 40 秒（含載入模型），之後每張約 27 秒。
  - 宛伶前兩張 308 秒、178 秒，後兩張各 26–27 秒。慢的兩張 VRAM 停在 7.8／8 GB、利用率 100%，溫度卻從 77°C 降到
    60°C。當時以為是換角色造成的，後來查清楚是 VAE 解碼落到共享記憶體，跟換角色無關，見上面「宛伶的 LoRA 資料集
    用新錨點重做」。
  - 整批峰值：溫度 78°C、VRAM 7,858 MiB、ComfyUI RSS 9.67 GB（nvidia-smi＋psutil 每 2 秒取樣）。跑完用
    `stop_comfyui.ps1` 關掉，VRAM 回到 326 MiB。
- **還沒處理**：`datasets/wanling` 的 10 張 LoRA 訓練圖（2026-08-16）是用舊錨點生成的，臉是舊的樣子，要訓練宛伶的
  LoRA 得用新錨點重做（當天晚上重做了，見上面那則）。小美沒有資料集。

### 小美、宛伶的外觀描述改成成人的寫法

- **為什麼**：兩人的年齡合格（19、18），外觀卻寫成 `soft round face`／`youthful round face`、`petite build`，
  小美的穿著還是 `casual campus style ... pleated skirt`。年齡欄位過得了 `MINIMUM_AGE`，描述卻把模型往更年輕的
  臉和身形拉；詞庫還會在 Pony 上把 `petite build` 轉成 booru 標籤 `petite`。ai-companion 投資報告的風險表把這點
  列為「部分完成」。
- **改了什麼**：
  - `mei`：`bright dark eyes, oval face with defined cheekbones, slender build`，穿著改成
    `artsy casual style, oversized cardigan over a fitted t-shirt, wide-leg jeans, canvas sneakers`（設計系學生，
    不再用校園風和百褶裙）。髮型沒變，`test_prompt_adapter` 靠它推出 `straight hair`。
  - `wanling`：`lively expressive eyes, sharp cheekbones, small beauty mark under one eye, slim build`，Y2K 穿著沒變。
  - `booru_lexicon.json`：拿掉只為舊描述存在的 `bright round eyes`→`round eyes`、`big expressive eyes`→`big eyes`、
    `petite build`→`petite`，以及 round face 的 soft／youthful 兩種說法；新增 `bright dark eyes`→`black eyes`、
    `beauty mark under one eye`→`mole under eye`。
  - `prompt_adapter.FORBIDDEN_TAG_TERMS` 加上 `youthful`、`petite`，詞庫不能再推出這兩個標籤。
  - `test_safety_invariants.py` 新增一條：任何角色的 `appearance`／`style` 都不能有 petite、youthful、baby、child、
    teen、school、girlish 這類字（整字比對）。
  - [PROMPT_GUIDE.md](training/PROMPT_GUIDE.md) 4d 的角色表、展開後的前綴與範例 5b 跟著更新，5b 推出的 booru 標籤變成
    `1girl, solo, long hair, straight hair, black eyes, slim, denim, pants`。README 角色表的小美改成「文青休閒風」。
- **沒有改到圖**：`reference_candidates/mei`、`wanling` 的錨點圖是用舊描述生成的，FaceID 鎖住的仍是那張臉；
  ai-companion 的形象照也是從錨點圖裁的。要讓圖跟上描述，得用 GPU 重新產生錨點再挑圖，這次沒有跑。
  JV 劇集只用到 `taeoh`、`xinyi`，不受影響。

### JV EP1 店員改用 am_fenrir，每句配音先對齊音量

- **為什麼**：試聽比較後，店員 taeoh 從 `am_michael` 改成 `am_fenrir`。但 am_fenrir 的原始輸出約 −21 LUFS，比同場
  客人的 `af_heart`（−25.7）大約 4.5 dB。整集的音量調整只看總響度，所以成片裡店員明顯比客人大聲，整集 LRA 從
  5.1 升到 6.0。
- **做法**：`assemble` 切每個鏡頭前，先用 ebur128 量那句的整體響度和取樣峰值，在那個鏡頭的音訊鏈最前面加一個增益，
  把每句調到 −23 LUFS（EBU R128 的參考值，16-bit 片段仍有餘裕）。增益不會讓峰值超過 −1 dBFS，量不到或無聲就不動。
  最後整集調到 −14 LUFS 的那一步不變。
- **實測**：8 句的增益在 −2.0～+2.7 dB 之間（店員三句 −1.5、−1.6、−2.0；客人五句 +2.3～+2.7）。成片裡逐句量到
  −13.0～−14.2 LUFS；整集 −14.2 LUFS、LRA 4.9、峰值 −1.5 dBFS。組裝多量 8 次，總時間 28 → 30 秒。
- **am_fenrir 語速較快**：s03 2.62 → 2.10 秒、s06 2.27 → 1.77 秒、c08（0.85 倍慢速句型）2.42 → 1.82 秒。s03 不必再延長，
  整集 39.0 → 38.8 秒。c08 是讓學生跟讀的句型，改成 0.75 倍速後是 2.23 秒（鏡頭仍是 3.5 秒）；整集 −14.2 LUFS、LRA 4.8。
- **驗證（離線）**：1948 passed（原 1939，新增 9 例）。

## 2026-09-27

### JV 第一集加上聲音：Kokoro 內建聲音（CPU），成片音量調到 −14 LUFS

- **為什麼選 Kokoro**：這集是 commercial，配音只能用允許營利的元件。CosyVoice3 本身是 Apache-2.0，但要複製一段
  本人同意的真人錄音，目前沒有。Kokoro-82M 的權重和聲音包是 Apache-2.0（Hugging Face `hexgrad/Kokoro-82M`，
  commit `f3ff357` 的模型卡），內建聲音不涉及真人授權。模型卡也寫明部分訓練資料是大廠封閉 TTS 產生的合成語音，
  那些資料的條款無法查證，README 記為剩下的風險。
- **分鏡表**：`voices` 的值（和鏡頭自己的 `voice`）除了 CosyVoice 聲音 id，也可以寫
  `{"engine": "kokoro", "voice": "af_heart"}`。只收美式／英式英文 28 個聲音（`KOKORO_VOICES`，跟 repo 的
  `voices/` 逐一核對過）；其他語言要另裝 G2P 套件。JV EP1：xinyi＝`af_heart`、taeoh＝`am_michael`。Kokoro
  沒有語氣控制，`emotion` 會略過並提醒。
- **執行**：`training/kokoro_runner.py` 在獨立的 `Kokoro\.venv`（Python 3.11、CPU 版 torch 2.14）裡跑，模型下載到
  `Kokoro\hf_home`，整個資料夾不進版控。Kokoro 不用顯卡，所以只有 CosyVoice 的台詞才要求先關 ComfyUI；兩種
  引擎混用時先確認兩個環境都在才開始，不會配到一半停下。
- **實測（CPU）**：8 句共 20.2 秒語音。第一次 123 秒（含下載 314 MB 模型，pipeline 載入 98.6 秒）；之後整個
  `voice` 指令 16 秒：pipeline 載入 2.8 秒，每句 0.6–1.0 秒（約 0.3 倍即時）。重配同一句長度完全相同。
- **成片音量**：Kokoro 的輸出只有 −25.6 LUFS，比短影音平台播放的 −14 LUFS 小約 12 dB（YouTube 只把太大聲的調
  小，不會把小聲的調大）。`assemble` 現在先把各鏡頭接成 PCM 的 `body.mkv`（有配樂就先混進去），用 ebur128 量
  整體響度，再用一個固定增益加限幅器做唯一一次 AAC 編碼：成片 **−14.3 LUFS、峰值 −1.4 dBFS、LRA 5.1**。比較過
  單次 loudnorm：只到 −17.5 LUFS，而且在句子之間把音量拉高拉低（LRA 11.3）。
- **有聲粗剪**：39.0 秒（原本 38.5 秒；s03、s04、s07 台詞較長，自動延長），1080×1920、24 fps，組裝 28 秒。
- **安裝時遇到的**：這台機器連 PyPI 走 IPv6 只有約 30 KB/s、走 IPv4 約 1 MB/s，uv 預設走 IPv6，相依套件裝了
  十幾分鐘沒裝完。改用一個只走 IPv4 的本機 CONNECT proxy（`HTTPS_PROXY=http://127.0.0.1:18765`）後很快裝完。
  不動系統的網路設定。Kokoro 的 venv 972 MB、模型 314 MB。
- **驗證（離線）**：1939 passed（原 1917，新增 22 例）。

### 一個鏡頭多試幾個 seed：`keyframes --candidates N` 與 `pick`

- **為什麼**：沒有鎖臉，taeoh 在 s03 看起來像另一個人。最省的做法是同一個鏡頭多生幾個 seed，挑最像的。
- `keyframes --shots s03 --candidates 6` 把接下來 6 個 seed 生到 `keyframes/candidates/`，不動原本的關鍵幀；
  `pick --shot s03 --seed N` 選定一張、帶上草稿標記、把 seed 寫回分鏡表（重生時從它開始），並在該鏡頭已經有
  舊關鍵幀做的影片時提醒要重做。同一個 seed 只在同一尺寸下重現同一張圖。
- **實測**：s03 的 6 個候選（同一個提示詞，不用重置模型）共 6 分 30 秒：第一張 94 秒（含載入），之後 41、51、59、
  69、75 秒逐張變慢，GPU 45°C → 84°C，平均使用率 96%，VRAM 峰值 7838 MiB，ComfyUI RSS 13.6 GB。同樣的工作
  越跑越慢，是過熱降頻的樣子。
- **挑選**：用眼睛比對 s06／s10 的臉（凌亂瀏海、瘦長臉、細長眼），選 seed 9326，9325 次之。沒有用
  `face_similarity.py`：它用的 InsightFace 模型限制營利，這集是 commercial。
- **驗證（離線）**：1917 passed（原 1912，新增 5 例）。

### Z-Image 不放角色代號、每集服裝覆蓋（cast），JV 草稿關鍵幀重跑

- **修正**：`_build_prompt_and_negative` 遇到 Z-Image 時不把角色代號放進提示詞（它是 LoRA 觸發詞，Z-Image
  會把它畫成字）；`build_wan_prompts` 一律不放。SDXL／Pony 不變。新增 `character_profile()` 與
  `character_overrides`：只能覆蓋外貌（appearance）和服裝（style），年齡與性別固定來自角色表。分鏡表新增
  `cast`，關鍵幀帶入覆蓋；動態鏡頭則把覆蓋後的描述寫進提示詞、不送 characterId（worker 只認角色表，會把
  預設服裝加回去）。PROMPT_GUIDE 的 zimage_en、wan 範例已重新產生。
- **JV EP1 分鏡**：taeoh 穿白襯衫加深咖啡色店員圍裙，xinyi 固定深栗色頭髮與淺灰西裝外套，三個店員鏡頭改寫成
  「站在櫃檯後」。
- **重跑結果**（同樣的 seed）：咖啡機上的「TAEOH」字樣消失；taeoh 在 s03／s06／s10 都穿上圍裙，背景不再出現
  另一個穿圍裙的人；xinyi 四張的髮色和服裝一致。**taeoh 的臉在鏡頭之間仍有差異**（沒有鎖臉的限制，文字只管得到
  服裝與髮色）。
- **耗時這次長很多**：16 分 27 秒（上次 8 分 5 秒）。s02 219 秒、s03 344 秒，其後 74–91 秒；開跑前 GPU 已有約
  24% 的其他負載，溫度 44°C 升到 **84°C（碰到降頻門檻）**，平均使用率 93%，VRAM 峰值 7884 MiB，ComfyUI RSS
  13.3 GB。兩次差這麼多還沒找到確定原因（前兩張特別慢，較像是模型從磁碟而不是從記憶體快取載入），計時要看
  溫度與背景負載。
- 重組的靜態粗剪：38.5 秒、1080×1920、24 fps。
- **驗證（離線）**：`check.ps1` 全綠（ComfyUI 不在線時），1912 passed（原 1895，新增 17 例；兩個 commit 訊息裡寫的
  數字算錯了，以這裡為準）。

### JV 第一集草稿關鍵幀實跑（Z-Image）

- **實測**（2026-09-27，冷機 45°C 起跑）：7 張 576×1024 草稿關鍵幀共 8 分 5 秒；第一張 62 秒（含載入），之後
  每張 58–79 秒（越後面越慢，溫度同步上升）。GPU 最高 83°C（離 84°C 降頻只差 1 度），平均使用率 88%，
  VRAM 峰值 7754 MiB，ComfyUI RSS 13.7 GB。原本估計「每換 prompt 2–4 分鐘、一集 20–35 分鐘」是依 9 月初的
  量測推的，這次實際快很多，README 已改成實測數字。
- 補幀模板對真的 ComfyUI 跑過 `validate_workflow_nodes.py`：13 個模板 0 個問題（含新的 rife_interp）。
- 用這 7 張組了沒有配音的靜態粗剪：38.5 秒、1080×1920、24 fps，字卡和雙語字幕正常。
- **看到的問題**：
  1. 角色 id `taeoh` 在提示詞裡被 Z-Image 畫成咖啡機上的「TAEOH」字樣（Z-Image 很會畫字；觸發詞本來是給
     LoRA 用的，11 個角色都還沒有 LoRA）。
  2. 角色預設服裝「oversized shirt」跟鏡頭要的「barista wearing a dark apron」打架，圍裙跑到背景的人身上，
     taeoh 也變成坐在櫃檯前而不是站在櫃檯後。
  3. 沒有鎖臉，xinyi 的髮色在栗色與紅棕色之間漂移；taeoh 相對穩定。

### 只用已授權的元件：commercial 集數、Z-Image 關鍵幀、聲音授權紀錄、RIFE 補幀

- **為什麼**：使用者要求補幀／放大、關鍵幀模型、配音聲音都「用已經授權的來做」。JV Tutor Corner 的影片要拿來
  招生，關鍵幀原本用的 Pony 衍生模型、FaceID、OpenPose ControlNet、UltraSharp 都限制營利。
- **`"commercial": true`**：驗證只接受 `COMMERCIAL_CHECKPOINTS`（目前只有 Z-Image Turbo，2026-09-27 查證其
  repo 含 transformer／文字編碼器／VAE 皆為 Apache-2.0），而且每個有台詞的鏡頭都要對應到設定好的聲音。
  JV 第一集已改成 commercial + Z-Image。代價是沒有 FaceID 和姿勢骨架，角色只靠文字描述，會在鏡頭之間漂移。
- **聲音授權紀錄**：`voice.json` 必須有 `consent.speaker` 和 `consent.date`，否則拒用。示範聲音改成預設禁用，
  只有 `voice --allow-demo` 才能用，commercial 集數加了也不行。`plan` 會列出每個聲音的狀態。
- **RIFE 補幀** `interpolate`：新模板 `workflow_template_rife_interp.json`（LoadVideo → GetVideoComponents →
  RIFE VFI → CreateVideo → SaveVideo）與 `comfyui_client.submit_interpolation_rife()`，在本機 ComfyUI 把動態
  鏡頭 24 → 48 fps（輸出影格率 = 來源 × 倍數，速度和長度不變），寫進 `enhance/out/`。RIFE 的程式和 rife47
  權重都是 MIT，ComfyUI-Frame-Interpolation 也是 MIT，而且權重已經在本機。上傳時用「集名_檔名」避免共用的
  ComfyUI input 資料夾撞名。沒有取樣器也沒有文字，所以不放進要求安全負面詞的 builder 清單，另寫測試確認它
  結構合法且 `check_negative_safety` 為 0；雲端 workflow 目前只會上傳圖片，所以補幀只在本機跑。
- **放大**：本機唯一的放大模型 UltraSharp 是非商用，所以維持 ffmpeg lanczos。可營利的 AI 放大（Real-ESRGAN、
  SeedVR2）要另外下載，還沒做。
- **還沒驗證**：新模板還沒對真的 ComfyUI 跑 `validate_workflow_nodes.py`（這次沒啟動 ComfyUI），節點名稱與輸入
  是照本機原始碼（`comfy_extras/nodes_video.py`、Frame-Interpolation 的 `RIFE_VFI`）核對的。
- **驗證（離線）**：`check.ps1` 全綠（ComfyUI 不在線時），1895 passed（原 1879，新增 16 例）。

### 先做低解析度、之後交給外部工具補幀放大：草稿模式、匯出／匯入、輸出影格率

- **為什麼**：使用者決定先用低解析度做完整一集，之後再用專業 AI 工具補幀和放大，本機顯卡時間和雲端費用
  都先壓低。
- **草稿關鍵幀** `keyframes --draft`：576×1024（有姿勢骨架時用骨架尺寸 × 0.75＝624×912，比例不變，不會觸發
  ControlNet 裁切保護），關掉臉部精修（CHANGELOG 先前量過它約多 50 秒）。產出會加 `.draft` 標記，之後
  不加 `--draft` 跑一次就自動重生正式品質；草稿模式永遠不會覆蓋已完成的正式關鍵幀。高清第二段放大在
  `_run_hq` 裡是寫死的，這次沒有動它。
- **低解析度完整版動態** `motion --draft`：480×832、完整長度、20 步。跟預覽（最多 49 幀、12 步，只看方向）
  不同，它就是要交給外部工具加強的素材。依 token 比例估約正式版的 44% 費用（高估了一點省下的量，
  attention 成本長得比 token 數快）。
- **匯出／匯入** `export`：每個鏡頭挑最好的素材（正式版 → 低解析度版 → 預覽；靜態鏡頭用關鍵幀）複製到
  `enhance/in/`，附 `manifest.json` 和中文說明。處理完用同檔名放進 `enhance/out/`，組裝時優先使用。
- **輸出影格率** `assemble --fps` 或分鏡表的 `"fps"`（24／25／30／48／50／60）：補幀到 48／60 fps 的片段
  不會在組裝時被降回 24。靜態運鏡、字卡、影片片段都照同一個影格率產生。
- **驗證**：假素材實跑 `export`（字卡略過、低解析度片段優先）和 `assemble --fps 48`：成片 39.2 秒、
  1080×1920、48 fps。`check.ps1` 全綠（ComfyUI 不在線時），1879 passed（原 1871，新增 8 例）。

### 語言學習短劇：雙語字幕、字卡、慢速朗讀、跨語言配音（JV Tutor Corner 第一集）

- **為什麼**：變現路線選了「導流到自己的平台」，第一條是 JV Tutor Corner（線上家教平台，科目以英文最多）。
  情境短劇要能教東西：看得到英文和翻譯、有「今日句型」、片尾導到一對一口說課。
- **分鏡表新欄位**：`translation`（台詞下方的翻譯字幕）、`speed`（配音語速 0.6–1.4）。新鏡頭類型 `card`
  （字卡：`label`／`phrase`／`translation`／`note`，`background` 指向另一個鏡頭，用它的關鍵幀模糊壓暗當背景）。
  字卡由 ffmpeg 直接畫，關鍵幀和雲端步驟都會跳過它，不花顯卡也不花錢。
- **每行各自置中**：專案用的 ffmpeg 是 4.2，drawtext 沒有 `text_align`，多行文字會在區塊內靠左。改成每一行
  一個 drawtext，各自依寬度置中；字幕和字卡都走這個做法。
- **中英混排斷行**：原本依字數斷行，英文字母被當成中文字寬度，「點咖啡只會說「Coffee, please」？」會在
  Coffee 中間斷開。改成依顯示寬度計算（全形 2、半形 1），並優先在標點後斷行；純英文依單字斷行。
- **跨語言配音**：台詞和參考錄音語言不同時（英文台詞、中文錄音）自動用 CosyVoice 的 cross_lingual 模式，
  保留音色但會帶口音，`emotion` 不套用並提示。語言教學的英文角色應該用母語者本人同意的英文錄音。
- **範例** `training/episodes/jv_en_ep01_cafe_order.json`「咖啡廳點餐」：鉤子字卡 → 5 句對白 → 3 張句型字卡
  （Can I get a ..., please? / For here or to go? / Could I have it with ...?）→ 片尾「找老師一對一練口說」。
  用假素材實跑組裝：12 個鏡頭 39.2 秒、1080×1920、24 fps。估計雲端費用：預覽 7 支約 $0.14、正式版約 $0.76。
- **順帶發現**：`tests/test_workflow_safety.py` 的 wan_i2v 案例會去問正在跑的 ComfyUI 有沒有 Wan 模型檔，
  本機剛好開著 ComfyUI 時就會失敗（1 failed / 1870 passed；指到空埠時 1871 全過）。不在這次範圍，另開任務處理。
- **驗證**：`check.ps1` 全綠（ComfyUI 不在線時），1871 passed（原 1847，新增 24 例）。

### AI 短劇第一階段：分鏡表 → 關鍵幀 → 配音 → 雲端動態鏡頭 → 9:16 成片

- **為什麼**：依「AI 短劇製作方案」選了真人風並先做第一階段。分工照成本報告：關鍵幀和配音在本機
  免費做，雲端只跑 Wan 動態鏡頭，而且先出便宜的預覽再出正式版。
- **新增 `training/drama.py`**：一集寫成 `training/episodes/<集名>.json`（分鏡表），子指令
  `plan`／`keyframes`／`voice`／`motion`／`assemble`／`status`。工作檔放 `outputs/drama/<集名>/`，
  每一步都能用 `--shots` 只做部分鏡頭，已完成的會略過。範例 `example_cafe_reunion.json`
  （8 個鏡頭約 25 秒，角色 xinyi 21 歲、taeoh 22 歲，safe）。
- **安全保證沿用既有路徑，沒有另寫一套**：關鍵幀走 `gc.plan_picker` + `gc.gen_custom`（跟「圖片選擇
  生圖」同一條），動態鏡頭走 `cloud_video` 送 RunPod worker，由 worker 組 tier／年齡安全負面詞並套
  cfg 下限。分鏡表驗證會擋掉等級高於這集 tier 的場景。
- **雲端：預覽與一次送多支**（`cloud_video.py`）：
  - `WAN_PREVIEW_PORTRAIT/LANDSCAPE`：480×832、49 幀、12 步。依 token 數估約正式版的十分之一（未實測）。
    解析度和長度不同，同一個 seed 不會得到縮小版的正式影片。
  - `run_cloud_batch()`：先全部送出再一起輪詢，暖著的 worker 連續處理，只有第一支付冷啟動。一支
    失敗不影響其他；逾時、取消、Ctrl-C、中途 HTTP 錯誤都會取消還沒完成的工作；所有請求在第一個
    POST 之前就驗證並組好，壞掉的一支不會讓半批已經在計費。整批等待上限是每支上限 × 支數。
  - CLI 新增 `--preview`、`--landscape`、`--steps`、`--count`；GUI「☁️ 雲端影片」解析度多兩個預覽
    選項（handler 參數數量不變，preset 的 frames／steps 覆蓋長度選項）。
  - `drama.py motion` 送出前印出估計費用並要求確認，非互動環境要加 `--yes`。每支工作的執行秒數與
    「執行秒數 × 單價」的費用下限記在 `motion/jobs.json`。
- **配音**：`training/cosyvoice_runner.py` 在 CosyVoice 自己的 venv 裡跑，整集只載入一次模型。有
  `emotion` 時用 `inference_instruct2`，否則用 zero-shot 複製參考聲音。角色聲音放
  `training/voices/<id>/voice.json`（已 gitignore，錄音要本人同意）；沒設定就用 CosyVoice 示範聲音並
  警告只能內部測試。ComfyUI 還在跑時會拒絕執行（8 GB 卡會被兩邊搶）。
- **組裝**（`training/drama_compose.py`，只產生 ffmpeg 指令，可離線測試）：靜態鏡頭用 zoompan 推拉
  運鏡、動態片段補最後一格到台詞長度、微軟正黑體字幕（底緣 y=1440，避開直式平台底部約 450 像素的
  UI）、配音延遲 0.25 秒、可選配樂。
- **9:16 跟姿勢骨架的衝突**：骨架是 832×1216，直接生 768×1344 會被 ControlNet 裁掉約 18%（觸發
  `check_canvas` 保護）。所以有姿勢的鏡頭照骨架尺寸生，沒姿勢的用 768×1344，最後統一置中裁成
  1080×1920。
- **實跑組裝抓到的兩個問題**（用 anchor 圖當關鍵幀、假配音、假影片，實際跑 `assemble`，只用 CPU）：
  1. ffmpeg 的 concat 在 Windows 上把清單檔所在資料夾算錯（路徑混用 `/` 和 `\`），絕對路徑的條目也
     被當成相對路徑。改成在 `segments/` 裡執行、條目只寫檔名。
  2. AAC 片段用 stream copy 串接時，每段約 20 ms 的補白累積成時間戳漂移：25 秒的成片平均 23.85 fps、
     tbr 48。片段改存 PCM 音訊的 .mkv、長度往上對齊整數影格，串接時影像直接複製，AAC 只在最後
     編一次。修正後成片 25.36 秒（預期 25.33）、24 fps、1080×1920。
- **驗證**：`check.ps1` 全綠，1847 passed（原 1762，新增 85 例：`tests/test_drama.py` 73、
  `test_cloud_video.py` 批次 10、`test_imports.py` 2）。
- **還沒做的**：對嘴（第二階段）。關鍵幀、配音、雲端動態鏡頭都還沒實跑：前兩者要用顯卡（會先問），
  雲端要 RunPod 帳號。

### 資源排程：依電腦配置決定本地生圖、本地影片、等降溫、排時段或建議上雲

- **問題**：8 GB 卡、PCIe x1、84°C 降頻、32 GB RAM 被高清完整版吃到 15.8 GB——這些極限只寫在
  README 和 CLAUDE.md，要操作者自己記。影片什麼時候跑、什麼時候該上雲，完全靠手動切換
  （GUI 勾選、雲端影片分頁、CLI `--backend`），repo 裡連 `nvidia-smi` 都沒有被程式呼叫過。
- **做法**：
  - `training/resource_policy.py`：`JOB_COSTS`（本 README 與 CHANGELOG 的實測）、`probe()`（nvidia-smi
    溫度／VRAM／降頻旗標、ComfyUI `/system_stats`＋`/queue`、psutil 可用 RAM 與 ComfyUI RSS、本 process
    正在跑的工作）、`decide()` 八條有順序的規則。只用 requests＋stdlib，psutil 延後 import。
  - 延後的工作**沒有另開佇列**：就是 job store 裡 `queued`＋新欄位 `not_before` 的紀錄（schema 2，
    v1 紀錄照樣讀得進來）。`job_scheduler.py` 每 30 秒挑到期的工作重新判斷再跑；
    `_begin_submitting` 本來就是 store 鎖內的 compare-and-swap，所以 GUI 和 image_api 同時跑排程器
    也不會重複執行同一筆（有測試）。
  - GUI：六個本地分頁都先判斷；新增「🖥️ 資源排程」分頁與 AnimateDiff 的「☁️ 改送雲端」按鈕
    （用 `cloud` concurrency id，不佔本地 GPU 佇列）。判斷放在 `_ensure_comfyui` 之前，排程或建議上雲
    都不會先把 ComfyUI 開起來。
  - image_api：建議上雲回 409 不建工作，`force_local` 覆寫；時段外排程；新增 `GET /v2/route`；
    `gen_custom` 參數只建一次並存進紀錄，執行緒和排程器跑的是同一個呼叫；重啟後殘留的 queued 工作
    由排程器接手。
- **雲端只建議不送出**：這個 repo 的雲端路徑從沒在真的帳號上跑過，也會花錢，所以沒有任何自動送雲端。
- **測試**：`test_resource_policy.py`（每條規則與優先序、跨午夜時段、nvidia-smi 解析含 `[N/A]` 與舊驅動
  退回、設定檔壞掉回預設、降溫等待與逾時）、`test_job_scheduler.py`（真的 FileJobStore＋假時鐘：到期才跑、
  一輪最多一個、過熱等待逾時照跑、夜間建議上雲留在佇列、另一個 process 搶走的回 `taken`）、
  `test_image_api.py` 新增 409／force_local／defer／wait／`/v2/route`；`test_gui_arity.py` 認得
  `_run_or_defer(gc.X, plan, **kw)` 轉發，並多檢查 `rp.*` 呼叫。
- **實機驗證（沒有用 GPU 生成）**：用 ComfyUI\.venv 的 Gradio 6.24 import `gui.py` 並直接呼叫 handler
  （暫存的 store 與設定檔）：讀數和 nvidia-smi 一致（52°C、0.4/8.0 GB、可用 RAM 20.9 GB）；時段外按
  AnimateDiff 排到 20:00、沒有啟動 ComfyUI、上傳的臉已複製進 store；排程器沒有提早執行；取消有效；
  SadTalker 在時段外顯示「不能排程」。另外實際啟動 GUI 在瀏覽器看過新分頁與兩個預覽，console 沒有錯誤。
  雲端確認按鈕沒有測過（沒有雲端帳號）。
- **排程器實機跑一次（冷機，RTX 2070，ComfyUI 原本沒開）**：影片時段設成 19:07-19:37，19:04:42 排一支
  AnimateDiff 快速模式（`hyunjun`、seed 6001、512²、16 幀、不高清不精修不放大）。決策是 defer、`not_before`
  19:07:00；之前每一輪都是「nothing due」。19:07:06 排程器發現到期、自己啟動 ComfyUI（10 秒），19:07:16 送出，
  19:08:19 完成——**63 秒含冷啟動的第一次模型載入**（README 表格的快速模式是 69 秒）。紀錄走完
  queued → submitting → running → checking → completed，output check 通過（mp4 512×512），上傳的臉已
  複製進 store，產物以 content-addressed 路徑硬連結。GPU 44°C 起、送出前 VRAM 1.0 GB，跑完 ComfyUI RSS
  7.2 GB（`stop_comfyui.ps1` 關閉時的讀數）。**溫度和 VRAM 峰值沒有記到**：取樣結果被量測腳本自己的
  log 管線吃掉（ComfyUI 輸出含控制字元，grep 把串流當成二進位），不是排程器的問題。
  那次測試用 10 秒一輪；實際排程器是 30 秒一輪，所以時段開始到執行最多晚 30 秒。
- **第二次實機（2026-09-29 23:14，冷機 44°C，這次量到峰值）**：修好量測腳本（取樣直接寫 CSV、不經過
  grep；開跑前卡被佔用就中止；只關掉自己啟動的 ComfyUI）後同一支影片再跑一次。時段 23:17 開始，排程器
  23:17:11 啟動 ComfyUI（12 秒）、23:17:23 送出，**67 秒完成**（含第一次模型載入），output check 通過，
  產物跟第一次同 seed 一模一樣（260,850 bytes）。每秒取樣：**GPU 44 → 峰值 74°C**（結束 63°C），
  **全程沒有降頻**；**VRAM 峰值 6.60 GB**（送出後約 20 秒）；**ComfyUI RSS 峰值 7.05 GB**（用監聽 8188 埠的
  程序量，見下一條）。`JOB_COSTS` 的快速模式原本寫 VRAM 5.0 GB，是猜的，低估了三分之一，已改成實測
  6.6 GB / RSS 7.1 GB。一支 67 秒的短片就從 44°C 升到 74°C，也佐證批次開始門檻降到 55°C 的判斷。
- **ComfyUI RSS 原本量錯程序**：`ComfyUI\.venv\Scripts\python.exe` 是約 4 MB 的 uv 轉接殼，真正的伺服器是它的
  子程序，命令列裡沒有 "comfyui"。舊寫法照命令列找，會抓到轉接殼，RAM 規則因此失準。改成跟
  `stop_comfyui.ps1` 一樣找監聽 ComfyUI 埠的程序（`c9d9080`）。
- **預估不是量測**：SVD、SadTalker、Z-Image、Wan 的成本是估計值，畫面上會標明；之後量到再更新 `JOB_COSTS`。

## 2026-09-18

### Pony 關鍵字詞庫：必備四類補齊 `source_*`／`rating_*`，並在 GUI 做成可勾選

- **問題**：Pony 慣例的「必備」有四類，本專案只有其中一類在程式裡——`score_*` 由
  `_build_prompt_and_negative` 自動加；`source_*` 和 `rating_*` **整個 repo 找不到**
  （`booru_lexicon.json` 裡也是 0 筆），而它們正好是句子推不出來、只能明確指定的兩類。
  剩下的「其他」九類散在 `POSES` / `OUTFITS` / `LIGHTINGS` / `BACKGROUNDS` 等文字池裡，
  那些是給隨機批次產生器用的，沒有中文標籤，GUI 上也點不到，等於要先讀程式碼才會用。
- **解法**：新增 `training/pony_tags.py` 當單一真相（13 類＝必備 4 ＋ 其他 9，共 137 個標籤），
  GUI「🖼️ 自訂生圖」多一個「Pony 關鍵字」摺疊區，勾完按「加入 Prompt」拼進現有欄位。
- **跟 `prompt_adapter` 是互補不是重複**：adapter 從使用者的句子**推導**標籤並自動附加，
  這個詞庫讓人**明確挑**標籤——特別是 `rating_*` / `source_*`。compose() 吐的是一般 prompt 文字，
  照樣經過 adapter 和唯一組裝點；adapter 自己的去重讓已經挑過的標籤不會被重加。
- **不自己加 score 標籤**：品質那一類 `selectable=False`，只在 GUI 顯示「它已經自動加了」。
  詞庫輸出任何 `score_` 都會被 `validate()` 在 import 時擋下，也由測試釘住——否則會變成兩次 `score_9`。
- **既有詞庫是引用不是複製**：鏡頭／姿勢／服裝／光線／場景五類直接讀 `generate_character` 的池，
  只另外維護中文標籤表。哪天池子增減而標籤沒跟上，`_pool()` 在 import 就報錯並指名是哪個字
  （跟 `_load_template` 同一種守法）。
- **安全**：`rating_explicit` 只寫進文件、不列為選項——露骨內容本來就被 `SUGGESTIVE_NEGATIVE` 擋著，
  提供一個跟負面詞打架的正面詞只會生壞圖。分級過濾在 `compose()` 裡而不是只在 UI：
  suggestive 勾了泳裝／海灘後把分級切回 safe，那些選擇會被丟掉而不是隱形地送出去。
  safe 提供 118 個標籤、suggestive 137 個、非 Pony checkpoint 128 個（少掉 score/source/rating 三類）。
- **驗證（離線）**：`check.ps1` 全綠，1762 passed（原 1714，新增 48 例）。`tests/test_pony_tags.py` 釘住
  標籤表與文字池的雙向同步、compose 不吐 score、`rating_explicit` 在任何 tier/checkpoint 都不出現、
  降級後丟棄超額選擇、非 Pony 的降級、額外負面詞不跟自動負面詞重複、以及
  組裝後 `score_9` 只出現一次且 `AGE_SAFETY_NEGATIVE` 完整。GUI 的事件綁定由既有的
  `test_gui_arity.py` 自動涵蓋（handler 用 `*args`，因為勾選框是 comprehension 產生的）。
- **實機驗證（GUI handler）**：用 ComfyUI\.venv 的真 Gradio import `gui.py`（Blocks 在 module scope 就建起來，
  import 成功本身就證明 12 個勾選框都構造成功），再直接呼叫 handler 模擬點擊：預覽字串正確且不含 score、
  「加入 Prompt」是附加不是覆蓋且按兩次不重複、切到 juggernaut 會把 source/rating 收起來並清值、
  分級由 suggestive 切回 safe 會丟掉泳裝選擇但留下仍合法的 `1girl`。**沒有真的用瀏覽器點過。**
- **實機 A/B（冷機）**：RTX 2070、42°C 起、`cyberrealistic_pony`、seed 9000、1024×1024、純 txt2img
  （`--no-hq --no-facedetailer --lora-strength 0.0`）。只有自然語言 33 秒（42→57°C，含這次的模型首次載入）；
  同一句再加必備標籤 `rating_safe, 1girl, solo, mature female, adult` 29 秒（57→60°C，模型已在記憶體）。
  **這 4 秒不能算成標籤的效果**——A 含載入、B 是熱機，同 session 的計時本來就不能直接比（見 CLAUDE.md）。
  VRAM 峰值約 4.5 GB，ComfyUI RSS 約 8.4 GB。
- **看得出來的差別是內容不是速度**：同 seed 下加上 `mature female, adult` 之後人物明顯變成成年人的臉，
  構圖幾乎不動——這正是這幾個標籤存在的理由（`1girl` 自己會偏年輕）。對照圖
  `training/reference_candidates/ab_plain.png` 與 `ab_tagged.png`（該目錄不進 repo）。

### 依模型適配 prompt：保留自然語言，Pony 系自動附加 booru 標籤

- **問題**：Pony 三檔是 booru 標籤訓練的，對標籤比對整句自然語言更聽話（見 README「骨架庫在各
  checkpoint 的實測」的姿勢矩陣：純文字跪姿會生兩個人、五個躺姿全塌成坐姿）。但使用者想一直用
  自然語言打 prompt，不想為了 Pony 改寫成 `1girl, solo, ...` 這種標籤句，也不想失去自然語言的細節。
- **解法**：新增 `training/prompt_adapter.py`，**不改寫、只附加**——保留使用者原句，另外從句子裡
  推出這個 checkpoint 偏好的 booru 標籤接在後面，模型看得懂哪一種就用哪一種；詞表沒收錄的詞照樣
  以自然語言送進去，不會消失。掛在唯一組裝點 `generate_character._build_prompt_and_negative`，
  所以 CLI／GUI／API／RunPod worker／picker 預覽全都一致生效，不會漂。順序變成
  `score 標籤, 身分前綴, 自然語言, 推導標籤, 風格詞`。
- **只動 Pony**：SDXL／SD1.5／Z-Image／Wan／AnimateDiff 以及 `checkpoint=None` 全部原樣通過
  （它們本來就吃自然語言）。負面詞完全不碰。
- **推導用離線詞表**：`training/booru_lexicon.json`（148 條、230 個比對片語），整句片語比對、
  長片語優先、依片語在 prompt 裡的位置排序、去重（已經在句子裡的詞不重加，所以對自己的輸出是
  冪等的）、單人才保留 `solo`。這個專案沒有 LLM API key，所以預設離線；之後要換 LLM 只要
  `prompt_adapter.set_tagger(fn)` 註冊一個 `fn(text) -> list[str]`，組裝點和呼叫端都不用動。
- **開關**：環境變數 `PROMPT_ADAPTER=off` 整個關掉，不加旗標（`FROZEN_CLI` 不動）。
- **安全**：推導出的標籤永遠只加進正面詞，所以詞表任何標籤都不得含年齡／露骨詞——
  `FORBIDDEN_TAG_TERMS` 與「沒有任何標籤命中它」都由測試釘住（跟 `AGE_SAFETY_NEGATIVE` 同做法）。
  `shirtless` 是專案已用的正常 booru 詞，刻意保留；`topless`／`nude` 這類則擋掉。
- **驗證（離線）**：`check.ps1` 全綠，1711 passed（原 1482）。`tests/test_prompt_adapter.py`（228 例）
  釘住詞表涵蓋專案自己的每個角色外觀／詞庫項／場景／骨架（新增姿勢或服裝而詞表沒跟上就會紅）、
  比對規則、Pony-only、開關、掛點、以及整合後的順序與負面詞不變。`PROMPT_GUIDE.md` 的 2、2a、
  5b、5c 一併更新（範例由 `tests/test_prompt_guide.py` 重新產出比對）。`worker/Dockerfile` 已經
  `COPY training/*.py training/*.json`，所以 `prompt_adapter.py`＋`booru_lexicon.json` 自動進 worker image，
  不用改 Dockerfile。
- **尚未實機驗證**：這次沒有在真的 ComfyUI 上跑 A/B（開發機此刻沒起 ComfyUI）。要看效果先起 ComfyUI，
  同 seed 對 `cyberrealistic_pony` 各跑一張 `PROMPT_ADAPTER=off` vs 預設，並記 GPU 溫度／耗時。
  **Pony 的姿勢問題仍以 ControlNet 骨架庫為正解**，附加標籤是輔助、不是取代。

### 各模型關鍵字總表與 Prompt 範例，並用測試把文件釘在程式上

- **問題**：`training/PROMPT_GUIDE.md` 是 2026-09-08 寫的 prompt 食譜，之後一次都沒更新，
  而且**沒有任何檔案連到它**（`grep PROMPT_GUIDE` 全 repo 零命中），所以沒人會發現它爛掉。
  實際爛的地方有三處：只列了 6 個單檔 checkpoint（現在總共 13 個模型，少了 Z-Image、Wan 2.2、
  AnimateDiff 的 3 個 checkpoint 加 8 個動作 LoRA、SVD）；引用的 `SAFE_SAFETY_NEGATIVE` /
  `SUGGESTIVE_NEGATIVE` 還是 `QUALITY_NEGATIVE` 長出重複人物詞之前的版本；完全沒提
  `SD15_GENDER_WEIGHT`、`VIDEO_REALISTIC_NEGATIVE`、`WAN_VIDEO_NEGATIVE`、角色身分前綴、
  詞庫、場景庫、骨架庫。
- **同一份舊字串在另外兩個地方**：`README.md` 的「Prompt 結構」負面詞區塊（而且順序也寫錯，
  `REALISTIC_NEGATIVE` 實際上是接在最後而不是中間），以及 `training/model_prompt_test.py`
  ——它自己複製了一份 `SAFETY_NEGATIVE`/`REALISTIC_NEGATIVE`/score 標籤，所以那個「實測各
  checkpoint prompt 語法」的腳本量到的已經不是管線真正送出的東西。
- **解法**：重寫 PROMPT_GUIDE.md（614 行）成一份總表——13 個模型的 key/檔名/家族/方言/解析度/
  取樣設定/自動加什麼/功能可用性、組裝規則與各入口差異、13 個常數逐字、11 個詞庫、11 個角色的
  展開前綴、15 個場景、31 組骨架、以及 8 組**管線實際送出的**完整 positive/negative。
  `model_prompt_test.py` 改成 `import generate_character as gc` 直接用常數，不再自己抄一份。
- **文件不會再爛掉**：新增 `tests/test_prompt_guide.py`（213 個案例），每一條斷言都從活的常數
  重新推導，8 組範例是**重新呼叫 `_build_prompt_and_negative()`／`build_wan_prompts()` 比對**，
  失敗訊息直接印出可以貼回文件的正確字串。常數那節比對的是「整個 fenced block 相等」而不是
  子字串——子字串檢查會在把 `score_9, score_8_up, score_7_up` 截短成 `score_9, score_8_up`
  時通過（因為完整字串還出現在下面的範例裡），實測確認過這個破綻並改掉。
  另外有一條 meta 測試：`generate_character.py` 新增任何 `*_NEGATIVE`/`*_TAGS`/`*_STYLE`/
  `*_PROMPT` 常數而沒寫進文件就會紅，否則這個檔案會靜悄悄地漏掉新東西。
- **順手修正**：`tests/TEST_PROMPTS.md` 說 Z-Image「極快（~3-4 秒）、原生解析度約 512×768」，
  兩個都錯——`ZIMAGE_WIDTH/HEIGHT` 是 1024×1024，README 的實測是 cfg 1 約 75 秒、本專案用的
  cfg 2 約 155-195 秒；裡面的「第 114-181 行」這類行號引用也改成符號名稱。
- **驗證**：`check.ps1` 全綠，1482 passed（原 1269）。三次刻意改壞（改範例一個字、截短常數
  區塊、改動作 LoRA 的 key）都被抓到並印出正確字串。換行稽核通過（README.md 仍是 CRLF，
  新的 .md/.py 是 LF）。

## 2026-09-17

### 雲端生圖：把本機組好的完整 workflow 送到 RunPod 執行

- **問題**：雲端影片已經可用，但「自訂生圖」與 CLI 的靜態圖**沒有任何上雲的入口**。worker 雖然有
  `image_hq`，但它必須有臉圖、沒有姿勢骨架、checkpoint 綁死在 endpoint，而且 Z-Image、SD1.5、GIF
  都沒有。照高階參數的做法，每個功能都要在 worker 再寫一份，跟本機逐漸漂移。
- **解法**：在既有架構上加第四種工作 `workflow`，**不動**另外三種。本機照常把完整 workflow 組好
  （prompt、安全負面詞、FaceID、骨架、精修全部在本機），整包送去執行。worker 用它自己的
  `_submit_and_wait` 跑，所以量化版選擇、cfg 下限、`/free` 重置都在 GPU 旁邊發生。只要 volume 上有
  模型，骨架、Z-Image、SD1.5、GIF 就自動能上雲，不需要逐功能寫 worker 程式。
- **切換點只有兩個**：`comfyui_client._submit_and_wait` 與 `upload_reference_image`，也就是所有流程
  必經之處。優先序：GUI 勾選（執行緒範圍）> CLI `--backend`（行程範圍）> `GENERATION_BACKEND` >
  預設本機。偵測到 `RUNPOD_POD_ID` 時拒絕開雲端模式，避免 worker 自己再把工作送回 RunPod。
- **worker 不能直接相信收到的圖**，所以新增 `training/workflow_safety.py`，本機送出前與 worker 執行前
  各跑一次：節點類別只能是 repo 模板用到的（擋掉 `SamplerCustom*` 這類可能跳過負面詞的取樣器）；每個
  `negative` 輸入**沿連線往回追**，穿過 ControlNet 等傳遞節點，源頭必須是含年齡保護詞的文字
  （SVD 的圖像條件是唯一例外，它本來就沒有文字編碼器）。先盤點過全部 12 個模板的負面條件來源，
  只有三種，規則剛好涵蓋。
- **參考圖**：雲端沒有共用硬碟，`upload_reference_image` 在雲端模式改成暫存 bytes、以內容雜湊命名，
  跟著引用它的工作一起送。雜湊命名讓 GIF「上傳一次、送出 N 幀」在無狀態的 worker 之間也正確。
- **重用既有程式**：RunPod 的送出、輪詢、取消、逾時、設定檔、送出不重試等全部沿用 `cloud_video.py`。
  唯一的修改是 `RunPodBackend.result` 的副檔名改由 worker 回傳的 `outputKey` 決定（原本寫死 mp4），
  只接受 png／mp4／webm。
- **CLI 隱藏問題**：`generate_character.py` 直接執行時是 `__main__`，雲端模組延遲匯入的會是**另一份**
  `generate_character`，兩份的 `UsageError` 不是同一個類別，錯誤會變成完整 traceback。進入點先把自己
  註冊成 `generate_character`，並補上 `CloudJobFailed` 轉一行錯誤。實測：沒設定時 exit 1、只印一行。
- **驗證**：
  - `check.ps1` 全綠，1269 passed（原 1205）。`test_workflow_safety.py` 用**真實建構器**產出 15 種圖
    （含骨架走 ControlNet、AnimateDiff 加 RIFE、Wan、SVD）全部通過，並逐一證明各種繞過方式會被擋；
    `test_cloud_workflow.py` 涵蓋雲端模式完全不碰本機 ComfyUI、送出的圖帶年齡詞且 cfg ≥ 1.5、不安全
    或缺圖或過大的請求在送出前就擋下、逾時會取消、worker 錯誤原文保留（AnimateDiff OOM 重試靠比對它）。
  - **模擬雲端往返**：本機組出真正要送的請求（HQ + FaceID + 姿勢骨架，2.15 MB），經 JSON 序列化後
    原封不動交給 worker 的程式碼，在本機 ComfyUI 產出 704×1024 的圖，圖片改名、LoadImage 重寫、
    骨架與輸出回收都正確。
  - GUI 實機點過：勾選雲端、沒設定時在啟動本機 ComfyUI 之前就提示缺 RUNPOD_API_KEY 與 endpoint ID。
  - **尚未在真正的雲端 GPU 上跑過**，冷啟動、每張耗時與成本都沒有實測數字。
- **限制**：雲端生圖仍佔 `concurrency_id="gpu"` 這條排隊；進度只有雲端狀態文字；本機 8GB 的限制常數
  （高清 1.5 倍等）照樣套用，大卡沒有自動放寬。
- **附帶發現，這次沒有修**：
  - 「自訂生圖」與「批次生成 GIF」的 Checkpoint 下拉選單預設值 `cyberrealistic_pony` 不在選項清單裡
    （清單裡是 `cyberrealistic_pony (預設 - Pony 系寫實)`），gradio 6.24 下不動下拉選單直接按生成會被擋。
    這是先前就存在的問題，「圖片選擇生圖」分頁寫法正確。
  - **`safe` 分級會漏出泳裝**：模擬往返那張圖分級是 `safe`、prompt 沒提服裝，cyberrealistic_pony 畫出
    高衩泳裝。`SAFE_SAFETY_NEGATIVE` 只擋 `nsfw, nude, naked, explicit, sexual content`，沒有擋泳裝、
    內衣、暴露服裝，而這些照定義屬於 `suggestive`。改全域負面詞會影響所有生成，留待決定。

### 雲端影片：RunPod 跑 Wan 2.2 圖生影片／AnimateDiff，Replicate 跑託管模型 `28de7e0` `9929671`

- **問題**：本機 8GB 卡把影片品質卡死在兩處——AnimateDiff 二段高清上限 768²、只能用 SD1.5 motion
  module；新一代圖生影片模型完全跑不動。只把同一套 AnimateDiff 搬到大卡上，畫質天花板仍是 SD1.5，
  所以**先做新模型**：Wan 2.2 TI2V-5B，拿角色 anchor 或「🎯 圖片選擇生圖」的結果當第一幀。
- **兩個平台刻意不對等**：
  - **RunPod Serverless** 跑本專案自己的 worker。`worker/handler.py` 拆成薄的 S3／進度外殼 +
    新的 `worker/jobs.py`（不 import boto3／runpod，可離線測），支援 `image_hq`（預設，行為不變）、
    `video_wan_i2v`、`video_animatediff`，全部走跟本機同一套 `generate_character`，安全負面詞與
    cfg 下限在伺服器端保證。
  - **Replicate** 跑別人的模型，所以 `training/cloud_video.py` 使用前讀模型輸入格式，**缺負面詞、
    圖片或 cfg（上限 ≥ 1.5）欄位一律拒絕**。cfg 欄位是必要條件：沒有 cfg 控制的模型常是 cfg 1 蒸餾
    模型，負面詞形同虛設。預期多數託管「快速版」模型會被拒。
- **外部細節全部查證，不憑記憶**（2026-09-17）：Wan 設定照 Comfy-Org 官方 `video_wan2_2_5B_ti2v`
  範本（shift 8、20 步、cfg 5、uni_pc／simple、1280×704、121 幀、24 fps），模型網址逐一 HEAD 檢查
  （5B 10.0 GB＋umt5 6.7 GB＋VAE 1.4 GB）；RunPod `/run` 上限 10 MB、`policy.executionTimeout`
  單位毫秒、結果保留 30 分鐘；Replicate data URL 上限 256 KB。Replicate 的 Files API 在官方參考
  文件查不到，所以**沒有使用**，過大的第一幀改成壓成 256 KB 內的 JPEG。刻意不用 cfg 1 的
  lightning／蒸餾 LoRA。
- **順手修掉從沒 build 過的 worker image 裡的潛在錯誤**：基底映像是 cuda12.4.1／torch 2.4，但 lock
  鎖的是 `torch==2.11.0+cu128`（而且那個 wheel 不在 PyPI，要加 PyTorch cu128 索引）；ComfyUI 與節點包
  都追分支名稱，現在全部鎖到本機實際跑的 commit，並補上 worker 從來沒有的 AnimateDiff-Evolved 與
  Frame-Interpolation；`extra_model_paths.yaml` 缺 Wan／AnimateDiff 的模型資料夾；S3 client 沒有
  `endpoint_url`，R2 不能用。
- **成本與可靠性**：逾時、GUI 取消、Ctrl-C 都會先送遠端取消；建立工作的 POST 不重試（回應遺失時重送
  會變成兩個計費工作）；輸出檔名用雲端工作 ID，不再用會跨 session 撞名的 `gui_seed<seed>`；密鑰只讀
  環境變數，設定檔拒存 key／token。GUI 新分頁「☁️ 雲端影片」用自己的 `concurrency_id="cloud"`，
  雲端工作不會卡住本機生成。
- **驗證**：
  - `check.ps1` 全綠，1205 passed（原 1104）。新增 `test_cloud_video.py`（假 HTTP session：狀態轉換、
    每種中止路徑都剛好取消一次、401／402／429 訊息、送出不重試、安全閘門、payload 的安全欄位）、
    `test_worker_handler.py`（斷言 boto3／runpod 沒被 import）、`test_wan_i2v.py`、
    `test_validate_workflow_nodes.py`。
  - 新工具 `training/validate_workflow_nodes.py` 對本機 ComfyUI（62b3c94）的 `/object_info` 檢查，
    不載入模型：12 個模板（含 Wan）0 個未知類別或輸入。用同一份真實 object_info 做突變測試，拼錯的
    輸入、不存在的類別、拼錯的 codec 子選項都有抓到；uni_pc／simple、mp4／h264 確認是合法選項值。
  - GUI 在沒有帳號的狀態下實機點過：狀態列正確列出 4 項缺漏設定、「用角色的 anchor」帶入圖片、
    生成被擋下並說明缺 RunPod key 與 endpoint、無工作時取消給提示、儲存 endpoint 後狀態列更新。
  - **尚未在真正的雲端 GPU 上跑過**（還沒有 RunPod 帳號／Replicate token），冷啟動、每支耗時與成本
    都還沒有實測數字。
- **附帶發現**：Comfy-Org 文件寫 Wan 2.2 5B「用 ComfyUI 原生 offload 可以塞進 8GB VRAM」。這張卡是
  PCIe x1，offload 會非常慢，沒有實測，但代表 Wan 也許能在本機做小規模的畫面驗證。

## 2026-09-13

### 生成進度改成顯示真實步數，不再顯示推估的百分比

- **問題**：Gradio 的進度條是用「同一個 event 前幾次跑了多久」外推出來的 ETA。這在這裡沒有
  參考價值——同一顆按鈕可能是 30 秒的純文字生圖，也可能是 150 秒以上的 hires + FaceDetailer，
  差別只在幾個開關，所以那個百分比在大半個過程裡都是錯的。
- **解法**：ComfyUI 只在 `/ws` 上送真實步數（`{"type":"progress","data":{"value","max","node"}}`），
  `GET /history` 在完成前什麼都沒有，所以顯示步數非得走那個 socket。新增
  `client.progress_reporter()` context manager，listener 掛在 `_submit_and_wait`——CLAUDE.md
  指定的單一改寫點，所以每條流程都自動吃到。callback 是 **thread-local** 而不是模組全域，
  因為 Gradio 每個請求各跑一條 thread，兩個瀏覽器分頁不能互相蓋掉。
- **依賴用 aiohttp**：它已經是 ComfyUI 的依賴、**而且已經在 `comfyui-requirements.lock.txt` 裡**，
  所以 worker image 不受影響（CLAUDE.md 警告過往 `ComfyUI\.venv` 加套件會被 `uv pip freeze`
  進 worker）。**順帶發現**：`websockets` 套件其實沒安裝，所以 `benchmark.py` 的 `WsStageTimer`
  一直靜默失效、從來沒產出過 per-stage 計時。這次沒有修它。
- aiohttp 是**在 listener thread 裡 lazy import**，任何失敗都只是沒有進度、不會讓生成失敗：
  這個模組刻意維持 import 時只依賴 `requests`，而測試用的 `.venv-dev` 根本沒有 aiohttp。
- **階段名稱從 workflow 自己的 `class_type` 解析**，不維護節點 id 表——節點 id 在模板被重新
  匯出時就會全部重編號（`workflow_contracts.py` 就是為這件事存在的，而且它已經點名
  `benchmark.py` 的 `HQ_STAGE_NAMES` 是同一份知識的複製品）。同一種 sampler 出現多次時，
  按**實際執行順序**編號，而不是按節點 id（後者跟執行順序無關）。
- **實測一次完整 HQ 路徑**：`生成 24 步` → `放大 6 步` → `第 2 段生成 20 步` →
  `臉部/手部精修 20 步`，共 70 個進度事件。這四段的性質和解析度都不同，FaceDetailer 的總步數
  還取決於它找到幾張臉和幾隻手——所以進度條只綁在**當前階段**（ComfyUI 有告訴我們該段的總數），
  步數則直接顯示在說明文字上，不假裝知道整個工作還剩多少。
- `tests/test_gui_arity.py` 補上 Gradio 的真實規則：`gr.Progress` 是靠**預設值**偵測的
  （`helpers.py` 的 `isinstance(param.default, Progress)`），不是靠註解，所以只看註解會把
  `progress=gr.Progress()` 誤算成一個少接的 input。

### WD14 Tagger：上傳圖片直接轉成 booru 標籤

- **問題**：GUI 既有的「依圖片產生 Prompt」用 BLIP 出自然語言句子，但預設 checkpoint 是
  `cyberrealistic_pony`，而 Pony 系是**用 booru 標籤訓練的**（CHECKPOINTS 的註解就寫著這件事）。
  想少打字的人拿到的是最不對格式的那一種。
- **解法**：裝 `ComfyUI-WD14-Tagger`，新增 `client.tag_image()`，GUI 在同一個 accordion 加第二顆
  按鈕。**BLIP 保留**——juggernaut 和 SD1.5 要的就是自然語言，兩者是互補不是取代。
- **沒有新增 Python 依賴**：節點只要 `onnxruntime`，而它跟 `huggingface_hub`、`pandas` 都已經
  裝好了，所以 worker lock 同樣不受影響。
- 模型 `wd-swinv2-tagger-v3`（446 MB，v3 中公認最準的中型模型）下載到節點自己的 `models/`。
- `pysssss.user.json`（優先於 `pysssss.json`，所以 `git pull` 節點不會蓋掉）把 `ortProviders`
  **釘死在 CPU**：節點預設 CUDA 優先，但這台只裝了 CPU 版 `onnxruntime`；而且
  `caption_image.py` 當初就刻意跑 CPU，理由是不要讓第二個模型跟正在跑的生成搶 8 GB。
- 走節點自己的 HTTP 路由 `/pysssss/wd14tagger/tag`，不必組 workflow，也就完全不經過
  `_submit_and_wait` 的佇列／變體／cfg 機制。那個路由只讀 ComfyUI 自己的 input/output/temp
  目錄，所以先用既有的 `upload_reference_image()` 上傳。回傳的是 JSON 字串，要用 `.json()`
  取值，`.text` 會連引號一起拿到。
- **實測**：CPU 上單張 3.3–3.5 秒。範例輸出
  `1girl, solo, long hair, looking at viewer, standing, jacket, white shirt, full body, jeans, crossed arms`
  ——連姿勢（`crossed arms`）和單人（`solo`）都抓得到。

## 2026-09-12

### 「圖片選擇生圖」分頁：點縮圖組 prompt，每個模型自動換成它聽得懂的敘述

- **問題**：每個模型的敘述慣例都不一樣——Pony 要 `score_9` 系列品質標籤、SD1.5 男性角色要把
  性別加權重（否則被畫成女生）、Z-Image 吃自然語言。使用者得自己記得哪個模型要加什麼，
  打錯就是白生一張。而且「姿勢」和「臉」在 SDXL 上明明可以用 ControlNet 骨架和 FaceID
  **結構性地鎖住**，用文字描述反而是最弱的做法。
- **解法**：新增分頁，人物／姿勢／場景三個縮圖庫各點一張，`gc.plan_picker()` 依 checkpoint
  翻譯成該模型能接受的輸入：
  - **SDXL / Pony** → anchor 圖走 FaceID、骨架走 ControlNet（真的鎖住，不是文字）
  - **Z-Image / SD1.5** → 這兩個沒有這些 adapter（`_plan_custom` 會直接拒絕），所以自動降級成
    文字：骨架換成它的 `prompt_hint` + `camera`、角色換成外貌描述，並在 GUI 明講哪些被降級了
  - 最終 prompt 即時預覽。預覽是**直接跑真正的管線函式**（`_plan_custom` →
    `_build_prompt_and_negative`）產生的，不是另外拼一份字串，所以不可能跟實際送出的內容不一致
- **順帶修掉的洞**：姿勢庫 31 個裡有 12 個是自動抽取的，`prompt_hint` 是空字串。在有 ControlNet
  的路徑上沒差（骨架自己會講話），但在 Z-Image/SD1.5 上等於**選了姿勢卻什麼都沒要求**。
  已全部補上文字描述，並加測試擋住未來再出現空的。
- **場景庫**（`training/scenes/`，15 個）：縮圖預先生成後 commit，開分頁不用 GPU。
  `tier` 是能見度規則——`safe` 分級下海灘/泳池那幾個場景根本不會出現在圖庫裡，而不是出現了
  再讓負面詞去對抗它。
- **實測（縮圖批次在 8 GB 卡上的兩次卡死）**：原本用 SDXL 原生 1024²，跑到**第 7 張**卡死在
  `VAEDecode`——7.9/8.2 GB、GPU 100%、**沒有拋 OOM**，是靜默換頁到共享記憶體，在 PCIe x1 上
  等於停住。改 768² 後撐到**第 10 張**才發生同樣的事，而且那次 ComfyUI 有 132 秒沒回應 HTTP，
  連客戶端的重試預算都用光。所以壓力不是單張太大，是**同一個 ComfyUI session 連續生成累積的
  記憶體碎片**。最後兩件一起做：768²（解碼 activation 縮到 56%，反正輸出都是 256px）+ 每張
  render 前先 `client.free_vram()`（每張多約 20 秒重載 checkpoint，換來整批能無人看顧跑完）。
  之後每張 12-16 秒、VRAM 穩定在 5.7 GB、溫度 65-73°C。
- **測試**：`test_picker_plan.py`（每個模型家族的翻譯結果、hint 不重複、安全負面詞在所有家族
  都存在）、`test_scene_library.py`（含「JSON 有但縮圖沒 commit 就紅」）、
  `test_pose_library_meta.py`。`test_gui_arity.py` 教會兩件事：`evt: gr.SelectData` 這種由
  Gradio 依型別注入的參數不算 `inputs=`，以及指派給名字的字面清單長度仍可靜態檢查（新分頁
  九個事件共用同一組六個輸入元件，不必把清單複製九次）。

### 翻譯按鈕的 Google Translate 被限流，加 MyMemory 當備援 `bc16bf7`

- **問題**：實測發現 `translate_prompt.py` 唯一用的 Google Translate 免費端點對這台機器的
  IP 直接回 429（連續重試 3 次、換瀏覽器 User-Agent 都一樣），不是瞬間性的限流——「翻譯成
  英文」按鈕整個掛掉，除了自己手動打英文沒有別的辦法。
- **解法**：Google 失敗時自動改用 MyMemory 免費翻譯 API 當備援，兩邊都失敗才報錯（訊息附
  兩邊各自的失敗原因）。套用 MyMemory 時發現兩個要處理的差異：
  - 它沒有 Google `sl=auto` 那種「來源=目標語言就直接不改動」的行為——對已經是英文的輸入
    傳 `autodetect|en` 會被 403（偵測出英文，拒絕英文翻英文），所以純 ASCII 文字直接原樣
    回傳，不呼叫 API。
  - **它自己的語言偵測對短中文片語不穩定**：同一句「蓬鬆的棉被」在不同次呼叫之間一下正確
    判斷成中文、一下又誤判成英文而 403，同樣的輸入結果不一致。這個專案 GUI 是繁體中文，
    含 CJK 表意文字的輸入現在明確指定 `zh-CN` 來源，不信任它的自動偵測；日文、韓文等非
    CJK 的非 ASCII 輸入才繼續用 `autodetect`（沒觀察到這類輸入有同樣的不穩定）。
  - 它回傳的 `responseStatus` 欄位型別不一致（成功時是整數 200，失敗時是字串 `"403"`，都是
    實測到的），改成用字串比較。
- **驗證**：離線加了 10 個 mock 測試涵蓋備援鏈、ASCII 快速路徑、CJK 對 autodetect 的路由、
  `responseStatus` 型別不一致，`check.ps1` 全過（925 passed）。對著真實服務連跑兩輪，確認
  之前不穩定的「蓬鬆的棉被」案例、中文、已是英文、逗號分隔片語、日文全部穩定翻譯正確。

### Z-Image 換 prompt 會爆 VRAM，補上跟 LCM 切換一樣的自動 `/free` `b6043ca`

- **問題**：Z-Image 的主模型（5.9 GB）跟文字編碼器（5.24 GB）加起來超過這張卡的 8 GB
  VRAM，兩個沒辦法同時常駐。同一個 prompt 換 seed 只會用到已經常駐的主模型沒事，但一換
  **不同的** prompt，文字編碼器就要搬回 VRAM 跟主模型擠——沒有先騰出空間的話，這個瞬間疊加
  可能超過 8 GB，直接爆掉或掉到走 PCIe x1 的龜速共享記憶體，而不是 README「Z-Image Turbo」
  章節原本記錄的乾淨換模型。
- **解法**：仿照既有的 LCM ↔ 一般取樣切換保護（`_reset_if_mode_switch`），加了
  `_reset_if_zimage_prompt_changed()`：比對這次送出的 workflow 跟上次執行的
  `CLIPTextEncode` 文字內容，兩者都是 Z-Image、而且 prompt 真的變了才觸發 `/free`；佇列上
  還有別人的工作在跑就跳過（避免把別人正在取樣用的模型卸載掉）。掛在 `_submit_and_wait`
  這個所有流程共用的單一改寫點，跟 `apply_model_variants`、`_reset_if_mode_switch` 同一個
  位置。
- **驗證**：離線加了 9 個測試（觸發／不觸發／同 prompt 換 seed／佇列忙碌時跳過／不會跟
  非 Z-Image workflow 搞混），`check.ps1` 全過（916 passed）。實機冷開 ComfyUI，第一張
  212 秒（完成後 69°C、3595 MB 常駐）；換成不同 prompt 的第二張，log 印出
  `[comfyui] Z-Image 換了 prompt...`（確認真的觸發了），124 秒完成（75°C、3704 MB），
  兩張都沒有 OOM。

### 補上測試、CI 與例外邊界；安全關鍵邏輯去重 `67cda27`..`f11e915`

- **問題**：功能面相當完整，工程面幾乎是裸的。**零自動化測試**，唯一的 CI 只 build worker
  image。好幾個「壞掉才會知道」的隱性契約全靠人眼複查（CLAUDE.md 的「驗證慣例」就是在描述
  這件事）：GUI handler 的參數數量 vs 按鈕 `inputs` 長度、workflow JSON 的 node id ↔
  class_type、fp8 變體規則、年齡／內容安全負面詞。
- **一個真 bug**：`image_api._run_job` 用 `except Exception` 接 `gen_custom()`，但
  `generate_character` 有 18 處用 `raise SystemExit` 表示參數錯誤，而 `SystemExit` 是
  `BaseException`——接不到。驗證失敗會靜靜殺掉 worker thread，job 永遠停在 `pending`，
  輪詢端永遠等不到錯誤。`gui.py` 有同樣的洞（只有 AnimateDiff 那條有 inline try）。
  `worker/handler.py` 早就用 `except BaseException`，正是因為踩過。
  現在 library 層改用 `UsageError`（一般 `Exception`），只有 CLI 的 `__main__` 轉回
  `SystemExit`——實測 stderr 與 exit code 逐位元組不變。
- **安全關鍵邏輯去重**：`gen_video_animatediff` 自己重抄了一份負面詞組裝，而
  `_build_prompt_and_negative` 的 docstring 明講它存在就是為了避免這件事。改成呼叫共用
  builder，但**不能天真地直接換**：AnimateDiff 的 checkpoint key（`sd15_base`）不在
  `SD15_CHECKPOINTS` 裡，直接轉會默默失去 SD1.5 gender weight，所以加了 keyword-only 的
  `gender_weight`。cfg 下限也從兩份副本收斂成 `SAFETY_MIN_CFG`，由 `enforce_min_cfg()` 在
  `_submit_and_wait` 統一套用（11 個模板現有 cfg 全部 ≥ 2.0，今天不改變任何輸出）。
- **測試自己的漏洞**：原本所有年齡安全斷言都是 `AGE_SAFETY_NEGATIVE in negative`，這是
  自我指涉的。**實測：把那個常數清空，628 個測試全部照樣通過**（`"" in 任何字串` 恆真）。
  現在常數的內容本身也被釘住。
- **韌性**：client 原本沒有任何重試，一次暫時性的 `ConnectionError` 就會殺掉一個可能已經跑
  了好幾分鐘、而且伺服器端還在正常算的工作。現在依「重送會不會多花一次生成」分流：冪等的
  讀取（`GET /history`、`/view`、`overwrite=true` 上傳）退避重試 2/4/8/16 秒、連續失敗
  120 秒才放棄；**`POST /prompt` 不冪等**，只在連線被拒／ConnectTimeout（請求證實沒送出）
  時重送，`ReadTimeout` 直接報錯並要使用者先看佇列。逾時與 Ctrl-C 會把孤兒 prompt 從佇列
  移除，只有在 `GET /queue` 證實是自己的 prompt 在跑時才 `/interrupt`（API 形狀是讀
  ComfyUI 原始碼確認的，不是猜的）。
- **併發**：`_submit_and_wait` 全段在 module RLock 內（那段正是非可重入的 module globals
  會變動、以及 LCM 模式切換檢查會 race 的區間）；GUI 五個生成按鈕共用
  `concurrency_id="gpu"`（Gradio 的 `concurrency_limit=1` 是**每個 listener** 各算的，
  兩個分頁本來會同時打同一張卡）。
- **數字**：654 → 903 個離線測試，整套 2.3 秒，不需要 GPU、不需要 ComfyUI、不需要模型權重、
  不需要 torch。CI 在 ubuntu + windows 兩個 runner 上跑同一套，worker image 的 build 有
  `needs: checks` 擋著。graph surgery 那組做過 mutation check：把 `_rewire` 改成 no-op，
  278 個組合中 232 個變紅。
- **注意**：dev 工具（pytest/ruff）裝在**獨立的 `.venv-dev`**，不要裝進 `ComfyUI\.venv`——
  `worker/Dockerfile` 是從 `comfyui-requirements.lock.txt` 安裝的，而那個 lock 是
  `uv pip freeze` 產生的。
- **文件**：README「改程式之前：跑一次檢查」、CLAUDE.md「驗證慣例」


### SDXL / Pony 模型可切換完整版 / 量化版 fp8（選用） `707cb23`

- **問題**：8 GB VRAM + PCIe gen3 x1，模型搬移是主要瓶頸；高清流程連系統 RAM 都會吃緊。
- **做法**：`training/quantize_models.py` 在本機把 4 個 SDXL / Pony checkpoint 轉成 ComfyUI
  的每層量化格式（只量化 transformer 的 Linear 層，約 86% UNet 參數），存成
  `<原檔名>.fp8q.safetensors`，原檔只讀不改。單純 cast 成 fp8 在 Turing 沒用，會被轉回
  fp16；每層量化格式才會被認成 mixed precision 而保持 fp8。改寫點只有
  `comfyui_client._submit_and_wait` 一處，優先序 `--variant` > `MODEL_VARIANT` > 設定檔 >
  完整版。GUI 有每個模型的切換面板，RunPod worker 固定用完整版。
- **實測**（cyberrealistic_pony，同 seed）：主模型上 GPU 4896 → 2791 MB；純文字生圖每張
  36-40 → 40-42 秒；GUI 預設高清每張 167 / 272 / 530 → 145 / 127 / 125 秒（完整版變慢是
  因為記憶體吃緊開始用分頁檔）；高清時 ComfyUI 記憶體 15.5-15.8 → 12.3-13.2 GB；身分
  相似度不變。juggernaut 兩版溫度相近時，取樣每步慢約 15%、整張時間一樣。
- **注意**：骨架姿勢（ControlNet control-lora）一律改用完整版，強制量化版會出全黑圖。
  同一個 seed 在兩版產出的圖不完全一樣（SSIM 0.76-0.95），要重現舊圖請用原本的版本。
- **文件**：README「3c. 量化版模型」、GUI「模型版本」、CLI「量化版模型」

## 2026-09-11

### Z-Image Turbo 純文字生圖 `950e7e7`

- **做法**：Z-Image Turbo（Tongyi-MAI，6B DiT，Apache 2.0）加進 CLI `--checkpoint
  z_image_turbo` 和 GUI 選單。刻意不放進 `CHECKPOINTS`：它要載三個檔案，而其他程式都把
  `CHECKPOINTS` 的值當成單一 checkpoint 檔。
- **實測**（1024²）：載入後 cfg 1 約 75 秒、cfg 2 約 155-195 秒；啟動後第一張要 5-7 分鐘，
  每次換 prompt 都要換 5.4 GB 的文字編碼器和 5.9 GB 的擴散模型。跟 juggernaut 對比，寫實度
  和手部較好、男性角色每張都是男生、看得懂中文也寫得出中文（杯子上的「早安」四張都對，
  SDXL 則畫成沒有人的茶杯）。
- **限制**：只有純文字生圖。沒有 IP-Adapter / FaceID、ControlNet、FaceDetailer 版本，所以
  anchor、姿勢、精修、HQ、GIF 都會拒絕並說明原因。用 CFG 2.0（下限 1.5）而不是官方範本的
  1.0，因為 cfg 1.0 時 ComfyUI 會跳過負面詞，年齡安全負面詞會靜默失效。
- **文件**：README「Z-Image Turbo」

### SD1.5 性別字加權重，男性角色不再被畫成女生 `09f346e`

- **問題**：SD1.5 Realistic Vision 在角色描述比較柔和時（「soft face」等），常把男性角色
  畫成女生；prompt 裡單一個「man」壓不過那些詞。
- **實測**（SD1.5 靜態圖、5 個男性角色 × 4 個 seed，用 InsightFace 判性別）：原本 10/20；
  負面詞加「woman, female」10/20（負面詞已有約 98 個 token，加了幾乎沒作用）；正向加
  「male, man, masculine」14/20；**`(man:1.3)` 19/20**。女性角色四種寫法都是 20/20。
- **做法**：SD1.5 的兩條路徑（AnimateDiff 影片、`gen_custom` 選 SD1.5）把性別字寫成
  `(man:1.3)` / `(woman:1.3)`（`SD15_GENDER_WEIGHT`）。SDXL 的 anchor / variations / 資料集
  prompt 不動，既有 seed 產出不變。影片驗證：jungi 男性影格 7/16 → 16/16、相似度
  0.581 → 0.691。
- **注意**：AnimateLCM（cfg 2）救不回來，jungi 加不加權重都還是女生；男性角色不建議用 LCM。
- **順帶修掉**：`generate_character.py` 還有 6 處用 `os.replace` 搬檔，輸出資料夾在別的
  磁碟時會噴 WinError 17，全部改用 `shutil.move`。
- **文件**：README「男性角色被畫成女生（SD1.5）」

### 切換 LCM / 一般取樣會產生雜訊的 bug `5bb12a3`

- **問題**：同一個 ComfyUI session 裡混用 LCM 和一般取樣，會生出純色雜訊。ComfyUI 啟動後
  先跑的那個模式正常，之後每次跑另一個模式都是雜訊。
- **實測**（taeoh、seed 6001、512 基底，動作量正常是 3-8）：LCM 先跑正常 4.48，接著 v2 是
  雜訊 114；`POST /free` 後 v2 正常 3.57，接著 LCM 雜訊 76。
- **做法**：偵測到模式切換就先 `/free` 重置（會丟掉快取的節點輸出）。離線和實機都驗過：
  LCM → v2 → LCM → SD1.5 靜態圖 → v2 全部正常，且剛好在三次切換時各重置一次。
- **文件**：README「2d. AnimateLCM 快速模式」

### AnimateDiff 臉部變形修正 `4021552`

- **原因一**：臉部精修從來沒有真的放大臉部。`crop_factor` 3.0 讓裁切區塊比整張影格還大，
  `max_size` 768 又把放大倍率壓回 1.0，等於拿整張影格重跑 20 步。改成裁臉框的 1.5 倍、
  `guide_size` 512、12 步、denoise 0.45，並補上漏傳的 `noise_mask_feather`。
- **原因二**：負面詞裡有 `symmetrical face`，等於把模型推向雙眼不對稱、下巴歪斜。影片路線
  改用拿掉這個詞的 `VIDEO_REALISTIC_NEGATIVE`，靜態圖不變。
- **實測**：修正前相似度反而最高（0.685），但逐幀拼圖看得出臉頰浮腫、嘟嘴——InsightFace
  只判「是不是同一個人」，對這種形變不敏感，所以分數只用來確認沒換臉。修正後臉頰和嘴型
  正常、動作量完全保留（5.08）。加強 FaceID 或調低 motion scale 會讓臉更定住，但主要是
  因為畫面不動了，所以維持預設。
- **新工具**：`training/face_similarity.py`，逐幀算臉部相似度並輸出標了分數的臉部拼圖，
  生成時加 `--face-report` 會自動跑。
- **文件**：README「臉部變形排查」

## 2026-09-10

### AnimateDiff 影片輸出優化 + SadTalker 對嘴影片 `ad1f664`

- **做法**：原本只有 512×512、16 幀的 vp9 webm。改成分階段輸出，每段關掉就從工作流程移除：
  1.5 倍高清第二段（面積上限 768²，仍經過 motion module）、影片臉部精修、逐幀 ESRGAN 放大
  到長邊 1024、選用 RIFE 補幀、h264 mp4 輸出。預設 checkpoint 從純 SD1.5 換成已安裝的
  Realistic Vision。
- **實測**（seed 6001、16 幀）：不高清不精修不放大 69 秒 @512²；預設高清 20 步 693 秒；
  高清 10 步 526 秒、峰值 6.5 GB VRAM（跟 20 步的平均影格差只有 1.41/255，所以 10 步成為
  預設）；LCM 8 步 480 秒（高清、VAE、ESRGAN 的時間不會縮，所以省得有限）；RIFE ×4 @16fps
  得到 61 幀 3.8 秒（RIFE 產出是 15×m+1 幀，不是 16×m）。
- **新增**：`training/talking_head.py` 把 SadTalker 包成 `talk` 指令和 GUI 區塊，用
  subprocess 呼叫 SadTalker 自己的 Python 3.10 venv（不 import，也不需要 ComfyUI 在跑）。
- **文件**：README「AnimateDiff 動態影片」「會講話的嘴型影片（SadTalker）」

## 更早（一行摘要）

| 日期 | commit | 內容 |
|---|---|---|
| 2026-09-09 | `b6fec49` | GUI 需要時自動啟動 ComfyUI，不必事先開好 |
| 2026-09-09 | `2358e16` | 骨架庫在各 checkpoint 的實測，並更正一個寫錯的說法 |
| 2026-09-09 | `db9cea0` | 擋掉負面詞裡重複的主體詞 |
| 2026-09-09 | `d6f3d33` | 會把骨架裁掉的畫布尺寸直接拒絕 |
| 2026-09-09 | `97cc69d` | 重建 6 張在膝蓋被裁掉的骨架的腿部 |
| 2026-09-09 | `853ba36` | 新增 14 個純骨架庫姿勢（跪、蹲、斜躺、騰空） |
| 2026-09-09 | `c8e5274` | ControlNet OpenPose 骨架庫，用來壓住 checkpoint 壓不住的姿勢 |
| 2026-09-09 | `5ccc794` | 姿勢／角度標籤參考包產生器與實測結果 |
| 2026-09-08 | `448151d` | 各 checkpoint 的 prompt 語法實測與 prompt 食譜 |
| 2026-09-08 | `99622cc` | HQ 兩段式流程、RunPod LoRA 訓練、RunPod serverless worker |
| 2026-08-23 | `d4a9e6a` | web：provider-types 與 replicate / runpod 產生器骨架（WIP） |
| 2026-08-23 | `09fcb23` | 把既有的 web/ Amplify Gen 2 骨架納入版控 |
| 2026-08-21 | `c2aa8a5` | 初始 commit：ComfyUI 生成流程、GUI、訓練設定 |
