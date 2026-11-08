# Prompt 工具模組說明

這份文件說明三個模組的用途、呼叫方式和目前執行的規則：

- [`content_gate.py`](content_gate.py)：在文字送到模型或生圖流程前，檢查目前啟用的字詞。
- [`prompt_chat.py`](prompt_chat.py)：提供 GUI 使用的本地 Qwen 對話介面，協助整理圖片或影片構想。
- [`prompt_rewrite.py`](prompt_rewrite.py)：把中文圖片情境改寫成 Pony 與 Z-Image 各自使用的英文 prompt。

生圖 prompt 的模型標籤、組裝後的範例和用詞，另見 [`PROMPT_GUIDE.md`](PROMPT_GUIDE.md)。

## 三者如何配合

```mermaid
flowchart LR
    A[中文圖片情境] --> B[content_gate.check]
    B --> C[prompt_rewrite.rewrite]
    C --> D[本地 Ollama / Qwen]
    D --> E[檢查 JSON、語言、長度與字詞]
    E --> F[Pony tags + Z-Image 句子]
    F --> G[生圖流程繼續組裝 prompt 並送交 ComfyUI]

    H[聊天訊息] --> I[content_gate.check]
    I --> J[prompt_chat.chat]
    J --> K[本地 Ollama / Qwen]
    K --> L[content_gate.check]
    L --> M[回覆交給 GUI 顯示或擷取區塊]
```

`content_gate` 也會被 H3 構想、影片描述及 prompt 調整等其他模組使用；它不是只有 `prompt_chat` 和 `prompt_rewrite` 才會呼叫。

## `content_gate.py`

### 用途與介面

這是文字比對閘門，不會呼叫模型或 ComfyUI：

```python
import content_gate

terms = content_gate.found_terms("a pre-teen character")
content_gate.check("一段要送出的文字", "另一段也要檢查的文字")
```

- `found_terms(text)` 回傳去重、排序後的命中字詞清單；傳入 `None` 或空值會當成空字串。
- `check(*texts)` 逐段檢查，沒有命中時回傳 `None`；有命中時以 `generate_character.UsageError` 中止，訊息列出最多五個命中詞。
- 沒有略過檢查的參數。呼叫端通常在翻譯、模型請求或 GPU 工作之前先檢查；生成文字的模型或翻譯器回傳內容也應再檢查。

### 目前啟用的字詞

目前 `ENGLISH` 與 `CHINESE` 的程式值只有：

| 欄位 | 啟用字詞 | 比對方式 |
|---|---|---|
| `ENGLISH` | `pre-teen` | 不分英文大小寫；字詞左右不能緊鄰英文字母 |
| `CHINESE` | `正太` | 直接比對中文字串 |

檔案裡較長的中英文詞表目前都在註解中，**不會參與比對**。因此這個模組是字面詞彙比對，不是語意分類器；不能由它推論其他性或年齡相關措辭也會被攔截。若修改詞表，請以 `ENGLISH`、`CHINESE` 兩個實際程式值為準。

## `prompt_chat.py`

### 用途

此模組不依賴 Gradio 元件，負責把對話整理成 Ollama `/api/chat` 請求，並回傳通過輸出檢查的回覆。GUI 的圖片構想聊天和導演台聊天會呼叫它；GUI 負責維護及顯示對話歷史、動畫狀態，以及把回覆區塊填入欄位。

主要介面：

```python
reply = prompt_chat.chat(history, "幫我整理一個咖啡廳的畫面")
prompt = prompt_chat.extract_block(reply, "prompt")
motion = prompt_chat.extract_block(reply, "motion")
```

`chat(history, message, ...)` 回傳回覆字串。`history` 使用 `{ "role": "user" | "assistant", "content": ... }` 訊息；可選參數包括 `model`、`url`、`system_extra` 和 `format_text`。`format_text` 會取代預設的區塊格式說明；GUI 導演台用它傳入自己的格式。

### 對話整理與回覆格式

- 單則新訊息不可空白，最多 `MAX_MESSAGE_CHARS`（1500）字元。
- `clean_history()` 最多保留最近 12 則 user/assistant 訊息，每則截到 1500 字元；忽略其他 role 和空白訊息。
- 歷史整理會移除 GUI 的「思考中」狀態、內容閘門通知及其被擋下的上一則使用者訊息，也會移除設定/微調附註及舊的設定、微調區塊，避免把工具註記當成模型說過的話。
- 預設區塊格式由 `BLOCK_FORMAT` 提供；標準擷取種類為 `prompt` 和 `motion`。`extract_block(text, kind)` 取最後一個指定種類的 fenced block、合併其中空白；沒有找到時回傳 `None`，其他 `kind` 會引發 `ValueError`。

### 請求與錯誤

- 預設模型是 `h3_idea.DEFAULT_MODEL`，目前為 `hf.co/HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive:Q4_K_M`。呼叫會送出非串流請求，`think=False`、temperature `0.6`、context `4096`。
- 呼叫前檢查使用者訊息，取得回覆後再檢查模型輸出。使用者訊息或回覆被擋時會丟棄該回覆並引發 `ChatBlocked`（也是 `ChatError`）；空白輸入、超長訊息、模型不可用或請求失敗則引發 `ChatError`。
- 若現有 Ollama 沒有指定模型，預設會嘗試啟動本機 Ollama；傳入 `starter=None` 可停用自動啟動。Ollama 位址選擇、模型資料夾和啟動條件由 `h3_idea` 管理。
- `keep_alive` 由 `gpu_topology.llm_keep_alive()` 決定：Qwen 使用獨立 GPU 時設為 `10m`；與生圖共用 GPU 時設為 `0`，讓模型在請求後卸載。

### 目前有效的系統提示

目前 `SYSTEM` 常數只有一段角色提示開頭；緊接在下方、內容較完整的版本是註解，**不會送給模型**。由於有效的 `SYSTEM` 沒包含 ` ```prompt`，標準呼叫會另外附上 `BLOCK_FORMAT`，但不能把註解中的年齡、性內容或其他規則視為目前生效的 system prompt。若需調整對話行為，請檢查有效的 `SYSTEM`、`BLOCK_FORMAT`，以及 GUI 傳入的 `system_extra` / `format_text`。

## `prompt_rewrite.py`

### 用途與介面

把一段中文圖片情境交給本地 Ollama/Qwen，產生兩個描述同一畫面的英文 prompt：

```python
pony_prompt, zimage_prompt = prompt_rewrite.rewrite("坐在圖書館看書的女生")
```

- `pony_prompt`：給 Pony/SDXL 使用的逗號分隔英文 tags。
- `zimage_prompt`：給 Z-Image 使用的自然語言英文句子。

GUI 的 Pony × Z-Image 單張、批次及人物產生流程會使用這個介面；中文情境且啟用 Qwen 改寫時才呼叫。此模組只負責改寫，不負責提交 ComfyUI 工作。下游生成程式會再處理 prompt 組裝及生成。

### 輸入、模型輸出與驗證

- 輸入去除頭尾空白後不可為空，最多 `MAX_IDEA_CHARS`（300）字元；送出前會呼叫 `content_gate.check()`。
- 要求模型回傳含 `pony` 和 `zimage` 欄位的 JSON。`SYSTEM` 要求 Pony 欄位是一行、最多 40 個英文 tag；Z-Image 欄位是描述同一畫面的兩到三句英文。它也要求人物設定為成人，並避免自行添加情境未提及的物件。預設設定是 `format="json"`、`think=False`、temperature `0`、seed `0`、context `4096`，用固定取樣設定減少同一情境改寫結果的變動。
- 兩個欄位都會修剪，並限制在 `MAX_PART_CHARS`（600）字元。過長時優先在句尾標點或逗號等位置截短，找不到合適位置時可能按空格或直接截斷。
- 每個欄位必須非空、不得含 CJK 字元、引號，或以指定形式出現的 `score_數字`、`source_`、`rating_` 標籤。這是程式實際執行的格式檢查；system prompt 中其他文字要求不等同於額外的程式驗證。
- 解析通過後，兩個欄位都會再交給 `content_gate.check()`；命中時不會回傳 prompt。

`rewrite()` 回傳 `(pony_prompt, zimage_prompt)`。無效輸入、模型 JSON/欄位格式錯誤、欄位驗證失敗或模型無法使用時會引發 `RewriteError`（繼承自 `generate_character.UsageError`）。內容閘門也會引發 `UsageError`。

### Ollama 的連線和生命週期

`rewrite()` 預設會先尋找已執行且載有指定模型的 Ollama；沒有時會透過 `h3_idea.start_own_ollama()` 嘗試啟動本機服務。模型必須已安裝在本機可找到的 Ollama 模型資料夾中；這個函式不會替使用者下載模型。傳入 `starter=None` 可停用自動啟動。使用共用 GPU 時，自行啟動的服務會在這次工作後停止；Qwen 使用獨立 GPU 時，服務會維持執行以供重用。

Ollama 位址可由 `url` 參數或 `OLLAMA_URL` 指定；未指定時由 `h3_idea.find_ollama()` 依 GPU 配置選擇服務位址。`keep_alive` 同樣透過 `gpu_topology.llm_keep_alive()` 計算，並非在所有 GPU 配置下都固定為 `0`。

### 命令列

在專案根目錄執行：

```powershell
ComfyUI\.venv\Scripts\python.exe training\prompt_rewrite.py --idea "坐在圖書館看書的女生"
```

可用 `--model MODEL_NAME` 指定另一個已安裝的 Ollama 模型。成功時會分別輸出 `PONY:` 和 `ZIMAGE:`；CLI 將 `UsageError` 轉成命令列錯誤訊息。執行這個指令只會改寫 prompt，不會生成圖片。

## 修改時的對照重點

- 改內容閘門時，同步確認 `content_gate.py` 的有效 regex、使用它的呼叫點，以及本文件的「目前啟用的字詞」一節。
- 改聊天格式時，同步確認 GUI 的區塊擷取按鈕；圖片構想聊天使用 `prompt` / `motion`，其他 GUI 聊天可透過 `format_text` 指定不同格式。
- 改重寫 JSON 欄位或輸出限制時，同步確認 `parse_reply()`、GUI 使用 Pony/Z-Image 兩個結果的路徑，以及 [`PROMPT_GUIDE.md`](PROMPT_GUIDE.md) 是否仍相符。
