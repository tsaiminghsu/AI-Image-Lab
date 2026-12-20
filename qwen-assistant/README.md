# Qwen 獨立多模態助手（Standalone Qwen Assistant）

完全獨立於 AI Image Lab 與 ComfyUI 的通用本機 AI 工作台，可隨時整個資料夾搬移至任意位置獨立運行。

## 核心特色
- **多模態看圖與文件閱讀**：原生支援附加圖片（PNG / JPG / WebP 視覺問答與中英 OCR）及文件（PDF、TXT、Markdown、CSV、JSON、各式程式碼）。
- **雙模式切換**：
  - `💬 純對話模式`：純文字＋看圖＋讀檔，不載入工具、速度最快、絕不誤觸發外部動作。
  - `🤖 Agent 工具模式`：可自由勾選啟用外掛，自動多步驟呼叫工具並彙整結果。
- **可擴充外掛系統（`plugins/`）**：只要在 `plugins/` 新增 `*_plugin.py` 並實作 `register(registry, context)`，重啟即自動載入，無需改動核心程式。內建 4 個外掛：
  1. `files_plugin.py`：鎖定在 `workspace/` 內的安全檔案列表、讀取、搜尋與寫筆記工具。
  2. `python_plugin.py`：隔離子程序 Python 沙盒（具超時保護與獨立工作目錄 `workspace/scratch/`）。
  3. `web_plugin.py`：公開網頁抓取摘要與搜尋（內建 SSRF 防護，拒絕內網／localhost）。
  4. `bridge_plugin.py`：選配外部 HTTP 服務橋接（預設關閉，僅連線 `config.json` 白名單服務，如本機 AI Image Lab，不綁死）。
- **多角色工作流與自訂角色**：內建 5 種專業角色（通用全能、程式碼工程師、寫作翻譯、文件資料分析、Prompt 設計師），並可在介面直接新增／刪除自訂角色。
- **多對話管理與匯出**：自動儲存歷史對話（`data/conversations/`），支援開新對話、切換、重新命名、刪除與匯出 Markdown。
- **獨立環境與智慧雙卡管理**：使用獨立 `.venv`（僅輕量依賴，不含 PyTorch／ComfyUI）；支援偵測本機 Ollama 或自動於獨立埠口（預設 `21436`）啟動並可優先配置於副卡。

## 快速啟動
1. 雙擊 `start_qwen_assistant.bat`（或執行 `.venv\Scripts\python.exe app.py`）。
2. 瀏覽器自動開啟 `http://127.0.0.1:7870`。

## 搬移成獨立專案
此資料夾對上層目錄 **零相依**。日後若想獨立出去，直接將整個 `qwen-assistant` 資料夾複製或搬移到任意目錄（例如 `D:\Qwen-Assistant`）即可直接執行。

## 新增自訂外掛範例
在 `plugins/my_tool_plugin.py` 建立：
```python
from core.registry import PluginContext, PluginMeta, ToolRegistry

def register(registry: ToolRegistry, context: PluginContext) -> None:
    registry.register_plugin(
        PluginMeta(id="my_tool", label="🛠️ 我的工具", description="自訂擴充功能", default_enabled=True)
    )
    registry.register_tool(
        name="say_hello",
        plugin_id="my_tool",
        description="向指定對象打招呼",
        parameters={"name": "對象名稱"},
        handler=lambda name="世界": f"你好，{name}！",
    )
```
