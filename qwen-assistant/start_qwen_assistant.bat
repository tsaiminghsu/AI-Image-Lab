@echo off
rem 一鍵啟動獨立版 Qwen 多模態助手（http://127.0.0.1:7870），完全不依賴 AI Image Lab 或 ComfyUI
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:7870/ | Out-Null; exit 0 } catch { exit 1 }"
if not errorlevel 1 (
    echo [Qwen Assistant] 已經在 7870 埠口執行中，直接開啟瀏覽器...
    start "" http://127.0.0.1:7870/
    timeout /t 2 >nul
    exit /b 0
)

if not exist ".venv\Scripts\python.exe" (
    echo [Qwen Assistant] 找不到獨立虛擬環境 .venv\Scripts\python.exe
    echo 請先執行：uv venv .venv --python 3.12 ^&^& uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    pause
    exit /b 1
)

start "" /min powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -Command "$url = 'http://127.0.0.1:7870/'; for ($i = 0; $i -lt 60; $i++) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 $url | Out-Null; Start-Process $url; break } catch { Start-Sleep -Seconds 1 } }"
".venv\Scripts\python.exe" app.py
echo.
echo [Qwen Assistant] 服務已停止。
pause
