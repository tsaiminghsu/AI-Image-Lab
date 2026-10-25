@echo off
rem Double-click to start Caption Editor Lite at http://127.0.0.1:7865 (local only).
rem First run: creates backend\.venv with uv and builds the frontend with npm (needs internet once).
rem   start.bat --rebuild   rebuild the frontend after changing its source.
rem Close this window to stop the editor.
setlocal
cd /d "%~dp0"
set URL=http://127.0.0.1:7865/

powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 %URL%api/health | Out-Null; exit 0 } catch { exit 1 }"
if not errorlevel 1 (
    echo [caption_editor] Already running - opening it in the browser.
    start "" %URL%
    timeout /t 3 >nul
    exit /b 0
)

if not exist "backend\.venv\Scripts\python.exe" (
    where uv >nul 2>nul || (
        echo [caption_editor] uv not found. Install it from https://docs.astral.sh/uv/ and run this again.
        pause
        exit /b 1
    )
    echo [caption_editor] Creating backend\.venv ...
    uv venv backend\.venv --python 3.11 || goto :fail
    uv pip install --python backend\.venv\Scripts\python.exe -r backend\requirements.txt || goto :fail
)

set NEED_BUILD=
if not exist "frontend\out\index.html" set NEED_BUILD=1
if "%~1"=="--rebuild" set NEED_BUILD=1
if defined NEED_BUILD (
    where npm >nul 2>nul || (
        echo [caption_editor] npm not found. Install Node.js 20 or newer and run this again.
        pause
        exit /b 1
    )
    echo [caption_editor] Building the frontend ...
    pushd frontend
    if not exist "node_modules" (
        call npm install --no-audit --no-fund || (popd & goto :fail)
    )
    set NEXT_TELEMETRY_DISABLED=1
    call npm run build || (popd & goto :fail)
    popd
)

start "" /min powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -Command "for ($i = 0; $i -lt 60; $i++) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 '%URL%api/health' | Out-Null; Start-Process '%URL%'; break } catch { Start-Sleep -Seconds 1 } }"
"backend\.venv\Scripts\python.exe" backend\run.py
echo.
echo [caption_editor] The editor has stopped.
pause
exit /b 0

:fail
echo.
echo [caption_editor] Setup failed - see the messages above.
pause
exit /b 1
