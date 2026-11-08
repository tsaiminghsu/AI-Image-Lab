@echo off
rem Double-click: type a prompt, get a Z-Image picture with the male-portrait LoRA (ComfyUI starts by itself).
chcp 65001 >nul
cd /d "%~dp0training"
if not exist "..\ComfyUI\.venv\Scripts\python.exe" (
    echo Cannot find ..\ComfyUI\.venv\Scripts\python.exe
    pause
    exit /b 1
)
set PYTHONUTF8=1
"..\ComfyUI\.venv\Scripts\python.exe" lora_portrait.py %*
echo.
pause
