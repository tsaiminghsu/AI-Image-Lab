@echo off
rem Double-click: check Docker (start it if needed), start Open WebUI, Ollama and the concept tool server,
rem load the Qwen chat model, then open the browser. All the logic is in training\start_concept_webui.ps1.
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "training\start_concept_webui.ps1" %*
echo.
pause
