# One-click start for the short-drama concept flow in Open WebUI:
#   Docker Desktop -> open-webui container -> concept_api tool server (127.0.0.1:7863) -> browser.
# It never starts ComfyUI or touches the GPU (the tool server starts ComfyUI itself, only after a confirmed
# generate_candidates). The Open WebUI registration of the tool server lives in the container's volume, so it
# only has to be done once; this script only brings the pieces up.
#
#   powershell -ExecutionPolicy Bypass -File training\start_concept_webui.ps1 [-NoBrowser] [-NoWarm]
#
# After Ollama is up it also loads the chat model (Ollama itself loads nothing until the first message, so the first
# reply would wait 10-20 s). -NoWarm skips that. It is skipped on its own when the card has less than 9 GB free, so it
# never competes with a running image job. Model: $env:CONCEPT_CHAT_MODEL (default: the Q4_K_M HauhauCS Qwen3.5 9B that
# Open WebUI is configured for), kept for $env:CONCEPT_WARM_KEEP_ALIVE (default 5m).

param([switch]$NoBrowser, [switch]$NoWarm)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$port = if ($env:CONCEPT_API_PORT) { $env:CONCEPT_API_PORT } else { "7863" }
$apiUrl = "http://127.0.0.1:$port"
$webUrl = "http://localhost:3000"
$container = "open-webui"
$python = Join-Path $repo "ComfyUI\.venv\Scripts\python.exe"
$dockerExe = @("$env:LOCALAPPDATA\Programs\DockerDesktop\Docker Desktop.exe", "C:\Program Files\Docker\Docker\Docker Desktop.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
$logDir = Join-Path $repo "outputs\logs"

# Port 8188 is reserved by Windows on this machine, so the tool server's own ComfyUI uses 9188.
if (-not $env:COMFYUI_URL) { $env:COMFYUI_URL = "http://127.0.0.1:9188" }
# Windows also reserves ranges that swallow Ollama's default 11434 (it moves on reboot), so Ollama runs on a fixed port
# well outside those ranges. Open WebUI's Ollama connection must point at host.docker.internal:<this port> (set once).
$ollamaPort = if ($env:CONCEPT_OLLAMA_PORT) { $env:CONCEPT_OLLAMA_PORT } else { "21434" }
$ollamaUrl = "http://127.0.0.1:$ollamaPort"
$env:OLLAMA_URL = $ollamaUrl

function Test-Url($url, $seconds = 5) {
    try { return (Invoke-WebRequest -UseBasicParsing $url -TimeoutSec $seconds).StatusCode -eq 200 } catch { return $false }
}

function Wait-Until($label, [scriptblock]$check, $seconds) {
    $deadline = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $deadline) {
        if (& $check) { return $true }
        Start-Sleep 3
    }
    Write-Host "  等了 $seconds 秒仍然沒好：$label" -ForegroundColor Red
    return $false
}

function Stop-Here($message) {
    Write-Host $message -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $python)) { Stop-Here "找不到 $python" }

# 1. Docker Desktop
Write-Host "[1/5] Docker Desktop"
docker info *> $null
if ($LASTEXITCODE -ne 0) {
    if (-not $dockerExe) { Stop-Here "Docker 沒有在跑，也找不到 Docker Desktop，請自己開啟後再執行。" }
    Write-Host "  Docker 沒開，正在啟動（最多等 3 分鐘）..."
    Start-Process $dockerExe
    $ready = Wait-Until "Docker 就緒" { docker info *> $null; $LASTEXITCODE -eq 0 } 180
    if (-not $ready) { Stop-Here "Docker Desktop 沒有在時間內就緒。" }
}
Write-Host "  Docker 已就緒"

# 2. Open WebUI container (created earlier; this never creates or deletes one)
Write-Host "[2/5] Open WebUI 容器"
docker inspect $container *> $null
if ($LASTEXITCODE -ne 0) { Stop-Here "找不到名為 $container 的容器，請先照 OPEN_WEBUI.md 建立。" }
if ((docker inspect $container --format "{{.State.Running}}") -ne "true") {
    docker start $container | Out-Null
}
$up = Wait-Until "Open WebUI 回應" { Test-Url $webUrl } 150
if (-not $up) { Stop-Here "Open WebUI 沒有回應 $webUrl" }
Write-Host "  Open WebUI 已就緒 $webUrl"

# 3. Ollama on the fixed port. `ollama serve` only opens the API; it loads no model, so the GPU stays idle.
Write-Host "[3/5] Ollama（$ollamaUrl）"
# A force-killed Ollama leaves its model runner (llama-server) behind: it keeps the chat model in video memory (7.4 GB on
# 2026-10-17) where no Ollama can unload it. A runner whose parent is gone serves nobody, so stop it.
Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" | Where-Object { -not (Get-Process -Id $_.ParentProcessId -ErrorAction SilentlyContinue) } | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    Write-Host "  清掉沒有 Ollama 管的模型程式 pid $($_.ProcessId)（它佔著顯示卡）" -ForegroundColor Yellow
}
if (-not (Test-Url "$ollamaUrl/api/tags")) {
    $ollama = (Get-Command ollama -ErrorAction SilentlyContinue).Source
    if (-not $ollama) { Stop-Here "找不到 ollama 指令。" }
    $env:OLLAMA_HOST = "127.0.0.1:$ollamaPort"
    # Ollama picks a 4096-token context on an 8 GB card, but Open WebUI sends the 11 tool definitions plus the system
    # prompt (about 6,200 tokens) with every message, and tool results such as list_scenes (about 3,800 tokens for one story) add more, so a 16k window filled up and a
    # tool call was cut off mid-JSON (2026-10-15). 32k costs only ~0.6 GB more VRAM (measured: Q4_K_M 6.15 -> 6.72 GB).
    $env:OLLAMA_CONTEXT_LENGTH = if ($env:CONCEPT_OLLAMA_CTX) { $env:CONCEPT_OLLAMA_CTX } else { "32768" }
    # Ollama keeps a model for 5 minutes after its last use. The chat reply that follows an image job loads the chat model
    # straight back (6-8 GB of the 16 GB card) and it then sits there, which is also what made a job wait out Ollama's
    # timer and fail on 2026-10-17. Two minutes covers the gap between two turns of a conversation and frees the card
    # sooner; the cost is about 8-10 s to load the model again after a longer pause.
    $env:OLLAMA_KEEP_ALIVE = if ($env:CONCEPT_OLLAMA_KEEP_ALIVE) { $env:CONCEPT_OLLAMA_KEEP_ALIVE } else { "2m" }
    # OLLAMA_MODELS can point at an empty folder while the pulled models sit elsewhere (seen here: D:\AI\Models\Ollama is
    # empty, qwen3.5:9b is in D:\Ollama\Models), so serve from the first candidate that actually holds a manifest.
    $candidates = @($env:OLLAMA_MODELS, [Environment]::GetEnvironmentVariable("OLLAMA_MODELS", "User"), "D:\Ollama\Models") |
        Where-Object { $_ } | Select-Object -Unique
    foreach ($dir in $candidates) {
        $manifests = Join-Path $dir "manifests"
        if ((Test-Path $manifests) -and (Get-ChildItem $manifests -Recurse -File -ErrorAction SilentlyContinue | Select-Object -First 1)) {
            $env:OLLAMA_MODELS = $dir
            break
        }
    }
    Write-Host "  模型資料夾：$env:OLLAMA_MODELS"
    New-Item -ItemType Directory -Force $logDir | Out-Null
    $olog = Join-Path $logDir "ollama_serve.log"
    Start-Process -FilePath $ollama -ArgumentList "serve" -WindowStyle Hidden -RedirectStandardOutput $olog -RedirectStandardError "$olog.err"
    Remove-Item Env:\OLLAMA_HOST
    $okOllama = Wait-Until "Ollama 回應" { Test-Url "$ollamaUrl/api/tags" } 40
    if (-not $okOllama) {
        if (Test-Path "$olog.err") { Get-Content "$olog.err" -Tail 8 }
        Stop-Here "Ollama 沒有起來，記錄在 $olog"
    }
}
$models = (Invoke-RestMethod "$ollamaUrl/api/tags").models.name -join ", "
Write-Host "  Ollama 在跑，模型：$models"

if (-not $NoWarm) {
    $chat = if ($env:CONCEPT_CHAT_MODEL) { $env:CONCEPT_CHAT_MODEL } else { "hf.co/HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive:Q4_K_M" }
    $keep = if ($env:CONCEPT_WARM_KEEP_ALIVE) { $env:CONCEPT_WARM_KEEP_ALIVE } else { "5m" }
    $have = @((Invoke-RestMethod "$ollamaUrl/api/tags").models.name)
    $loadedNow = @((Invoke-RestMethod "$ollamaUrl/api/ps").models.name)
    $freeMib = [int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
    if ($have -notcontains $chat) {
        Write-Host "  預先載入略過：Ollama 裡沒有 $chat" -ForegroundColor Yellow
    } elseif ($loadedNow -contains $chat) {
        Write-Host "  聊天模型已經載入"
    } elseif ($freeMib -gt 0 -and $freeMib -lt 9000) {
        Write-Host "  預先載入略過：顯示卡只剩 $freeMib MiB（有生圖或別的程式在用），第一則訊息時才會載入" -ForegroundColor Yellow
    } else {
        Write-Host "  載入聊天模型（約 10-20 秒）..."
        # num_ctx must equal what Open WebUI sends, or Ollama reloads the model on the first message
        $body = @{ model = $chat; prompt = ""; keep_alive = $keep; options = @{ num_ctx = $(if ($env:OLLAMA_CONTEXT_LENGTH) { [int]$env:OLLAMA_CONTEXT_LENGTH } else { 32768 }) } } | ConvertTo-Json -Depth 4
        try {
            Invoke-RestMethod "$ollamaUrl/api/generate" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 180 | Out-Null
            Write-Host "  聊天模型已載入（閒置 $keep 後自動卸載）"
        } catch {
            Write-Host "  聊天模型載入失敗，第一則訊息時會再試：$($_.Exception.Message)" -ForegroundColor Yellow
        }
    }
}

# 4. Tool server, detached so it survives this window and the Claude session
Write-Host "[4/5] 工具伺服器（concept_api）"
if (Test-Url "$apiUrl/openapi.json") {
    Write-Host "  已經在跑，沿用"
} else {
    New-Item -ItemType Directory -Force $logDir | Out-Null
    $log = Join-Path $logDir "concept_api.log"
    Start-Process -FilePath $python -ArgumentList "training\concept_api.py" -WorkingDirectory $repo `
        -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    $ok = Wait-Until "工具伺服器回應" { Test-Url "$apiUrl/openapi.json" } 60
    if (-not $ok) {
        if (Test-Path "$log.err") { Get-Content "$log.err" -Tail 15 }
        Stop-Here "工具伺服器沒有起來，記錄在 $log"
    }
    Write-Host "  已啟動 $apiUrl（記錄 $log）"
}

# 4. Can the container reach the tool server, and is the chat model's backend (Ollama) up?
Write-Host "[5/5] 連線檢查"
$probe = "import urllib.request;print(urllib.request.urlopen('http://host.docker.internal:$port/openapi.json',timeout=10).status)"
$reach = (docker exec $container python -c $probe 2>$null | Select-Object -Last 1)
if ($reach -eq "200") { Write-Host "  容器連得到工具伺服器" } else { Write-Host "  容器連不到工具伺服器（host.docker.internal:$port）" -ForegroundColor Yellow }
$probe2 = "import urllib.request;print(urllib.request.urlopen('http://host.docker.internal:$ollamaPort/api/tags',timeout=10).status)"
$reachOllama = (docker exec $container python -c $probe2 2>$null | Select-Object -Last 1)
if ($reachOllama -eq "200") { Write-Host "  容器連得到 Ollama" } else { Write-Host "  容器連不到 Ollama（host.docker.internal:$ollamaPort）" -ForegroundColor Yellow }

Write-Host ""
Write-Host "完成。顯示卡沒有被動用；要生圖時由聊天裡的工具啟動 ComfyUI。" -ForegroundColor Green
Write-Host "Open WebUI 的 Ollama 連線要指向 http://host.docker.internal:$ollamaPort（只要設一次）。"
Write-Host "提醒：生圖期間盡量不要聊天（聊天模型和生圖共用同一張 16 GB 顯示卡）。"
if (-not $NoBrowser) { Start-Process $webUrl }
