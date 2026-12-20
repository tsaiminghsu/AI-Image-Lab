"""Standalone NVIDIA GPU discovery and optional Ollama CUDA_VISIBLE_DEVICES selection."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class GPUInfo:
    index: int
    name: str
    vram_total_mib: int
    vram_used_mib: int
    temperature_c: int | None = None

    @property
    def vram_free_mib(self) -> int:
        return max(0, self.vram_total_mib - self.vram_used_mib)

    def label(self) -> str:
        temp = f", {self.temperature_c}°C" if self.temperature_c is not None else ""
        return f"GPU {self.index}: {self.name} ({self.vram_used_mib}/{self.vram_total_mib} MiB{temp})"


def detect_gpus(runner=subprocess.check_output) -> list[GPUInfo]:
    """Query local NVIDIA GPUs via nvidia-smi. Returns [] gracefully if unavailable."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        raw = runner(
            [
                exe,
                "--query-gpu=index,name,memory.total,memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    gpus: list[GPUInfo] = []
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            total = int(float(parts[2]))
            used = int(float(parts[3]))
            temp = int(float(parts[4])) if len(parts) >= 5 and parts[4].isdigit() else None
            gpus.append(GPUInfo(index=idx, name=name, vram_total_mib=total, vram_used_mib=used, temperature_c=temp))
        except ValueError:
            continue
    return gpus


def cuda_env_for_mode(gpu_mode: str, gpus: list[GPUInfo] | None = None) -> dict[str, str]:
    """Choose CUDA_VISIBLE_DEVICES for a managed Ollama process.

    Modes:
      - "auto_secondary": on multi-GPU systems, pin to the secondary GPU (e.g. RTX 2070)
        when it has >= 6 GiB VRAM so the primary GPU stays free for games/other apps.
      - "gpu:0", "gpu:1", ...: pin explicitly to that GPU index.
      - "all" / "default": do not restrict CUDA_VISIBLE_DEVICES.
    """
    mode = (gpu_mode or "auto_secondary").strip().lower()
    if mode in ("all", "default", ""):
        return {}
    if mode.startswith("gpu:"):
        idx_str = mode.split(":", 1)[1].strip()
        if idx_str.isdigit():
            return {"CUDA_VISIBLE_DEVICES": idx_str}
        return {}
    if mode == "auto_secondary":
        found = detect_gpus() if gpus is None else gpus
        if len(found) >= 2:
            # Prefer a non-primary GPU with at least ~6 GiB VRAM
            secondaries = [g for g in found[1:] if g.vram_total_mib >= 6000]
            if secondaries:
                best = max(secondaries, key=lambda g: g.vram_total_mib)
                return {"CUDA_VISIBLE_DEVICES": str(best.index)}
        return {}
    return {}


def gpu_summary_markdown(gpus: list[GPUInfo] | None = None) -> str:
    found = detect_gpus() if gpus is None else gpus
    if not found:
        return "🖥️ 未偵測到 NVIDIA GPU（將由系統 Ollama 預設裝置執行）"
    return " / ".join(g.label() for g in found)
