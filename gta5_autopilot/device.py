"""Smart compute device selection with CUDA architecture compatibility checking.

Handles dual-GPU Windows workstations cleanly (e.g. RTX 5060 Ti sm_120 + RTX 2070 sm_75):
if PyTorch lacks kernels for a newer GPU architecture (e.g. cu126 on sm_120), automatically
selects a compatible CUDA device instead of crashing at runtime with 'no kernel image'.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceSelection:
    device: str
    name: str
    is_cuda: bool
    supports_fp16: bool
    reason: str


def _parse_arch_sm(arch: str) -> int | None:
    """Extract numeric compute capability (e.g. 'sm_86' -> 86, 'compute_120' -> 120)."""
    cleaned = arch.strip().lower().rstrip("a")
    for prefix in ("sm_", "compute_"):
        if cleaned.startswith(prefix):
            digits = cleaned[len(prefix) :]
            if digits.isdigit():
                return int(digits)
    return None


def is_cuda_capability_supported(major: int, minor: int, arch_list: list[str]) -> bool:
    """Return True if a PyTorch build's arch_list can execute kernels on (major, minor)."""
    if not arch_list:
        return True
    target = major * 10 + minor
    exact_sms: set[int] = set()
    ptx_sms: list[int] = []
    for arch in arch_list:
        val = _parse_arch_sm(arch)
        if val is None:
            continue
        if arch.lower().startswith("compute_"):
            ptx_sms.append(val)
        else:
            exact_sms.add(val)

    if target in exact_sms:
        return True
    # PTX forward-compatibility only works within the same major architecture or via explicit compute_XX <= target
    if any(ptx <= target and (ptx // 10) == major for ptx in ptx_sms):
        return True
    if any(sm <= target and (sm // 10) == major for sm in exact_sms):
        return True
    return False


def select_best_device(requested: str = "auto") -> DeviceSelection:
    """Resolve the best usable PyTorch device ('auto', 'cpu', '0', 'cuda:1', etc.)."""
    req = (requested or "auto").strip().lower()
    if req == "cpu":
        return DeviceSelection("cpu", "CPU", False, False, "requested cpu")

    try:
        import torch
    except ImportError:
        return DeviceSelection("cpu", "CPU", False, False, "torch not installed")

    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return DeviceSelection("cpu", "CPU", False, False, "CUDA unavailable")

    arch_list = list(torch.cuda.get_arch_list()) if hasattr(torch.cuda, "get_arch_list") else []

    def _inspect(idx: int) -> tuple[bool, DeviceSelection]:
        props = torch.cuda.get_device_properties(idx)
        ok = is_cuda_capability_supported(props.major, props.minor, arch_list)
        supports_fp16 = props.major >= 7  # Volta/Turing+ fast tensor-core FP16
        sel = DeviceSelection(
            device=f"cuda:{idx}",
            name=f"{props.name} (sm_{props.major}{props.minor}, {props.total_memory // (1024**2)} MiB)",
            is_cuda=True,
            supports_fp16=supports_fp16,
            reason="compatible" if ok else f"sm_{props.major}{props.minor} unsupported by torch {torch.__version__}",
        )
        return ok, sel

    if req != "auto":
        idx_str = req.replace("cuda:", "")
        if idx_str.isdigit():
            idx = int(idx_str)
            if 0 <= idx < torch.cuda.device_count():
                ok, sel = _inspect(idx)
                if ok:
                    return sel
                return DeviceSelection("cpu", "CPU", False, False, f"requested {req} unsupported: {sel.reason}")

    # Auto mode: pick the highest-memory compatible CUDA device (prefers RTX 5060 Ti on cu128,
    # gracefully falls back to RTX 2070 on cu126!).
    candidates: list[tuple[int, DeviceSelection]] = []
    skipped_reasons: list[str] = []
    for idx in range(torch.cuda.device_count()):
        ok, sel = _inspect(idx)
        if ok:
            mem = torch.cuda.get_device_properties(idx).total_memory
            candidates.append((mem, sel))
        else:
            skipped_reasons.append(f"cuda:{idx} {sel.reason}")

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        best = candidates[0][1]
        note = "auto-selected" if not skipped_reasons else f"auto-selected (skipped: {'; '.join(skipped_reasons)})"
        return DeviceSelection(best.device, best.name, True, best.supports_fp16, note)

    return DeviceSelection(
        "cpu",
        "CPU",
        False,
        False,
        f"no compatible CUDA GPU ({'; '.join(skipped_reasons)})",
    )
