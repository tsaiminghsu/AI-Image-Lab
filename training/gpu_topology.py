"""Which graphics card does what, when the machine has more than one.

The GUI runs two kinds of GPU work: ComfyUI (pictures and video, 16 GB class) and the local Qwen chat model (qwen3.5:9b
through Ollama, in three builds, see LLM_BUILDS). On a single card they take turns: Qwen is unloaded before every picture
and ComfyUI's models are freed before every Qwen call. With a second card the two can be kept apart, so Qwen can stay
loaded and chat and rendering can run at the same time.

Default (no settings): ComfyUI goes to the card with the most memory, Qwen to the other card with the most memory, as
long as that card can hold the chosen build (LLM_BUILDS) and, when its server is not running yet, has room right now
(LLM_MIN_FREE_MIB). A build that second card cannot hold moves to the picture card: Ollama would otherwise put what does
not fit on the CPU, at a quarter of the speed or worse. It then takes turns with the pictures like on a single card, on a
server of its own (SHARED_PORT) pinned to that card. Anything else - one card, an occupied second card, GPU_SPLIT=off -
leaves the old single-card behaviour untouched. Overrides, read from the environment: IMAGE_GPU and LLM_GPU (an index, a
UUID or a part of the name), QWEN_BUILD (one of LLM_BUILDS, wins over the GUI's choice), GPU_SPLIT=off to switch the whole
thing off (nothing is pinned then).

Cards are pinned with CUDA_VISIBLE_DEVICES set to a UUID (and CUDA_DEVICE_ORDER=PCI_BUS_ID), so the choice does not depend
on how the driver orders them. nvidia-smi's own index is used for the telemetry (temperature, memory) of the picture card.

No gradio and no torch here; the nvidia-smi call is injectable.
"""

import contextlib
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass

# build -> the smallest card that holds it whole (at num_ctx 4096 when measured, 2026-11-01; 8192 with LLM_SERVER_ENV
# takes the same memory on the 2070, see LLM_NUM_CTX) (tok/s of the reply, pinned server):
#   Q4_K_M  RTX 2070 whole, 58.7 tok/s
#   Q6_K    RTX 2070 only 5.6 of 8.0 GB, the rest on the CPU, 12.9 tok/s; RTX 5060 Ti whole, 55.0 tok/s, 7.9 GB by nvidia-smi
#   Q8_0    RTX 2070 only 5.7 of 10.2 GB, 6.2 tok/s; RTX 5060 Ti whole, 43.8 tok/s, 9.7 GB by nvidia-smi
LLM_BUILDS = {"Q4_K_M": 7500, "Q6_K": 8400, "Q8_0": 10200}
DEFAULT_BUILD = "Q4_K_M"
# The num_ctx of every Qwen call and the settings of every Ollama server this tool starts. Measured 2026-11-09 with
# training/qwen_context.py (outputs/qwen_context/20261109_210135.json and _212331.json): on the RTX 2070, Q4_K_M above
# 4096 no longer fit whole (8192: 88% in VRAM, reply 57 -> 44 tok/s; 32768: 78%, 11 tok/s) until flash attention and a
# q8_0 KV cache were switched on: then 8192 is 100% in VRAM (6.35 GB), reply 55 tok/s, first word 5 s with the context
# 90% full; 16384 still spills. On the RTX 5060 Ti 8192 costs Q4 +0.2 GB and Q8 +0.25 GB against 4096. Of the facts said
# in a 10k-token chat Qwen recalled none at 4096 and 39-61% at 8192; the ```prompt block prompt_chat carries kept the
# settled picture (17-18 of 18 facts) at every size. Bigger was not better: at 16384 and 32768 the ```prompt block came back in
# English more often (Q8 12 of 19 Chinese, against 17-20 of 20 up to 8192) and the first word waits 4-10 s.
LLM_NUM_CTX = 8192
LLM_SERVER_ENV = {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}
BUILD_FILE = os.environ.get(
    "QWEN_BUILD_FILE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings", "qwen_build.json")
)
LLM_MIN_FREE_MIB = 7000  # needed free on the card when the pinned server has to be started
PINNED_PORT = 21435  # the Ollama server this tool starts for the Qwen card (21434 is the shared one)
SHARED_PORT = 21436  # the same, for a build that has to share the picture card
KEEP_ALIVE_SPLIT = "10m"  # Qwen stays on its own card between chat turns; on a shared card it is unloaded at once
CACHE_SECONDS = 15
QUERY = "index,name,uuid,memory.total,memory.used"


@dataclass(frozen=True)
class Gpu:
    index: int
    name: str
    uuid: str
    total_mib: float
    used_mib: float

    @property
    def free_mib(self):
        return self.total_mib - self.used_mib

    @property
    def label(self):
        return self.name.replace("NVIDIA GeForce ", "")


@dataclass(frozen=True)
class Plan:
    image: Gpu  # ComfyUI (pictures, video)
    llm: Gpu  # Qwen
    split: bool  # the two are on different cards
    reason: str
    pinned: bool = False  # not split, but Qwen's server is pinned to the picture card so nothing lands on the small one


def detect(run=subprocess.run):
    """Every card nvidia-smi lists; an empty list when it cannot be read."""
    try:
        out = run(["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"], capture_output=True,
                  text=True, timeout=15).stdout  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in (out or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            gpus.append(Gpu(int(parts[0]), parts[1], parts[2], float(parts[3]), float(parts[4])))
        except ValueError:
            continue
    return gpus


def _find(gpus, spec):
    spec = (spec or "").strip()
    if not spec:
        return None
    for g in gpus:
        if spec.isdigit() and g.index == int(spec) or spec == g.uuid:
            return g
    low = spec.lower()
    return next((g for g in gpus if low in g.name.lower()), None)


def _biggest(gpus):
    return max(gpus, key=lambda g: (g.total_mib, -g.index))


_local = threading.local()  # use_build's choice, for the calls of one thread only


@contextlib.contextmanager
def use_build(build, keep_alive=None):
    """Inside the block this thread's Qwen calls use `build`, on the card that holds it, and keep it loaded for keep_alive
    when it shares the picture card. The agent's code mode runs on its worker thread this way, so a chat in another tab
    goes on with the build the person chose. None changes nothing."""
    if build is None:
        yield
        return
    if build not in LLM_BUILDS:
        raise ValueError(f"unknown Qwen build {build!r}: {', '.join(LLM_BUILDS)}")
    before = getattr(_local, "build", None), getattr(_local, "keep", None)
    _local.build, _local.keep = build, keep_alive
    try:
        yield
    finally:
        _local.build, _local.keep = before


def llm_build(env=None, path=None):
    """The chosen Qwen build: use_build's for this thread, else QWEN_BUILD, else the GUI's choice in BUILD_FILE, else
    DEFAULT_BUILD. An unknown one is ignored. An explicit env or path (the tests) is never overridden by use_build."""
    forced = getattr(_local, "build", None)
    if forced and env is None and path is None:
        return forced
    env = os.environ if env is None else env
    chosen = (env.get("QWEN_BUILD") or "").strip()
    if not chosen:
        try:
            with open(path or BUILD_FILE, encoding="utf-8") as f:
                chosen = json.load(f).get("build", "")
        except (OSError, ValueError, AttributeError):
            chosen = ""
    return chosen if chosen in LLM_BUILDS else DEFAULT_BUILD


def set_build(build, path=None):
    """Keep the GUI's choice; the next Qwen call uses it, on the card that holds it."""
    if build not in LLM_BUILDS:
        raise ValueError(f"unknown Qwen build {build!r}: {', '.join(LLM_BUILDS)}")
    path = path or BUILD_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"build": build}, f)
    reset()


def _split_off(env=None):
    env = os.environ if env is None else env
    return (env.get("GPU_SPLIT") or "").strip().lower() in ("0", "off", "false", "no")


def make_plan(gpus, env=None):
    """The plan for these cards, or None when nothing should be pinned (no nvidia-smi or GPU_SPLIT=off). One card gives
    a plan with split False."""
    build = llm_build(env)  # before env is filled in: an explicit env must not be overridden, the live one may be
    env = os.environ if env is None else env
    if not gpus or _split_off(env):
        return None
    need = LLM_BUILDS[build]
    image = _find(gpus, env.get("IMAGE_GPU")) or _biggest(gpus)
    tight = "" if image.total_mib >= need else f"（{build} 也放不完，部分會跑在 CPU，很慢）"
    others = [g for g in gpus if g is not image]
    if not others:
        return Plan(image, image, False, f"只有一張卡（{image.label}）：圖片、影片和 Qwen 輪流用{tight}")
    llm = _find(others, env.get("LLM_GPU")) or _biggest(others)
    if llm.total_mib < need:
        return Plan(image, image, False, f"{llm.label} 只有 {llm.total_mib / 1024:.0f} GB，放不下 Qwen {build}："
                                         f"改用 {image.label}，和圖片輪流用{tight}", pinned=True)  # fmt: skip
    return Plan(image, llm, True, f"圖片／影片 → {image.label}；Qwen {build} → {llm.label}")


_cache = {"at": None, "gpus": []}


def reset():
    _cache.update(at=None, gpus=[])


def _refresh(run=subprocess.run, now=time.monotonic):
    if _split_off():
        _cache.update(at=None, gpus=[])  # switched off: nvidia-smi is not even asked
        return
    if _cache["at"] is not None and now() - _cache["at"] < CACHE_SECONDS:
        return
    _cache.update(at=now(), gpus=detect(run))


def plan(run=subprocess.run, now=time.monotonic):
    """The current Plan, or None when nothing is pinned. The card listing is cached for CACHE_SECONDS; the plan itself is
    made on every call, because it depends on the build, which use_build can change for one thread."""
    _refresh(run, now)
    return make_plan(_cache["gpus"])


def gpus(run=subprocess.run, now=time.monotonic):
    _refresh(run, now)
    return list(_cache["gpus"])


def planned_split():
    p = plan()
    return bool(p and p.split)


def shared_pin():
    """True when the chosen build is too big for the Qwen card and its server is pinned to the picture card."""
    p = plan()
    return bool(p and p.pinned)


def llm_port():
    """The port of the server pinned for Qwen, on whichever card holds the chosen build."""
    return SHARED_PORT if shared_pin() else PINNED_PORT


def pinned_server_up(get=None):
    """True when the Ollama server this tool started for the Qwen card answers."""
    import requests

    get = get or requests.get
    try:
        return get(f"http://127.0.0.1:{llm_port()}/api/tags", timeout=2).status_code == 200
    except requests.RequestException:
        return False


def effective_split(get=None):
    """True when Qwen really is on its own card right now: a split is planned and either the pinned server is already
    running (it holds the card) or the card has room to start it. A second card that something else filled falls back to
    the single-card behaviour instead of failing."""
    p = plan()
    if not (p and p.split):
        return False
    if pinned_server_up(get):
        return True
    fresh = next((g for g in gpus() if g.index == p.llm.index), None)
    return bool(fresh and fresh.free_mib >= LLM_MIN_FREE_MIB)


def _pin(gpu):
    return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu.uuid}


def image_env():
    """Environment for the ComfyUI process: only the picture card visible. Empty when nothing is pinned."""
    p = plan()
    return _pin(p.image) if p else {}


def llm_env():
    """Environment for the Ollama server of the Qwen card. Empty when nothing is pinned.

    CUDA_VISIBLE_DEVICES alone is not enough: Ollama 0.40 also enumerates cards through Vulkan (OLLAMA_VULKAN is on), and
    the Vulkan backend ignores CUDA_VISIBLE_DEVICES, so the picture card still showed up as a second compute device and,
    having more free memory, won (found 2026-10-23: Qwen loaded on the RTX 5060 Ti while the RTX 2070 stayed at 0 MiB).
    Vulkan is switched off for this server so the CUDA card named above is the only one it can use."""
    p = plan()
    return {**_pin(p.llm), "OLLAMA_VULKAN": "0"} if p and (p.split or p.pinned) else {}


def llm_num_ctx():
    """The num_ctx of every Qwen call. One value for all callers: Ollama reloads the model when a call asks for another."""
    return LLM_NUM_CTX


def llm_keep_alive(get=None):
    """Ollama's keep_alive for a Qwen call: a few minutes on its own card, else what use_build asked for (the picture
    guard unloads it before every picture either way), else 0: unload at once."""
    if effective_split(get):
        return KEEP_ALIVE_SPLIT
    return getattr(_local, "keep", None) or 0


def smi_command():
    """['nvidia-smi'] or ['nvidia-smi', '-i', N]: the telemetry of the picture card, not of whichever the driver lists first."""
    p = plan()
    return ["nvidia-smi", "-i", str(p.image.index)] if p else ["nvidia-smi"]


def describe():
    """One line for the GUI: which card does what."""
    p = plan()
    if p is None:
        return "GPU：沒有指定（單卡或已用 GPU_SPLIT=off 關閉）"
    return f"GPU：{p.reason}"
