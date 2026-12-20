"""Wan 2.2 5B image-to-video on the local card (RTX 5060 Ti 16 GB): one image -> one silent MP4 (Apache 2.0).

Uses built-in ComfyUI nodes only (UNETLoader, CLIPLoader, VAELoader, ModelSamplingSD3, LoadImage, CLIPTextEncode,
Wan22ImageToVideoLatent, KSampler, VAEDecode, CreateVideo, SaveVideo) — no custom nodes required.

Total model weights are ~16.9 GB (roughly half of MiniMax H3), so it fits much more comfortably on 32 GB system RAM.
No native audio; pair with Kokoro / CosyVoice / SadTalker if speech or sound effects are needed.
"""

import json
import os
import re
import shutil
import time
import uuid

import requests

import comfyui_client as client
import content_gate
import generate_character as gc
import h3_local as hl
import output_dir as od
import run_metrics as rm

UNET = "wan2.2_ti2v_5B_fp16.safetensors"
TEXT_ENCODER = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan2.2_vae.safetensors"

FPS = 24
MIN_SECONDS = 2.0
MAX_SECONDS = 8.0
DEFAULT_SECONDS = 5.0
DEFAULT_STEPS = 20
DEFAULT_CFG = 5.0
SAMPLER = "uni_pc"
SCHEDULER = "simple"
SHIFT = 8.0
SIZE_STEP = 32
SIZE_RANGE = (256, 1280)
MAX_PIXELS = 921_600  # 1280x720
DEFAULT_SIZE = (704, 1248)
DEFAULT_MEGAPIXELS = 0.88
MAX_ASPECT_MISMATCH = 0.1
POLL_SECONDS = 3
TIMEOUT_SECONDS = 1800

SIZE_CHOICES = {
    "704×1248（直式 9:16，預設｜實測 10m14s／RAM 剩 9.6 GB）": (704, 1248),
    "自動（跟隨首幀比例，≤0.88 MP）": None,
    "576×1024（直式 9:16｜實測 5m58s／RAM 剩 11.8 GB）": (576, 1024),
    "480×864（直式 9:16｜實測 4m01s／RAM 剩 17.1 GB）": (480, 864),
    "384×672（直式 9:16｜實測 2m02s／RAM 剩 19.3 GB）": (384, 672),
    "864×480（橫式 16:9，標準畫質）": (864, 480),
    "640×640（正方形 1:1）": (640, 640),
    "576×768（直式 3:4）": (576, 768),
    "768×576（橫式 4:3）": (768, 576),
    "256×448（最低直式 9:16）": (256, 448),
    "448×256（最低橫式 16:9）": (448, 256),
    "256×256（最低 1:1）": (256, 256),
}

_CJK = re.compile(r"[㐀-鿿]")


def required_files():
    """(folder, file) pairs the graph loads, relative to ComfyUI/models."""
    return [
        ("diffusion_models", UNET),
        ("text_encoders", TEXT_ENCODER),
        ("vae", VAE),
    ]


def missing_files(models_dir=None):
    models_dir = models_dir or os.path.join(client.COMFYUI_DIR, "models")
    return [f"{d}/{f}" for d, f in required_files() if not os.path.isfile(os.path.join(models_dir, d, f))]


def seconds_to_frames(seconds):
    """Snap requested duration (2-8 s) to Wan 2.2's `4*k + 1` frame grid at 24 fps."""
    if not (MIN_SECONDS <= seconds <= MAX_SECONDS):
        raise gc.UsageError(f"Wan 2.2 影片長度要在 {MIN_SECONDS:g}–{MAX_SECONDS:g} 秒之間（收到 {seconds:g} 秒）")
    requested = max(1, round(seconds * FPS))
    return requested + (1 - requested % 4) % 4


def auto_size(img_w, img_h, megapixels=DEFAULT_MEGAPIXELS):
    """Pick multiples of 32 matching the first frame's aspect ratio inside the pixel budget."""
    budget = min(megapixels * 1_000_000, MAX_PIXELS)
    aspect = img_w / img_h
    lo, hi = SIZE_RANGE
    best = None
    for w in range(lo, hi + 1, SIZE_STEP):
        h = round(w / aspect / SIZE_STEP) * SIZE_STEP
        if not lo <= h <= hi or w * h > budget:
            continue
        key = (round(abs((w / h) / aspect - 1) * 50), -w * h)
        if best is None or key < best[0]:
            best = (key, (w, h))
    return best[1] if best else DEFAULT_SIZE


def validate_size(width, height):
    width, height = int(width), int(height)
    lo, hi = SIZE_RANGE
    if not (lo <= width <= hi and lo <= height <= hi):
        raise gc.UsageError(f"解析度每邊要在 {lo}–{hi} 之間（收到 {width}×{height}）")
    if width % SIZE_STEP or height % SIZE_STEP:
        raise gc.UsageError(f"解析度要是 {SIZE_STEP} 的倍數（收到 {width}×{height}）")
    if width * height > MAX_PIXELS:
        raise gc.UsageError(f"總像素超過 Wan 2.2 上限 {MAX_PIXELS}（收到 {width}×{height}）")
    return width, height


def build_graph(
    prompt,
    negative_prompt,
    image_name,
    *,
    seed,
    width,
    height,
    frames,
    tag,
    steps=DEFAULT_STEPS,
    cfg=DEFAULT_CFG,
    sampler=SAMPLER,
    scheduler=SCHEDULER,
    shift=SHIFT,
):
    """ComfyUI API graph for Wan 2.2 5B image-to-video using built-in CreateVideo/SaveVideo nodes."""
    cfg = max(float(cfg), client.SAFETY_MIN_CFG)
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "wan", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "4": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": float(shift)}},
        "5": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["2", 0]}},
        "8": {
            "class_type": "Wan22ImageToVideoLatent",
            "inputs": {
                "vae": ["3", 0],
                "start_image": ["5", 0],
                "width": width,
                "height": height,
                "length": frames,
                "batch_size": 1,
            },
        },
        "9": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["8", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler,
                "scheduler": scheduler,
                "denoise": 1.0,
            },
        },
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
        "11": {"class_type": "CreateVideo", "inputs": {"images": ["10", 0], "fps": float(FPS)}},
        "12": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["11", 0],
                "filename_prefix": f"video/wanlocal_{tag}",
                "format": "auto",
                "codec": "auto",
            },
        },
    }


def _find_output(prefix):
    import glob

    pattern = os.path.join(client.COMFYUI_DIR, "output", f"{prefix}*.mp4")
    matches = sorted(glob.glob(pattern), key=os.path.getmtime)
    return matches[-1] if matches else None


def _wait(prompt_id, get=requests.get, log=print):
    deadline = time.time() + TIMEOUT_SECONDS
    t0 = time.time()
    last_beat = t0
    while time.time() < deadline:
        try:
            resp = get(f"{client.COMFYUI_URL}/history/{prompt_id}", timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException:
            time.sleep(POLL_SECONDS)
            continue
        entry = data.get(prompt_id)
        if entry:
            status = entry.get("status") or {}
            if status.get("status_str") == "error":
                raise RuntimeError(f"Wan 2.2 生成失敗：{status.get('messages')}")
            if status.get("completed"):
                return
        now = time.time()
        if now - last_beat >= 10:
            log(f"生成中 {round(now - t0)} 秒｜{hl.machine_status()}")
            last_beat = now
        time.sleep(POLL_SECONDS)
    raise TimeoutError(f"Wan 2.2 生成逾時（超過 {TIMEOUT_SECONDS} 秒）")


def generate(
    image,
    prompt,
    *,
    negative="",
    seconds=DEFAULT_SECONDS,
    seed=None,
    width=None,
    height=None,
    steps=DEFAULT_STEPS,
    cfg=DEFAULT_CFG,
    tag=None,
    out_dir=None,
    guard=None,
    post=requests.post,
    get=requests.get,
    start=None,
    server_up=None,
    translate=None,
    log=print,
):
    """Generate one silent MP4 from a first-frame image using local Wan 2.2 5B."""
    out_dir = out_dir or od.clips_dir()
    start = start or client.start_server
    server_up = server_up or client.is_server_running
    if not image or not os.path.isfile(image):
        raise gc.UsageError(f"找不到首幀圖片：{image}")
    prompt = (prompt or "").strip()
    if not prompt:
        raise gc.UsageError("請輸入動作與鏡頭描述（英文最準）")
    frames = seconds_to_frames(float(seconds))
    if (width is None) != (height is None):
        raise gc.UsageError("請同時指定寬與高")
    shape = hl._image_size(image)
    if width is None:
        if shape and shape[0] % SIZE_STEP == 0 and shape[1] % SIZE_STEP == 0:
            lo, hi = SIZE_RANGE
            if lo <= shape[0] <= hi and lo <= shape[1] <= hi and shape[0] * shape[1] <= DEFAULT_MEGAPIXELS * 1_000_000:
                width, height = shape
                how = f"維持首幀 {shape[0]}×{shape[1]} 原尺寸"
            else:
                width, height = auto_size(*shape)
                how = f"依首幀 {shape[0]}×{shape[1]} 比例"
        elif shape:
            width, height = auto_size(*shape)
            how = f"依首幀 {shape[0]}×{shape[1]} 比例"
        else:
            width, height = DEFAULT_SIZE
            how = "讀不到圖片尺寸，用預設"
    else:
        width, height = validate_size(width, height)
        how = "指定"
        if shape and abs((width / height) / (shape[0] / shape[1]) - 1) > MAX_ASPECT_MISMATCH:
            log(f"⚠ 指定的 {width}×{height} 和首幀 {shape[0]}×{shape[1]} 比例差很多，畫面可能會被拉伸或裁切")
    content_gate.check(prompt)
    original_prompt = prompt
    if _CJK.search(prompt):
        if translate is None:
            raise gc.UsageError("描述含中文：要先翻成英文（GUI 會自動翻譯）")
        log("描述含中文：翻譯成英文中…")
        prompt = hl.adultize(translate(prompt).strip())
        content_gate.check(prompt)
    extra_neg = (negative or "").strip()
    if extra_neg and _CJK.search(extra_neg):
        if translate is None:
            raise gc.UsageError("負面詞含中文：要先翻成英文（GUI 會自動翻譯）")
        extra_neg = translate(extra_neg).strip()
    full_prompt, full_negative = gc._build_prompt_and_negative(
        prompt, extra_neg, "safe", None, None, None, "z_image_turbo", solo=False, allow_text=False
    )
    cfg = max(float(cfg), client.SAFETY_MIN_CFG)
    missing = missing_files()
    if missing:
        raise gc.UsageError(f"找不到 Wan 2.2 5B 模型檔：{', '.join(missing)}")
    seed = int(seed) if seed is not None else int(time.time()) % 1_000_000
    tag = tag or f"{os.path.splitext(os.path.basename(image))[0]}_{seed}_{uuid.uuid4().hex[:6]}"
    log(f"Wan 2.2 5B｜首幀：{os.path.basename(image)}｜{seconds:g} 秒 = {frames} 幀｜影片 {width}×{height}（{how}）")
    if guard is None:
        import gpu_guard as guard
    log("卸載聊天模型（Ollama）、等 GPU 降溫…")
    hl._guard_call(guard.before_image, log)
    hl._guard_call(guard.wait_until_cool, log)
    log(f"目前狀態：{hl.machine_status()}")
    started = None
    rec = None
    if not server_up():
        log("ComfyUI 沒在跑：啟動中（第一次約 30 秒）…")
        started = start()
    try:
        image_name = client.upload_reference_image(image)
        graph = build_graph(
            full_prompt,
            full_negative,
            image_name,
            seed=seed,
            width=width,
            height=height,
            frames=frames,
            tag=tag,
            steps=int(steps),
            cfg=cfg,
        )
        t0 = time.time()
        rec = rm.Recorder(f"wan {tag}")
        resp = post(f"{client.COMFYUI_URL}/prompt", json={"prompt": graph}, timeout=60)
        resp.raise_for_status()
        prompt_id = resp.json()["prompt_id"]
        log(f"已送出給 ComfyUI（Wan 2.2 5B，seed {seed}，{steps} 步，cfg {cfg}）")
        with hl._Heartbeat(log, "生成中", recorder=rec):
            _wait(prompt_id, get=get, log=log)
        raw = _find_output(f"video/wanlocal_{tag}")
        if not raw:
            raise RuntimeError(f"ComfyUI 完成了但找不到 video/wanlocal_{tag}*.mp4")
        os.makedirs(out_dir, exist_ok=True)
        dest = os.path.join(out_dir, f"wan_local_{tag}.mp4")
        shutil.move(raw, dest)
        elapsed = round(time.time() - t0)
        log(f"完成：{elapsed} 秒 → {dest}")
        meta = {
            "output": dest,
            "model": "wan2.2_ti2v_5b",
            "tag": tag,
            "image": image,
            "seed": seed,
            "width": width,
            "height": height,
            "frames": frames,
            "fps": FPS,
            "seconds_requested": float(seconds),
            "steps": int(steps),
            "cfg": cfg,
            "prompt": full_prompt,
            "prompt_original": original_prompt if original_prompt != prompt else None,
            "prompt_english": prompt,
            "negative_prompt": full_negative,
            "seconds_taken": elapsed,
            "metrics_file": os.path.join(out_dir, f"wan_local_{tag}.metrics.json"),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        with open(os.path.join(out_dir, f"wan_local_{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        return meta
    finally:
        hl._save_metrics(rec, out_dir, f"wan_local_{tag}")
        if started is not None:
            started.terminate()
