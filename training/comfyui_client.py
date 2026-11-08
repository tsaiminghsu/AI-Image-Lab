"""Thin HTTP client for a persistently-running ComfyUI server.

Model lifecycle (checkpoint/CLIP/VAE/IP-Adapter loading, VRAM management,
caching between prompts) is entirely ComfyUI's responsibility. This module
never imports torch or touches CUDA directly - it only builds workflow JSON,
submits it over HTTP, polls for completion, and downloads the result.

Start the server once, separately, before using this client:
    D:\\AI-Image-Lab\\ComfyUI\\.venv\\Scripts\\python.exe D:\\AI-Image-Lab\\ComfyUI\\main.py --listen 127.0.0.1 --port 8188
"""

import contextlib
import copy
import json
import os
import socket
import subprocess
import threading
import time
import uuid

import requests

import ai_label
import workflow_contracts

# Overridable so the exact same client code runs unchanged inside a RunPod
# Serverless worker (ComfyUI on localhost there too) or against a RunPod Pod
# (https://<POD_ID>-8188.proxy.runpod.net) - see CLOUD_GPU.md. _submit_and_wait/
# _download_output read this module global at call time, so nothing else needs
# to change.
# Windows reserves ranges of ports after some restarts (Hyper-V / WSL / Docker): 8181-8280 on 2026-10-04, 8139-8338 on
# 2026-10-20. Nothing can bind a reserved port ("PermissionError: [Errno 13]" / WinError 10013), so ComfyUI
# exited at start and every GUI picture or video job failed with "ComfyUI process exited early". Changing the
# reservation needs administrator rights, so the default URL now moves to the first usable port instead.
DEFAULT_COMFYUI_PORTS = (8188, 18188, 18288, 28188)


def probe_port(port, host="127.0.0.1"):
    """'up' when something already listens there (a running ComfyUI), 'free' when it can be bound, 'blocked'
    otherwise (on Windows: reserved by the system, or taken by a program that does not answer)."""
    with socket.socket() as sock:
        sock.settimeout(0.25)
        if sock.connect_ex((host, port)) == 0:
            return "up"
    with socket.socket() as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return "blocked"
    return "free"


def default_comfyui_url(probe=probe_port, env=None):
    """COMFYUI_URL when set; else the first of DEFAULT_COMFYUI_PORTS that is up or free. Every process (the GUI, the
    CLI, a scratch script) probes in the same order, so they agree on the port as long as one of them keeps its
    ComfyUI running there. Falls back to 8188 when nothing is usable, so the error still names the usual port."""
    env = os.environ if env is None else env
    if env.get("COMFYUI_URL"):
        return env["COMFYUI_URL"]
    for port in DEFAULT_COMFYUI_PORTS:
        if probe(port) in ("up", "free"):
            return f"http://127.0.0.1:{port}"
    return f"http://127.0.0.1:{DEFAULT_COMFYUI_PORTS[0]}"


COMFYUI_URL = default_comfyui_url()
COMFYUI_DIR = os.path.join(os.path.dirname(__file__), "..", "ComfyUI")
WORKFLOW_TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "workflow_template.json")
WORKFLOW_TEMPLATE_HQ_PATH = os.path.join(os.path.dirname(__file__), "workflow_template_hq.json")
WORKFLOW_TEMPLATE_TXT2IMG_PATH = os.path.join(os.path.dirname(__file__), "workflow_template_txt2img.json")
WORKFLOW_TEMPLATE_TXT2IMG_SD15_PATH = os.path.join(os.path.dirname(__file__), "workflow_template_txt2img_sd15.json")
WORKFLOW_TEMPLATE_IMG2VID_PATH = os.path.join(os.path.dirname(__file__), "workflow_template_img2vid.json")
WORKFLOW_TEMPLATE_CONTROLNET_PATH = os.path.join(os.path.dirname(__file__), "workflow_template_controlnet.json")
WORKFLOW_TEMPLATE_FACEDETAILER_PATH = os.path.join(os.path.dirname(__file__), "workflow_template_facedetailer.json")
WORKFLOW_TEMPLATE_MEDIAPIPE_FACEDETAILER_PATH = os.path.join(os.path.dirname(__file__), "workflow_template_mediapipe_facedetailer.json")
WORKFLOW_TEMPLATE_ANIMATEDIFF_PATH = os.path.join(os.path.dirname(__file__), "workflow_template_animatediff_facedetailer.json")
WORKFLOW_TEMPLATE_IMG2IMG_PATH = os.path.join(os.path.dirname(__file__), "workflow_template_img2img.json")
WORKFLOW_TEMPLATE_TXT2IMG_ZIMAGE_PATH = os.path.join(os.path.dirname(__file__), "workflow_template_txt2img_zimage.json")
WORKFLOW_TEMPLATE_IMG2IMG_ZIMAGE_PATH = os.path.join(os.path.dirname(__file__), "workflow_template_img2img_zimage.json")
WORKFLOW_TEMPLATE_WAN_I2V_PATH = os.path.join(os.path.dirname(__file__), "workflow_template_wan_i2v.json")
WORKFLOW_TEMPLATE_RIFE_INTERP_PATH = os.path.join(os.path.dirname(__file__), "workflow_template_rife_interp.json")

CHECKPOINTS = {
    "juggernaut": "juggernaut_xl_v9_photo.safetensors",
    "pony": "ponyDiffusionV6XL_v6StartWithThisOne.safetensors",  # same SDXL UNet/CLIP shape as
    # juggernaut, so it drops into the exact same workflow templates (IP-Adapter FaceID, ControlNet,
    # FaceDetailer all reuse the SDXL-family files already installed). Trained on booru tags, not
    # natural language - benefits from a "score_9, score_8_up, score_7_up" quality-tag prefix, which
    # generate_character.py's gen_custom() auto-prepends when this checkpoint is picked (see
    # PONY_CHECKPOINTS below) - callers never need to type the tag themselves, prompt input stays
    # plain natural language regardless of checkpoint choice.
    # sdxl_photorealistic_slider_v1-0.safetensors (baked into every template at strength 2.5) was
    # tuned against photoreal SDXL checkpoints, not Pony's more illustration-leaning training data -
    # pass lora_strength=0.0 when using pony to leave it out rather than fighting its style.
    "cyberrealistic_pony": "CyberRealisticPony_V18.0_F16.safetensors",  # also Pony/SDXL-architecture
    # (same drop-in compatibility as "pony" above) - Cyberdelia's photoreal-tuned merge onto the Pony
    # base, meant to keep Pony's prompt/tag conventions while looking less illustration/anime-leaning
    # than vanilla Pony Diffusion. Same score_9/score_8_up prompt convention applies (auto-prepended,
    # see PONY_CHECKPOINTS).
    "realistic_vision": "Realistic_Vision_V6.0_NV_B1_fp16.safetensors",  # SD1.5, not SDXL - different
    # UNet/CLIP shape than every checkpoint above, so it does NOT drop into the SDXL workflow templates
    # (the baked-in sdxl_photorealistic_slider LoRA and IP-Adapter/ControlNet SDXL model files don't
    # match its architecture). Only plain txt2img is wired up so far (WORKFLOW_TEMPLATE_TXT2IMG_SD15_PATH,
    # no LoRA node) - see SD15_CHECKPOINTS and submit_txt2img_generation_sd15. Natural-language prompts,
    # not Pony's booru tags. Native training resolution is ~512x512-768 range, not SDXL's 1024.
    "cyberrealistic": "CyberRealistic_FINAL_FP16.safetensors",  # SD1.5, same caveats as realistic_vision above
    "pony_realism": "ponyRealism_V22.safetensors",  # also Pony/SDXL-architecture (same drop-in
    # compatibility as "pony"/"cyberrealistic_pony") - ZyloO's photoreal-tuned Pony checkpoint, VAE
    # baked in. Same score_9/score_8_up prompt convention applies (auto-prepended, see PONY_CHECKPOINTS).
}
CHECKPOINT = CHECKPOINTS["juggernaut"]
CHECKPOINTS_DIR = os.path.join(COMFYUI_DIR, "models", "checkpoints")

# Full vs quantized (fp8) variants of the four SDXL/Pony checkpoints - see training/quantize_models.py
# and README "3c". The quantized files use ComfyUI's per-layer format (<layer>.comfy_quant +
# <layer>.weight_scale on the transformer Linear layers), which ComfyUI keeps in fp8 even on this
# RTX 2070 (no fp8 compute -> "emulated ops": stored fp8, dequantized to fp16 per layer). A plain
# cast-to-fp8 file would not help here: CheckpointLoaderSimple upcasts it to fp16 when the GPU has no
# fp8 compute and the model fits. Callers keep passing the FULL filename everywhere;
# apply_model_variants() (called from _submit_and_wait) swaps in the chosen file per workflow.
# Content-safety floor for classifier-free guidance. At cfg == 1.0 ComfyUI skips the negative
# conditioning entirely, which would silently disable the mandatory age-safety / explicit-content
# negative terms - so no sampler in any workflow may run below this. Two callers used to carry
# their own copy of the value and their own max(); enforce_min_cfg() below is the single guard,
# applied at the one choke point every generation goes through.
SAFETY_MIN_CFG = 1.5

QUANT_SUFFIX = ".fp8q.safetensors"
QUANT_MODEL_KEYS = ("juggernaut", "pony", "cyberrealistic_pony", "pony_realism")
VARIANT_CHOICES = ("full", "quant")


def quant_filename(full: str) -> str:
    return full[: -len(".safetensors")] + QUANT_SUFFIX


MODEL_VARIANTS = {k: {"full": CHECKPOINTS[k], "quant": quant_filename(CHECKPOINTS[k])} for k in QUANT_MODEL_KEYS}
_VARIANT_KEY_BY_FULL = {v["full"]: k for k, v in MODEL_VARIANTS.items()}
QUANT_UNSUPPORTED = {}  # key -> reason; filled if a model turns out not to work quantized
MODEL_VARIANTS_FILE = os.environ.get(
    "MODEL_VARIANTS_FILE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings", "model_variants.json"),
)
_variant_override = None      # set by the CLI's --variant; wins over env and the settings file
_variant_notices_shown = set()
LAST_VARIANT_NOTICES = []     # notices from the most recent apply_model_variants() call
SD15_CHECKPOINTS = {"realistic_vision", "cyberrealistic"}  # keys into CHECKPOINTS that are SD1.5,
# not SDXL/Pony - callers use this to route to submit_txt2img_generation_sd15 and pick SD15-appropriate
# resolution instead of the SDXL-family submit_* functions (which all assume an SDXL-shaped checkpoint)
PONY_CHECKPOINTS = {"pony", "cyberrealistic_pony", "pony_realism"}  # keys into CHECKPOINTS that are
# Pony-Diffusion-architecture (SDXL-shaped, drop into the same workflow templates as juggernaut, but
# trained on a "score_9, score_8_up, score_7_up"-style quality-tag prefix convention rather than plain
# natural language) - generate_character.py's gen_custom() uses this set to auto-prepend that prefix,
# so every caller (GUI/API/CLI) can keep writing plain natural-language prompts no matter which
# checkpoint is selected, instead of needing to know/type the Pony-specific tag convention themselves.
SD15_WIDTH, SD15_HEIGHT = 512, 768

# Z-Image Turbo (Tongyi-MAI, 6B single-stream DiT, Apache 2.0) - plain txt2img only. Kept OUT of
# CHECKPOINTS on purpose: it loads as three separate files (diffusion model / Qwen3-4B text encoder /
# Flux VAE) rather than one CheckpointLoaderSimple file, and pose_pack.py / model_prompt_test.py / the
# GIF path treat every CHECKPOINTS value as such a file. No IP-Adapter/FaceID, ControlNet or
# FaceDetailer wiring exists for it.
# History: the 8 GB RTX 2070 needed int8 (z_image_turbo_int8_convrot.safetensors, 5.8 GB) + fp8 builds because the
# bf16 ones (12.3 + 8.0 GB) did not fit; there ComfyUI computed in fp16 (no native bf16) and the int8 layers went
# through comfy_kitchen's eager backend: ~9 s/step, 131-141 s per 720x1280 image, and a text-encoder swap on every
# prompt change. On the RTX 5060 Ti (16 GB, driver 617.42, 2026-10-17, 720x1280, 8 steps, cfg 2.0) the official bf16
# diffusion model measured 26.3 s warm (48.5 s cold, VRAM peak 13.2 GB) against 36.5 s warm (56.7 s cold, 8.0 GB) for
# int8, with no visible quality difference, so bf16 is the default. The text encoder is still the fp8 build; the
# official bf16 encoder (qwen_3_4b.safetensors, 8.0 GB) is what the Colab worker uses. On an 8 GB card set unet back to
# z_image_turbo_int8_convrot.safetensors (README "Z-Image Turbo").
ZIMAGE_MODELS = {
    "z_image_turbo": dict(unet="z_image_turbo_bf16.safetensors",
                          text_encoder="qwen_3_4b_fp8_mixed.safetensors",
                          vae="ae.safetensors"),
}
ZIMAGE_WIDTH, ZIMAGE_HEIGHT = 1024, 1024
ZIMAGE_STEPS = 8                  # official Comfy-Org template: 8 steps, res_multistep / simple, shift 3
ZIMAGE_SAMPLER = "res_multistep"
ZIMAGE_SCHEDULER = "simple"
ZIMAGE_SHIFT = 3.0
# The official template runs cfg 1.0, and at cfg 1.0 ComfyUI skips the negative conditioning entirely -
# the mandatory age-safety / explicit-content negatives would silently stop applying. cfg 2.0 looked
# almost identical in the side-by-side test, at twice the time per step. Never go below the floor.
ZIMAGE_CFG = 2.0
ZIMAGE_MIN_CFG = SAFETY_MIN_CFG  # kept as a name because the Z-Image docstrings refer to it
POLL_TIMEOUT_SECONDS_ZIMAGE = 1200  # first image after startup took up to ~7 min on the 2070

# Wan 2.2 TI2V-5B image-to-video, run on a RunPod GPU (see worker/ and cloud_video.py) rather than
# the local card. Filenames and sampler settings are Comfy-Org's official video_wan2_2_5B_ti2v
# template, read 2026-09-17 - not recalled: shift 8, 20 steps, cfg 5, uni_pc/simple, 1280x704,
# 121 frames (5 s) at 24 fps. The official cfg is already well above SAFETY_MIN_CFG, so the floor
# costs nothing here. Deliberately NO cfg-1 "lightning"/distill LoRA: those only work at cfg 1.0,
# where ComfyUI drops the negative conditioning - and with it AGE_SAFETY_NEGATIVE.
WAN_MODELS = {
    "wan22_ti2v_5b": dict(unet="wan2.2_ti2v_5B_fp16.safetensors",
                          text_encoder="umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                          vae="wan2.2_vae.safetensors"),
}
WAN_DEFAULT_MODEL = "wan22_ti2v_5b"
WAN_WIDTH, WAN_HEIGHT = 1280, 704   # Wan22ImageToVideoLatent steps width/height by 32
WAN_FRAMES = 121                    # length must be 4n+1 (the VAE packs 4 frames per latent step)
WAN_FPS = 24
WAN_STEPS = 20
WAN_CFG = 5.0
WAN_SHIFT = 8.0
WAN_SAMPLER = "uni_pc"
WAN_SCHEDULER = "simple"
# Generous: first job on a cold RunPod worker loads ~15 GB of weights off a network volume.
POLL_TIMEOUT_SECONDS_WAN = 2400
POLL_TIMEOUT_SECONDS_RIFE = 900
WIDTH, HEIGHT = 1024, 1024   # switch to 768/832/896 as needed - not hardcoded elsewhere
BATCH_SIZE = 1                # RTX 2070 8GB - always 1, no multi-image batches
STEPS = 30
CFG = 6.0
SAMPLER = "dpmpp_2m"
SCHEDULER = "karras"
IP_ADAPTER_PRESET = "FACEID PLUS V2"  # InsightFace face-recognition embedding, not CLIP-vision
# similarity - "PLUS FACE" conditions on general visual resemblance and drifted across generations
# (different seeds could look like different people despite the same anchor). FaceID locks onto the
# actual face identity, which is what a LoRA training dataset needs: one consistent character across
# every image. Reuses the same ViT-H clip vision encoder as PLUS FACE did (still needed - FaceID Plus
# V2 combines the InsightFace ID embedding with CLIP-vision features, it doesn't replace it). Needs
# ip-adapter-faceid-plusv2_sdxl.bin + ip-adapter-faceid-plusv2_sdxl_lora.safetensors + the
# `insightface` package + its buffalo_l model (auto-downloads to ComfyUI/models/insightface/ on
# first use, same lazy-download pattern as the ControlNet OpenPose detector weights).
IP_ADAPTER_WEIGHT = 1.0  # FaceID's own weight scale (-1 to 3) is different from PLUS FACE's (0-1.5ish)

# Control-LoRA (not a full ControlNet checkpoint) - the full OpenPoseXL2
# ControlNet is ~5GB, which alongside the 6.6GB Juggernaut checkpoint + 848MB
# IP-Adapter + 2.5GB CLIP vision would blow the 8GB VRAM budget. The
# control-lora variant is a rank-decomposed adapter at ~774MB instead, chosen
# specifically to fit this card. Needs the comfyui_controlnet_aux custom node
# for the OpenposePreprocessor that turns a reference photo into a skeleton.
CONTROLNET_MODEL = "control-lora-openposeXL2-rank256.safetensors"
CONTROLNET_STRENGTH = 0.8  # 0=ignored, 1=rigidly locked to the skeleton; 0.8 leaves some room for the prompt

# ADetailer-equivalent post-process (ComfyUI-Impact-Pack's FaceDetailer node +
# ComfyUI-Impact-Subpack's UltralyticsDetectorProvider) - detects the face
# (and separately the hands), crops just that region, and re-samples it at
# guide_size/max_size with a low denoise as an inpaint pass. Fixes the small
# SDXL face/hand artifacts (warped fingers, slightly mismatched eyes) that
# survive at the full 1024-ish canvas resolution because that region is only
# a small fraction of the total pixels the base KSampler pass spent its steps
# on. Models are the small YOLOv8 "nano" variants (~6-7MB each, negligible
# VRAM/time cost compared to the checkpoint/FaceID/ControlNet stack) - see
# check_adetailer_models.py for the one-time download.
FACEDETAILER_DENOISE = 0.5  # 0=no change, 1=fully re-generate the cropped region from noise

# --- HQ two-pass path (workflow_template_hq.json, submit_generation_hq) ---
# The single unified high-quality path: style LoRA -> optional character LoRA ->
# FaceID -> optional ControlNet -> base KSampler at a LOWER first-pass resolution
# -> ESRGAN model upscale + downscale to the target -> second KSampler at low
# denoise (hires fix) -> FaceDetailer face pass -> FaceDetailer hand pass. Replaces
# the three separate FaceID / FaceDetailer / ControlNet templates for the main
# path by bypassing (rewiring + dropping) whichever optional nodes aren't needed.
UPSCALE_MODEL = "4x-UltraSharp.pth"  # 4x ESRGAN, ~67MB - real pixel detail so the
# hires pass only needs denoise ~0.4 (vs latent upscale's >=0.55 where FaceID
# identity drifts and hands get re-invented). Chosen over RealESRGAN_x4plus, which
# over-smooths skin - the "plastic"/3D-render complaint. Put the .pth in
# models/upscale/ and NTFS-hardlink into ComfyUI/models/upscale_models/ (README).
UPSCALE_MODEL_SCALE = 4  # the model's native scale factor (4x-UltraSharp is 4x)
HIRES_SCALE = 1.5        # final size / first-pass size. 1.5x keeps the 8GB card
# out of the 1024->1536^2 (2.4MP) danger zone while still restoring real detail.
HIRES_DENOISE = 0.4
HIRES_STEPS = 20
HQ_BASE_STEPS = 24
# Explicit first-pass sizes for the three canonical output sizes (all /64 for the
# UNet and /8 for the VAE). Anything else falls back to round64(dim / HIRES_SCALE).
HQ_FIRST_PASS = {
    (1024, 1024): (832, 832),    # square   -> 1248x1248
    (832, 1216): (704, 1024),    # portrait -> 1056x1536 (full-body / back view)
    (1216, 832): (1024, 704),    # landscape-> 1536x1056
}
FACEDETAILER_FACE_DENOISE = 0.4
FACEDETAILER_HAND_DENOISE = 0.35
FACEDETAILER_FACE_GUIDE_SIZE = 768
FACEDETAILER_HAND_GUIDE_SIZE = 512
CHARACTER_LORA_STRENGTH = 0.8  # per-character LoRA (node 14), trained on RunPod;
# used TOGETHER with FaceID (which drops to faceid_weight ~0.7 when a LoRA is present)
INSIGHTFACE_PROVIDER = os.environ.get("INSIGHTFACE_PROVIDER", "CPU")  # "CPU" or "CUDA".
# FaceID's insightface runs an onnxruntime session whose ~1GB VRAM lives OUTSIDE
# torch's allocator, so ComfyUI's VRAM accounting is wrong and it thrashes (the
# reason FaceID cost 150-180s vs 36s plain). Detection runs once per anchor (~1-2s)
# and its output is cached across seeds, so CPU barely costs anything and stops the
# thrash. Override to CUDA to A/B the difference (see benchmark.py).

# SVD (Stable Video Diffusion) img2vid - low-res/low-frame defaults, 8GB VRAM
# can't comfortably run the model's native 1024x576 training resolution
# alongside everything else, and "low quality is fine" was the explicit ask.
SVD_CHECKPOINT = "svd.safetensors"
# Square, not 16:9 - anchor/dataset images are 1024x1024 portraits, and SVD's
# center-crop would otherwise chop off the top/bottom of the face to fit a
# wide frame. motion_bucket_id defaults to SVD's own 127, which is tuned for
# landscape/camera-motion shots; on a static portrait it drives the classic
# face-melting artifact, so keep it low for subtle, coherent motion instead.
# Half the imported image's native 1024x1024 - this was left at full 1024
# despite the "low-res is fine" intent above, which made SVD_img2vid_Conditioning
# resize/encode at full resolution and made an already-slow ~9.5GB checkpoint
# swap even slower for what's meant to be a quick "does it move" test, not a
# final-quality render.
VIDEO_WIDTH, VIDEO_HEIGHT = 512, 512
VIDEO_FRAMES = 14        # svd.safetensors (base) is trained for 14 frames; svd_xt for 25
VIDEO_FPS = 6
MOTION_BUCKET_ID = 15    # higher = more motion but more warping/distortion on portraits
VIDEO_STEPS = 30
VIDEO_CFG = 2.5
VIDEO_MIN_CFG = 1.0
VIDEO_SAMPLER = "euler"
VIDEO_SCHEDULER = "karras"
VIDEO_CRF = 40           # vp9 crf - higher = lower quality/smaller file

# AnimateDiff (SD1.5) + IPAdapter-FaceID + per-frame FaceDetailer - fixes the
# face warping/melting that plain SVD img2vid produces (see MOTION_BUCKET_ID's
# comment above). SVD is a separate temporal-U-Net architecture that ComfyUI's
# IPAdapter nodes can't patch into, so identity-locking isn't possible there;
# AnimateDiff instead injects a motion module into a normal SD1.5 UNet, so the
# existing IPAdapterUnifiedLoaderFaceID/IPAdapterFaceID nodes work on it
# unmodified (they auto-detect SD1.5 vs SDXL from the model and pick the
# matching *_sd15.bin/*_sd15_lora.safetensors files - same CLIP-ViT-H vision
# encoder and buffalo_l InsightFace model as the SDXL FaceID path already
# uses, no separate copies needed). The FaceDetailer pass afterward re-samples
# just the face crop from every frame using this same AnimateDiff-patched
# model, so the crops are denoised together as a short temporal sequence
# (not independently per frame) - that's what keeps the touched-up face
# consistent frame to frame instead of flickering.
# AnimateDiff's mature/well-supported motion modules are SD1.5-only (the SDXL ones are beta and
# much heavier on VRAM). Default used to be the plain official SD1.5 base on the theory that realism
# could come from prompt/negative tuning alone - in practice the base model's skin/face rendering is
# the weakest link of the whole video pipeline, and Realistic Vision (already installed for the SD1.5
# still path) is a photo fine-tune of the exact same UNet shape, so it's a free quality win.
ANIMATEDIFF_CHECKPOINT = CHECKPOINTS["realistic_vision"]
ANIMATEDIFF_CHECKPOINTS = {
    "sd15_base": "v1-5-pruned-emaonly.safetensors",
    "realistic_vision": CHECKPOINTS["realistic_vision"],
    "cyberrealistic": CHECKPOINTS["cyberrealistic"],
}  # any SD1.5 checkpoint works here (same UNet shape the motion module patches into) - deliberately
# NOT sharing CHECKPOINTS/SD15_CHECKPOINTS directly since those also list SDXL/Pony entries that would
# crash AnimateDiff (motion module tensor shapes don't match an SDXL UNet)
ANIMATEDIFF_MOTION_MODULE = "mm_sd_v15_v2.ckpt"

# Motion LoRAs (official guoyww/animatediff release) - these condition the
# motion module for a specific CAMERA movement (zoom/pan/tilt/roll of the
# whole frame), not a body-part-specific physical effect (e.g. no "bounce"/
# "jiggle" control - the motion module has no dedicated mechanism for that,
# camera-motion LoRAs are the only officially-supported motion LoRA category
# for this v2 motion module). Only compatible with v2-based motion modules
# (mm_sd_v15_v2 - what ANIMATEDIFF_MOTION_MODULE already is - and mm-p_0.5/
# mm-p_0.75), per the ComfyUI-AnimateDiff-Evolved project's own compatibility
# notes. Download to ComfyUI/models/animatediff_motion_lora/, see README's
# "AnimateDiff Motion LoRA" install section. Optional - submit_generation_
# animatediff() only wires the loader node in when motion_lora_name is given.
ANIMATEDIFF_MOTION_LORAS = {
    "zoom_in": "v2_lora_ZoomIn.ckpt",
    "zoom_out": "v2_lora_ZoomOut.ckpt",
    "pan_left": "v2_lora_PanLeft.ckpt",
    "pan_right": "v2_lora_PanRight.ckpt",
    "tilt_up": "v2_lora_TiltUp.ckpt",
    "tilt_down": "v2_lora_TiltDown.ckpt",
    "rolling_clockwise": "v2_lora_RollingClockwise.ckpt",
    "rolling_anticlockwise": "v2_lora_RollingAnticlockwise.ckpt",
}
ANIMATEDIFF_WIDTH, ANIMATEDIFF_HEIGHT = 512, 512
ANIMATEDIFF_FRAMES = 16   # mm_sd_v15_v2's trained context length. Tried going over this via a
# sliding-context-window node (ADE_StandardUniformContextOptions) to get more time for an action
# to visibly progress - both context_overlap=4 and =8 produced worse artifacts than staying at 16
# (overlap=4: a visible clothing/appearance jump at the window boundary around frame 16-17;
# overlap=8: much worse - progressive zoom/composition drift and background ghosting across the
# clip). Reverted; for a smoother/longer clip use RIFE frame interpolation instead
# (interp_multiplier below: 16 sampled frames -> 31/61 output frames (RIFE inserts between each pair: 15*m+1), then pick the output fps -
# e.g. x4 at 16fps is a smooth ~3.8s clip) rather than sampling more frames. This replaces the old
# manual `ffmpeg -filter:v "setpts=2.0*PTS"` retiming, which only made the clip longer, not smoother.
ANIMATEDIFF_FPS = 8  # fps of the 16 SAMPLED frames; with interpolation the default output fps is
# ANIMATEDIFF_FPS * interp_multiplier (same duration, smoother)
ANIMATEDIFF_STEPS = 20
ANIMATEDIFF_CFG = 7.5      # SD1.5's usual cfg range, higher than SDXL's 6.0
ANIMATEDIFF_SAMPLER = "dpmpp_2m"
ANIMATEDIFF_SCHEDULER = "karras"
ANIMATEDIFF_VIDEO_CRF = 20  # h264 crf (0-51, lower = better/larger). Output is mp4/h264 via core
# CreateVideo + SaveVideo (plays in any browser/player, unlike the old vp9 .webm at crf 32)

# Face stability (video). Found by pulling every frame of the test clips apart: the video face
# detailer never actually zoomed in on the face - with crop_factor 3.0 the crop grew past the
# whole frame and max_size 768 clamped the upscale back to ~1.0 (ComfyUI log: "crop region
# (768, 768) x 1.0006 -> (768, 768)"), so the "face fix" was a second full-frame 0.5-denoise pass
# that added puffiness and drift, not detail. Now the crop is 1.5x the face box and guide_size 512
# re-draws the face at ~512px. That, plus dropping "symmetrical face" from the video negative
# (generate_character.VIDEO_REALISTIC_NEGATIVE), is what fixed the warped faces - with full motion.
#
# The FaceID/motion knobs below were measured on the 2070 (seed 6001, 512 base + detailer) and left
# at their original values: stronger FaceID (weight_faceidv2 2.0, LoRA 0.75) cut motion by ~60%
# with no identity gain (InsightFace similarity ~0.64 either way), and motion_scale 0.85 alone froze
# the clip (-83% motion) and lowered identity. They stay exposed for a steadier, stiller face.
ANIMATEDIFF_FACEID_V2_WEIGHT = 1.0
ANIMATEDIFF_FACEID_LORA_STRENGTH = 0.6
ANIMATEDIFF_MOTION_SCALE = 1.0
ANIMATEDIFF_FACE_CROP_FACTOR = 1.5
ANIMATEDIFF_FACE_GUIDE_SIZE = 512
ANIMATEDIFF_FACEDETAILER_STEPS = 12  # a refinement pass at 0.45 denoise; was tied to the base's 20
ANIMATEDIFF_FACEDETAILER_DENOISE = 0.45  # video-specific; the still path keeps FACEDETAILER_DENOISE

# Hires for video - same ESRGAN-seeded two-pass idea as the HQ still path (UPSCALE_MODEL/
# HIRES_* above): 4x ESRGAN -> lanczos down to base*scale -> VAEEncode -> second KSampler at low
# denoise THROUGH THE SAME AnimateDiff+FaceID model (node 12), so the motion module keeps the
# re-sampled frames temporally coherent. Capped by area because 16 frames of latents are sampled
# as one batch - 768x768 is the practical ceiling for SD1.5 + motion module + FaceID on 8GB.
ANIMATEDIFF_HIRES_SCALE = 1.5
ANIMATEDIFF_HIRES_DENOISE = 0.4
ANIMATEDIFF_HIRES_STEPS = 10  # measured on the 2070: 20 -> 10 steps cut the default clip from 693s to 526s
# with no visible difference at denoise 0.4 (the HQ still path keeps 20; video pays it 16x)
ANIMATEDIFF_HIRES_MAX_PIXELS = 768 * 768
# Final size comes from a deterministic per-frame ESRGAN upscale (no new temporal artifacts,
# ImageUpscaleWithModel tiles itself on OOM) - long edge in px, 0 = keep the sampled size.
ANIMATEDIFF_UPSCALE_TO = 1024
ANIMATEDIFF_UPSCALE_CHOICES = (0, 768, 1024)

# RIFE frame interpolation (optional custom node Fannovel16/ComfyUI-Frame-Interpolation, see
# README). Runs after the final upscale so ESRGAN only processes the 16 sampled frames.
RIFE_NODE = "RIFE VFI"
RIFE_CKPT = "rife47.pth"
ANIMATEDIFF_INTERP_CHOICES = (1, 2, 4)

# LCM fast mode - consistency-distilled sampling at ~8 steps instead of 20. "animatelcm" (default)
# swaps in AnimateLCM's own motion module + its UNet LoRA, which were distilled together (less
# flicker than bolting a generic LCM LoRA onto mm_sd_v15_v2); "lcm_lora" keeps mm_sd_v15_v2 + the
# generic lcm-lora-sdv1-5 as a fallback, and is the one where the v2 camera motion LoRAs are known
# to still apply. Every KSampler in the graph (base, hires, video detailer) must switch together -
# the detailer re-samples through the same LCM-patched model and produces mush at karras/20 steps.
ANIMATEDIFF_LCM_PRESETS = {
    "animatelcm": dict(motion_module="AnimateLCM_sd15_t2v.ckpt", lora="AnimateLCM_sd15_t2v_lora.safetensors",
                       beta_schedule="lcm", steps=8, hires_steps=10, cfg=2.0, sampler="lcm",
                       scheduler="sgm_uniform", motion_lora_verified=False),
    "lcm_lora": dict(motion_module="mm_sd_v15_v2.ckpt", lora="lcm-lora-sdv1-5.safetensors",
                     beta_schedule="lcm", steps=8, hires_steps=10, cfg=2.0, sampler="lcm",
                     scheduler="sgm_uniform", motion_lora_verified=True),
}
LCM_MIN_CFG = SAFETY_MIN_CFG  # see SAFETY_MIN_CFG; kept as a name for the LCM docstrings

POLL_TIMEOUT_SECONDS_ANIMATEDIFF = 2400  # 16 frames x (base KSampler + hires pass + batched
# video-detailer + ESRGAN + optional RIFE) on an 8GB card; first run also lazy-loads a new
# checkpoint/motion-module/FaceID-SD1.5 stack ComfyUI hasn't cached yet

POLL_INTERVAL_SECONDS = 2
# 900s, not the more typical 300s - FaceID (now the default IP_ADAPTER_PRESET
# for every generation mode) lazy-downloads the buffalo_l InsightFace model
# (~280MB) on its very first use ever, inside the ComfyUI process; the
# OpenposePreprocessor does the same for its own ~200MB of pose weights on
# its first use. Both only matter once - the weights get cached locally
# (ComfyUI/models/insightface/ and .../comfyui_controlnet_aux/ckpts/) and
# every call after that is as fast as a normal generation - but a client-side
# timeout that's too tight abandons a job that's still succeeding server-side
# (measured: OpenPose's first run alone took ~345s on a ~300KB/s link).
POLL_TIMEOUT_SECONDS = 900
POLL_TIMEOUT_SECONDS_VIDEO = 1800  # svd.safetensors is ~9.5GB - first load / swap from another
# checkpoint (SDXL or, worse, the AnimateDiff SD1.5+motion-module stack) already loaded in VRAM
# is slow, and can be much slower still if VRAM is fragmented from a prior session's models -
# measured one run taking >900s this way even with VIDEO_WIDTH/HEIGHT halved to 512

# How long a run of CONSECUTIVE failed polls may last before we stop believing the job is still
# alive. Sized against what a transient actually looks like here: the HQ path pages to disk on
# this 32GB box, and a ComfyUI busy swapping can take tens of seconds to answer an HTTP request
# (or serve the aiohttp error page instead of JSON while it restarts). 120s of retrying is cheap
# next to a 900-2400s job; the old behaviour - one ConnectionError/ReadTimeout kills the client
# while the server keeps rendering to completion - is what this budget buys out of.
POLL_RETRY_BUDGET_SECONDS = 120
RETRY_BACKOFF_SECONDS = (2, 4, 8, 16)  # then 16s forever, until the budget or deadline runs out
PROMPT_POST_MAX_ATTEMPTS = 3  # POST /prompt is NOT idempotent - see _post_prompt_with_retry


def _load_template(path=WORKFLOW_TEMPLATE_PATH):
    """Load a workflow template and fail immediately if its node ids moved.

    Every submit_* function below reaches into the loaded dict by hardcoded node id
    (wf["4"]["inputs"]["ckpt_name"] and friends). Re-exporting a template from the ComfyUI UI
    renumbers nodes, and without this check the mismatch surfaces minutes into a run - after
    the models have loaded - as a KeyError or an opaque ComfyUI node_errors response that says
    nothing about which node actually moved. workflow_contracts is pure stdlib, so importing it
    keeps this module's "requests only, no torch" property intact for the RunPod worker.
    """
    with open(path, encoding="utf-8") as f:
        wf = json.load(f)
    problems = workflow_contracts.check(os.path.basename(path), wf)
    if problems:
        raise RuntimeError("workflow template does not match its contract:\n  " + "\n  ".join(problems))
    return wf


def is_server_running(timeout: float = 2) -> bool:
    """Cheap reachability check - lets gui.py start ComfyUI on demand instead
    of requiring it pre-started for every session (idle ComfyUI otherwise
    sits at ~2GB RAM/VRAM doing nothing)."""
    try:
        requests.get(f"{COMFYUI_URL}/system_stats", timeout=timeout)
        return True
    except requests.exceptions.RequestException:
        return False


def has_node(class_name: str) -> bool:
    """True if the running ComfyUI server knows this node class - used to fail fast with an
    install hint when an optional custom node pack (e.g. RIFE frame interpolation) is missing,
    instead of a raw workflow-validation error."""
    if backend() == "runpod":
        # The local server says nothing about the worker. The worker image installs every node the
        # templates use; a genuinely missing one comes back as the job's error instead.
        return True
    try:
        r = requests.get(f"{COMFYUI_URL}/object_info/{requests.utils.quote(class_name)}", timeout=10)
        return r.status_code == 200 and bool(r.json())
    except requests.exceptions.RequestException:
        return False


def free_vram() -> None:
    """Ask ComfyUI to unload its cached models - used before running a non-ComfyUI GPU tool
    (SadTalker) so the two processes don't fight over the 8GB card. No-op if ComfyUI is down."""
    try:
        requests.post(f"{COMFYUI_URL}/free", json={"unload_models": True, "free_memory": True}, timeout=30)
    except requests.exceptions.RequestException:
        pass


# --- Transient-failure handling -------------------------------------------------------------
# Everything below is about one distinction: whether repeating a request can cost a second
# generation on the 8GB card. Reads (GET /history, GET /view, GET /queue) and the
# overwrite=true image upload are idempotent and get retried generously; POST /prompt is not
# and gets retried only when the request provably never left this process.


class ComfyUIUnavailable(RuntimeError):
    """ComfyUI could not be reached, or stopped answering, after the retries were exhausted.

    An environment problem, not a bug and not a caller error, so every entry point turns it
    into a single readable line: the CLI exits 1 with the message (see generate_character's
    __main__), the GUI shows it as a toast, image_api records it as the job error. Without its
    own type the CLI printed a full requests/urllib3 traceback for "ComfyUI is not running",
    which buries the one fact the user needs.
    """


class _TransientHTTPError(Exception):
    """A 5xx from ComfyUI. Not a requests exception, so it needs its own type to flow through
    the same retry path (r.raise_for_status() would raise HTTPError, which we deliberately do
    NOT retry: a 4xx is our own bad request and repeating it just fails again)."""


def _transient_exceptions():
    """Retriable exception types, resolved at call time because `requests` is a module global
    that the test suite swaps for a fake. ValueError covers `.json()` on a non-JSON body -
    ComfyUI's aiohttp serves an HTML error page while it is restarting, and modern requests
    raises JSONDecodeError, which subclasses ValueError."""
    ex = requests.exceptions
    return (ex.ConnectionError, ex.Timeout, ValueError)


def _http_with_retry(call, what: str, budget_seconds: float = POLL_RETRY_BUDGET_SECONDS, deadline: float = None):
    """Run an IDEMPOTENT HTTP call, retrying transient failures with a capped backoff.

    Gives up once a run of consecutive failures has cost more than budget_seconds, or once the
    optional absolute `deadline` (the job's own timeout) has passed. Callers get a fresh window
    per call, which is what makes a single successful poll reset the budget.

    The elapsed figure is max(wall clock, time actually slept): wall clock is the honest measure
    in production (a poll that times out burns its own 10s before we even back off), and the
    slept total keeps the bound deterministic when time.sleep is stubbed out in tests.
    """
    retriable = (_TransientHTTPError,) + _transient_exceptions()
    waited, attempt, window_start = 0.0, 0, time.time()
    while True:
        try:
            return call()
        except retriable as exc:
            attempt += 1
            spent = max(time.time() - window_start, waited)
            delay = RETRY_BACKOFF_SECONDS[min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)]
            out_of_time = spent > budget_seconds or (deadline is not None and time.time() >= deadline)
            if out_of_time:
                raise ComfyUIUnavailable(
                    f"ComfyUI 伺服器連續 {attempt} 次沒有回應（已重試 {spent:.0f} 秒）：{what}。"
                    f"請確認 {COMFYUI_URL} 還活著。最後一次的錯誤是 {type(exc).__name__}: {exc}"
                ) from exc
            if attempt == 1:
                # Once per failure window, not once per retry - a 900s job that hiccups every
                # few minutes would otherwise fill the console.
                print(f"[comfyui] {what}失敗（{type(exc).__name__}: {exc}），{delay} 秒後重試"
                      f"（最多再試 {budget_seconds:.0f} 秒）。ComfyUI 可能還在算圖 - 高畫質流程會用到分頁檔，"
                      f"這時候它回應 HTTP 會很慢，工作本身通常還活著。", flush=True)
            time.sleep(delay)
            waited += delay


def _is_connection_refused(exc) -> bool:
    """True when a requests.ConnectionError provably never reached the server.

    requests wraps urllib3: a refused TCP connect arrives as
    ConnectionError(MaxRetryError(NewConnectionError(...))). urllib3 is deliberately not
    imported here (this module stays requests + stdlib only, for the GPU-less worker image),
    so match on the wrapped exception's class name and on WSAECONNREFUSED (WinError 10061),
    which is what "ComfyUI is not running" looks like on this Windows box.
    """
    text, names, node, hops = "", [], exc, 0
    while node is not None and hops < 8:
        names.append(type(node).__name__)
        text += f" {node}"
        nested = next((a for a in getattr(node, "args", ()) if isinstance(a, BaseException)), None)
        node = nested if nested is not None else (node.__cause__ or node.__context__)
        hops += 1
    blob = f"{' '.join(names)} {text}".lower()
    return "newconnectionerror" in blob or "10061" in blob or "refused" in blob


def _post_prompt_with_retry(payload: dict):
    """POST /prompt, retrying ONLY when the request cannot have been received.

    The endpoint is not idempotent: server.py's post_prompt puts the workflow straight onto the
    queue (server.py:1131), so a blind retry queues a second full generation on a card that can
    only run one at a time. Retriable: ConnectTimeout, and a ConnectionError whose cause is a
    refused connection - in both cases no bytes reached ComfyUI. A ReadTimeout is the opposite
    case: the request WAS sent, the job may well be queued, and only the user can tell.
    """
    ex = requests.exceptions
    for attempt in range(1, PROMPT_POST_MAX_ATTEMPTS + 1):
        try:
            return requests.post(f"{COMFYUI_URL}/prompt", json=payload, timeout=30)
        except ex.RequestException as exc:
            never_sent = isinstance(exc, ex.ConnectTimeout) or (
                isinstance(exc, ex.ConnectionError) and _is_connection_refused(exc)
            )
            if not never_sent:
                if isinstance(exc, ex.Timeout):
                    raise RuntimeError(
                        "送出 prompt 之後讀取回應時逾時 - ComfyUI 可能已經收到並排進佇列了。"
                        f"直接重送會在這張 8GB 顯示卡上多跑一次生成，請先看 {COMFYUI_URL} 的佇列（Queue）"
                        f"確認之後再決定要不要重送。原始錯誤：{type(exc).__name__}: {exc}"
                    ) from exc
                raise ComfyUIUnavailable(
                    f"連不上 ComfyUI（{COMFYUI_URL}）：{type(exc).__name__}: {exc}"
                ) from exc
            if attempt == PROMPT_POST_MAX_ATTEMPTS:
                raise ComfyUIUnavailable(
                    f"連不上 ComfyUI（{COMFYUI_URL}），重試 {attempt} 次都被拒絕。"
                    "ComfyUI 沒有在跑的話，用 GUI 會自動啟動它，或自己先把它開起來。"
                ) from exc
            delay = RETRY_BACKOFF_SECONDS[attempt - 1]
            print(f"[comfyui] 連不上 ComfyUI（{type(exc).__name__}），{delay} 秒後重送第 {attempt + 1} 次 - "
                  f"連線被拒代表這個請求沒有送達，重送不會多排一次生成。", flush=True)
            time.sleep(delay)


def _queue_ids():
    """(running_ids, pending_ids) from GET /queue.

    Shape straight from the server: {"queue_running": [...], "queue_pending": [...]}
    (ComfyUI/server.py:1064-1070), where each entry is the queue tuple
    (number, prompt_id, prompt, extra_data, outputs_to_execute) with the sensitive 6th element
    stripped (ComfyUI/server.py:69-71, execution.py:1317-1321) - so the prompt id is at index 1.
    """
    body = requests.get(f"{COMFYUI_URL}/queue", timeout=10).json()

    def ids(key):
        return [e[1] for e in (body.get(key) or []) if isinstance(e, (list, tuple)) and len(e) > 1]

    return ids("queue_running"), ids("queue_pending")


def _cleanup_orphan_prompt(prompt_id: str) -> None:
    """Best-effort: get our own prompt out of ComfyUI's queue after we stopped waiting for it.

    Two mechanisms, because the queue has two halves:
      - pending: POST /queue {"delete": [id]} (ComfyUI/server.py:1146-1158). delete_queue_item
        only scans the pending heap (execution.py:1351), so this is a no-op on a running job.
      - running: POST /interrupt. This checkout's handler takes an OPTIONAL prompt_id and only
        interrupts when that id is the one running (ComfyUI/server.py:1160-1190) - but older
        ComfyUI builds ignore the body and interrupt whatever is executing, and this client also
        runs against remote/RunPod servers of unknown vintage. So check GET /queue ourselves
        first and skip the call entirely unless our prompt is the running one: never kill
        somebody else's job while tidying up after ours.

    Every call is wrapped. This runs from an except/finally path, and a failure here must never
    replace the TimeoutError/KeyboardInterrupt the caller actually needs to see.
    """
    try:
        requests.post(f"{COMFYUI_URL}/queue", json={"delete": [prompt_id]}, timeout=10)
    except Exception:
        pass
    try:
        running, _pending = _queue_ids()
    except Exception:
        return  # can't prove it is ours that is running -> do not interrupt anything
    if prompt_id not in running:
        return
    try:
        requests.post(f"{COMFYUI_URL}/interrupt", json={"prompt_id": prompt_id}, timeout=10)
        print(f"[comfyui] 已要求 ComfyUI 中斷還在執行的 prompt {prompt_id}（本次工作已放棄，"
              f"不中斷的話它會繼續佔著顯示卡把圖畫完）。", flush=True)
    except Exception:
        pass


# LCM <-> non-LCM mode switching. Measured on this setup (ComfyUI 62b3c94, AnimateDiff-Evolved
# 1.6.0, IPAdapter_plus, SD1.5 Realistic Vision): whichever mode runs FIRST after ComfyUI starts
# (or after a /free reset) works, and every later run in the OTHER mode comes out as pure colour
# noise - LCM first then v2 = v2 is noise; v2 first then LCM = LCM is noise; a /free reset fixes
# the next run, which then becomes the new "first" mode. The state lives in something ComfyUI's
# executor cache holds (the reset is PromptExecutor.reset(), which drops every cached node output,
# including the shared CheckpointLoaderSimple MODEL both modes load). Rather than depend on which
# node mutates it, reset the server whenever the mode differs from the last executed prompt.
LCM_LORA_FILES = {p["lora"] for p in ANIMATEDIFF_LCM_PRESETS.values()}
MODE_SWITCH_RESET_WAIT_SECONDS = 3  # /free sets a queue flag and wakes the idle worker, which
# runs e.reset() on its next loop pass; give it that pass before our prompt lands in the queue.


def _is_lcm_workflow(wf: dict) -> bool:
    """True if the workflow samples in LCM mode. Checks the LCM beta schedule, the LCM LoRA and
    the lcm sampler - not the motion module name, since the lcm_lora preset reuses mm_sd_v15_v2."""
    for node in wf.values():
        if not isinstance(node, dict):
            continue
        ct, inp = node.get("class_type"), node.get("inputs", {})
        if ct == "ADE_AnimateDiffLoaderGen1" and str(inp.get("beta_schedule", "")).startswith("lcm"):
            return True
        if ct in ("LoraLoaderModelOnly", "LoraLoader") and inp.get("lora_name") in LCM_LORA_FILES:
            return True
        if ct == "KSampler" and inp.get("sampler_name") == "lcm":
            return True
    return False


def _last_executed_workflow():
    """The most recently finished prompt on the server (any client), or None on a fresh server."""
    try:
        hist = requests.get(f"{COMFYUI_URL}/history", params={"max_items": 1}, timeout=10).json()
    except (requests.exceptions.RequestException, ValueError):
        return None
    for entry in hist.values():
        prompt = entry.get("prompt")
        if isinstance(prompt, (list, tuple)) and len(prompt) > 2 and isinstance(prompt[2], dict):
            return prompt[2]
    return None


def _reset_if_mode_switch(wf: dict) -> bool:
    """Reset ComfyUI's model/cache state before a prompt whose LCM mode differs from the last one
    the server ran (see the comment above LCM_LORA_FILES). Returns True if it reset."""
    last = _last_executed_workflow()
    if last is None or _is_lcm_workflow(last) == _is_lcm_workflow(wf):
        return False
    new_mode = "LCM" if _is_lcm_workflow(wf) else "non-LCM"
    # /free unloads every cached model process-wide. Our own prompt is not queued yet at this
    # point, so anything the server reports as running or pending belongs to another client
    # (a second GUI tab, image_api, a CLI run) - freeing there would yank the models out from
    # under a job mid-sample. A wrong-mode render is recoverable; someone else's ruined 15
    # minute run is not. Only asked when a switch is actually needed, so the common path still
    # costs no extra request.
    try:
        running, pending = _queue_ids()
    except Exception:
        running, pending = [], []  # server can't say - behave as before and reset
    if running or pending:
        print(f"[comfyui] 要切換到 {new_mode} 取樣，但 ComfyUI 佇列上還有別的工作"
              f"（執行中 {len(running)}、排隊中 {len(pending)}），這次跳過模型快取重置 - "
              f"現在 /free 會把別人正在用的模型卸載掉。這次的結果有可能是雜訊，等佇列空了再重跑一次。",
              flush=True)
        return False
    print(f"[comfyui] switching to {new_mode} sampling - resetting ComfyUI's model cache first "
          f"(mixing LCM and non-LCM in one session otherwise produces noise)", flush=True)
    try:
        requests.post(f"{COMFYUI_URL}/free", json={"unload_models": True, "free_memory": True}, timeout=30)
    except requests.exceptions.RequestException:
        return False
    time.sleep(MODE_SWITCH_RESET_WAIT_SECONDS)
    return True


# Z-Image's UNet (5.9GB) and text encoder (5.24GB) together exceed this card's 8GB VRAM (see
# README "Z-Image Turbo"), so the two can never both sit resident - whichever one a prompt
# doesn't need gets swapped out. A same-prompt re-run (new seed) only touches the already-loaded
# UNet, but a NEW prompt needs the text encoder pulled back into VRAM alongside it. Measured: this
# can transiently need more than 8GB and either OOM or spill into slow shared/system memory over
# the PCIe x1 link, instead of the clean ~2-4 minute reload the README describes. Same fix and
# same race avoided as _reset_if_mode_switch above (only /free when no other client's job is
# running or queued) - kept as a separate function rather than merged with it because the
# condition that triggers a reset is unrelated (LCM-vs-not there, prompt text here) and Z-Image
# never runs in LCM mode, so the two conditions can't both fire on the same submission anyway.
ZIMAGE_PROMPT_RESET_WAIT_SECONDS = 3


def _is_zimage_workflow(wf: dict) -> bool:
    """True if this workflow is Z-Image Turbo's pipeline (see workflow_template_txt2img_zimage.json)
    rather than an SDXL/SD1.5 checkpoint. Checked by class_type (ModelSamplingAuraFlow is unique to
    this workflow), not by unet_name, so it still matches if ZIMAGE_MODELS grows a second entry."""
    return any(isinstance(n, dict) and n.get("class_type") == "ModelSamplingAuraFlow" for n in wf.values())


def _zimage_prompt_texts(wf: dict) -> frozenset:
    """The set of CLIPTextEncode text inputs (positive + negative) - used to tell whether a Z-Image
    submission is a genuinely new prompt or just a re-run with a different seed."""
    return frozenset(
        n["inputs"]["text"] for n in wf.values()
        if isinstance(n, dict) and n.get("class_type") == "CLIPTextEncode"
    )


def _reset_if_zimage_prompt_changed(wf: dict) -> bool:
    """Reset ComfyUI's model cache before a Z-Image prompt that differs from the last one the
    server ran (see the comment above ZIMAGE_PROMPT_RESET_WAIT_SECONDS). Returns True if it reset."""
    last = _last_executed_workflow()
    if last is None or not _is_zimage_workflow(last) or not _is_zimage_workflow(wf):
        return False
    if _zimage_prompt_texts(last) == _zimage_prompt_texts(wf):
        return False  # same prompt (e.g. only the seed changed) - the resident text encoder is still valid
    try:
        running, pending = _queue_ids()
    except Exception:
        running, pending = [], []
    if running or pending:
        print(f"[comfyui] Z-Image 換了 prompt，但 ComfyUI 佇列上還有別的工作"
              f"（執行中 {len(running)}、排隊中 {len(pending)}），這次跳過模型快取重置 - "
              f"文字編碼器要跟主模型擠 8GB VRAM，這次如果很慢或失敗屬預期，等佇列空了再重跑一次。",
              flush=True)
        return False
    print("[comfyui] Z-Image 換了 prompt - 主模型 + 文字編碼器加起來放不進 8GB VRAM，"
          "先重置模型快取，讓文字編碼器乾淨地重新載入", flush=True)
    try:
        requests.post(f"{COMFYUI_URL}/free", json={"unload_models": True, "free_memory": True}, timeout=30)
    except requests.exceptions.RequestException:
        return False
    time.sleep(ZIMAGE_PROMPT_RESET_WAIT_SECONDS)
    return True


def server_port() -> int:
    """The port of COMFYUI_URL (8188 by default). start_server listens on the same port the client talks to:
    on 2026-10-04 Windows reserved 8181-8280 after a restart, so ComfyUI could not bind 8188 and the only
    way out without touching system settings was COMFYUI_URL=http://127.0.0.1:<free port>."""
    from urllib.parse import urlparse

    return urlparse(COMFYUI_URL).port or 8188


def launch_server(extra_args=None) -> subprocess.Popen:
    """Start the ComfyUI server as a background process and return at once (see wait_until_up). Assumes this
    repo's local layout (COMFYUI_DIR) - not used by the cloud worker, which manages its own already-running ComfyUI
    process via COMFYUI_URL instead. extra_args are appended to ComfyUI's command line: batch callers pass
    --disable-smart-memory, without which a long Z-Image batch can stall in the VAE decode on this card."""
    import gpu_topology  # local launch only: the RunPod worker and the Colab scripts never start a ComfyUI from here

    python_exe = os.path.join(COMFYUI_DIR, ".venv", "Scripts", "python.exe")
    return subprocess.Popen(
        [python_exe, "main.py", "--listen", "127.0.0.1", "--port", str(server_port()), *(extra_args or [])],
        cwd=COMFYUI_DIR,
        env={**os.environ, **gpu_topology.image_env()},  # with two cards ComfyUI only sees the picture card
    )


def wait_until_up(process: subprocess.Popen, startup_timeout: float = 120, on_wait=None) -> None:
    """Block until the server answers. Raises RuntimeError when `process` exits first and TimeoutError after
    startup_timeout; on a timeout the process is left running, so a caller can keep waiting for it.
    on_wait(seconds_waited) is called about every 15 s so a caller can show that it is still starting."""
    started = time.time()
    deadline = started + startup_timeout
    next_note = started + 15
    while time.time() < deadline:
        if is_server_running():
            return
        if process.poll() is not None:
            raise RuntimeError(f"ComfyUI process exited early (code {process.returncode})")
        if on_wait is not None and time.time() >= next_note:
            on_wait(int(time.time() - started))
            next_note += 15
        time.sleep(1)
    raise TimeoutError(f"ComfyUI server didn't come up within {startup_timeout}s")


def start_server(startup_timeout: float = 120, extra_args=None) -> subprocess.Popen:
    """launch_server, then block until it responds."""
    process = launch_server(extra_args)
    wait_until_up(process, startup_timeout)
    return process


def log_gpu_memory(stage: str):
    """VRAM used/total at a named point, or (nan, nan) if the server cannot answer.

    Callers use this purely as instrumentation, and some run it AFTER the output file is
    already saved (generate_character's video path). An unguarded raise there would throw away
    a finished render over a telemetry call. nan rather than 0 so benchmark.py's arithmetic
    comes out visibly broken instead of quietly reporting a plausible-looking zero.
    """
    if backend() == "runpod":
        return float("nan"), float("nan")   # the local card is not the one doing the work
    try:
        r = requests.get(f"{COMFYUI_URL}/system_stats", timeout=10)
        r.raise_for_status()
        device = r.json()["devices"][0]
    except (requests.exceptions.RequestException, ValueError, KeyError, IndexError) as exc:
        print(f"[MEMORY] {stage}: 讀不到 VRAM 用量（{type(exc).__name__}: {exc}）", flush=True)
        return float("nan"), float("nan")
    total = device["vram_total"] / (1024 ** 2)
    free = device["vram_free"] / (1024 ** 2)
    used = total - free
    print(f"[MEMORY] {stage}: VRAM used {used:.0f} MB / {total:.0f} MB (free {free:.0f} MB)", flush=True)
    return used, total


def upload_reference_image(local_path: str) -> str:
    """Upload a face-reference image into ComfyUI's input/ dir. Returns the
    filename to use as the LoadImage node's `image` input.

    With the runpod backend nothing is uploaded here: the bytes are staged and shipped inside the
    job that references them, since a serverless worker shares no disk with this machine."""
    if backend() == "runpod":
        import cloud_workflow

        return cloud_workflow.stage_upload(local_path)
    filename = os.path.basename(local_path)

    def attempt():
        # Re-opened per attempt: a retried POST has to send the file from byte 0, and the
        # handle from the failed attempt is already partially consumed. Safe to repeat at all
        # only because of overwrite=true - the upload lands on the same name every time.
        with open(local_path, "rb") as f:
            r = requests.post(
                f"{COMFYUI_URL}/upload/image",
                files={"image": (filename, f)},
                data={"overwrite": "true"},
                timeout=60,
            )
        if getattr(r, "status_code", 200) >= 500:
            raise _TransientHTTPError(f"HTTP {r.status_code}")
        r.raise_for_status()
        return r

    return _http_with_retry(attempt, f"上傳參考圖 {filename}").json()["name"]


# Route added by ComfyUI/custom_nodes/ComfyUI-WD14-Tagger (pythongosssss). It reads the image
# straight off disk and returns the tag string, so tagging needs no workflow submission and
# none of _submit_and_wait's queue/variant/cfg machinery.
WD14_TAG_ROUTE = "/pysssss/wd14tagger/tag"


def tag_image(local_path: str, timeout: int = 300) -> str:
    """Image -> comma-separated booru tags, via the WD14 Tagger custom node.

    Complements caption_image.py's BLIP captioner instead of replacing it. BLIP writes
    natural-language prose, which is what juggernaut and the SD1.5 checkpoints want; this
    returns the booru tags the Pony-family checkpoints were actually trained on (see
    PONY_CHECKPOINTS), which is the format that needs the least hand-written prompt.

    Model and thresholds come from the node's own pysssss.user.json - wd-swinv2-tagger-v3
    with ortProviders pinned to CPU, so the tagger never competes with an in-flight
    generation for the 8GB card (same reasoning as caption_image.py running BLIP on CPU).
    The HTTP route accepts no overrides for them, only which file to read.

    The tagger runs inside ComfyUI's process and only reads ComfyUI's own input/output/temp
    dirs, so the image is uploaded there first.
    """
    filename = upload_reference_image(local_path)
    r = requests.get(f"{COMFYUI_URL}{WD14_TAG_ROUTE}",
                     params={"filename": filename, "type": "input"}, timeout=timeout)
    if r.status_code == 404:
        # Either the route doesn't exist (node missing, or ComfyUI wasn't restarted after the
        # install) or the upload vanished. The first is overwhelmingly the likely one here,
        # since the upload above succeeded.
        raise ComfyUIUnavailable(
            "WD14 Tagger 沒有回應。確認 ComfyUI/custom_nodes/ComfyUI-WD14-Tagger 已安裝，"
            "並且 ComfyUI 在安裝之後重新啟動過"
        )
    r.raise_for_status()
    # The route returns a JSON string, so .text would keep the surrounding quotes.
    return r.json()


def submit_generation(
    prompt: str,
    negative_prompt: str,
    seed: int,
    ip_adapter_image_filename: str,
    filename_prefix: str,
    width: int = WIDTH,
    height: int = HEIGHT,
    steps: int = STEPS,
    cfg: float = CFG,
    ip_adapter_weight: float = IP_ADAPTER_WEIGHT,
    checkpoint: str = CHECKPOINT,
    lora_strength: float = None,
) -> str:
    """Submit one generation job, block until done, return the local path of
    the saved output image. Does not import torch / touch CUDA - ComfyUI
    owns the model and VRAM."""
    wf = copy.deepcopy(_load_template())
    wf["4"]["inputs"]["ckpt_name"] = checkpoint
    if lora_strength is not None:
        wf["13"]["inputs"]["strength_model"] = lora_strength
        wf["13"]["inputs"]["strength_clip"] = lora_strength
    wf["10"]["inputs"]["image"] = ip_adapter_image_filename
    wf["11"]["inputs"]["preset"] = IP_ADAPTER_PRESET
    wf["12"]["inputs"]["weight"] = ip_adapter_weight
    wf["6"]["inputs"]["text"] = prompt
    wf["7"]["inputs"]["text"] = negative_prompt
    wf["5"]["inputs"]["width"] = width
    wf["5"]["inputs"]["height"] = height
    wf["5"]["inputs"]["batch_size"] = BATCH_SIZE
    wf["3"]["inputs"]["seed"] = seed
    wf["3"]["inputs"]["steps"] = steps
    wf["3"]["inputs"]["cfg"] = cfg
    wf["3"]["inputs"]["sampler_name"] = SAMPLER
    wf["3"]["inputs"]["scheduler"] = SCHEDULER
    wf["9"]["inputs"]["filename_prefix"] = filename_prefix

    return _submit_and_wait(wf)


def build_img2img_plain_workflow(
    prompt, negative_prompt, seed, init_image_filename, denoise, filename_prefix,
    steps=STEPS, cfg=CFG, checkpoint=CHECKPOINT, lora_strength=None,
):
    """img2img on init_image_filename with NO IP-Adapter/FaceID: the picture itself (composition, colours,
    outfit, pose) is the reference, so it works for images without a detectable face. Same template as
    submit_img2img_generation with the FaceID nodes removed (not zeroed) and the sampler fed from the LoRA."""
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_IMG2IMG_PATH))
    for node_id in ("10", "11", "12"):
        del wf[node_id]
    wf["3"]["inputs"]["model"] = ["13", 0]
    wf["4"]["inputs"]["ckpt_name"] = checkpoint
    if lora_strength is not None:
        wf["13"]["inputs"]["strength_model"] = lora_strength
        wf["13"]["inputs"]["strength_clip"] = lora_strength
    wf["6"]["inputs"]["text"] = prompt
    wf["7"]["inputs"]["text"] = negative_prompt
    wf["20"]["inputs"]["image"] = init_image_filename
    wf["3"]["inputs"]["seed"] = seed
    wf["3"]["inputs"]["steps"] = steps
    wf["3"]["inputs"]["cfg"] = cfg
    wf["3"]["inputs"]["sampler_name"] = SAMPLER
    wf["3"]["inputs"]["scheduler"] = SCHEDULER
    wf["3"]["inputs"]["denoise"] = min(max(float(denoise), 0.05), 1.0)
    wf["9"]["inputs"]["filename_prefix"] = filename_prefix
    return wf


FOOCUS_INPAINT_FILES = ("fooocus_inpaint_head.pth", "inpaint_v26.fooocus.patch")  # (head, patch) in models/inpaint


def fooocus_inpaint_missing() -> list:
    """What ComfyUI cannot find for the Fooocus inpaint option: the node pack and the two model files. [] = ready."""
    missing = []
    if not has_node("INPAINT_ApplyFooocusInpaint"):
        missing.append("ComfyUI-Inpaint-Nodes（custom_nodes\\comfyui-inpaint-nodes，裝好要重啟 ComfyUI）")
    for name in FOOCUS_INPAINT_FILES:
        if not os.path.isfile(os.path.join(COMFYUI_DIR, "models", "inpaint", name)):
            missing.append(f"models\\inpaint\\{name}")
    return missing


def build_inpaint_workflow(
    prompt, negative_prompt, seed, image_filename, mask_filename, denoise, grow, filename_prefix,
    steps=STEPS, cfg=CFG, checkpoint=CHECKPOINT, lora_strength=None, feather=0, soften=0, reshape=False,
    fooocus=False,
):
    """Redraw only the white area of mask_filename (hand-painted, white = repaint). Built on the plain img2img
    graph: the latent gets the mask as a noise mask, and the result is composited back onto the ORIGINAL pixels
    so everything outside the mask stays byte-identical (no VAE round trip). `grow` feathers the mask edge by
    that many pixels. feather blurs the mask used for the final paste (a soft seam instead of a hard cut-out edge);
    soften blurs the repainted pixels a little before the paste, for when a fresh render looks sharper than the
    rest of the picture. Both are 0 = off (nodes absent, not zeroed).

    reshape=True lets the part change SHAPE or SIZE: the painted pixels are blanked before encoding
    (VAEEncodeForInpaint) and sampled from scratch (denoise 1.0), so the old outline no longer anchors the new one.
    The new shape can only appear inside the painted area, so the mask has to cover where it will grow.

    fooocus=True samples with the Fooocus inpaint patch (ComfyUI-Inpaint-Nodes; files in models/inpaint, see
    FOOCUS_INPAINT_FILES): a patch trained to make the repainted area follow the light, skin tone and texture of
    what surrounds it, which a plain checkpoint does not do. It replaces the latent noise mask / VAEEncodeForInpaint
    step (the conditioning node encodes the picture itself); reshape then only forces denoise 1.0."""
    wf = build_img2img_plain_workflow(prompt, negative_prompt, seed, image_filename, denoise, filename_prefix,
                                      steps=steps, cfg=cfg, checkpoint=checkpoint, lora_strength=lora_strength)
    wf["30"] = {"class_type": "LoadImageMask", "inputs": {"image": mask_filename, "channel": "red"}}
    wf["31"] = {"class_type": "GrowMask", "inputs": {"mask": ["30", 0], "expand": int(grow), "tapered_corners": True}}
    if fooocus:
        del wf["21"]
        head, patch = FOOCUS_INPAINT_FILES
        wf["40"] = {"class_type": "INPAINT_LoadFooocusInpaint", "inputs": {"head": head, "patch": patch}}
        wf["41"] = {"class_type": "INPAINT_VAEEncodeInpaintConditioning",
                    "inputs": {"positive": ["6", 0], "negative": ["7", 0], "vae": ["4", 2], "pixels": ["20", 0],
                               "mask": ["31", 0]}}
        wf["42"] = {"class_type": "INPAINT_ApplyFooocusInpaint",
                    "inputs": {"model": ["13", 0], "patch": ["40", 0], "latent": ["41", 2]}}
        wf["3"]["inputs"].update({"model": ["42", 0], "positive": ["41", 0], "negative": ["41", 1],
                                  "latent_image": ["41", 3]})
        if reshape:
            wf["3"]["inputs"]["denoise"] = 1.0
    elif reshape:
        del wf["21"]
        wf["32"] = {"class_type": "VAEEncodeForInpaint",
                    "inputs": {"pixels": ["20", 0], "vae": ["4", 2], "mask": ["31", 0], "grow_mask_by": 6}}
        wf["3"]["inputs"]["denoise"] = 1.0
    else:
        wf["32"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["21", 0], "mask": ["31", 0]}}
    if not fooocus:
        wf["3"]["inputs"]["latent_image"] = ["32", 0]
    paste_mask, paste_source = ["31", 0], ["8", 0]
    if int(feather) > 0:
        wf["34"] = {"class_type": "MaskToImage", "inputs": {"mask": ["31", 0]}}
        wf["35"] = {"class_type": "ImageBlur", "inputs": {"image": ["34", 0], "blur_radius": int(feather),
                                                          "sigma": max(0.5, int(feather) / 2)}}
        wf["36"] = {"class_type": "ImageToMask", "inputs": {"image": ["35", 0], "channel": "red"}}
        paste_mask = ["36", 0]
    if int(soften) > 0:
        wf["37"] = {"class_type": "ImageBlur", "inputs": {"image": ["8", 0], "blur_radius": int(soften),
                                                          "sigma": max(0.5, int(soften) / 2)}}
        paste_source = ["37", 0]
    wf["33"] = {"class_type": "ImageCompositeMasked",
                "inputs": {"destination": ["20", 0], "source": paste_source, "x": 0, "y": 0,
                           "resize_source": False, "mask": paste_mask}}
    wf["9"]["inputs"]["images"] = ["33", 0]
    return wf


def submit_inpaint(*args, **kwargs) -> str:
    """Run build_inpaint_workflow (same arguments); both files must already be uploaded."""
    return _submit_and_wait(build_inpaint_workflow(*args, **kwargs))


def submit_img2img_plain(*args, **kwargs) -> str:
    """Run build_img2img_plain_workflow (same arguments); init_image_filename must already be uploaded."""
    return _submit_and_wait(build_img2img_plain_workflow(*args, **kwargs))


def submit_img2img_generation(
    prompt: str,
    negative_prompt: str,
    seed: int,
    ip_adapter_image_filename: str,
    init_image_filename: str,
    denoise: float,
    filename_prefix: str,
    steps: int = STEPS,
    cfg: float = CFG,
    ip_adapter_weight: float = IP_ADAPTER_WEIGHT,
    checkpoint: str = CHECKPOINT,
    lora_strength: float = None,
) -> str:
    """img2img on an existing image (init_image_filename), with IP-Adapter
    FaceID conditioning same as submit_generation. Used by generate_character.
    gen_gif()'s "wiggle" frames: starting from the same init image every call
    with a low denoise keeps composition/pose locked to that image while a
    different seed each call still introduces small per-frame variation -
    unlike a from-scratch txt2img call (submit_generation), which resamples
    the whole composition independently every time with no shared structure
    between calls at all. width/height aren't parameters here - VAEEncode
    just encodes whatever size init_image_filename already is, output stays
    that size. Both image filenames must already be uploaded (see
    upload_reference_image) - can be the same file (the init image's own
    face doubling as the FaceID reference) or different ones."""
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_IMG2IMG_PATH))
    wf["4"]["inputs"]["ckpt_name"] = checkpoint
    if lora_strength is not None:
        wf["13"]["inputs"]["strength_model"] = lora_strength
        wf["13"]["inputs"]["strength_clip"] = lora_strength
    wf["10"]["inputs"]["image"] = ip_adapter_image_filename
    wf["11"]["inputs"]["preset"] = IP_ADAPTER_PRESET
    wf["12"]["inputs"]["weight"] = ip_adapter_weight
    wf["6"]["inputs"]["text"] = prompt
    wf["7"]["inputs"]["text"] = negative_prompt
    wf["20"]["inputs"]["image"] = init_image_filename
    wf["3"]["inputs"]["seed"] = seed
    wf["3"]["inputs"]["steps"] = steps
    wf["3"]["inputs"]["cfg"] = cfg
    wf["3"]["inputs"]["sampler_name"] = SAMPLER
    wf["3"]["inputs"]["scheduler"] = SCHEDULER
    wf["3"]["inputs"]["denoise"] = denoise
    wf["9"]["inputs"]["filename_prefix"] = filename_prefix

    return _submit_and_wait(wf)


def submit_generation_with_pose(
    prompt: str,
    negative_prompt: str,
    seed: int,
    ip_adapter_image_filename: str,
    pose_image_filename: str,
    filename_prefix: str,
    width: int = WIDTH,
    height: int = HEIGHT,
    steps: int = STEPS,
    cfg: float = CFG,
    ip_adapter_weight: float = IP_ADAPTER_WEIGHT,
    controlnet_strength: float = CONTROLNET_STRENGTH,
    checkpoint: str = CHECKPOINT,
    lora_strength: float = None,
) -> str:
    """Same as submit_generation, but additionally skeleton-conditions the
    pose via ControlNet: pose_image_filename is auto-converted to an OpenPose
    skeleton by the OpenposePreprocessor node, then that skeleton constrains
    KSampler's positive/negative conditioning alongside the IP-Adapter face
    conditioning. Both pose_image_filename and ip_adapter_image_filename must
    already be uploaded (see upload_reference_image) - they can be the same
    file or two different ones (e.g. a fictional anchor for the face, a
    separate reference photo purely for its pose)."""
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_CONTROLNET_PATH))
    wf["4"]["inputs"]["ckpt_name"] = checkpoint
    if lora_strength is not None:
        wf["13"]["inputs"]["strength_model"] = lora_strength
        wf["13"]["inputs"]["strength_clip"] = lora_strength
    wf["10"]["inputs"]["image"] = ip_adapter_image_filename
    wf["11"]["inputs"]["preset"] = IP_ADAPTER_PRESET
    wf["12"]["inputs"]["weight"] = ip_adapter_weight
    wf["6"]["inputs"]["text"] = prompt
    wf["7"]["inputs"]["text"] = negative_prompt
    wf["5"]["inputs"]["width"] = width
    wf["5"]["inputs"]["height"] = height
    wf["5"]["inputs"]["batch_size"] = BATCH_SIZE
    wf["20"]["inputs"]["image"] = pose_image_filename
    wf["22"]["inputs"]["control_net_name"] = CONTROLNET_MODEL
    wf["23"]["inputs"]["strength"] = controlnet_strength
    wf["3"]["inputs"]["seed"] = seed
    wf["3"]["inputs"]["steps"] = steps
    wf["3"]["inputs"]["cfg"] = cfg
    wf["3"]["inputs"]["sampler_name"] = SAMPLER
    wf["3"]["inputs"]["scheduler"] = SCHEDULER
    wf["9"]["inputs"]["filename_prefix"] = filename_prefix

    return _submit_and_wait(wf)


def submit_generation_with_facedetailer(
    prompt: str,
    negative_prompt: str,
    seed: int,
    ip_adapter_image_filename: str,
    filename_prefix: str,
    width: int = WIDTH,
    height: int = HEIGHT,
    steps: int = STEPS,
    cfg: float = CFG,
    ip_adapter_weight: float = IP_ADAPTER_WEIGHT,
    facedetailer_denoise: float = FACEDETAILER_DENOISE,
    checkpoint: str = CHECKPOINT,
    lora_strength: float = None,
) -> str:
    """Same as submit_generation, but runs two ADetailer-style refinement
    passes on the output afterward: detect the face (YOLOv8 bbox) -> crop ->
    re-sample at higher effective resolution -> paste back, then the same
    again for hands. Fixes small face/hand artifacts without needing a
    ControlNet pose reference or a bigger base resolution. See
    check_adetailer_models.py for the one-time model download this depends
    on (face_yolov8n.pt, hand_yolov8n.pt - yolov8n-seg.pt is downloaded
    alongside for segmentation-based masking but isn't wired into this
    default bbox-based chain)."""
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_FACEDETAILER_PATH))
    wf["4"]["inputs"]["ckpt_name"] = checkpoint
    if lora_strength is not None:
        wf["13"]["inputs"]["strength_model"] = lora_strength
        wf["13"]["inputs"]["strength_clip"] = lora_strength
    wf["10"]["inputs"]["image"] = ip_adapter_image_filename
    wf["11"]["inputs"]["preset"] = IP_ADAPTER_PRESET
    wf["12"]["inputs"]["weight"] = ip_adapter_weight
    wf["6"]["inputs"]["text"] = prompt
    wf["7"]["inputs"]["text"] = negative_prompt
    wf["5"]["inputs"]["width"] = width
    wf["5"]["inputs"]["height"] = height
    wf["5"]["inputs"]["batch_size"] = BATCH_SIZE
    wf["3"]["inputs"]["seed"] = seed
    wf["3"]["inputs"]["steps"] = steps
    wf["3"]["inputs"]["cfg"] = cfg
    wf["3"]["inputs"]["sampler_name"] = SAMPLER
    wf["3"]["inputs"]["scheduler"] = SCHEDULER
    for node_id in ("41", "43"):
        wf[node_id]["inputs"]["seed"] = seed
        wf[node_id]["inputs"]["cfg"] = cfg
        wf[node_id]["inputs"]["sampler_name"] = SAMPLER
        wf[node_id]["inputs"]["scheduler"] = SCHEDULER
        wf[node_id]["inputs"]["denoise"] = facedetailer_denoise
    wf["9"]["inputs"]["filename_prefix"] = filename_prefix

    return _submit_and_wait(wf)


def submit_generation_with_facedetailer_mediapipe(
    prompt: str,
    negative_prompt: str,
    seed: int,
    ip_adapter_image_filename: str,
    filename_prefix: str,
    width: int = WIDTH,
    height: int = HEIGHT,
    steps: int = STEPS,
    cfg: float = CFG,
    ip_adapter_weight: float = IP_ADAPTER_WEIGHT,
    facedetailer_denoise: float = FACEDETAILER_DENOISE,
    checkpoint: str = CHECKPOINT,
    lora_strength: float = None,
) -> str:
    """Same as submit_generation_with_facedetailer, but the face pass uses
    MediaPipeFaceMeshToSEGS + DetailerForEach instead of the YOLOv8 bbox
    detector: the inpaint mask follows the actual face-mesh contour (a
    rounded face-shaped region) rather than a rectangular bounding box, so
    less non-face background/hair gets pulled into the re-sampled region -
    fewer blend-boundary artifacts around the jawline/hairline than the bbox
    version can produce. Hand pass is unchanged (still YOLOv8 bbox - there's
    no equivalent mediapipe hand-mesh node installed). Needs the `mediapipe`
    package (see README's ADetailer install section)."""
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_MEDIAPIPE_FACEDETAILER_PATH))
    wf["4"]["inputs"]["ckpt_name"] = checkpoint
    if lora_strength is not None:
        wf["13"]["inputs"]["strength_model"] = lora_strength
        wf["13"]["inputs"]["strength_clip"] = lora_strength
    wf["10"]["inputs"]["image"] = ip_adapter_image_filename
    wf["11"]["inputs"]["preset"] = IP_ADAPTER_PRESET
    wf["12"]["inputs"]["weight"] = ip_adapter_weight
    wf["6"]["inputs"]["text"] = prompt
    wf["7"]["inputs"]["text"] = negative_prompt
    wf["5"]["inputs"]["width"] = width
    wf["5"]["inputs"]["height"] = height
    wf["5"]["inputs"]["batch_size"] = BATCH_SIZE
    wf["3"]["inputs"]["seed"] = seed
    wf["3"]["inputs"]["steps"] = steps
    wf["3"]["inputs"]["cfg"] = cfg
    wf["3"]["inputs"]["sampler_name"] = SAMPLER
    wf["3"]["inputs"]["scheduler"] = SCHEDULER
    for node_id in ("41", "43"):
        wf[node_id]["inputs"]["seed"] = seed
        wf[node_id]["inputs"]["cfg"] = cfg
        wf[node_id]["inputs"]["sampler_name"] = SAMPLER
        wf[node_id]["inputs"]["scheduler"] = SCHEDULER
        wf[node_id]["inputs"]["denoise"] = facedetailer_denoise
    wf["9"]["inputs"]["filename_prefix"] = filename_prefix

    return _submit_and_wait(wf)


def submit_generation_animatediff(
    prompt: str,
    negative_prompt: str,
    seed: int,
    face_ref_image_filename: str,
    filename_prefix: str,
    width: int = ANIMATEDIFF_WIDTH,
    height: int = ANIMATEDIFF_HEIGHT,
    frames: int = ANIMATEDIFF_FRAMES,
    fps: int = None,
    steps: int = ANIMATEDIFF_STEPS,
    cfg: float = ANIMATEDIFF_CFG,
    ip_adapter_weight: float = IP_ADAPTER_WEIGHT,
    facedetailer_denoise: float = ANIMATEDIFF_FACEDETAILER_DENOISE,
    checkpoint: str = ANIMATEDIFF_CHECKPOINT,
    motion_lora_name: str = None,
    motion_lora_strength: float = 1.0,
    faceid_v2_weight: float = ANIMATEDIFF_FACEID_V2_WEIGHT,
    faceid_lora_strength: float = ANIMATEDIFF_FACEID_LORA_STRENGTH,
    motion_scale: float = ANIMATEDIFF_MOTION_SCALE,
    facedetailer_steps: int = ANIMATEDIFF_FACEDETAILER_STEPS,
    hires: bool = True,
    hires_scale: float = ANIMATEDIFF_HIRES_SCALE,
    hires_denoise: float = ANIMATEDIFF_HIRES_DENOISE,
    upscale_to: int = ANIMATEDIFF_UPSCALE_TO,
    interp_multiplier: int = 1,
    use_facedetailer: bool = True,
    lcm_preset: str = None,
    video_crf: float = ANIMATEDIFF_VIDEO_CRF,
    hires_max_pixels: int = None,
) -> str:
    """AnimateDiff (SD1.5) txt2vid with IPAdapter-FaceID identity locking. Returns the local
    path of the saved .mp4 (h264). face_ref_image_filename must already be uploaded (see
    upload_reference_image) - the same anchor image used for still-image FaceID works here.

    Graph (optional stages are removed with _rewire/_drop_nodes when switched off):
      3 base KSampler -> 8 VAEDecode
      -> [31-35 hires: ESRGAN 4x, lanczos to base*hires_scale (area-capped at
          ANIMATEDIFF_HIRES_MAX_PIXELS), VAEEncode, KSampler through the SAME AnimateDiff+FaceID
          model at hires_denoise, VAEDecodeTiled]                              (hires)
      -> [50/52 video face detailer: face detected across all frames at once, the whole crop
          batch re-sampled together through the AnimateDiff model, so the fix doesn't flicker
          frame to frame]                                                     (use_facedetailer)
      -> [36/37 per-frame ESRGAN + lanczos to long edge upscale_to]           (upscale_to > 0)
      -> [70 RIFE frame interpolation x interp_multiplier]                    (interp_multiplier > 1)
      -> 90 CreateVideo(fps) -> 9 SaveVideo mp4/h264

    fps is the OUTPUT fps; None = ANIMATEDIFF_FPS * interp_multiplier (same duration, smoother).
    Interpolation needs the optional RIFE custom node (check has_node(RIFE_NODE) first).

    lcm_preset (optional) is a key of ANIMATEDIFF_LCM_PRESETS - swaps the motion module, adds the
    matching LCM LoRA (node 61, model-only), and switches every sampler in the graph to the
    preset's low-step lcm settings. cfg is floored at LCM_MIN_CFG so the safety negatives apply.

    motion_lora_name (optional) is a filename from ANIMATEDIFF_MOTION_LORAS (e.g.
    "v2_lora_ZoomIn.ckpt") - conditions the motion module for a specific CAMERA movement, not a
    body-part physical effect. The loader node (ADE_AnimateDiffLoRALoader) is only added when
    given, since it's an optional input on node "2". motion_lora_strength scales its effect
    (typical range 0-2, values much above 1 tend to distort the frame).

    Face stability knobs (see the ANIMATEDIFF_FACEID_* / MOTION_SCALE constants): faceid_v2_weight
    is FaceID's face-structure branch (node 12 weight_faceidv2), faceid_lora_strength the FaceID
    LoRA on node 11, motion_scale the motion module's temporal-attention scale (node 62
    ADE_MultivalDynamic, only injected when != 1.0; lower = less motion and less face drift), and
    facedetailer_steps the video detailer's own step count (LCM presets override it).

    hires_max_pixels overrides ANIMATEDIFF_HIRES_MAX_PIXELS, which is an 8GB-card ceiling - a
    cloud GPU can lift it. None keeps the local default."""
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_ANIMATEDIFF_PATH))

    sampler, scheduler = ANIMATEDIFF_SAMPLER, ANIMATEDIFF_SCHEDULER
    hires_steps = ANIMATEDIFF_HIRES_STEPS
    detailer_steps = facedetailer_steps
    motion_module = ANIMATEDIFF_MOTION_MODULE
    if lcm_preset:
        preset = ANIMATEDIFF_LCM_PRESETS[lcm_preset]
        motion_module = preset["motion_module"]
        wf["2"]["inputs"]["beta_schedule"] = preset["beta_schedule"]
        steps, hires_steps = preset["steps"], preset["hires_steps"]
        detailer_steps = preset["steps"]
        cfg = preset["cfg"]
        sampler, scheduler = preset["sampler"], preset["scheduler"]
        # Rewire first, THEN add node 61 - otherwise 61's own model input would point at itself.
        _rewire(wf, ["1", 0], ["61", 0])
        wf["61"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["1", 0], "lora_name": preset["lora"], "strength_model": 1.0},
        }
    # Never let cfg drop to where ComfyUI skips the negative (safety) conditioning.
    cfg = max(cfg, LCM_MIN_CFG)

    wf["1"]["inputs"]["ckpt_name"] = checkpoint
    wf["2"]["inputs"]["model_name"] = motion_module
    if motion_lora_name:
        wf["60"] = {
            "class_type": "ADE_AnimateDiffLoRALoader",
            "inputs": {"name": motion_lora_name, "strength": motion_lora_strength},
        }
        wf["2"]["inputs"]["motion_lora"] = ["60", 0]
    if motion_scale is not None and abs(float(motion_scale) - 1.0) > 1e-6:
        wf["62"] = {"class_type": "ADE_MultivalDynamic", "inputs": {"float_val": float(motion_scale)}}
        wf["2"]["inputs"]["scale_multival"] = ["62", 0]
    wf["10"]["inputs"]["image"] = face_ref_image_filename
    wf["11"]["inputs"]["preset"] = IP_ADAPTER_PRESET
    wf["11"]["inputs"]["lora_strength"] = faceid_lora_strength
    wf["12"]["inputs"]["weight"] = ip_adapter_weight
    wf["12"]["inputs"]["weight_faceidv2"] = faceid_v2_weight
    wf["6"]["inputs"]["text"] = prompt
    wf["7"]["inputs"]["text"] = negative_prompt
    wf["5"]["inputs"]["width"] = width
    wf["5"]["inputs"]["height"] = height
    wf["5"]["inputs"]["batch_size"] = frames
    for node_id, node_steps in (("3", steps), ("34", hires_steps), ("52", detailer_steps)):
        wf[node_id]["inputs"]["seed"] = seed
        wf[node_id]["inputs"]["steps"] = node_steps
        wf[node_id]["inputs"]["cfg"] = cfg
        wf[node_id]["inputs"]["sampler_name"] = sampler
        wf[node_id]["inputs"]["scheduler"] = scheduler
    wf["52"]["inputs"]["denoise"] = facedetailer_denoise
    wf["50"]["inputs"]["crop_factor"] = ANIMATEDIFF_FACE_CROP_FACTOR
    wf["52"]["inputs"]["guide_size"] = ANIMATEDIFF_FACE_GUIDE_SIZE

    # Video face detailer (50/52; 40/51 only feed it).
    if not use_facedetailer:
        _rewire(wf, ["52", 0], ["35", 0])
        _drop_nodes(wf, ["40", "50", "51", "52"])

    # Hires second pass (31-35). Frame size after this stage = cur_w x cur_h.
    cur_w, cur_h = width, height
    if hires:
        max_pixels = ANIMATEDIFF_HIRES_MAX_PIXELS if hires_max_pixels is None else hires_max_pixels
        eff_scale = min(hires_scale, (max_pixels / float(width * height)) ** 0.5)
        eff_scale = max(eff_scale, 1.0)
        cur_w, cur_h = _round8(width * eff_scale), _round8(height * eff_scale)
        wf["32"]["inputs"]["scale_by"] = eff_scale / UPSCALE_MODEL_SCALE
        wf["34"]["inputs"]["denoise"] = hires_denoise
    else:
        _rewire(wf, ["35", 0], ["8", 0])
        _drop_nodes(wf, ["31", "32", "33", "34", "35"])

    # Final per-frame ESRGAN upscale (36/37) to long edge upscale_to.
    if upscale_to and upscale_to > max(cur_w, cur_h):
        k = upscale_to / float(max(cur_w, cur_h))
        wf["37"]["inputs"]["width"] = _round_even(cur_w * k)
        wf["37"]["inputs"]["height"] = _round_even(cur_h * k)
    else:
        _rewire(wf, ["37", 0], wf["36"]["inputs"]["image"])
        _drop_nodes(wf, ["36", "37"])
    if "31" not in wf and "36" not in wf:
        _drop_nodes(wf, ["30"])

    # RIFE frame interpolation (70), code-injected so the template still validates without the pack.
    if interp_multiplier and interp_multiplier > 1:
        wf["70"] = {
            "class_type": RIFE_NODE,
            "inputs": {
                "ckpt_name": RIFE_CKPT,
                "frames": wf["90"]["inputs"]["images"],
                "clear_cache_after_n_frames": 10,
                "multiplier": int(interp_multiplier),
                "fast_mode": True,
                "ensemble": True,
                "scale_factor": 1.0,
                "dtype": "float32",
                "torch_compile": False,
                "batch_size": 1,
            },
        }
        wf["90"]["inputs"]["images"] = ["70", 0]

    if fps is None:
        fps = ANIMATEDIFF_FPS * max(1, int(interp_multiplier or 1))
    wf["90"]["inputs"]["fps"] = float(fps)
    wf["9"]["inputs"]["filename_prefix"] = filename_prefix
    wf["9"]["inputs"]["codec.encoding.crf"] = float(video_crf)

    return _submit_and_wait(wf, timeout_seconds=POLL_TIMEOUT_SECONDS_ANIMATEDIFF)


def submit_txt2img_generation(
    prompt: str,
    negative_prompt: str,
    seed: int,
    filename_prefix: str,
    width: int = WIDTH,
    height: int = HEIGHT,
    steps: int = STEPS,
    cfg: float = CFG,
    checkpoint: str = CHECKPOINT,
    lora_strength: float = None,
) -> str:
    """Plain txt2img, no IP-Adapter - used for the anchor stage where there's
    no reference face yet to condition on."""
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_TXT2IMG_PATH))
    wf["4"]["inputs"]["ckpt_name"] = checkpoint
    if lora_strength is not None:
        wf["13"]["inputs"]["strength_model"] = lora_strength
        wf["13"]["inputs"]["strength_clip"] = lora_strength
    wf["6"]["inputs"]["text"] = prompt
    wf["7"]["inputs"]["text"] = negative_prompt
    wf["5"]["inputs"]["width"] = width
    wf["5"]["inputs"]["height"] = height
    wf["5"]["inputs"]["batch_size"] = BATCH_SIZE
    wf["3"]["inputs"]["seed"] = seed
    wf["3"]["inputs"]["steps"] = steps
    wf["3"]["inputs"]["cfg"] = cfg
    wf["3"]["inputs"]["sampler_name"] = SAMPLER
    wf["3"]["inputs"]["scheduler"] = SCHEDULER
    wf["9"]["inputs"]["filename_prefix"] = filename_prefix

    return _submit_and_wait(wf)


def submit_txt2img_generation_sd15(
    prompt: str,
    negative_prompt: str,
    seed: int,
    filename_prefix: str,
    checkpoint: str,
    width: int = SD15_WIDTH,
    height: int = SD15_HEIGHT,
    steps: int = STEPS,
    cfg: float = 7.0,
) -> str:
    """Plain txt2img for an SD1.5 checkpoint (e.g. CHECKPOINTS["realistic_vision"] or
    ["cyberrealistic"]) - no LoRA node, no IP-Adapter/ControlNet, since the SDXL-family
    LoRA/adapter files baked into the other templates don't match SD1.5's UNet/CLIP shape.
    checkpoint is required (not defaulted to CHECKPOINT) since this function only makes
    sense for an SD1.5 file - see SD15_CHECKPOINTS."""
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_TXT2IMG_SD15_PATH))
    wf["4"]["inputs"]["ckpt_name"] = checkpoint
    wf["6"]["inputs"]["text"] = prompt
    wf["7"]["inputs"]["text"] = negative_prompt
    wf["5"]["inputs"]["width"] = width
    wf["5"]["inputs"]["height"] = height
    wf["5"]["inputs"]["batch_size"] = BATCH_SIZE
    wf["3"]["inputs"]["seed"] = seed
    wf["3"]["inputs"]["steps"] = steps
    wf["3"]["inputs"]["cfg"] = cfg
    wf["3"]["inputs"]["sampler_name"] = SAMPLER
    wf["3"]["inputs"]["scheduler"] = SCHEDULER
    wf["9"]["inputs"]["filename_prefix"] = filename_prefix

    return _submit_and_wait(wf)


def zimage_missing_files(model: str = "z_image_turbo") -> list:
    """Files of a ZIMAGE_MODELS entry that the running ComfyUI server does not list (empty = all
    present). Lets callers fail with a download hint instead of a raw workflow-validation error."""
    return _missing_loader_files(ZIMAGE_MODELS[model])


def wan_missing_files(model: str = WAN_DEFAULT_MODEL) -> list:
    """Same check as zimage_missing_files, for a WAN_MODELS entry."""
    return _missing_loader_files(WAN_MODELS[model])


def _missing_loader_files(files: dict, unet_node: str = "UNETLoader") -> list:
    need = [(unet_node, "unet_name", files["unet"]),
            ("CLIPLoader", "clip_name", files["text_encoder"]),
            ("VAELoader", "vae_name", files["vae"])]
    missing = []
    for node, field, fname in need:
        options = _loader_options(node, field)
        if options is None:
            continue  # can't tell - leave it to the prompt's own validation
        if fname not in options:
            missing.append(fname)
    return missing


def _loader_options(node: str, field: str):
    """The file list ComfyUI offers for a loader node's combo input, or None if the server can't say.
    Handles both the classic [[files...]] and the newer ["COMBO", {"options": [...]}] shapes."""
    try:
        spec = requests.get(f"{COMFYUI_URL}/object_info/{node}", timeout=10).json()[node]["input"]["required"][field]
    except (requests.exceptions.RequestException, ValueError, KeyError, TypeError):
        return None
    if isinstance(spec, list) and spec and isinstance(spec[0], list):
        return spec[0]
    if isinstance(spec, list) and len(spec) > 1 and spec[0] == "COMBO" and isinstance(spec[1], dict):
        return spec[1].get("options", [])
    return None


def _round16(x: int) -> int:
    """EmptySD3LatentImage wants multiples of 16."""
    return max(256, int(round(x / 16.0)) * 16)


def submit_txt2img_generation_zimage(
    prompt: str,
    negative_prompt: str,
    seed: int,
    filename_prefix: str,
    model: str = "z_image_turbo",
    width: int = ZIMAGE_WIDTH,
    height: int = ZIMAGE_HEIGHT,
    steps: int = ZIMAGE_STEPS,
    cfg: float = ZIMAGE_CFG,
    lora: str | None = None,
    lora_strength: float = 1.0,
) -> str:
    """Plain txt2img with Z-Image Turbo (see ZIMAGE_MODELS). cfg is floored at ZIMAGE_MIN_CFG so the
    negative prompt - and with it the mandatory safety negatives - is never skipped. `lora` is the file
    name of a Z-Image LoRA in ComfyUI/models/loras (model-only; the text encoder is not patched)."""
    missing = zimage_missing_files(model)
    if missing:
        raise RuntimeError(f"Z-Image model files not found by ComfyUI: {', '.join(missing)} - see README "
                           "'Z-Image Turbo' for the download commands")
    if lora:
        options = _loader_options("LoraLoaderModelOnly", "lora_name")
        if options is not None and lora not in options:
            raise RuntimeError(f"LoRA file not found by ComfyUI: {lora} (put it in ComfyUI/models/loras)")
    wf = build_zimage_txt2img_workflow(prompt, negative_prompt, seed, filename_prefix, ZIMAGE_MODELS[model],
                                       width=width, height=height, steps=steps, cfg=cfg,
                                       lora=lora, lora_strength=lora_strength)
    return _submit_and_wait(wf, timeout_seconds=POLL_TIMEOUT_SECONDS_ZIMAGE)


def build_zimage_txt2img_workflow(
    prompt: str,
    negative_prompt: str,
    seed: int,
    filename_prefix: str,
    files: dict,
    width: int = ZIMAGE_WIDTH,
    height: int = ZIMAGE_HEIGHT,
    steps: int = ZIMAGE_STEPS,
    cfg: float = ZIMAGE_CFG,
    batch_size: int = BATCH_SIZE,
    lora: str | None = None,
    lora_strength: float = 1.0,
) -> dict:
    """The filled Z-Image txt2img graph, with no I/O beyond reading the template. Split out of
    submit_txt2img_generation_zimage so the Colab skill (.claude/skills/z-image-colab), which posts to a
    remote ComfyUI and never goes through _submit_and_wait, fills the exact same graph. `files` is a
    ZIMAGE_MODELS-shaped dict - the skill passes the official bf16 names, which are not in ZIMAGE_MODELS
    because they don't fit the local 8 GB card. The cfg floor stays here for the same reason.
    `batch_size` defaults to the local card's 1; only the Colab skill asks for more (one prompt, N pictures)."""
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_TXT2IMG_ZIMAGE_PATH))
    wf["10"]["inputs"]["unet_name"] = files["unet"]
    wf["11"]["inputs"]["clip_name"] = files["text_encoder"]
    wf["12"]["inputs"]["vae_name"] = files["vae"]
    wf["13"]["inputs"]["shift"] = ZIMAGE_SHIFT
    wf["6"]["inputs"]["text"] = prompt
    wf["7"]["inputs"]["text"] = negative_prompt
    wf["5"]["inputs"]["width"] = _round16(width)
    wf["5"]["inputs"]["height"] = _round16(height)
    wf["5"]["inputs"]["batch_size"] = batch_size
    wf["3"]["inputs"]["seed"] = seed
    wf["3"]["inputs"]["steps"] = steps
    wf["3"]["inputs"]["cfg"] = max(cfg, ZIMAGE_MIN_CFG)
    wf["3"]["inputs"]["sampler_name"] = ZIMAGE_SAMPLER
    wf["3"]["inputs"]["scheduler"] = ZIMAGE_SCHEDULER
    wf["9"]["inputs"]["filename_prefix"] = filename_prefix
    # Optional model-only LoRA between the loader (10) and ModelSamplingAuraFlow (13). Off = the node does not exist
    # (not a node at strength 0), so the graph is byte-identical to the template when no LoRA is asked for.
    if lora and lora_strength:
        wf["20"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["10", 0], "lora_name": lora, "strength_model": float(lora_strength)},
        }
        wf["13"]["inputs"]["model"] = ["20", 0]
    return wf


ZIMAGE_REFINE_DENOISE = 0.2  # texture pass; measured 2026-10-21, face similarity to the Pony picture: 0.75 at 0.2, 0.62-0.65 at 0.3,
# 0.48 at 0.4, 0.38 at 0.5. Z-Image ages the face even at 0.3, so the default is the lowest tried; raise it for scenes where
# the face is small.


def build_zimage_img2img_workflow(
    prompt: str,
    negative_prompt: str,
    seed: int,
    filename_prefix: str,
    files: dict,
    init_image: str,
    width: int,
    height: int,
    denoise: float = ZIMAGE_REFINE_DENOISE,
    steps: int = ZIMAGE_STEPS,
    cfg: float = ZIMAGE_CFG,
) -> dict:
    """Z-Image Turbo re-rendering an existing picture (`init_image` is a name ComfyUI's LoadImage can see). The
    picture is scaled to width x height (rounded to multiples of 16) first. cfg keeps the same floor as txt2img so
    the negative prompt - and the age-safety terms in it - is never skipped."""
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_IMG2IMG_ZIMAGE_PATH))
    wf["10"]["inputs"]["unet_name"] = files["unet"]
    wf["11"]["inputs"]["clip_name"] = files["text_encoder"]
    wf["12"]["inputs"]["vae_name"] = files["vae"]
    wf["13"]["inputs"]["shift"] = ZIMAGE_SHIFT
    wf["6"]["inputs"]["text"] = prompt
    wf["7"]["inputs"]["text"] = negative_prompt
    wf["20"]["inputs"]["image"] = init_image
    wf["22"]["inputs"]["width"] = _round16(width)
    wf["22"]["inputs"]["height"] = _round16(height)
    wf["3"]["inputs"]["seed"] = seed
    wf["3"]["inputs"]["steps"] = steps
    wf["3"]["inputs"]["cfg"] = max(cfg, ZIMAGE_MIN_CFG)
    wf["3"]["inputs"]["sampler_name"] = ZIMAGE_SAMPLER
    wf["3"]["inputs"]["scheduler"] = ZIMAGE_SCHEDULER
    wf["3"]["inputs"]["denoise"] = min(max(float(denoise), 0.05), 1.0)
    wf["9"]["inputs"]["filename_prefix"] = filename_prefix
    return wf


def submit_img2img_refine_zimage(
    init_image_path: str,
    prompt: str,
    negative_prompt: str,
    seed: int,
    filename_prefix: str,
    model: str = "z_image_turbo",
    denoise: float = ZIMAGE_REFINE_DENOISE,
    steps: int = ZIMAGE_STEPS,
    cfg: float = ZIMAGE_CFG,
) -> str:
    """Re-render the picture at `init_image_path` with Z-Image Turbo at a low denoise. Keeps its size."""
    from PIL import Image

    missing = zimage_missing_files(model)
    if missing:
        raise RuntimeError(f"Z-Image model files not found by ComfyUI: {', '.join(missing)} - see README "
                           "'Z-Image Turbo' for the download commands")
    with Image.open(init_image_path) as im:
        width, height = im.size
    name = upload_reference_image(init_image_path)
    wf = build_zimage_img2img_workflow(prompt, negative_prompt, seed, filename_prefix, ZIMAGE_MODELS[model],
                                       init_image=name, width=width, height=height, denoise=denoise,
                                       steps=steps, cfg=cfg)
    return _submit_and_wait(wf, timeout_seconds=POLL_TIMEOUT_SECONDS_ZIMAGE)


# --- Qwen-Image 2.1 ----------------------------------------------------------------------------
# A second still-image model for the concept stills, INTERNAL TEST ONLY: its Qwen Research License is non-commercial.
# Official sampler settings use cfg 1, where ComfyUI drops the negative prompt and with it the age-safety terms, so
# this path never runs below SAFETY_MIN_CFG: the base (non-Turbo) model is used with a true cfg of 2.0 and the same
# safety negatives as Z-Image; the Turbo variant is distilled for cfg 1 and is deliberately not offered. The graph
# comes from Comfy-Org's official template (TextEncodeQwenImage21 yields positive and negative conditioning), with the
# community GGUF loader instead of the int8 file. Measured 2026-10-17 at cfg 1: 62.5 s warm for 720x1280 / 25 steps.
QWEN_IMAGE21_MODELS = {
    "qwen_image_2_1": dict(unet="qwen_image_2.1-Q6_K.gguf", text_encoder="qwen3vl_8b_int8_convrot.safetensors",
                           vae="qwen_image_2.1_vae_bf16.safetensors"),
}
QWEN_IMAGE21_STEPS = 25
QWEN_IMAGE21_CFG = 2.0
QWEN_IMAGE21_SAMPLER = "euler"
QWEN_IMAGE21_SCHEDULER = "simple"
QWEN_IMAGE21_LICENSE = "qwen-research (non-commercial)"
POLL_TIMEOUT_SECONDS_QWEN_IMAGE21 = 1200


def qwen_image21_missing_files(model: str = "qwen_image_2_1") -> list:
    """Same check as zimage_missing_files, for a QWEN_IMAGE21_MODELS entry (its diffusion model is a GGUF)."""
    return _missing_loader_files(QWEN_IMAGE21_MODELS[model], unet_node="UnetLoaderGGUF")


def build_qwen_image21_txt2img_workflow(
    prompt: str,
    negative_prompt: str,
    seed: int,
    filename_prefix: str,
    files: dict,
    width: int = ZIMAGE_WIDTH,
    height: int = ZIMAGE_HEIGHT,
    steps: int = QWEN_IMAGE21_STEPS,
    cfg: float = QWEN_IMAGE21_CFG,
) -> dict:
    """The filled Qwen-Image 2.1 txt2img graph, no I/O. cfg is floored at SAFETY_MIN_CFG here as well as by
    enforce_min_cfg, because at cfg 1 the negative prompt (and its safety terms) would not be used at all."""
    return {
        "10": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": files["unet"]}},
        "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": files["text_encoder"], "type": "qwen_image",
                                                      "device": "default"}},
        "12": {"class_type": "VAELoader", "inputs": {"vae_name": files["vae"]}},
        "6": {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["11", 0], "prompt": prompt,
                                                                "negative_prompt": negative_prompt,
                                                                "resolution": 1024}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": _round16(width), "height": _round16(height),
                                                           "batch_size": 1}},
        "3": {"class_type": "KSampler", "inputs": {
            "model": ["10", 0], "positive": ["6", 0], "negative": ["6", 1], "latent_image": ["5", 0], "seed": seed,
            "steps": steps, "cfg": max(cfg, SAFETY_MIN_CFG), "sampler_name": QWEN_IMAGE21_SAMPLER,
            "scheduler": QWEN_IMAGE21_SCHEDULER, "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["12", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix}},
    }


def submit_txt2img_generation_qwen_image21(
    prompt: str,
    negative_prompt: str,
    seed: int,
    filename_prefix: str,
    model: str = "qwen_image_2_1",
    width: int = ZIMAGE_WIDTH,
    height: int = ZIMAGE_HEIGHT,
    steps: int = QWEN_IMAGE21_STEPS,
    cfg: float = QWEN_IMAGE21_CFG,
) -> str:
    """Plain txt2img with Qwen-Image 2.1 (see QWEN_IMAGE21_MODELS); the cfg floor and the safety negatives apply."""
    missing = qwen_image21_missing_files(model)
    if missing:
        raise RuntimeError(f"Qwen-Image 2.1 model files not found by ComfyUI: {', '.join(missing)} - they belong in "
                           "ComfyUI/models/{unet,text_encoders,vae} (and ComfyUI-GGUF must be installed)")
    wf = build_qwen_image21_txt2img_workflow(prompt, negative_prompt, seed, filename_prefix,
                                             QWEN_IMAGE21_MODELS[model], width=width, height=height, steps=steps,
                                             cfg=cfg)
    return _submit_and_wait(wf, timeout_seconds=POLL_TIMEOUT_SECONDS_QWEN_IMAGE21)


def _round_to(x: float, step: int, minimum: int) -> int:
    return max(minimum, int(round(x / float(step))) * step)


def submit_generation_wan_i2v(
    prompt: str,
    negative_prompt: str,
    seed: int,
    start_image_filename: str,
    filename_prefix: str,
    model: str = WAN_DEFAULT_MODEL,
    width: int = WAN_WIDTH,
    height: int = WAN_HEIGHT,
    frames: int = WAN_FRAMES,
    fps: int = WAN_FPS,
    steps: int = WAN_STEPS,
    cfg: float = WAN_CFG,
    shift: float = WAN_SHIFT,
    video_crf: float = ANIMATEDIFF_VIDEO_CRF,
) -> str:
    """Wan 2.2 image-to-video (see WAN_MODELS). start_image_filename must already be uploaded (see
    upload_reference_image) and becomes frame 0. Returns the local path of the saved .mp4.

    Graph: 1-3 loaders -> 4 ModelSamplingSD3(shift) -> 12 KSampler over 11 Wan22ImageToVideoLatent
    (encodes the start image into the first latent step and masks it) -> 8 VAEDecode ->
    90 CreateVideo(fps) -> 9 SaveVideo mp4/h264.

    Width/height are snapped to Wan22ImageToVideoLatent's step of 32 and frames to 4n+1. cfg is
    floored by enforce_min_cfg inside _submit_and_wait like every other path; callers that take
    user input should reject a low cfg themselves rather than rely on the silent floor."""
    missing = wan_missing_files(model)
    if missing:
        raise RuntimeError(f"Wan model files not found by ComfyUI: {', '.join(missing)} - see "
                           "worker/download_video_models.sh")
    files = WAN_MODELS[model]
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_WAN_I2V_PATH))
    wf["1"]["inputs"]["unet_name"] = files["unet"]
    wf["2"]["inputs"]["clip_name"] = files["text_encoder"]
    wf["3"]["inputs"]["vae_name"] = files["vae"]
    wf["4"]["inputs"]["shift"] = float(shift)
    wf["6"]["inputs"]["text"] = prompt
    wf["7"]["inputs"]["text"] = negative_prompt
    wf["10"]["inputs"]["image"] = start_image_filename
    wf["11"]["inputs"]["width"] = _round_to(width, 32, 256)
    wf["11"]["inputs"]["height"] = _round_to(height, 32, 256)
    wf["11"]["inputs"]["length"] = max(5, (int(frames) - 1) // 4 * 4 + 1)
    wf["12"]["inputs"]["seed"] = seed
    wf["12"]["inputs"]["steps"] = steps
    wf["12"]["inputs"]["cfg"] = cfg
    wf["12"]["inputs"]["sampler_name"] = WAN_SAMPLER
    wf["12"]["inputs"]["scheduler"] = WAN_SCHEDULER
    wf["90"]["inputs"]["fps"] = float(fps)
    wf["9"]["inputs"]["filename_prefix"] = filename_prefix
    wf["9"]["inputs"]["codec.encoding.crf"] = float(video_crf)
    return _submit_and_wait(wf, timeout_seconds=POLL_TIMEOUT_SECONDS_WAN)


def submit_interpolation_rife(video_filename: str, filename_prefix: str, multiplier: int = 2,
                              fps: float = WAN_FPS, video_crf: float = 18.0) -> str:
    """Frame-interpolate a clip already in ComfyUI's input/ (upload_reference_image takes any file)
    with RIFE - Practical-RIFE code and rife47 weights are MIT, as is ComfyUI-Frame-Interpolation.
    No sampler and no text: it only adds in-between frames to footage that exists.

    fps is the SOURCE rate; the output plays at fps * multiplier, so motion keeps its speed and the
    clip its length. Returns the local path of the saved .mp4."""
    if not has_node(RIFE_NODE):
        raise RuntimeError(f"frame interpolation needs the '{RIFE_NODE}' node - install "
                           "ComfyUI-Frame-Interpolation and restart ComfyUI")
    multiplier = int(multiplier)
    if multiplier < 2:
        raise ValueError(f"multiplier must be at least 2, got {multiplier}")
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_RIFE_INTERP_PATH))
    wf["1"]["inputs"]["file"] = video_filename
    wf["3"]["inputs"]["ckpt_name"] = RIFE_CKPT
    wf["3"]["inputs"]["multiplier"] = multiplier
    wf["4"]["inputs"]["fps"] = float(fps) * multiplier
    wf["9"]["inputs"]["filename_prefix"] = filename_prefix
    wf["9"]["inputs"]["codec.encoding.crf"] = float(video_crf)
    return _submit_and_wait(wf, timeout_seconds=POLL_TIMEOUT_SECONDS_RIFE)


def submit_img2vid_generation(
    init_image_filename: str,
    seed: int,
    filename_prefix: str,
    width: int = VIDEO_WIDTH,
    height: int = VIDEO_HEIGHT,
    video_frames: int = VIDEO_FRAMES,
    fps: int = VIDEO_FPS,
    motion_bucket_id: int = MOTION_BUCKET_ID,
    steps: int = VIDEO_STEPS,
    cfg: float = VIDEO_CFG,
    crf: float = VIDEO_CRF,
) -> str:
    """Submit one SVD img2vid job, block until done, return the local path of
    the saved .webm. init_image_filename must already be uploaded (see
    upload_reference_image). Same non-torch, ComfyUI-owns-the-model model as
    submit_generation - this just builds a different workflow graph."""
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_IMG2VID_PATH))
    wf["1"]["inputs"]["ckpt_name"] = SVD_CHECKPOINT
    wf["2"]["inputs"]["image"] = init_image_filename
    wf["3"]["inputs"]["width"] = width
    wf["3"]["inputs"]["height"] = height
    wf["3"]["inputs"]["video_frames"] = video_frames
    wf["3"]["inputs"]["fps"] = fps
    wf["3"]["inputs"]["motion_bucket_id"] = motion_bucket_id
    wf["4"]["inputs"]["min_cfg"] = VIDEO_MIN_CFG
    wf["5"]["inputs"]["seed"] = seed
    wf["5"]["inputs"]["steps"] = steps
    wf["5"]["inputs"]["cfg"] = cfg
    wf["5"]["inputs"]["sampler_name"] = VIDEO_SAMPLER
    wf["5"]["inputs"]["scheduler"] = VIDEO_SCHEDULER
    wf["7"]["inputs"]["filename_prefix"] = filename_prefix
    wf["7"]["inputs"]["fps"] = fps
    wf["7"]["inputs"]["crf"] = crf

    return _submit_and_wait(wf, output_node_id="7", timeout_seconds=POLL_TIMEOUT_SECONDS_VIDEO)


def _round64(x: int) -> int:
    """Round to the nearest multiple of 64 (SDXL UNet + VAE both want /64)."""
    return max(64, int(round(x / 64.0)) * 64)


def _round8(x: float) -> int:
    """Round to the nearest multiple of 8 (SD1.5 VAE latent grid)."""
    return max(8, int(round(x / 8.0)) * 8)


def _round_even(x: float) -> int:
    """h264/yuv420p needs even frame dimensions."""
    return max(2, int(round(x / 2.0)) * 2)


def _rewire(wf: dict, old_ref: list, new_ref: list) -> None:
    """Replace every node input that links to old_ref (e.g. ["14", 0]) with
    new_ref, so a node can be dropped and its consumers re-pointed at its
    upstream. Used to bypass optional HQ nodes (character LoRA / ControlNet /
    IP-Adapter / hires / FaceDetailer) instead of keeping separate templates -
    a LoraLoader with a missing file fails validation, so it must be removed
    from the graph entirely, not just set to strength 0."""
    for node in wf.values():
        for key, val in node.get("inputs", {}).items():
            if isinstance(val, list) and len(val) == 2 and val == old_ref:
                node["inputs"][key] = list(new_ref)


def _drop_nodes(wf: dict, ids) -> None:
    for node_id in ids:
        wf.pop(node_id, None)


def submit_generation_hq(
    prompt: str,
    negative_prompt: str,
    seed: int,
    filename_prefix: str,
    ip_adapter_image_filename: str = None,
    width: int = WIDTH,
    height: int = HEIGHT,
    steps: int = HQ_BASE_STEPS,
    cfg: float = CFG,
    ip_adapter_weight: float = IP_ADAPTER_WEIGHT,
    checkpoint: str = CHECKPOINT,
    lora_strength: float = None,
    character_lora: str = None,
    character_lora_strength: float = CHARACTER_LORA_STRENGTH,
    pose_image_filename: str = None,
    controlnet_strength: float = CONTROLNET_STRENGTH,
    pose_is_skeleton: bool = False,
    hires: bool = True,
    hires_denoise: float = HIRES_DENOISE,
    hires_steps: int = HIRES_STEPS,
    use_facedetailer: bool = True,
    face_denoise: float = FACEDETAILER_FACE_DENOISE,
    hand_denoise: float = FACEDETAILER_HAND_DENOISE,
    client_id: str = None,
) -> str:
    """Unified high-quality generation (see workflow_template_hq.json and the
    HQ constants above). width/height are the FINAL output size; the first
    pass runs at HQ_FIRST_PASS[(w,h)] (or round64(dim/HIRES_SCALE)) and the
    hires pass brings it up to width/height via ESRGAN + a low-denoise resample.

    Optional stages are bypassed by rewiring + dropping their nodes so one
    template serves every combination:
      - character_lora=None  -> drop node 14 (second LoraLoader)
      - ip_adapter_image_filename=None -> drop the IP-Adapter chain (10/11/12)
      - pose_image_filename=None -> drop the ControlNet chain (20-23)
      - hires=False -> drop the ESRGAN/hires chain (30-35)
      - use_facedetailer=False -> drop the FaceDetailer chain (40-43)

    character_lora is a filename (or "characters/<id>.safetensors" subpath)
    relative to ComfyUI's loras dir; used TOGETHER with FaceID (callers lower
    ip_adapter_weight to ~0.7 when a LoRA is present - the LoRA carries
    identity, FaceID only corrects drift). ControlNet is honoured when
    pose_image_filename is given but is the slowest stage on 8GB - callers
    keep it off by default. pose_is_skeleton=True means pose_image_filename is
    already an OpenPose skeleton render (from training/poses/) rather than a
    photo, so the OpenposePreprocessor (node 21) is skipped and the skeleton
    feeds ControlNet directly."""
    wf = copy.deepcopy(_load_template(WORKFLOW_TEMPLATE_HQ_PATH))
    wf["4"]["inputs"]["ckpt_name"] = checkpoint

    # node 13: style slider LoRA (default baked at 0.0 for Pony)
    if lora_strength is not None:
        wf["13"]["inputs"]["strength_model"] = lora_strength
        wf["13"]["inputs"]["strength_clip"] = lora_strength

    # node 14: per-character LoRA
    if character_lora:
        wf["14"]["inputs"]["lora_name"] = character_lora
        wf["14"]["inputs"]["strength_model"] = character_lora_strength
        wf["14"]["inputs"]["strength_clip"] = character_lora_strength
    else:
        _rewire(wf, ["14", 0], ["13", 0])
        _rewire(wf, ["14", 1], ["13", 1])
        _drop_nodes(wf, ["14"])

    # nodes 10/11/12: IP-Adapter FaceID
    if ip_adapter_image_filename:
        wf["10"]["inputs"]["image"] = ip_adapter_image_filename
        wf["11"]["inputs"]["preset"] = IP_ADAPTER_PRESET
        wf["11"]["inputs"]["provider"] = INSIGHTFACE_PROVIDER
        wf["12"]["inputs"]["weight"] = ip_adapter_weight
        wf["12"]["inputs"]["weight_faceidv2"] = ip_adapter_weight
        model_source = ["12", 0]
    else:
        # KSamplers/FaceDetailer take the model straight from node 14 (or 13 if
        # 14 was dropped - _rewire above already collapsed 14->13 in that case).
        model_source = ["14", 0] if character_lora else ["13", 0]
        _rewire(wf, ["12", 0], model_source)
        _drop_nodes(wf, ["10", "11", "12"])

    wf["6"]["inputs"]["text"] = prompt
    wf["7"]["inputs"]["text"] = negative_prompt

    # nodes 20-23: ControlNet OpenPose (optional, slowest on 8GB)
    if pose_image_filename:
        wf["20"]["inputs"]["image"] = pose_image_filename
        wf["22"]["inputs"]["control_net_name"] = CONTROLNET_MODEL
        wf["23"]["inputs"]["strength"] = controlnet_strength
        if pose_is_skeleton:
            # The image IS already an OpenPose skeleton render (from the pose
            # library), not a photo - feed node 23 straight from LoadImage and
            # drop the preprocessor, which would otherwise try to detect a body
            # in a stick figure and produce garbage.
            _rewire(wf, ["21", 0], ["20", 0])
            _drop_nodes(wf, ["21"])
    else:
        # pass 1 KSampler positive/negative go straight to the text encoders
        _rewire(wf, ["23", 0], ["6", 0])
        _rewire(wf, ["23", 1], ["7", 0])
        _drop_nodes(wf, ["20", "21", "22", "23"])

    # first-pass resolution
    fp_w, fp_h = HQ_FIRST_PASS.get((width, height), (_round64(width / HIRES_SCALE), _round64(height / HIRES_SCALE)))
    wf["5"]["inputs"]["width"] = fp_w
    wf["5"]["inputs"]["height"] = fp_h
    wf["5"]["inputs"]["batch_size"] = BATCH_SIZE

    wf["3"]["inputs"]["seed"] = seed
    wf["3"]["inputs"]["steps"] = steps
    wf["3"]["inputs"]["cfg"] = cfg
    wf["3"]["inputs"]["sampler_name"] = SAMPLER
    wf["3"]["inputs"]["scheduler"] = SCHEDULER

    # nodes 30-35: ESRGAN upscale + hires resample. scale_by brings the 4x
    # ESRGAN output down to the requested HIRES_SCALE of the first pass.
    if hires:
        wf["30"]["inputs"]["model_name"] = UPSCALE_MODEL
        wf["32"]["inputs"]["scale_by"] = HIRES_SCALE / UPSCALE_MODEL_SCALE
        wf["34"]["inputs"]["model"] = list(model_source)
        wf["34"]["inputs"]["seed"] = seed
        wf["34"]["inputs"]["steps"] = hires_steps
        wf["34"]["inputs"]["cfg"] = cfg
        wf["34"]["inputs"]["sampler_name"] = SAMPLER
        wf["34"]["inputs"]["scheduler"] = SCHEDULER
        wf["34"]["inputs"]["denoise"] = hires_denoise
    else:
        _rewire(wf, ["35", 0], ["8", 0])
        _drop_nodes(wf, ["30", "31", "32", "33", "34", "35"])

    # nodes 40-43: FaceDetailer face pass then hand pass
    if use_facedetailer:
        wf["41"]["inputs"]["model"] = list(model_source)
        wf["41"]["inputs"]["seed"] = seed
        wf["41"]["inputs"]["cfg"] = cfg
        wf["41"]["inputs"]["sampler_name"] = SAMPLER
        wf["41"]["inputs"]["scheduler"] = SCHEDULER
        wf["41"]["inputs"]["denoise"] = face_denoise
        wf["41"]["inputs"]["guide_size"] = FACEDETAILER_FACE_GUIDE_SIZE
        wf["43"]["inputs"]["model"] = list(model_source)
        wf["43"]["inputs"]["seed"] = seed
        wf["43"]["inputs"]["cfg"] = cfg
        wf["43"]["inputs"]["sampler_name"] = SAMPLER
        wf["43"]["inputs"]["scheduler"] = SCHEDULER
        wf["43"]["inputs"]["denoise"] = hand_denoise
        wf["43"]["inputs"]["guide_size"] = FACEDETAILER_HAND_GUIDE_SIZE
    else:
        # SaveImage takes the hires (or base) decode directly
        _rewire(wf, ["43", 0], ["35", 0] if hires else ["8", 0])
        _drop_nodes(wf, ["40", "41", "42", "43"])

    wf["9"]["inputs"]["filename_prefix"] = filename_prefix

    return _submit_and_wait(wf, client_id=client_id)


def set_variant_override(variant):
    """Process-wide full/quant choice (the CLI's --variant); None clears it."""
    global _variant_override
    if variant is not None and variant not in VARIANT_CHOICES:
        raise ValueError(f"variant must be one of {VARIANT_CHOICES}, got {variant!r}")
    _variant_override = variant


def _notice_once(msg: str) -> None:
    LAST_VARIANT_NOTICES.append(msg)
    if msg not in _variant_notices_shown:
        _variant_notices_shown.add(msg)
        print(f"[variant] {msg}", flush=True)


def load_variant_settings() -> dict:
    """Settings file contents, validated; missing file = all full. Read on every submit, so a GUI save
    applies to the next image without restarting anything."""
    empty = {"version": 1, "default": "full", "models": {}}
    try:
        with open(MODEL_VARIANTS_FILE, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
    except FileNotFoundError:
        return empty
    except (OSError, ValueError) as exc:
        _notice_once(f"設定檔 {MODEL_VARIANTS_FILE} 讀不懂（{exc}），全部改用完整版")
        return empty
    models = {k: v for k, v in (data.get("models") or {}).items() if k in MODEL_VARIANTS and v in VARIANT_CHOICES}
    default = data.get("default") if data.get("default") in VARIANT_CHOICES else "full"
    return {"version": 1, "default": default, "models": models}


def save_variant_settings(models: dict = None, default: str = None) -> str:
    """Merge per-model choices (and optionally the default) into the settings file; atomic write."""
    cur = load_variant_settings()
    for k, v in (models or {}).items():
        if k not in MODEL_VARIANTS or v not in VARIANT_CHOICES:
            raise ValueError(f"bad variant setting {k}={v}")
        cur["models"][k] = v
    if default is not None:
        if default not in VARIANT_CHOICES:
            raise ValueError(f"bad default variant {default!r}")
        cur["default"] = default
    os.makedirs(os.path.dirname(MODEL_VARIANTS_FILE), exist_ok=True)
    tmp = MODEL_VARIANTS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cur, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, MODEL_VARIANTS_FILE)
    return MODEL_VARIANTS_FILE


def chosen_variant(key: str, settings: dict = None) -> str:
    """full/quant for a MODEL_VARIANTS key. Precedence: CLI override > env MODEL_VARIANT > settings
    file per-model > settings file default > full. Unknown or unsupported models are always full."""
    if key not in MODEL_VARIANTS or key in QUANT_UNSUPPORTED:
        return "full"
    if _variant_override:
        return _variant_override
    env = os.environ.get("MODEL_VARIANT")
    if env in VARIANT_CHOICES:
        return env
    s = settings or load_variant_settings()
    return s["models"].get(key, s["default"])


def convert_command(key: str) -> str:
    return f"ComfyUI\\.venv\\Scripts\\python.exe training\\quantize_models.py convert --model {key}"


def _uses_control_lora(wf: dict) -> bool:
    for node in wf.values():
        if (isinstance(node, dict) and node.get("class_type") in ("ControlNetLoader", "DiffControlNetLoader")
                and "control-lora" in str(node.get("inputs", {}).get("control_net_name", "")).lower()):
            return True
    return False


def _control_lora_forces_full() -> bool:
    # ControlLora.pre_run copies the base UNet state_dict into the control model; for a per-layer
    # quantized Linear that is the raw fp8 data without its scale (comfy/controlnet.py pre_run +
    # ControlLoraOps.Linear), so pose conditioning would come out wrong. Env switch exists for testing.
    return os.environ.get("MODEL_VARIANT_ALLOW_CONTROLLORA") != "1"


def _quant_present(fname: str, options) -> bool:
    if options is not None:
        return fname in options
    return os.path.isfile(os.path.join(CHECKPOINTS_DIR, fname))  # server can't say - check the folder


def apply_model_variants(wf: dict) -> list:
    """Swap each CheckpointLoaderSimple ckpt_name that is one of the four SDXL/Pony full files for its
    quantized file when that model is set to quant and the file exists; otherwise keep the full file
    and add a notice (missing file, or a ControlNet control-lora in the workflow). Mutates wf."""
    notices, settings, options = [], None, "unset"
    for node in wf.values():
        if not isinstance(node, dict) or node.get("class_type") != "CheckpointLoaderSimple":
            continue
        inputs = node.get("inputs", {})
        key = _VARIANT_KEY_BY_FULL.get(inputs.get("ckpt_name"))
        if key is None:
            continue
        settings = settings or load_variant_settings()
        if chosen_variant(key, settings) != "quant":
            continue
        quant = MODEL_VARIANTS[key]["quant"]
        if _uses_control_lora(wf) and _control_lora_forces_full():
            notices.append(f"{key}：骨架姿勢（ControlNet control-lora）需要完整版權重，本次改用完整版")
            continue
        if options == "unset":
            options = _loader_options("CheckpointLoaderSimple", "ckpt_name")
        if not _quant_present(quant, options):
            notices.append(f"{key}：找不到量化版 {quant}，本次改用完整版。建立量化檔：{convert_command(key)}")
            continue
        inputs["ckpt_name"] = quant
        notices.append(f"{key}：使用量化版 {quant}")
    LAST_VARIANT_NOTICES[:] = []
    for n in notices:
        _notice_once(n)
    return notices


def effective_checkpoint(full_name: str, uses_pose: bool = False) -> str:
    """The file apply_model_variants would load for this full filename (filesystem check, no server)."""
    key = _VARIANT_KEY_BY_FULL.get(full_name)
    if key is None or chosen_variant(key) != "quant":
        return full_name
    if uses_pose and _control_lora_forces_full():
        return full_name
    quant = MODEL_VARIANTS[key]["quant"]
    return quant if os.path.isfile(os.path.join(CHECKPOINTS_DIR, quant)) else full_name


def variant_preflight(key: str, uses_pose: bool = False) -> list:
    """What would happen for this model, as user-facing notices, without touching a workflow."""
    if key not in MODEL_VARIANTS or chosen_variant(key) != "quant":
        return []
    quant = MODEL_VARIANTS[key]["quant"]
    if uses_pose and _control_lora_forces_full():
        return [f"{key}：骨架姿勢（ControlNet）需要完整版權重，這張改用完整版"]
    if not os.path.isfile(os.path.join(CHECKPOINTS_DIR, quant)):
        return [f"{key}：還沒有量化版 {quant}，這張改用完整版。建立量化檔：{convert_command(key)}"]
    return [f"{key}：使用量化版（fp8）"]


def variant_status() -> list:
    """Per-model file presence, sizes and current choice, straight from the checkpoints folder."""
    rows, settings = [], load_variant_settings()
    for key in QUANT_MODEL_KEYS:
        full, quant = MODEL_VARIANTS[key]["full"], MODEL_VARIANTS[key]["quant"]
        fp, qp = os.path.join(CHECKPOINTS_DIR, full), os.path.join(CHECKPOINTS_DIR, quant)
        rows.append({
            "key": key, "full": full, "quant": quant,
            "full_present": os.path.isfile(fp), "quant_present": os.path.isfile(qp),
            "full_gb": round(os.path.getsize(fp) / 1e9, 2) if os.path.isfile(fp) else None,
            "quant_gb": round(os.path.getsize(qp) / 1e9, 2) if os.path.isfile(qp) else None,
            "chosen": chosen_variant(key, settings), "unsupported": QUANT_UNSUPPORTED.get(key),
        })
    return rows


def enforce_min_cfg(wf: dict) -> list:
    """Raise every sampler's cfg in the workflow to SAFETY_MIN_CFG. Returns the node ids changed.

    Applied at _submit_and_wait rather than in each submit_* function, per the single-rewrite-point
    convention: a caller passing cfg=1.0 to any path - including one added later - would otherwise
    hand ComfyUI a workflow where the negative prompt, and with it the age-safety terms, is ignored.
    Every template currently ships cfg >= 2.0, so this changes nothing today; it is the safety net.
    """
    changed = []
    for nid, node in wf.items():
        if not isinstance(node, dict):
            continue
        cfg = node.get("inputs", {}).get("cfg")
        if isinstance(cfg, (int, float)) and not isinstance(cfg, bool) and cfg < SAFETY_MIN_CFG:
            node["inputs"]["cfg"] = SAFETY_MIN_CFG
            changed.append(nid)
    if changed:
        print(f"[safety] raised cfg to {SAFETY_MIN_CFG} on node(s) {', '.join(changed)} - at cfg 1.0 "
              f"ComfyUI drops the negative prompt entirely", flush=True)
    return changed


# One generation at a time, per process. This is the exact region where the non-reentrant
# module globals are mutated (_variant_notices_shown / LAST_VARIANT_NOTICES inside
# apply_model_variants) and where _reset_if_mode_switch's read-/history-then-POST-/free check
# races: two threads switching mode together could both see "the last prompt was the other
# mode" and one could /free the models the other is already sampling with. It is also a plain
# hardware fact that the 8GB card runs one job at a time, so serialising here costs nothing.
# RLock, not Lock: the region is long and any helper that ends up re-entering it (a retry path
# that resubmits, say) should block on ComfyUI rather than deadlock on ourselves.
_CLIENT_LOCK = threading.RLock()


# --- live step progress -------------------------------------------------------------------
# Gradio's own progress bar is an ETA extrapolated from how long previous runs of the same
# event took, which is meaningless here: one generation is ~30s of plain txt2img and the next
# is ~150s of hires + FaceDetailer, so the percentage is confidently wrong for most of the
# run. ComfyUI publishes the real sampler step counter as
# {"type":"progress","data":{"value":N,"max":M,"node":id}} on /ws, and nowhere else - GET
# /history has nothing until the job finishes - so surfacing steps needs that socket.
#
# aiohttp is used for it because it is already a ComfyUI dependency AND already in
# comfyui-requirements.lock.txt, so the worker image is unaffected. It is imported lazily
# inside the listener thread for two reasons: this module deliberately keeps its import-time
# dependencies to `requests` so it runs where torch/aiohttp are absent (.venv-dev, which the
# tests use, has no aiohttp), and progress reporting is a nicety that must never be a reason
# for a generation to fail.

# class_type -> user-facing stage name. Keyed by CLASS rather than node id on purpose: node
# ids are renumbered whenever a template is re-exported from the ComfyUI UI (the whole reason
# workflow_contracts.py exists), and benchmark.py's HQ_STAGE_NAMES is already called out there
# as a duplicated copy of that knowledge. Reading class_type off the workflow we are about to
# submit needs no id table at all.
_SAMPLER_STAGE = "生成"
_STAGE_LABELS = {
    "KSampler": _SAMPLER_STAGE,
    "KSamplerAdvanced": _SAMPLER_STAGE,
    "FaceDetailer": "臉部/手部精修",
    "ImageUpscaleWithModel": "放大",
    "OpenposePreprocessor": "抽取骨架",
    "DWPreprocessor": "抽取骨架",
    "VAEDecode": "解碼",
    "VAEEncode": "編碼",
}

_progress_local = threading.local()


# --- job sink -----------------------------------------------------------------------------
# A caller that is recording a job needs to know the exact moment a prompt is about to leave
# this process, and the id it came back with. Both facts live inside _submit_and_wait_locked,
# and neither is worth a signature change on a function twelve submit_* callers share - so the
# sink rides a thread-local, the same mechanism _progress_local and _backend_local already use
# for per-request context. A caller that sets no sink pays one attribute lookup and three
# no-op calls.
_sink_local = threading.local()


class _NullSink:
    """The default. Exists so the call sites never have to test for None."""

    def on_submitting(self):
        pass

    def on_submitted(self, provider, provider_job_id):
        pass

    def on_submit_failed(self, exc):
        pass


_NULL_SINK = _NullSink()


def job_sink():
    return getattr(_sink_local, "sink", None) or _NULL_SINK


@contextlib.contextmanager
def job_sink_scope(sink):
    """Record submission events for everything generated inside this block, on this thread.

    Thread-local rather than global because the GUI serves several requests from a pool and each
    one owns a different job; a module-level sink would file one tab's prompt_id under another
    tab's job.
    """
    previous = getattr(_sink_local, "sink", None)
    _sink_local.sink = sink
    try:
        yield sink
    finally:
        _sink_local.sink = previous


# --- generation backend -------------------------------------------------------------------
# "local" runs the workflow on the ComfyUI at COMFYUI_URL, as always. "runpod" sends the SAME
# fully-built workflow to this repo's RunPod worker (worker/jobs.py, jobType "workflow") instead,
# so every local feature runs on a bigger card without a per-feature copy in the worker. The
# switch lives here because _submit_and_wait and upload_reference_image are the only two places
# every flow passes through.
BACKEND_CHOICES = ("local", "runpod")
_backend_local = threading.local()
_backend_override = None


def set_backend_override(name):
    """Process-wide backend (the CLI's --backend). None restores env/default resolution."""
    global _backend_override
    if name is not None and name not in BACKEND_CHOICES:
        raise ValueError(f"unknown backend {name!r}; choices: {list(BACKEND_CHOICES)}")
    _backend_override = name


@contextlib.contextmanager
def backend_scope(name):
    """Backend for generations started in THIS thread (the GUI's per-request cloud toggle).
    Thread-local for the same reason as progress_reporter: each Gradio request is its own thread."""
    if name not in BACKEND_CHOICES:
        raise ValueError(f"unknown backend {name!r}; choices: {list(BACKEND_CHOICES)}")
    previous = getattr(_backend_local, "name", None)
    _backend_local.name = name
    try:
        yield
    finally:
        _backend_local.name = previous


def backend():
    """Resolved backend: thread scope > process override > env GENERATION_BACKEND > "local"."""
    name = getattr(_backend_local, "name", None) or _backend_override or os.environ.get("GENERATION_BACKEND") or "local"
    if name not in BACKEND_CHOICES:
        raise ValueError(f"GENERATION_BACKEND={name!r} is not one of {list(BACKEND_CHOICES)}")
    # The worker imports this module too. Inside a RunPod container a "runpod" backend would make
    # the worker submit its own job back to RunPod instead of running it - refuse outright.
    if name == "runpod" and os.environ.get("RUNPOD_POD_ID"):
        raise RuntimeError("the runpod backend cannot be used inside a RunPod worker (RUNPOD_POD_ID is set)")
    return name


def _stage_labeller(wf: dict):
    """Returns node_id -> user-facing stage name, resolved from the workflow's own class_type."""
    def label(node_id):
        cls = (wf.get(str(node_id)) or {}).get("class_type", "")
        return _STAGE_LABELS.get(cls, cls or "處理中")
    return label


@contextlib.contextmanager
def progress_reporter(callback):
    """Report real sampler steps for generations started in THIS thread.

    `callback(stage, current, total)` is invoked from a listener thread while the job runs -
    stage is a user-facing label like "生成", current/total are ComfyUI's own step counter.

    Thread-local rather than a module global because Gradio serves each request on its own
    thread, so two browser tabs must not overwrite each other's callback. _submit_and_wait
    runs synchronously in the caller's thread, so it sees whatever this context manager set.
    """
    previous = getattr(_progress_local, "callback", None)
    _progress_local.callback = callback
    try:
        yield
    finally:
        _progress_local.callback = previous


class _StepProgressListener:
    """Streams ComfyUI's /ws step counter to a callback for one generation."""

    def __init__(self, client_id, callback, stage_label):
        self.client_id = client_id
        self.callback = callback
        self.stage_label = stage_label
        self._sampler_order = {}      # node id -> 1-based order of first progress message
        self._stop = threading.Event()
        self._connected = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        # Connect before the prompt is posted, or the first node's steps are missed. Capped so
        # a socket that never opens delays the generation by seconds, not indefinitely.
        self._connected.wait(timeout=5)

    def stop(self):
        self._stop.set()

    def _run(self):
        try:
            import asyncio

            import aiohttp
        except Exception:
            self._connected.set()   # nothing will connect; let start() stop waiting
            return
        try:
            asyncio.run(self._listen(asyncio, aiohttp))
        except Exception:
            pass
        finally:
            self._connected.set()

    async def _listen(self, asyncio, aiohttp):
        ws_url = (COMFYUI_URL.replace("https://", "wss://").replace("http://", "ws://")
                  + f"/ws?clientId={self.client_id}")
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=10)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.ws_connect(ws_url) as ws:
                self._connected.set()
                while not self._stop.is_set():
                    try:
                        msg = await asyncio.wait_for(ws.receive(), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    if msg.type is not aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR,
                                        aiohttp.WSMsgType.CLOSING):
                            return
                        continue   # binary frames are ComfyUI's preview images
                    try:
                        self._handle(json.loads(msg.data))
                    except Exception:
                        pass

    def _handle(self, msg):
        if msg.get("type") != "progress":
            return
        data = msg.get("data") or {}
        total = data.get("max")
        if not total:
            return
        node = str(data.get("node"))
        label = self.stage_label(node)
        if label == _SAMPLER_STAGE:
            # Several samplers run per job (the base pass, then the hires resample). Number
            # them by the order they actually executed rather than by node id, which says
            # nothing about execution order.
            index = self._sampler_order.setdefault(node, len(self._sampler_order) + 1)
            if index > 1:
                label = f"第 {index} 段生成"
        try:
            self.callback(label, int(data.get("value") or 0), int(total))
        except Exception:
            pass   # a broken UI callback must not take the generation down with it


def _submit_and_wait(wf: dict, output_node_id: str = "9", timeout_seconds: int = POLL_TIMEOUT_SECONDS,
                     client_id: str = None) -> str:
    callback = getattr(_progress_local, "callback", None)
    if backend() == "runpod":
        # Before the lock and the websocket listener: neither applies to a remote job, and the
        # model-variant / /free steps below belong next to the remote GPU, where the worker's own
        # _submit_and_wait runs them. Imported lazily - cloud_workflow imports this module.
        import cloud_workflow

        return cloud_workflow.submit_and_wait(wf, output_node_id, timeout_seconds, progress=callback)
    listener = None
    if callback is not None:
        # ComfyUI only sends /ws messages to the client_id that submitted the prompt, so a
        # reporting caller needs one even when it did not ask for a specific id.
        client_id = client_id or uuid.uuid4().hex
        listener = _StepProgressListener(client_id, callback, _stage_labeller(wf))
    with _CLIENT_LOCK:
        if listener is not None:
            listener.start()
        try:
            return _submit_and_wait_locked(wf, output_node_id, timeout_seconds, client_id)
        finally:
            if listener is not None:
                listener.stop()


def _submit_and_wait_locked(wf: dict, output_node_id: str, timeout_seconds: int, client_id: str) -> str:
    apply_model_variants(wf)
    enforce_min_cfg(wf)
    _reset_if_mode_switch(wf)
    _reset_if_zimage_prompt_changed(wf)
    payload = {"prompt": wf}
    if client_id:
        payload["client_id"] = client_id
    sink = job_sink()
    # Announced BEFORE the first POST, and the order is the whole value of the hook. If ComfyUI
    # accepts the prompt and the HTTP response is then lost, there is a job occupying the 8 GB
    # card whose prompt_id we never learned. Today nobody knows it exists; a caller that recorded
    # "submitting" first can at least go looking for it in /queue.
    sink.on_submitting()
    try:
        r = _post_prompt_with_retry(payload)
        r.raise_for_status()
    except BaseException as exc:
        # The caller classifies: a refused connection never left this machine, anything else may
        # have. _is_connection_refused is the same test _http_with_retry already uses.
        sink.on_submit_failed(exc)
        raise
    body = r.json()
    if body.get("node_errors"):
        # Not on_submit_failed: the POST succeeded and ComfyUI answered by rejecting the graph, so
        # nothing was queued. That is a clean failure, not an uncertain one.
        raise RuntimeError(f"workflow validation failed: {body['node_errors']}")
    prompt_id = body["prompt_id"]
    sink.on_submitted("comfyui", prompt_id)

    def poll():
        r = requests.get(f"{COMFYUI_URL}/history/{prompt_id}", timeout=10)
        if getattr(r, "status_code", 200) >= 500:
            raise _TransientHTTPError(f"HTTP {r.status_code}")
        return r.json()

    deadline = time.time() + timeout_seconds
    try:
        while time.time() < deadline:
            # Each poll gets its own retry window, so one good answer wipes out the failures
            # before it - exactly the semantics we want for a job that hiccups repeatedly over
            # 900s without ever being dead.
            hist = _http_with_retry(poll, f"查詢 prompt {prompt_id} 的進度",
                                    deadline=deadline)
            entry = hist.get(prompt_id)
            if entry:
                status = entry["status"]
                # status["completed"] never becomes True on a server-side node error - it just
                # stays False forever, so a naive "wait for completed" loop spins for the full
                # timeout_seconds (up to 1800s) on a job that actually failed in under a second.
                # Check status_str explicitly so failures surface immediately with the real cause.
                if status["status_str"] == "error":
                    raise RuntimeError(f"generation failed: {_format_execution_error(status)}")
                if status["completed"]:
                    image_info = entry["outputs"][output_node_id]["images"][0]
                    return _download_output(image_info)
            time.sleep(POLL_INTERVAL_SECONDS)
        raise TimeoutError(f"prompt {prompt_id} did not complete within {timeout_seconds}s")
    except (TimeoutError, KeyboardInterrupt):
        # We are walking away from a job the server still owns. Left alone it would keep the
        # 8GB card busy (or sit in the queue and start later, after the user has already moved
        # on), so take it out of the queue and - only if it is the one actually running -
        # interrupt it. Deliberately NOT done for the retry-budget RuntimeError above: a server
        # that has stopped answering will not answer a cleanup request either.
        try:
            _cleanup_orphan_prompt(prompt_id)
        except Exception:
            pass
        raise


def _format_execution_error(status: dict) -> str:
    for kind, payload in status.get("messages", []):
        if kind == "execution_error":
            return f"{payload.get('node_type')} (node {payload.get('node_id')}): {payload.get('exception_message')}"
    return str(status)


def raw_output_dir() -> str:
    """Where a finished generation lands before its caller moves it. Shared by the local download
    and the runpod backend, so every caller's shutil.move works the same for both. Overridable so
    the RunPod worker can write to a tempdir instead of the repo's outputs/ tree (which doesn't
    exist in the container)."""
    out_dir = os.environ.get(
        "COMFYUI_RAW_OUTPUT_DIR",
        os.path.join(os.path.dirname(__file__), "..", "outputs", "_comfyui_raw"),
    )
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def _download_output(image_info: dict) -> str:
    params = {
        "filename": image_info["filename"],
        "subfolder": image_info.get("subfolder", ""),
        "type": image_info.get("type", "output"),
    }
    def attempt():
        # Idempotent read of a file ComfyUI already wrote - worth retrying, since failing here
        # throws away a finished generation (the expensive part is already paid for).
        r = requests.get(f"{COMFYUI_URL}/view", params=params, timeout=60)
        if getattr(r, "status_code", 200) >= 500:
            raise _TransientHTTPError(f"HTTP {r.status_code}")
        r.raise_for_status()
        return r

    r = _http_with_retry(attempt, f"下載輸出檔 {image_info['filename']}")
    out_dir = raw_output_dir()
    # basename: the filename comes back from ComfyUI's own response, but it is still untrusted
    # input being joined into a local path - a subfolder or traversal component in it would
    # write outside out_dir.
    out_path = os.path.join(out_dir, os.path.basename(image_info["filename"]))
    with open(out_path, "wb") as f:
        # Every ComfyUI result passes here, so this is the one place the machine-readable AI
        # label is added (ai_label; a non-PNG such as a video is written unchanged).
        f.write(ai_label.stamp_png_bytes(r.content))
    return out_path
