"""Generate reference/dataset images for original fictional characters using
SDXL via a persistently-running ComfyUI server (see comfyui_client.py).
Model lifecycle, VRAM management, and caching between prompts is entirely
ComfyUI's responsibility - this script never imports torch.

Supports multiple independent characters (own trigger word, own identity,
own anchor + dataset folder) - see CHARACTERS below.

Start ComfyUI once before running this script:
    D:\\AI-Image-Lab\\ComfyUI\\.venv\\Scripts\\python.exe D:\\AI-Image-Lab\\ComfyUI\\main.py --listen 127.0.0.1 --port 8188

Stage 1 (mode="anchor"): plain txt2img, generate a handful of candidate
identity anchor images from different seeds. Pick the best one manually.

Stage 2 (mode="variations"): IP-Adapter conditioned on the chosen anchor's
face, varying pose/angle/outfit/lighting/background prompts while keeping
the character recognizable across the dataset.
"""

import argparse
import glob
import os
import random
import re
import shutil
import sys
from types import SimpleNamespace

import ai_label
import capability_catalog as catalog
import comfyui_client as client
import pose_skeletons
import prompt_adapter
import scene_library

# "photorealistic, high detail" reads to SDXL as "polished digital art" as
# much as "photo" - it's a big part of why outputs look like a 3D render.
# Short, specific camera/skin-texture terms push it toward an actual photo
# instead; kept brief so it survives the CLIP 77-token budget alongside the
# per-image angle/pose/outfit/lighting/background terms. "candid photograph"
# and "film grain" push further against the smooth, symmetric, overlit look
# that reads as "render" even after the first pass of these terms - that look
# kept showing up in practice, so the negative list also got more explicit
# about naming it (smooth/perfect skin, symmetrical face, digital art/render)
# rather than relying on "3d render, cgi" alone to cover it.
REALISTIC_STYLE = "shot on DSLR, natural skin texture, visible pores, film photo, candid photograph, slight film grain"
REALISTIC_NEGATIVE = (
    "3d render, cgi, illustration, airbrushed, plastic skin, doll-like, "
    "smooth skin, perfect skin, symmetrical face, digital art, render, unreal engine"
)
# Fresh 18-25 adult portrait style preset: drops the pore/grain aging push and the
# negative "smooth skin, perfect skin" penalty, and explicitly steers away from 35+
# wrinkles/nasolabial folds while keeping AGE_SAFETY_NEGATIVE 100% untouched.
FRESH_ADULT_STYLE = (
    "shot on DSLR, fresh natural skin, soft even daylight, bright clear eyes, "
    "early twenties adult portrait, candid photograph"
)
FRESH_ADULT_NEGATIVE = (
    "3d render, cgi, illustration, airbrushed, plastic skin, doll-like, digital art, render, unreal engine, "
    "wrinkles, aged, old, middle-aged, deep smile lines, nasolabial folds, crow's feet, tired eyes, gaunt face"
)
# Video (AnimateDiff) variant: the same list minus "symmetrical face". Negating symmetry pushes
# the model toward lopsided eyes and jaw. On stills the HQ path's face detailer re-draws the face
# at full resolution and hides it, but an SD1.5 video face is ~180px across, and the push showed
# up directly as asymmetric faces that warped from frame to frame.
VIDEO_REALISTIC_NEGATIVE = REALISTIC_NEGATIVE.replace("symmetrical face, ", "")
assert "symmetrical" not in VIDEO_REALISTIC_NEGATIVE
# Wan 2.2 style negative: the failure modes of a video DiT (frozen frames, flicker, smeared limbs)
# rather than the "3d render / plastic skin" list aimed at SDXL stills. Written in English - the
# official template's negative is Chinese, but this project's safety terms are English and one
# language per prompt keeps the umt5 encoding predictable. Safety negatives are added on top by
# _build_prompt_and_negative, never by this constant.
WAN_VIDEO_NEGATIVE = (
    "static image, frozen frame, flickering, jitter, blurry, overexposed, low quality, jpeg artifacts, "
    "deformed hands, extra fingers, distorted face, morphing face, melting limbs, subtitles, watermark"
)

# Pony-family checkpoints (client.PONY_CHECKPOINTS) were trained on a
# "score_9, score_8_up, score_7_up"-style quality-tag prefix convention, not
# plain natural language - this is a technical quality switch baked into
# Pony's training data, not content description, so gen_custom() auto-
# prepends it whenever a Pony checkpoint is selected (see below). Callers
# (GUI/API/CLI) never need to know or type this themselves - prompt input
# stays plain natural language no matter which checkpoint is picked.
PONY_QUALITY_TAGS = "score_9, score_8_up, score_7_up"

# Negative-side complement to PONY_QUALITY_TAGS - excludes the quality tiers
# just below the positive prefix's floor (score_7_up means "7 or better", so
# these push away from the 4-6 range). Same auto-prepend treatment, same
# reasoning: a Pony-specific technical convention, not something callers
# should need to know about or type into extra_negative/style_negative
# themselves.
PONY_QUALITY_NEGATIVE_TAGS = "score_6, score_5, score_4"

# Always included no matter the content tier below - not a dial that gets
# loosened for the suggestive/nsfw modes.
AGE_SAFETY_NEGATIVE = "child, children, kid, minor, teen, teenager, underage, young girl"

# Always-on correctness floor, shared by both content tiers so the two can't
# drift apart. The solo terms are here because ControlNet is additive guidance:
# a skeleton says "a body goes here", never "and nobody else", so a compact pose
# that leaves large empty margins (kneeling, lying, squatting) can render a
# SECOND person in the empty space. Measured on the kneeling skeleton: 1 of 3
# seeds duplicated, and adding these terms fixed the failing seed. Every
# generator in this project renders exactly one character, so this is always the
# intent, pose or not. The three parts are separate constants only so the Colab
# Z-Image skill (general scenes: products, groups, lettering) can drop the solo
# and "text" terms via _build_prompt_and_negative(solo=False, allow_text=True);
# the composite below is byte-identical to what every other caller always got.
QUALITY_CORE_NEGATIVE = "lowres, blurry, deformed, extra limbs, bad anatomy, watermark"
TEXT_NEGATIVE = "text"
SOLO_NEGATIVE = "multiple people, two people, duplicate, twins, extra person, crowd"
QUALITY_NEGATIVE = f"{QUALITY_CORE_NEGATIVE}, {TEXT_NEGATIVE}, {SOLO_NEGATIVE}"

# Safety-only, no style/quality terms baked in - kept separate from
# REALISTIC_NEGATIVE specifically so gen_custom's style_negative param (see
# below, exposed as an editable GUI field) can be freely overridden without
# ever touching this. Never expose this constant itself as user-editable.
# The *_CONTENT_NEGATIVE halves carry the age terms on their own, so no quality
# switch can ever drop them.
SAFE_CONTENT_NEGATIVE = f"nsfw, nude, naked, explicit, sexual content, {AGE_SAFETY_NEGATIVE}"
SAFE_SAFETY_NEGATIVE = f"{SAFE_CONTENT_NEGATIVE}, {QUALITY_NEGATIVE}"

NEGATIVE_PROMPT = f"{SAFE_SAFETY_NEGATIVE}, {REALISTIC_NEGATIVE}"

# Blocks fully explicit content specifically (genitals, sex acts, porn) while
# allowing suggestive/artistic content (swimwear, lingerie, implied nudity,
# bare shoulders/back) through. AGE_SAFETY_NEGATIVE is never dropped.
SUGGESTIVE_CONTENT_NEGATIVE = (
    f"exposed genitalia, exposed vulva, exposed penis, exposed nipples, "
    f"sexual intercourse, penetration, pornographic, explicit sexual act, "
    f"{AGE_SAFETY_NEGATIVE}"
)
SUGGESTIVE_NEGATIVE = f"{SUGGESTIVE_CONTENT_NEGATIVE}, {QUALITY_NEGATIVE}"

# Hard floor - 16/17 are minors in most jurisdictions and are never
# generated here, regardless of per-character age choices below.
MINIMUM_AGE = 18

# Each entry is an independent fictional adult character: own trigger word,
# own identity, own anchor + dataset folder. Ages vary 18-25, each with a
# distinct face/build and a distinct modern style so they stay visually
# separable from one another and from the original "mylora" character.
# Descriptions read as adults: no youth-coded wording (petite, youthful, baby
# face, school uniform...) - test_safety_invariants pins that.
CHARACTERS = {
    "mylora": {
        "age": 28,
        "gender": "woman",
        "appearance": "long straight black hair, dark brown eyes, oval face, mature adult features, natural healthy build",
        "style": "girl-next-door style, casual outfit",
    },
    "mei": {
        "age": 19,
        "gender": "woman",
        "appearance": "long straight jet-black hair with blunt bangs, bright dark eyes, oval face with defined cheekbones, slender build",
        "style": "artsy casual style, oversized cardigan over a fitted t-shirt, wide-leg jeans, canvas sneakers",
    },
    "xinyi": {
        "age": 21,
        "gender": "woman",
        "appearance": "shoulder-length wavy chestnut brown hair, almond eyes, heart-shaped face, slim build",
        "style": "modern minimalist chic, tailored blazer and trousers",
    },
    "ruoxi": {
        "age": 23,
        "gender": "woman",
        "appearance": "long layered hair with soft curls, dark brown eyes, oval face, athletic build",
        "style": "trendy streetwear, cropped jacket and jeans",
    },
    "yuqing": {
        "age": 25,
        "gender": "woman",
        "appearance": "sleek short bob haircut, sharp eyes, angular face, tall slender build",
        "style": "elegant office chic, fitted blouse and skirt",
    },
    "wanling": {
        "age": 18,
        "gender": "woman",
        "appearance": "high ponytail, lively expressive eyes, sharp cheekbones, small beauty mark under one eye, slim build",
        "style": "y2k fashion, colorful crop top and cargo pants",
    },
    "minjun": {
        "age": 18,
        "gender": "man",
        "appearance": "tousled black hair, warm friendly eyes, soft face, slim build",
        "style": "Taiwanese street style, oversized hoodie and cargo pants",
    },
    "junho": {
        "age": 20,
        "gender": "man",
        "appearance": "undercut hairstyle, calm reserved eyes, angular face, lean build",
        "style": "Japanese minimalist style, monochrome knit sweater and slim trousers",
    },
    "taeoh": {
        "age": 22,
        "gender": "man",
        "appearance": "soft permed hair, cool detached eyes, refined face, toned build",
        "style": "Korean urban style, oversized shirt and black trousers",
    },
    "hyunjun": {
        "age": 24,
        "gender": "man",
        "appearance": "tweed cut hairstyle, deep-set eyes, sharp jawline, athletic build",
        "style": "Japanese minimalist elegance, cream sweater and dark grey trousers",
    },
    "jungi": {
        "age": 25,
        "gender": "man",
        "appearance": "slicked side part hair, confident sharp eyes, angular jaw, fit build",
        "style": "Taiwanese flashy streetwear, bold surf-brand jacket and fitted pants",
    },
}

# Per-character LoRA registry. None until a LoRA is trained on RunPod and its
# .safetensors is dropped into ComfyUI/models/loras/ (see runpod_bundle.py
# install). When set, it's a dict:
#   {"file": "xinyi_pony_v1.safetensors", "trigger": "xinyi", "base_family": "pony",
#    "strength_model": 0.8, "strength_clip": 0.8, "faceid_weight": 0.7}
# The trigger equals the CHARACTERS key (already the first caption token). Used
# TOGETHER with IP-Adapter FaceID: the LoRA carries identity, FaceID (dropped to
# faceid_weight) only corrects drift. base_family lets gen_custom warn when the
# selected checkpoint family doesn't match what the LoRA was trained on.
for _name, _profile in CHARACTERS.items():
    if _profile["age"] < MINIMUM_AGE:
        raise ValueError(f"character '{_name}' age {_profile['age']} is below MINIMUM_AGE={MINIMUM_AGE}")
    _profile.setdefault("lora", None)

# Where character LoRAs live locally (hardlinked from models/lora/, see README).
# gen_custom checks a LoRA file exists here before wiring it into the workflow.
# Project layout, derived from this file's location instead of hardcoded. The CLI's --out
# defaults used to be literal r"D:\AI-Image-Lab\..." strings, which made the whole CLI
# unusable from a checkout anywhere else unless every invocation passed --out explicitly.
# os.path.abspath normalises the separators, so on this machine the effective defaults are
# byte-for-byte the strings they replaced. AI_IMAGE_LAB_ROOT overrides for an unusual layout.
TRAINING_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get("AI_IMAGE_LAB_ROOT") or os.path.abspath(os.path.join(TRAINING_DIR, ".."))
REFERENCE_CANDIDATES_DIR = os.path.join(TRAINING_DIR, "reference_candidates")
REFERENCE_VIDEOS_DIR = os.path.join(REFERENCE_CANDIDATES_DIR, "videos")
DATASETS_DIR = os.path.join(PROJECT_ROOT, "datasets")
COMFYUI_LORAS_DIR = os.path.join(PROJECT_ROOT, "ComfyUI", "models", "loras")

# Longest prompt any entry point accepts. Defined here, not in the API layer, so the HTTP
# wrapper and the RunPod worker enforce the same number instead of each carrying their own.
# Not enforced inside gen_custom itself: that would change CLI behaviour for no gain, since a
# person typing a 2000-character prompt at a shell is not the case this guards against.
MAX_PROMPT_CHARS = 2000

# Default checkpoint for the HQ custom-generation path (GUI/API/CLI) when the
# caller doesn't pick one. Pony-family photoreal merge - matches the GUI's
# shipped default. client.CHECKPOINT stays juggernaut for the anchor/variations
# dataset stages (gen_anchors / gen_variations), which are a separate concern.
DEFAULT_CUSTOM_CHECKPOINT = "cyberrealistic_pony"


class UsageError(Exception):
    """Invalid caller-supplied arguments - an unknown character, an impossible flag
    combination, a checkpoint the requested feature is not wired up for.

    The message is the user-facing text. The CLI's __main__ turns it back into SystemExit so
    exit code and stderr output are unchanged; gui.py shows it as a gr.Error toast; image_api
    and worker/handler.py record it as a job error. Library code must NOT raise SystemExit:
    it derives from BaseException, so `except Exception` at any of those boundaries lets it
    through and kills the calling thread instead of reporting the message.
    """


def get_character(trigger):
    try:
        return CHARACTERS[trigger]
    except KeyError:
        raise UsageError(
            f"unknown character '{trigger}'. Known characters: {', '.join(sorted(CHARACTERS))}"
        )


# SD1.5 photo checkpoints (Realistic Vision) often render male characters as women when the
# appearance text is soft ("soft face", "soft permed hair, refined face"): one plain "man" token
# loses to it. Measured 2026-09-11, SD1.5 txt2img without FaceID, 5 male characters x 4 seeds:
# plain prompt 10/20 male, "male, man, masculine" added 14/20, "(man:1.3)" 19/20; the 5 female
# characters stayed 20/20 female under every variant. Adding "woman, female" to the NEGATIVE did
# nothing (10/20) - the negative is already ~98 tokens, so the terms land at the end of the second
# CLIP chunk. Applied only where SD1.5 gets a character prompt (AnimateDiff, SD1.5 gen_custom); the
# SDXL anchor/variation/dataset prompts are untouched so existing seeds reproduce. It does NOT
# rescue AnimateLCM (cfg 2): jungi still came out female there, with or without the weight.
SD15_GENDER_WEIGHT = 1.3


def character_base_prompt(trigger, profile, gender_weight=None, include_trigger=True):
    gender = profile["gender"]
    if gender_weight:
        gender = f"({gender}:{gender_weight})"
    identity = f"{profile['age']} year old adult {gender}, east asian, {profile['appearance']}, {profile['style']}"
    return f"{trigger}, {identity}" if include_trigger else identity


CHARACTER_OVERRIDE_KEYS = ("appearance", "style")


def character_profile(trigger, overrides=None):
    """A character's profile with per-use overrides of its descriptive fields - e.g. an episode that
    puts the character in a barista apron. Only appearance and style can change: age and gender
    always come from CHARACTERS, where MINIMUM_AGE is enforced at import."""
    profile = dict(get_character(trigger))
    for key, value in (overrides or {}).items():
        if key not in CHARACTER_OVERRIDE_KEYS:
            raise UsageError(f"character override {key!r} is not allowed - only {list(CHARACTER_OVERRIDE_KEYS)}")
        if not isinstance(value, str) or not value.strip():
            raise UsageError(f"character override {key!r} must be non-empty text")
        profile[key] = value.strip()
    return profile


def gen_anchors(trigger, out_dir, seeds):
    profile = get_character(trigger)
    os.makedirs(out_dir, exist_ok=True)
    pending = []
    for seed in seeds:
        path = os.path.join(out_dir, f"anchor_seed{seed}.png")
        if os.path.exists(path):
            print(f"skip (already exists): {path}", flush=True)
        else:
            pending.append(seed)
    if not pending:
        print("all anchors already generated, nothing to do", flush=True)
        return

    prompt = f"{character_base_prompt(trigger, profile)}, soft studio lighting, {REALISTIC_STYLE}"

    client.log_gpu_memory("before_anchor_batch")
    for seed in pending:
        raw_path = client.submit_txt2img_generation(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            seed=seed,
            filename_prefix=f"{trigger}_anchor_seed{seed}",
        )
        path = os.path.join(out_dir, f"anchor_seed{seed}.png")
        shutil.move(raw_path, path)
        print(f"saved {path}", flush=True)
    client.log_gpu_memory("after_anchor_batch")


CLOSE_ANGLES = [
    "front view portrait", "3/4 view portrait", "side profile portrait",
    "looking over shoulder", "slightly from above", "slightly from below",
    "close-up headshot", "medium shot upper body",
    "overhead view looking down at camera", "high angle view from directly above",
]
# Separate pool + explicit odds below, instead of one flat ANGLES list - at
# 1/9 odds a square 1024x1024 canvas kept cropping "full body shot" down to
# upper-body anyway (no vertical room for full height). FULL_BODY_RESOLUTION
# gives it the room; the ~45% pick rate actually gets a visible fraction of
# the dataset to render as full body instead of a few stragglers.
FULL_BODY_ANGLES = [
    "full body shot", "full body shot from a distance", "full length shot standing",
    "full body shot walking", "head-to-toe full body shot",
]
FULL_BODY_PICK_RATE = 0.35
FULL_BODY_RESOLUTION = (832, 1216)  # SDXL-native portrait aspect - room for head to feet

# No angle pool had an actual back-facing option before (closest was "looking
# over shoulder", which is still a front-of-face shot) - that's the entire
# reason nothing ever came out from behind, not just low odds. Separate pool
# + its own lowered weight below: the reference face isn't visible from
# behind at all, so conditioning at the normal ip_adapter_weight fights the
# pose the same way the old "VIT-G" preset used to fight prompted poses -
# high identity-matching pressure with no face to match just pulls the
# composition back toward frontal.
BACK_VIEW_ANGLES = [
    "back view, from behind", "rear view, walking away, seen from behind",
    "3/4 back view, looking back over shoulder from behind",
    "back of head and shoulders, from behind",
]
BACK_VIEW_PICK_RATE = 0.30  # bumped from 0.20 - even at a 50% weight cut, generations still
# came back mostly frontal (observed on FaceID Plus V2's default anchors). FaceID's InsightFace
# lock turned out to fight a faceless pose harder than PLUS FACE ever did (see weight cut below).
BACK_VIEW_IP_ADAPTER_WEIGHT = 0.3  # cut from 0.5 to 0.3 for the same reason - 0.5 still wasn't
# enough headroom for "back view" in the prompt to actually win out over FaceID's identity pull.
POSES = [
    "standing straight", "sitting on a chair", "leaning against a wall",
    "walking", "hands in pockets", "arms crossed", "hand touching hair",
    "looking directly at camera", "looking away from camera", "slight smile",
    "sitting on the floor, knees bent",
    "lying on back, relaxed", "lying on back, one knee bent, arms above head",
    "lying on side, relaxed, head resting on hand",
    "lying on stomach, propped up on elbows, reading a book",
    "lying on stomach, chin resting on hands, ankles crossed in the air",
    "seated yoga stretch pose", "standing yoga tree pose",
    "stretching arms overhead after exercise", "jogging pose, mid-stride",
]
OUTFITS = [
    "white t-shirt and jeans", "beige knit sweater", "denim jacket over t-shirt",
    "floral summer dress", "beige trench coat", "cream cardigan",
    "white blouse", "casual hoodie", "light sweater and skirt",
]
MALE_OUTFITS = [
    "white t-shirt and jeans", "black bomber jacket over t-shirt", "denim jacket over t-shirt",
    "casual button-up shirt", "beige trench coat", "knit sweater",
    "graphic hoodie", "casual blazer over t-shirt", "cargo pants and hoodie",
]
LIGHTINGS = [
    "soft natural window light", "golden hour sunlight", "studio softbox lighting",
    "overcast daylight", "warm indoor lighting", "soft rim light",
]
BACKGROUNDS = [
    "plain white studio background", "cozy cafe interior", "quiet city street",
    "park with trees", "bright bedroom interior", "outdoor garden",
    "minimalist indoor setting", "bookstore interior",
]

# Swimwear/athletic-wear level only - same ceiling as SUGGESTIVE_NEGATIVE
# enforces (no exposed genitalia/nipples, no sexual acts). Separate pools
# from OUTFITS/MALE_OUTFITS since regular clothing doesn't make sense here.
SUGGESTIVE_OUTFITS = [
    "bikini", "one-piece swimsuit", "sports bra and yoga shorts",
    "off-shoulder top and shorts", "tank top and short shorts", "camisole and shorts",
]
MALE_SUGGESTIVE_OUTFITS = [
    "swim trunks", "athletic shorts, shirtless", "board shorts",
    "tank top and shorts", "shirtless, joggers", "swim shorts",
]
SUGGESTIVE_BACKGROUNDS = [
    "beach at sunset", "poolside", "beach during the day",
    "outdoor shower area", "tropical resort", "lakeside dock",
]


def pick_angle(rng):
    """Returns (angle, width, height, ip_adapter_weight_override). Full-body
    prompts get a taller canvas so there's actually room to render feet-to-
    head instead of getting cropped back down to upper-body. Back-view
    prompts additionally get a lowered IP-Adapter weight override (see
    BACK_VIEW_IP_ADAPTER_WEIGHT) - None means "use the caller's default"."""
    roll = rng.random()
    if roll < BACK_VIEW_PICK_RATE:
        return rng.choice(BACK_VIEW_ANGLES), *FULL_BODY_RESOLUTION, BACK_VIEW_IP_ADAPTER_WEIGHT
    if roll < BACK_VIEW_PICK_RATE + FULL_BODY_PICK_RATE:
        return rng.choice(FULL_BODY_ANGLES), *FULL_BODY_RESOLUTION, None
    return rng.choice(CLOSE_ANGLES), client.WIDTH, client.HEIGHT, None


def build_variation_prompt(trigger, profile, rng):
    angle, width, height, weight_override = pick_angle(rng)
    pose = rng.choice(POSES)
    outfit_pool = OUTFITS if profile["gender"] == "woman" else MALE_OUTFITS
    outfit = rng.choice(outfit_pool)
    lighting = rng.choice(LIGHTINGS)
    background = rng.choice(BACKGROUNDS)
    prompt = (
        f"{trigger}, {profile['age']} year old adult {profile['gender']}, east asian, "
        f"{profile['appearance']}, "
        f"{angle}, {pose}, wearing {outfit}, {lighting}, {background}, "
        f"{REALISTIC_STYLE}"
    )
    caption = (
        f"{trigger}, adult {profile['gender']}, portrait, {angle}, {pose}, {outfit}, "
        f"{lighting}, {background}"
    )
    return prompt, caption, width, height, weight_override


def _resume_point(out_dir, prefix):
    """(images already in out_dir, index the next one gets) for a resumable dataset batch.

    Files are named <prefix><index:04d>_seed<seed>.png. A batch continues after the HIGHEST
    existing index, not at the number of files: deleting a bad image while curating the set
    leaves a gap, and counting files restarted inside the numbered range and overwrote the
    newest image."""
    pattern = re.compile(rf"{re.escape(prefix)}(\d+)_seed\d+\.png")
    indices = [int(m.group(1)) for m in map(pattern.fullmatch, os.listdir(out_dir)) if m]
    return len(indices), max(indices, default=-1) + 1


def gen_variations(trigger, anchor_path, out_dir, count, ip_adapter_weight, base_seed):
    profile = get_character(trigger)
    os.makedirs(out_dir, exist_ok=True)
    have, start_idx = _resume_point(out_dir, "var_")
    if have >= count:
        print(f"already have {have} variations >= requested {count}, nothing to do", flush=True)
        return

    ref_filename = client.upload_reference_image(anchor_path)
    rng = random.Random(base_seed)
    # Image i gets draw i however the batch was split across runs. A resumed run used to start
    # over at draw 0 and repeat image 0's angle/pose/outfit and caption. Replay the builder rather
    # than skipping a fixed number of calls: rng.choice consumes a variable amount of randomness.
    for _ in range(start_idx):
        build_variation_prompt(trigger, profile, rng)

    client.log_gpu_memory("before_variation_batch")
    for i in range(start_idx, start_idx + count - have):
        prompt, caption, width, height, weight_override = build_variation_prompt(trigger, profile, rng)
        seed = base_seed + i
        stem = f"var_{i:04d}_seed{seed}"
        raw_path = client.submit_generation(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            seed=seed,
            ip_adapter_image_filename=ref_filename,
            filename_prefix=stem,
            ip_adapter_weight=weight_override if weight_override is not None else ip_adapter_weight,
            width=width,
            height=height,
        )
        img_path = os.path.join(out_dir, f"{stem}.png")
        txt_path = os.path.join(out_dir, f"{stem}.txt")
        shutil.move(raw_path, img_path)
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(caption)
        print(f"saved {img_path}", flush=True)
        if i == start_idx or (i + 1) % 10 == 0:
            client.log_gpu_memory(f"after_image_{i}")
    client.log_gpu_memory("after_variation_batch")


def gen_test_suggestive(trigger, anchor_path, out_dir, seed, ip_adapter_weight):
    profile = get_character(trigger)
    os.makedirs(out_dir, exist_ok=True)
    ref_filename = client.upload_reference_image(anchor_path)

    swimwear = "bikini" if profile["gender"] == "woman" else "swim trunks"
    prompt = (
        f"{trigger}, {profile['age']} year old adult {profile['gender']}, east asian, "
        f"{profile['appearance']}, "
        f"wearing {swimwear}, standing on a beach, sunset lighting, alluring pose, "
        f"looking at camera, {REALISTIC_STYLE}"
    )
    caption = f"{trigger}, adult {profile['gender']}, portrait, {swimwear}, beach, sunset lighting, alluring pose"
    stem = f"test_suggestive_seed{seed}"

    raw_path = client.submit_generation(
        prompt=prompt,
        negative_prompt=f"{SUGGESTIVE_NEGATIVE}, {REALISTIC_NEGATIVE}",
        seed=seed,
        ip_adapter_image_filename=ref_filename,
        filename_prefix=stem,
        ip_adapter_weight=ip_adapter_weight,
    )
    img_path = os.path.join(out_dir, f"{stem}.png")
    txt_path = os.path.join(out_dir, f"{stem}.txt")
    shutil.move(raw_path, img_path)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(caption)
    print(f"saved {img_path}", flush=True)


def build_suggestive_variation_prompt(trigger, profile, rng):
    """Same shape as build_variation_prompt, but swimwear/athletic-wear
    outfits and beach/pool backgrounds, and SUGGESTIVE_NEGATIVE at the call
    site instead of NEGATIVE_PROMPT. Still capped at swimwear-level - never
    exposes what SUGGESTIVE_NEGATIVE blocks, and AGE_SAFETY_NEGATIVE is
    unchanged."""
    angle, width, height, weight_override = pick_angle(rng)
    pose = rng.choice(POSES)
    outfit_pool = SUGGESTIVE_OUTFITS if profile["gender"] == "woman" else MALE_SUGGESTIVE_OUTFITS
    outfit = rng.choice(outfit_pool)
    lighting = rng.choice(LIGHTINGS)
    background = rng.choice(SUGGESTIVE_BACKGROUNDS)
    prompt = (
        f"{trigger}, {profile['age']} year old adult {profile['gender']}, east asian, "
        f"{profile['appearance']}, "
        f"{angle}, {pose}, wearing {outfit}, {lighting}, {background}, "
        f"{REALISTIC_STYLE}"
    )
    caption = (
        f"{trigger}, adult {profile['gender']}, portrait, {angle}, {pose}, {outfit}, "
        f"{lighting}, {background}"
    )
    return prompt, caption, width, height, weight_override


def gen_suggestive_variations(trigger, anchor_path, out_dir, count, ip_adapter_weight, base_seed):
    """Batch suggestive-tier variations, resumed the same way as gen_variations
    (see _resume_point). Filenames are prefixed "sugg_" so they can share a
    dataset folder with gen_variations' "var_" files without colliding."""
    profile = get_character(trigger)
    os.makedirs(out_dir, exist_ok=True)
    have, start_idx = _resume_point(out_dir, "sugg_")
    if have >= count:
        print(f"already have {have} suggestive variations >= requested {count}, nothing to do", flush=True)
        return

    ref_filename = client.upload_reference_image(anchor_path)
    rng = random.Random(base_seed)
    for _ in range(start_idx):  # image i gets draw i, as in gen_variations
        build_suggestive_variation_prompt(trigger, profile, rng)
    negative_prompt = f"{SUGGESTIVE_NEGATIVE}, {REALISTIC_NEGATIVE}"

    client.log_gpu_memory("before_suggestive_variation_batch")
    for i in range(start_idx, start_idx + count - have):
        prompt, caption, width, height, weight_override = build_suggestive_variation_prompt(trigger, profile, rng)
        seed = base_seed + i
        stem = f"sugg_{i:04d}_seed{seed}"
        raw_path = client.submit_generation(
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            ip_adapter_image_filename=ref_filename,
            filename_prefix=stem,
            ip_adapter_weight=weight_override if weight_override is not None else ip_adapter_weight,
            width=width,
            height=height,
        )
        img_path = os.path.join(out_dir, f"{stem}.png")
        txt_path = os.path.join(out_dir, f"{stem}.txt")
        shutil.move(raw_path, img_path)
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(caption)
        print(f"saved {img_path}", flush=True)
        if i == start_idx or (i + 1) % 10 == 0:
            client.log_gpu_memory(f"after_suggestive_image_{i}")
    client.log_gpu_memory("after_suggestive_variation_batch")


def _build_prompt_and_negative(prompt, extra_negative, tier, trigger, style_positive, style_negative, checkpoint,
                               *, gender_weight="auto", include_trigger=None, character_overrides=None,
                               solo=True, allow_text=False):
    """Shared by gen_custom(), gen_gif() and gen_video_animatediff() so they all compose the
    final positive/negative prompt strings identically - character identity prefix, style
    terms, safety negatives, and the Pony quality-tag auto-prepend all live in exactly one
    place instead of copies that could drift out of sync.

    gender_weight is keyword-only so every existing positional caller (pose_pack,
    worker/handler, gen_custom, gen_gif) is untouched. "auto" applies the weight only for
    SD1.5 checkpoints, which is the rule the still-image paths want. gen_video_animatediff
    passes it explicitly instead: its checkpoint argument is an ANIMATEDIFF_CHECKPOINTS key
    (e.g. "sd15_base") that is deliberately NOT in SD15_CHECKPOINTS, so "auto" would silently
    drop the weight that path has always applied.

    The character id at the front of the identity prefix is a LoRA trigger word. include_trigger
    None means "auto": kept for every checkpoint except Z-Image, which has no LoRA path here and
    paints prompt words as visible text (the id "taeoh" came out lettered on a coffee machine).
    character_overrides replaces the character's appearance/style text for this call only (see
    character_profile); age and gender cannot be overridden.

    solo/allow_text only trim the quality floor (QUALITY_NEGATIVE's solo and "text" terms) for callers
    whose scene is not one character - the Colab Z-Image skill's product shots, groups and requested
    lettering. The defaults reproduce SAFE_SAFETY_NEGATIVE / SUGGESTIVE_NEGATIVE exactly, and the
    content half (with AGE_SAFETY_NEGATIVE) is never affected by either switch."""
    style_positive = REALISTIC_STYLE if style_positive is None else style_positive
    style_negative = REALISTIC_NEGATIVE if style_negative is None else style_negative

    content_negative = SAFE_CONTENT_NEGATIVE if tier == "safe" else SUGGESTIVE_CONTENT_NEGATIVE
    quality_parts = [QUALITY_CORE_NEGATIVE]
    if not allow_text:
        quality_parts.append(TEXT_NEGATIVE)
    if solo:
        quality_parts.append(SOLO_NEGATIVE)
    safety_negative = f"{content_negative}, {', '.join(quality_parts)}"
    base_negative = f"{safety_negative}, {style_negative}" if style_negative else safety_negative
    negative_prompt = f"{base_negative}, {extra_negative}" if extra_negative else base_negative
    if checkpoint in client.PONY_CHECKPOINTS:
        negative_prompt = f"{PONY_QUALITY_NEGATIVE_TAGS}, {negative_prompt}"

    if trigger:
        profile = character_profile(trigger, character_overrides)
        weight = (SD15_GENDER_WEIGHT if checkpoint in client.SD15_CHECKPOINTS else None) \
            if gender_weight == "auto" else gender_weight
        if include_trigger is None:
            include_trigger = checkpoint not in client.ZIMAGE_MODELS
        identity = character_base_prompt(trigger, profile, gender_weight=weight, include_trigger=include_trigger)
        full_prompt = f"{identity}, {prompt}"
    else:
        full_prompt = prompt
    # Keep the user's natural language, append the booru tags this checkpoint prefers. No-op for
    # every non-Pony family and when PROMPT_ADAPTER=off. Runs on the identity prefix + user prompt
    # together, before the style suffix, so a character's "long straight black hair" also yields
    # tags but REALISTIC_STYLE's constant phrasing doesn't get tagged every image. See prompt_adapter.
    full_prompt, _ = prompt_adapter.adapt(full_prompt, checkpoint)
    if style_positive:
        full_prompt = f"{full_prompt}, {style_positive}"
    if checkpoint in client.PONY_CHECKPOINTS:
        full_prompt = f"{PONY_QUALITY_TAGS}, {full_prompt}"

    return full_prompt, negative_prompt


def _checkpoint_family(checkpoint_key):
    """Maps a CHECKPOINTS key to a family label for LoRA compatibility checks."""
    if checkpoint_key in client.PONY_CHECKPOINTS:
        return "pony"
    if checkpoint_key in client.SD15_CHECKPOINTS:
        return "sd15"
    return "sdxl"


def sampling_kwargs(steps=None, cfg=None):
    """The sampler settings a caller chose, as submit_* keyword arguments (only those given). cfg below
    SAFETY_MIN_CFG is refused, not floored: at cfg 1.0 ComfyUI skips the negative prompt and with it the safety terms."""
    out = {}
    if steps is not None:
        if not 1 <= int(steps) <= 100:
            raise UsageError(f"steps must be between 1 and 100, got {steps}")
        out["steps"] = int(steps)
    if cfg is not None:
        if not client.SAFETY_MIN_CFG <= float(cfg) <= 20:
            raise UsageError(f"cfg must be between {client.SAFETY_MIN_CFG} and 20 (below {client.SAFETY_MIN_CFG} "
                             f"ComfyUI skips the negative prompt, including the mandatory safety terms), got {cfg}")
        out["cfg"] = float(cfg)
    return out


def _run_hq(full_prompt, negative_prompt, seed, stem, trigger, anchor_path, pose_reference_path,
            width, height, ip_adapter_weight, effective_checkpoint, lora_strength,
            character_lora_strength, controlnet_strength, hires_denoise, use_facedetailer,
            face_denoise, hand_denoise, pose_is_skeleton=False, sampling=None):
    """Resolves the per-character LoRA (if any), lowers FaceID weight when a
    LoRA carries identity, uploads anchor/pose, and calls submit_generation_hq.
    Shared by gen_custom's HQ branch. anchor_path (IP-Adapter) and
    pose_reference_path (ControlNet) are both optional here - the HQ template
    bypasses whichever nodes aren't needed."""
    character_lora = None
    resolved_lora_strength = character_lora_strength
    if trigger:
        loradef = get_character(trigger).get("lora")
        if loradef:
            fname = loradef["file"]
            # The local loras folder says nothing about a cloud worker's volume. Trust the profile
            # there; a LoRA the worker lacks fails its job with ComfyUI's own "not in list" error.
            if client.backend() == "runpod" or os.path.isfile(os.path.join(COMFYUI_LORAS_DIR, fname)):
                character_lora = fname
                if resolved_lora_strength is None:
                    resolved_lora_strength = loradef.get("strength_model", client.CHARACTER_LORA_STRENGTH)
                fam = loradef.get("base_family")
                if fam and effective_checkpoint and _checkpoint_family(effective_checkpoint) != fam:
                    print(f"warning: character LoRA {fname} was trained on '{fam}' but checkpoint "
                          f"{effective_checkpoint!r} is '{_checkpoint_family(effective_checkpoint)}' - "
                          "identity may transfer poorly", flush=True)
                # LoRA carries identity, so FaceID only corrects drift - drop its
                # weight unless the caller explicitly changed it from the default.
                if anchor_path and ip_adapter_weight == client.IP_ADAPTER_WEIGHT:
                    ip_adapter_weight = loradef.get("faceid_weight", 0.7)
            else:
                print(f"warning: character LoRA {fname} not found in {COMFYUI_LORAS_DIR} - "
                      "generating with FaceID only (train it on RunPod, see runpod_bundle.py install)", flush=True)

    ip_filename = client.upload_reference_image(anchor_path) if anchor_path else None
    pose_filename = client.upload_reference_image(pose_reference_path) if pose_reference_path else None

    hq_kwargs = {}
    if effective_checkpoint:
        hq_kwargs["checkpoint"] = client.CHECKPOINTS[effective_checkpoint]
    if lora_strength is not None:
        hq_kwargs["lora_strength"] = lora_strength
    elif effective_checkpoint in client.PONY_CHECKPOINTS:
        hq_kwargs["lora_strength"] = 0.0  # style slider was tuned for juggernaut, off for Pony
    if controlnet_strength is not None:
        hq_kwargs["controlnet_strength"] = controlnet_strength
    hq_kwargs.update(sampling or {})

    return client.submit_generation_hq(
        prompt=full_prompt,
        negative_prompt=negative_prompt,
        seed=seed,
        filename_prefix=stem,
        ip_adapter_image_filename=ip_filename,
        width=width,
        height=height,
        ip_adapter_weight=ip_adapter_weight,
        character_lora=character_lora,
        character_lora_strength=(resolved_lora_strength if resolved_lora_strength is not None
                                 else client.CHARACTER_LORA_STRENGTH),
        pose_image_filename=pose_filename,
        pose_is_skeleton=pose_is_skeleton,
        hires=True,
        hires_denoise=(hires_denoise if hires_denoise is not None else client.HIRES_DENOISE),
        use_facedetailer=use_facedetailer,
        face_denoise=(face_denoise if face_denoise is not None else client.FACEDETAILER_FACE_DENOISE),
        hand_denoise=(hand_denoise if hand_denoise is not None else client.FACEDETAILER_HAND_DENOISE),
        **hq_kwargs,
    )


def list_capabilities(checkpoint=None, *, as_json=False):
    """Render the capability catalog. Returns a string rather than printing, so the GUI and the
    tests can use the same rendering the CLI shows.

    A disabled row is printed with its reason, never omitted: a capability that simply is not
    listed reads as "this tool cannot do that at all" rather than "not with this checkpoint, and
    here is why".
    """
    if checkpoint is not None and checkpoint not in catalog.checkpoints():
        raise UsageError(f"unknown checkpoint {checkpoint!r} - choices: {list(catalog.checkpoints())}")
    targets = [checkpoint] if checkpoint else list(catalog.checkpoints())
    if as_json:
        import json

        return json.dumps(
            [{"catalog_id": row.catalog_id, "checkpoint": row.checkpoint, "family": row.family,
              "kind": row.kind, "name": row.name, "label": row.label, "enabled": row.enabled,
              "reason": row.reason, "params": row.params}
             for name in targets for row in catalog.rows_for(name)],
            ensure_ascii=False, indent=2,
        )
    lines = []
    for name in targets:
        lines.append(f"{name}  ({catalog.family_of(name)})")
        for row in catalog.rows_for(name):
            mark = "v" if row.enabled else "x"
            lines.append(f"  [{mark}] {row.name:<16} {row.label}")
            if not row.enabled:
                lines.append(f"        {row.reason}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _requested_capability(anchor_path, pose_reference_path, pose_name, use_facedetailer):
    """Which catalog row the caller tripped over, so a refusal names the thing they asked for.

    Order matters only for the message: a caller who passed several unavailable options hears
    about the first one, which is enough to explain why the checkpoint cannot do this.
    """
    if anchor_path:
        return catalog.FEATURE_FACEID_ANCHOR
    if pose_reference_path:
        return catalog.FEATURE_POSE_CONTROLNET
    if pose_name:
        return catalog.FEATURE_POSE_SKELETON
    if use_facedetailer:
        return catalog.FEATURE_FACEDETAILER
    raise AssertionError("_requested_capability called with nothing requested")


def _plan_custom(prompt, anchor_path, pose_reference_path, pose_name, use_facedetailer,
                 checkpoint, hq, width, height, lora_strength):
    """Resolve gen_custom's flag combinations into one settled plan, or raise UsageError.

    Lifted verbatim out of gen_custom, which had grown to ~275 lines of interleaved
    validation and dispatch across five workflow paths (HQ / pose / facedetailer / SD1.5 /
    Z-Image). Pure apart from reading the pose library off disk, so every combination of
    flags is testable without a GPU or a running ComfyUI - previously the only way to find
    out what a given combination resolved to was to run a generation.

    Returns the settled values the dispatch below needs; the caller replaces its own
    locals with these, since several are rewritten here (prompt gains the skeleton's camera
    hint, pose_reference_path becomes the resolved skeleton file, width/height get their
    per-family defaults).
    """
    if checkpoint and checkpoint not in client.CHECKPOINTS and checkpoint not in client.ZIMAGE_MODELS:
        raise UsageError(f"unknown checkpoint {checkpoint!r} - choices: "
                         f"{sorted(client.CHECKPOINTS) + sorted(client.ZIMAGE_MODELS)}")
    is_sd15 = checkpoint in client.SD15_CHECKPOINTS
    is_zimage = checkpoint in client.ZIMAGE_MODELS
    # The messages below come from capability_catalog rather than being written here, so the GUI's
    # Chinese explanation and this English one can never describe different capabilities. The
    # control flow is unchanged - only the strings moved house. _requested_capability names which
    # row the caller actually tripped over, so the error is about the thing they asked for.
    if is_zimage and (anchor_path or pose_reference_path or pose_name or use_facedetailer):
        raise UsageError(catalog.reason_en_for(
            checkpoint, _requested_capability(anchor_path, pose_reference_path, pose_name, use_facedetailer)))

    # pose_name selects a pre-built skeleton from the training/poses/ library
    # (fed to ControlNet directly, no preprocessor) - distinct from
    # pose_reference_path, which is a photo the OpenposePreprocessor turns into
    # a skeleton. The library exists because Pony checkpoints ignore pose tags
    # like "lying on ..." from text alone (see pose_skeletons.py). Its camera
    # hint is appended to the prompt so the 2D skeleton isn't ambiguous.
    pose_is_skeleton = False
    if pose_name:
        if pose_reference_path:
            raise UsageError("pass either pose_name (library skeleton) or pose_reference_path (photo), not both")
        skel = pose_skeletons.resolve(pose_name)
        if not skel:
            raise UsageError(f"unknown pose {pose_name!r} - choices: {pose_skeletons.list_names()}")
        pose_reference_path = skel
        pose_is_skeleton = True
        hint = pose_skeletons.load_meta(pose_name).get("prompt_hint")
        if hint:
            prompt = f"{prompt}, {hint}"

    # HQ two-pass path is the default for SDXL/Pony. It combines the FaceID,
    # ControlNet and FaceDetailer chains into one workflow, so the old "can't
    # combine" restrictions only apply to the legacy (hq=False) path. SD1.5
    # has no HQ path (no SDXL-family adapter/upscale wiring), so it falls back.
    use_hq = hq and not is_sd15 and not is_zimage

    if pose_is_skeleton and not use_hq:
        # A combination rule, not a capability: the SDXL family does have an HQ path, the caller
        # just turned it off. capability_catalog keeps the sentence but gives it no row.
        raise UsageError(catalog.SKELETON_NEEDS_HQ_EN)

    if use_facedetailer is None:
        use_facedetailer = use_hq  # HQ defaults FaceDetailer on; legacy defaults off

    if not use_hq:
        if pose_reference_path and not anchor_path:
            raise UsageError("pose_reference requires anchor_path (ControlNet workflow still needs a face anchor for IP-Adapter)")
        if use_facedetailer and pose_reference_path:
            raise UsageError("use_facedetailer and pose_reference are on separate workflow templates and can't be combined yet (turn on hq to combine them)")
        if use_facedetailer and not anchor_path:
            raise UsageError("use_facedetailer requires anchor_path (the FaceDetailer workflow still needs a face anchor for IP-Adapter)")
    if is_sd15 and (anchor_path or pose_reference_path):
        raise UsageError(catalog.reason_en_for(
            checkpoint, _requested_capability(anchor_path, pose_reference_path, None, None)))

    # HQ custom generation defaults to the Pony-family photoreal checkpoint when
    # the caller didn't pick one (matches the GUI default). Dataset stages
    # (gen_anchors/gen_variations) keep client.CHECKPOINT (juggernaut) - separate.
    effective_checkpoint = checkpoint
    if effective_checkpoint is None and use_hq:
        effective_checkpoint = DEFAULT_CUSTOM_CHECKPOINT

    if width is None or height is None:
        if is_sd15:
            width, height = client.SD15_WIDTH, client.SD15_HEIGHT
        elif is_zimage:
            width, height = client.ZIMAGE_WIDTH, client.ZIMAGE_HEIGHT
        elif pose_is_skeleton:
            # match the skeleton's own canvas so ControlNet has nothing to crop
            width, height = pose_skeletons.canvas_for(pose_name)
        else:
            width, height = FULL_BODY_RESOLUTION if pose_reference_path else (client.WIDTH, client.HEIGHT)

    if pose_is_skeleton:
        # An explicit mismatching size is silently destructive otherwise: the hint
        # is center-cropped to the canvas aspect, not letterboxed.
        try:
            pose_skeletons.check_canvas(pose_name, width, height)
        except ValueError as exc:
            raise UsageError(str(exc))

    ckpt_kwargs = {}
    if checkpoint and not is_zimage:
        ckpt_kwargs["checkpoint"] = client.CHECKPOINTS[checkpoint]
    if lora_strength is not None:
        ckpt_kwargs["lora_strength"] = lora_strength

    return SimpleNamespace(
        prompt=prompt,
        is_sd15=is_sd15,
        is_zimage=is_zimage,
        use_hq=use_hq,
        use_facedetailer=use_facedetailer,
        pose_reference_path=pose_reference_path,
        pose_is_skeleton=pose_is_skeleton,
        width=width,
        height=height,
        effective_checkpoint=effective_checkpoint,
        ckpt_kwargs=ckpt_kwargs,
    )


def picker_anchor_path(trigger):
    """The character's identity reference for the picker, or None if it has no anchor yet.

    Matches only anchor_seed*.png deliberately: reference_candidates/<char>/ also accumulates
    var_*.png and gui_seed*.png, which are generated outputs. Feeding one of those back as the
    FaceID reference would compound whatever drift it already had.
    """
    return next(iter(sorted(glob.glob(os.path.join(REFERENCE_CANDIDATES_DIR, trigger, "anchor_seed*.png")))), None)


def plan_picker(character=None, pose_slug=None, scene_slug=None, checkpoint=None, tier="safe", extra_text=None):
    """Resolve three thumbnail picks - character, pose, scene - into what the chosen checkpoint
    can actually be given, plus a preview of the exact strings it will receive.

    The picker UI offers the same three choices whatever the checkpoint, but only the SDXL/Pony
    family can honour them structurally: it takes the pose as a ControlNet skeleton and the
    character as a FaceID anchor. Z-Image and SD1.5 have neither adapter wired up (_plan_custom
    rejects both outright), so for those the same picks are degraded to words - the skeleton's
    prompt_hint and camera, and the character's description with no face locking. That degrade
    is the point of the tab rather than a limitation to hide: every family gets asked in the
    dialect it understands. `notices` says in Chinese which picks became text-only, so the GUI
    can warn before the user spends a generation discovering the pose was only a suggestion.

    preview_prompt/preview_negative come from running the real pipeline helpers (_plan_custom,
    then _build_prompt_and_negative) over the resolved plan rather than re-deriving them, so the
    preview cannot drift from what gen_custom will send - Pony's quality tags, SD1.5's gender
    weight, the safety negatives and the skeleton's hint all appear exactly where they will.
    Callers pass the returned prompt_body/anchor_path/pose_name straight on to the generator.
    """
    trigger = character or None
    label = checkpoint or DEFAULT_CUSTOM_CHECKPOINT
    # Asked of the catalog rather than re-tested against client.ZIMAGE_MODELS /
    # client.SD15_CHECKPOINTS here. Those two membership tests were a third copy of what
    # _plan_custom already enforces, and a checkpoint added to one set but not this line would
    # have made the picker promise face locking that _plan_custom then refuses.
    is_text_only = not (catalog.is_enabled(label, catalog.FEATURE_FACEID_ANCHOR)
                        or catalog.is_enabled(label, catalog.FEATURE_POSE_CONTROLNET))
    notices = []
    parts = []

    if scene_slug:
        parts.append(scene_library.scene_text(scene_slug))

    anchor_path = None
    pose_name = None
    if is_text_only:
        if pose_slug:
            meta = pose_skeletons.load_meta(pose_slug)
            parts.extend(v for v in (meta.get("prompt_hint"), meta.get("camera")) if v)
            tag = str(meta.get("tag") or pose_slug).replace("_", " ")
            notices.append(f"{label} 沒有 ControlNet：姿勢「{tag}」只會用文字描述，實際姿勢不保證跟骨架一樣")
        if trigger:
            notices.append(f"{label} 沒有 FaceID：角色「{trigger}」只會用文字描述，不會鎖臉")
    else:
        pose_name = pose_slug or None
        if trigger:
            anchor_path = picker_anchor_path(trigger)
            if not anchor_path:
                # Not "will fall back to text": the SDXL path refuses trigger-without-anchor
                # rather than putting a stranger's face under that character's name, so the
                # notice has to predict the refusal instead of promising a degrade.
                notices.append(
                    f"角色「{trigger}」還沒有 anchor 圖——這個 checkpoint 需要它才能鎖臉，"
                    "請先產生一張，或改用 Z-Image / SD1.5（那些本來就只用文字描述）"
                )

    if extra_text and extra_text.strip():
        parts.append(extra_text.strip())

    prompt_body = ", ".join(parts)
    ready = bool(prompt_body.strip())
    preview_prompt = preview_negative = ""
    if ready:
        plan = _plan_custom(prompt_body, anchor_path, None, pose_name, None, checkpoint, True, None, None, None)
        preview_prompt, preview_negative = _build_prompt_and_negative(
            plan.prompt, None, tier, trigger, REALISTIC_STYLE, REALISTIC_NEGATIVE, plan.effective_checkpoint,
        )

    return SimpleNamespace(
        mode="text_only" if is_text_only else "controlnet_faceid",
        trigger=trigger,
        anchor_path=anchor_path,
        pose_name=pose_name,
        prompt_body=prompt_body,
        preview_prompt=preview_prompt,
        preview_negative=preview_negative,
        notices=notices,
        ready=ready,
    )


def gen_custom(prompt, extra_negative, tier, trigger, anchor_path, out_dir, seed, filename, ip_adapter_weight,
                pose_reference_path=None, controlnet_strength=None, width=None, height=None,
                use_facedetailer=None, facedetailer_denoise=None, facedetailer_backend="yolo",
                style_positive=None, style_negative=None, checkpoint=None, lora_strength=None,
                hq=True, character_lora_strength=None, hires_denoise=None,
                facedetailer_face_denoise=None, facedetailer_hand_denoise=None, pose_name=None,
                character_overrides=None, zimage_lora=None, zimage_lora_strength=1.0, steps=None, cfg=None,
                solo=True, allow_text=False):
    """Free-form prompt generation for one-off tests. The descriptive part of
    the prompt is fully up to the caller, but the safety negatives are not a
    dial that gets turned off here: AGE_SAFETY_NEGATIVE is always included,
    and even the "suggestive" tier still blocks explicit content via
    SUGGESTIVE_NEGATIVE - same ceiling as test-suggestive.

    trigger and anchor_path are independent: trigger (if given) prepends a
    known CHARACTERS profile's identity description; anchor_path (if given)
    face-conditions via IP-Adapter. Either can be used without the other -
    e.g. a custom-uploaded anchor with no trigger, for a one-off identity
    that isn't one of the predefined characters. anchor_path must itself be
    a fictional/AI-generated face, same as every other anchor in this
    project - never a real person's photo.

    pose_name (optional) picks a pre-built skeleton from the training/poses/
    library (pose_skeletons.resolve) and feeds it to ControlNet directly - the
    fix for pose tags Pony checkpoints ignore from text alone (lying down etc).
    HQ path only; the library entry's camera prompt_hint is appended to the
    prompt so the 2D skeleton isn't ambiguous. Mutually exclusive with
    pose_reference_path.

    pose_reference_path (optional) is the photo equivalent: the
    OpenposePreprocessor extracts a skeleton from this image at run time. In the
    HQ path it needs no anchor and combines freely with FaceID/FaceDetailer;
    only the legacy (hq=False) path still requires anchor_path. pose_reference
    is about body position, not identity, so it needn't be the same photo as
    anchor_path and doesn't carry the fictional-only requirement - a real
    person's photo is fine since only the stick-figure pose is extracted.

    facedetailer_backend picks which face detector the face pass uses when
    use_facedetailer is set: "yolo" (default, bounding-box detection via
    face_yolov8n.pt) or "mediapipe" (face-mesh contour via
    MediaPipeFaceMeshToSEGS - follows the actual face shape instead of a
    rectangle, so less hair/background gets pulled into the re-sampled
    region). Hand pass is YOLO either way - no mediapipe hand-mesh node.

    style_positive/style_negative override REALISTIC_STYLE/REALISTIC_NEGATIVE
    (the photorealism-tuning terms) for this call only - meant to be exposed
    as editable GUI fields so prompt/negative-prompt tuning (e.g. fighting
    the "3D render" look, or SDXL's usual face/hand artifacts) can happen
    from the browser instead of editing this file each time. This is
    strictly the style dial: SAFE_SAFETY_NEGATIVE/SUGGESTIVE_NEGATIVE (age
    protection + explicit-content blocking) are never touched by these and
    have no override path - they're the same regardless of what's passed
    here.

    checkpoint (optional) picks a name from comfyui_client.CHECKPOINTS
    (e.g. "pony") instead of the pipeline default (Juggernaut); omit for the
    default. lora_strength (optional) overrides the sdxl_photorealistic_slider
    LoRA baked into every template at 2.5 - pass 0.0 when using a non-Juggernaut
    checkpoint like pony, since that LoRA was tuned against Juggernaut's
    photoreal style, not Pony's more illustration-leaning training data.

    checkpoints in comfyui_client.PONY_CHECKPOINTS (pony, cyberrealistic_pony,
    pony_realism) expect a "score_9, score_8_up, score_7_up"-style quality-tag
    prefix per Pony's training convention, plus its negative-side complement
    ("score_6, score_5, score_4") - PONY_QUALITY_TAGS/PONY_QUALITY_NEGATIVE_TAGS
    are auto-prepended to prompt/negative_prompt whenever one of these is
    selected, so both stay plain natural language regardless of checkpoint;
    callers never need to type either tag set themselves.

    checkpoints in comfyui_client.SD15_CHECKPOINTS (e.g. "realistic_vision",
    "cyberrealistic") are SD1.5, not SDXL/Pony - only plain txt2img works with
    these so far (no trigger/anchor_path, pose_reference_path, or
    use_facedetailer - those need the SDXL-family IP-Adapter/ControlNet files,
    which don't match SD1.5's UNet/CLIP shape). width/height default to
    comfyui_client.SD15_WIDTH/SD15_HEIGHT (512x768) instead of the SDXL 1024x1024
    default when omitted.

    checkpoints in comfyui_client.ZIMAGE_MODELS ("z_image_turbo") are Z-Image Turbo,
    a separate 6B DiT architecture loaded as three files (diffusion model, Qwen3-4B
    text encoder, VAE) - plain txt2img only, like SD1.5: no anchor_path/IP-Adapter,
    pose, HQ or FaceDetailer; trigger still adds the character's text description.
    It runs at comfyui_client.ZIMAGE_CFG (2.0, floor ZIMAGE_MIN_CFG) instead of the
    official cfg 1.0, because at cfg 1.0 ComfyUI skips the negative prompt and the
    mandatory safety negatives would silently stop applying. width/height default to
    ZIMAGE_WIDTH/ZIMAGE_HEIGHT (1024x1024).

    width/height default to a portrait canvas (FULL_BODY_RESOLUTION) when
    pose_reference_path is given, since a square 1024x1024 canvas has no
    vertical room for a full body and just gets cropped back to upper-body -
    same issue that build_variation_prompt's pick_angle() works around for
    the batch generators. Explicit width/height always wins over that
    default. Plain 1024x1024 stays the default with no pose reference."""
    plan = _plan_custom(prompt, anchor_path, pose_reference_path, pose_name, use_facedetailer,
                        checkpoint, hq, width, height, lora_strength)
    prompt = plan.prompt
    is_sd15, is_zimage, use_hq = plan.is_sd15, plan.is_zimage, plan.use_hq
    use_facedetailer = plan.use_facedetailer
    pose_reference_path, pose_is_skeleton = plan.pose_reference_path, plan.pose_is_skeleton
    width, height = plan.width, plan.height
    effective_checkpoint, ckpt_kwargs = plan.effective_checkpoint, plan.ckpt_kwargs
    sampling = sampling_kwargs(steps, cfg)
    if sampling and (is_zimage or is_sd15):
        raise UsageError("steps / cfg can only be set here for SDXL / Pony checkpoints")
    ckpt_kwargs = {**ckpt_kwargs, **sampling}
    if zimage_lora and not is_zimage:
        raise UsageError("--zimage-lora only works with --checkpoint z_image_turbo (the LoRA is a Z-Image LoRA)")

    os.makedirs(out_dir, exist_ok=True)
    stem = filename or f"custom_seed{seed}"

    full_prompt, negative_prompt = _build_prompt_and_negative(
        prompt, extra_negative, tier, trigger, style_positive, style_negative, effective_checkpoint,
        character_overrides=character_overrides, solo=solo, allow_text=allow_text,
    )

    if use_hq:
        raw_path = _run_hq(
            full_prompt, negative_prompt, seed, stem, trigger, anchor_path, pose_reference_path,
            width, height, ip_adapter_weight, effective_checkpoint, lora_strength,
            character_lora_strength, controlnet_strength,
            hires_denoise, use_facedetailer,
            facedetailer_face_denoise if facedetailer_face_denoise is not None else facedetailer_denoise,
            facedetailer_hand_denoise,
            pose_is_skeleton=pose_is_skeleton, sampling=sampling,
        )
    elif pose_reference_path:
        ref_filename = client.upload_reference_image(anchor_path)
        pose_filename = client.upload_reference_image(pose_reference_path)
        kwargs = dict(ckpt_kwargs)
        if controlnet_strength is not None:
            kwargs["controlnet_strength"] = controlnet_strength
        raw_path = client.submit_generation_with_pose(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            ip_adapter_image_filename=ref_filename,
            pose_image_filename=pose_filename,
            filename_prefix=stem,
            ip_adapter_weight=ip_adapter_weight,
            width=width,
            height=height,
            **kwargs,
        )
    elif use_facedetailer:
        ref_filename = client.upload_reference_image(anchor_path)
        kwargs = dict(ckpt_kwargs)
        if facedetailer_denoise is not None:
            kwargs["facedetailer_denoise"] = facedetailer_denoise
        submit_fn = (client.submit_generation_with_facedetailer_mediapipe if facedetailer_backend == "mediapipe"
                     else client.submit_generation_with_facedetailer)
        raw_path = submit_fn(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            ip_adapter_image_filename=ref_filename,
            filename_prefix=stem,
            ip_adapter_weight=ip_adapter_weight,
            width=width,
            height=height,
            **kwargs,
        )
    elif anchor_path:
        ref_filename = client.upload_reference_image(anchor_path)
        raw_path = client.submit_generation(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            ip_adapter_image_filename=ref_filename,
            filename_prefix=stem,
            ip_adapter_weight=ip_adapter_weight,
            width=width,
            height=height,
            **ckpt_kwargs,
        )
    elif is_zimage:
        raw_path = client.submit_txt2img_generation_zimage(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            filename_prefix=stem,
            model=checkpoint,
            width=width,
            height=height,
            lora=zimage_lora,
            lora_strength=zimage_lora_strength,
        )
    elif is_sd15:
        raw_path = client.submit_txt2img_generation_sd15(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            filename_prefix=stem,
            checkpoint=client.CHECKPOINTS[checkpoint],
            width=width,
            height=height,
        )
    else:
        raw_path = client.submit_txt2img_generation(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            filename_prefix=stem,
            width=width,
            height=height,
            **ckpt_kwargs,
        )

    img_path = os.path.join(out_dir, f"{stem}.png")
    shutil.move(raw_path, img_path)
    print(f"saved {img_path}", flush=True)


def gen_reference_img2img(prompt, extra_negative, tier, trigger, init_image_path, out_dir, seed, filename,
                          denoise, checkpoint=None, style_positive=None, style_negative=None,
                          lora_strength=None, steps=None, cfg=None):
    """Redraw init_image_path (SDXL / Pony) guided by the whole picture instead of a FaceID face: no face is
    needed. denoise is how far it may move away from the reference (low = close copy, high = loose)."""
    checkpoint = checkpoint or DEFAULT_CUSTOM_CHECKPOINT
    if checkpoint not in client.CHECKPOINTS or checkpoint in client.SD15_CHECKPOINTS:
        raise UsageError("reference-image img2img only supports SDXL / Pony checkpoints "
                         f"(got {checkpoint!r})")
    if not os.path.isfile(init_image_path):
        raise UsageError(f"reference image not found: {init_image_path}")
    os.makedirs(out_dir, exist_ok=True)
    stem = filename or f"ref_seed{seed}"
    full_prompt, negative_prompt = _build_prompt_and_negative(
        prompt, extra_negative, tier, trigger, style_positive, style_negative, checkpoint)
    kwargs = dict(sampling_kwargs(steps, cfg))
    if lora_strength is not None:
        kwargs["lora_strength"] = lora_strength
    raw_path = client.submit_img2img_plain(
        full_prompt, negative_prompt, seed, client.upload_reference_image(init_image_path), denoise, stem,
        checkpoint=client.CHECKPOINTS[checkpoint], **kwargs)
    img_path = os.path.join(out_dir, f"{stem}.png")
    shutil.move(raw_path, img_path)
    print(f"saved {img_path}", flush=True)
    return img_path


def _face_boxes(image_path):
    """Face boxes in the picture for the skin colour match of a repaint; [] when InsightFace cannot run here or finds
    none (the match then recognises skin by a fixed colour range)."""
    try:
        import face_similarity as fs

        return [tuple(float(v) for v in f.bbox) for f in fs._get_app().get(fs._read_image_bgr(image_path))
                if f.det_score >= 0.5]
    except Exception as exc:
        print(f"膚色校正：臉部偵測無法執行（{type(exc).__name__}），改用固定膚色範圍", flush=True)
        return []


def gen_inpaint(prompt, extra_negative, tier, trigger, image_path, mask_path, out_dir, seed, filename,
                denoise=0.75, grow=12, checkpoint=None, style_positive=None, style_negative=None,
                lora_strength=None, steps=None, cfg=None, feather=8, soften=1, adaptive=True, report=None, reshape=False,
                fooocus=False, mosaic=False):
    """Redraw only the painted (white) part of mask_path on image_path (SDXL / Pony); the rest of the picture
    is kept pixel for pixel. Needs no face. prompt should describe what the painted area should become.

    adaptive=True (default) ignores feather/soften: the patch is blurred just enough to match the detail level
    of the original around it and the seam width follows the mask size (inpaint_blend); report(text) is told
    what was chosen. adaptive=False uses the fixed feather/soften values inside the ComfyUI graph.

    reshape=True is for changing a part's size or shape (denoise is then 1.0; see build_inpaint_workflow): paint
    the area the part should grow into, not just the part as it is now.

    fooocus=True samples with the Fooocus inpaint patch so the repainted area follows the surrounding light, skin
    tone and texture (comfyui_client.build_inpaint_workflow); it needs ComfyUI-Inpaint-Nodes and two files in
    ComfyUI/models/inpaint, and refuses with the list of what is missing.

    mosaic=True repairs pixelated/mosaic regions regardless of rough brushwork: snaps the mask to any touching
    mosaic grid + clean margin, smoothly pre-fills the masked pixels before VAE encoding so zero mosaic blocks
    leak into the latent, crops small regions to SDXL resolution, prefers Fooocus (or reshape fallback) at high
    denoise, and blends without sampling destroyed mosaic pixels inside the mask."""
    checkpoint = checkpoint or DEFAULT_CUSTOM_CHECKPOINT
    if checkpoint not in client.CHECKPOINTS or checkpoint in client.SD15_CHECKPOINTS:
        raise UsageError(f"inpainting only supports SDXL / Pony checkpoints (got {checkpoint!r})")
    if mosaic:
        if not fooocus and not client.fooocus_inpaint_missing():
            fooocus = True
        elif not fooocus:
            reshape = True
        denoise = max(float(denoise), 0.95)
    if fooocus:
        missing = client.fooocus_inpaint_missing()
        if missing:
            raise UsageError("Fooocus 修補還缺：" + "；".join(missing))
    for label, path in (("image", image_path), ("mask", mask_path)):
        if not os.path.isfile(path):
            raise UsageError(f"{label} not found: {path}")
    os.makedirs(out_dir, exist_ok=True)
    stem = filename or f"inpaint_seed{seed}"
    if mosaic:
        import inpaint_mosaic

        if not (prompt or "").strip():
            prompt = inpaint_mosaic.MOSAIC_DEFAULT_PROMPT
        extra_negative = (f"{extra_negative}, {inpaint_mosaic.MOSAIC_EXTRA_NEGATIVE}"
                          if (extra_negative or "").strip() else inpaint_mosaic.MOSAIC_EXTRA_NEGATIVE)
    full_prompt, negative_prompt = _build_prompt_and_negative(
        prompt, extra_negative, tier, trigger, style_positive, style_negative, checkpoint)
    kwargs = dict(sampling_kwargs(steps, cfg))
    if lora_strength is not None:
        kwargs["lora_strength"] = lora_strength

    temp_files = []
    crop_meta = None
    mosaic_notes = []
    effective_grow = int(grow)
    upload_image_path = image_path
    upload_mask_path = mask_path
    snapped_mask_path = mask_path
    try:
        if mosaic:
            from PIL import Image

            import inpaint_blend
            import inpaint_mosaic

            with Image.open(image_path) as orig_img, Image.open(mask_path) as raw_mask:
                orig_rgb = orig_img.convert("RGB")
                snapped_mask, snap_info = inpaint_mosaic.detect_and_snap_mask(orig_rgb, raw_mask)
                if snap_info["detected"]:
                    mosaic_notes.append(
                        f"偵測到 {snap_info['block_size']}×{snap_info['block_size']} px 馬賽克並自動對齊遮罩"
                    )
                else:
                    mosaic_notes.append("以塗抹遮罩為準（未偵測到規則方塊，保留安全邊界）")
                effective_grow = max(int(grow), 16, inpaint_blend.feather_for(snapped_mask) + 6)
                prefilled = inpaint_mosaic.prefill_masked(orig_rgb, snapped_mask)
                crop_img, crop_mask, crop_meta = inpaint_mosaic.crop_for_inpaint(prefilled, snapped_mask)

                snapped_mask_path = os.path.join(out_dir, f".{stem}_mosaic_mask.png")
                snapped_mask.convert("RGB").save(snapped_mask_path)
                temp_files.append(snapped_mask_path)

                if crop_meta is not None:
                    upload_image_path = os.path.join(out_dir, f".{stem}_mosaic_crop_src.png")
                    upload_mask_path = os.path.join(out_dir, f".{stem}_mosaic_crop_mask.png")
                    crop_img.save(upload_image_path)
                    crop_mask.convert("RGB").save(upload_mask_path)
                    temp_files.extend([upload_image_path, upload_mask_path])
                    submit_grow = max(4, int(round(effective_grow * crop_meta["scale"])))
                    w_s, h_s = crop_meta["scaled_size"]
                    mosaic_notes.append(f"局部裁切重繪 {w_s}×{h_s}")
                else:
                    upload_image_path = os.path.join(out_dir, f".{stem}_mosaic_src.png")
                    prefilled.save(upload_image_path)
                    temp_files.append(upload_image_path)
                    upload_mask_path = snapped_mask_path
                    submit_grow = effective_grow
        else:
            submit_grow = effective_grow

        raw_path = client.submit_inpaint(
            full_prompt, negative_prompt, seed, client.upload_reference_image(upload_image_path),
            client.upload_reference_image(upload_mask_path), denoise, submit_grow, stem,
            checkpoint=client.CHECKPOINTS[checkpoint], feather=0 if adaptive else feather,
            soften=0 if adaptive else soften, reshape=reshape, fooocus=fooocus, **kwargs)
        img_path = os.path.join(out_dir, f"{stem}.png")
        if crop_meta is not None:
            from PIL import Image

            import inpaint_mosaic

            with Image.open(image_path) as orig_img, Image.open(raw_path) as crop_res:
                stitched = inpaint_mosaic.paste_crop(orig_img, crop_res, crop_meta)
                stitched.save(raw_path)
        if adaptive:
            from PIL import Image

            import inpaint_blend

            with Image.open(image_path) as original, Image.open(raw_path) as result, Image.open(snapped_mask_path) as mask:
                blended, info = inpaint_blend.adapt(
                    original, result, mask, grow=effective_grow, faces=_face_boxes(image_path),
                    ignore_original_inside=bool(mosaic))
                blended.save(img_path)
            ai_label.stamp_file(img_path)  # the PIL re-save dropped the label the download added
            os.remove(raw_path)
            tone = ("、梯度融合（顏色從邊緣自然過渡）" if info.get("tone") == "seamless"
                    else f"、膚色校正 {info['tone']}" if info.get("tone") else "")
            if info.get("skin") is not None:
                tone += "、膚色對齊原圖"
            prefix = f"馬賽克修復（{'｜'.join(mosaic_notes)}）｜" if mosaic_notes else ""
            text = (f"{prefix}自適應：重畫部分柔化 {info['sigma']:g}、接縫 {info['feather']} px{tone}"
                    f"（重畫處細節 {info['patch_detail']}，周圍 {info['ring_detail']}）")
            print(text, flush=True)
            if report:
                report(text)
        else:
            shutil.move(raw_path, img_path)
            if crop_meta is not None:
                ai_label.stamp_file(img_path)
            if mosaic_notes and report:
                report(f"馬賽克修復：{'｜'.join(mosaic_notes)}")
    finally:
        for tmp in temp_files:
            if os.path.isfile(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    print(f"saved {img_path}", flush=True)
    return img_path


PONY_ZIMAGE_DEFAULT_PONY = "cyberrealistic_pony"


def gen_pony_zimage(prompt, extra_negative, tier, trigger, anchor_path, out_dir, seed, filename, ip_adapter_weight,
                    denoise=None, pony_checkpoint=PONY_ZIMAGE_DEFAULT_PONY, skip_refine=False, refine_prompt=None,
                    log=print, pony_steps=None, pony_cfg=None, zimage_steps=None, zimage_cfg=None, **custom_kwargs):
    """Two stages in one call: a Pony checkpoint decides who it is and what the pose is (FaceID anchor, ControlNet
    pose, the character's text - everything gen_custom already does), then Z-Image Turbo re-renders that picture at a
    low denoise for skin, light and fabric texture. Z-Image has no FaceID or ControlNet, so it only touches texture;
    the denoise is the dial between "same picture, better material" (low) and "Z-Image's own take" (high).

    Writes <filename>_pony.png (stage 1) and <filename>.png (stage 2) into out_dir and returns both paths. With
    skip_refine only stage 1 runs (the second path is None). The Z-Image prompt is built by the same
    _build_prompt_and_negative as every other path, so the age-safety negatives and the cfg floor apply to it too.
    refine_prompt, when given, is what Z-Image gets instead of `prompt` (the Qwen rewrite writes tags for Pony and
    sentences for Z-Image); the same safety additions apply to it.
    The two models do not fit in 16 GB together; ComfyUI swaps them, which is most of the added time.
    log(message) is told which stage starts and ends (the GUI shows it in its log box and the terminal)."""
    if pony_checkpoint not in client.PONY_CHECKPOINTS:
        raise UsageError(f"pony_checkpoint must be one of {sorted(client.PONY_CHECKPOINTS)}, got {pony_checkpoint!r}")
    refine_denoise = client.ZIMAGE_REFINE_DENOISE if denoise is None else denoise
    if not 0.05 <= refine_denoise <= 1.0:
        raise UsageError(f"denoise must be between 0.05 and 1.0, got {refine_denoise}")
    sampling_kwargs(pony_steps, pony_cfg)  # checked before the first stage runs, not after minutes of Pony work
    refine_sampling = sampling_kwargs(zimage_steps, zimage_cfg)
    stem = filename or f"pony_zimage_seed{seed}"
    log(f"① Pony 底圖：{pony_checkpoint}，seed {seed}，載入模型並生成中…")
    gen_custom(prompt, extra_negative, tier, trigger, anchor_path, out_dir, seed, f"{stem}_pony", ip_adapter_weight,
               checkpoint=pony_checkpoint, steps=pony_steps, cfg=pony_cfg, **custom_kwargs)
    base_path = os.path.join(out_dir, f"{stem}_pony.png")
    log(f"① Pony 底圖完成：{base_path}")
    if skip_refine:
        return base_path, None
    missing = client.zimage_missing_files("z_image_turbo")
    if missing:
        raise UsageError(f"Z-Image model files not found by ComfyUI: {', '.join(missing)} - the Pony picture is "
                         f"saved at {base_path}")
    refine_prompt, refine_negative = _build_prompt_and_negative(
        refine_prompt or prompt, extra_negative, tier, trigger, custom_kwargs.get("style_positive"),
        custom_kwargs.get("style_negative"), "z_image_turbo", character_overrides=custom_kwargs.get("character_overrides"),
        solo=custom_kwargs.get("solo", True), allow_text=custom_kwargs.get("allow_text", False),
    )
    log(f"② Z-Image 重畫：denoise {refine_denoise}，換載 Z-Image 模型後重畫質感…")
    raw_path = client.submit_img2img_refine_zimage(
        base_path, refine_prompt, refine_negative, seed, f"{stem}_zimg", denoise=refine_denoise, **refine_sampling,
    )
    final_path = os.path.join(out_dir, f"{stem}.png")
    shutil.move(raw_path, final_path)
    print(f"saved {final_path}", flush=True)
    log(f"② Z-Image 重畫完成：{final_path}")
    return base_path, final_path


GIF_WIGGLE_DENOISE = 0.45  # measured, not guessed: diffed actual output pixels at 0.3/0.5/0.7 against
# the same base frame (juggernaut, 1024x1024). 0.3 -> ~19% of pixels changed >10/255, 0% changed
# >50/255 - reads as static because it's texture/edge shimmer only (skin/hair/fabric grain jitter),
# no actual pose movement. 0.7 -> 93%/36% changed, and the diff shows visible double-exposure
# ghosting (hand and head clearly in two different positions) - past the "same pose" point, this is
# a different pose the sampler resampled its way into, not the base frame wiggling. 0.45 sits inside
# the still-unmeasured gap between those two data points, picked as a starting point that should read
# as visible motion without yet crossing into pose drift - not itself verified at this exact value,
# only bracketed between two that were.


def gen_gif(prompt, extra_negative, tier, trigger, anchor_path, out_dir, base_seed, frame_count,
            ip_adapter_weight, duration_ms=300, denoise=GIF_WIGGLE_DENOISE, width=None, height=None,
            style_positive=None, style_negative=None, checkpoint=None, lora_strength=None):
    """Generates ONE base frame via gen_custom() (full txt2img, establishes
    the person/pose/scene), then frame_count-1 more frames via low-denoise
    img2img on that SAME base frame image (same prompt, different seed each
    time), then stitches all frames into an animated GIF with Pillow.

    This is a fix for an earlier version of this function that called
    gen_custom() from scratch for every frame (same prompt, different seed,
    nothing else shared) - independent txt2img samples don't share any
    structure with each other even under an identical prompt, so that
    produced a "different person/outfit/scene each frame" slideshow instead
    of the same scene wiggling. img2img at a low denoise barely perturbs the
    base frame's composition, so every frame stays the same person, same
    pose, same scene - the different seed only introduces small per-frame
    variation (the "wiggle"), because the sampler starts from the base
    frame's own (lightly re-noised) latent instead of pure noise.

    denoise controls how far each wiggle frame is allowed to drift from the
    base frame: 0 = identical to the base (no motion at all), 1 = fully
    independent resample (back to the old from-scratch behavior). Measured
    against real output (see GIF_WIGGLE_DENOISE's comment): 0.3 reads as
    static (only texture/edge-level jitter, no pose movement), 0.7 already
    shows the pose visibly drifting (double-exposure-style ghosting in a
    pixel diff against the base frame) - default 0.45 sits in the
    unmeasured gap between those two, turn it down toward 0.3 if frames
    still drift too far, up toward 0.6-0.7 if they still look static.

    Still not real motion like gen_video_animatediff - there's no temporal
    model, just the same base image repeatedly perturbed with fresh noise -
    but every frame now actually shares the base frame's composition, which
    independent per-frame txt2img never guaranteed.

    A face reference is required for the wiggle frames' IP-Adapter FaceID
    conditioning: anchor_path if given, otherwise the base frame's own
    generated image is used as its own face reference (self-conditioning) -
    this assumes the base frame actually contains a recognizable face, which
    holds for this project's normal character-generation use but won't for
    an anchor-less, trigger-less object/scene prompt (e.g. "a cup of coffee
    on a wooden table" from gen_custom's own docstring example) - IP-Adapter
    FaceID has no face to lock onto in that case. gen_gif is meant for
    character generation, not that edge case; use gen_custom directly for a
    single object/scene image instead.

    Deliberately skips pose_reference_path/use_facedetailer (gen_custom's
    per-frame extras) - not wired into the img2img workflow template."""
    if checkpoint in client.SD15_CHECKPOINTS:
        raise UsageError(f"checkpoint {checkpoint!r} is SD1.5 - gen_gif's img2img wiggle frames need "
                          "IP-Adapter, which needs the SDXL-family model files SD1.5 doesn't have")
    if checkpoint in client.ZIMAGE_MODELS:
        raise UsageError(f"checkpoint {checkpoint!r} is Z-Image - gen_gif's img2img wiggle frames need "
                         "IP-Adapter, which has no Z-Image version; pick an SDXL-family checkpoint")

    os.makedirs(out_dir, exist_ok=True)

    base_stem = f"gif_frame_000_seed{base_seed}"
    gen_custom(prompt, extra_negative, tier, trigger, anchor_path, out_dir, base_seed, base_stem, ip_adapter_weight,
               width=width, height=height,
               style_positive=style_positive, style_negative=style_negative,
               checkpoint=checkpoint, lora_strength=lora_strength,
               hq=False, use_facedetailer=False)  # gif base frame stays single-pass to match the img2img wiggle frames' size/speed
    base_path = os.path.join(out_dir, f"{base_stem}.png")
    frame_paths = [base_path]

    full_prompt, negative_prompt = _build_prompt_and_negative(
        prompt, extra_negative, tier, trigger, style_positive, style_negative, checkpoint,
    )
    ckpt_kwargs = {}
    if checkpoint:
        ckpt_kwargs["checkpoint"] = client.CHECKPOINTS[checkpoint]
    if lora_strength is not None:
        ckpt_kwargs["lora_strength"] = lora_strength

    face_ref_path = anchor_path or base_path
    ip_ref_filename = client.upload_reference_image(face_ref_path)
    base_image_filename = client.upload_reference_image(base_path)

    for i in range(1, frame_count):
        seed = base_seed + i
        stem = f"gif_frame_{i:03d}_seed{seed}"
        raw_path = client.submit_img2img_generation(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            ip_adapter_image_filename=ip_ref_filename,
            init_image_filename=base_image_filename,
            denoise=denoise,
            filename_prefix=stem,
            ip_adapter_weight=ip_adapter_weight,
            **ckpt_kwargs,
        )
        frame_path = os.path.join(out_dir, f"{stem}.png")
        shutil.move(raw_path, frame_path)
        print(f"saved {frame_path}", flush=True)
        frame_paths.append(frame_path)

    from PIL import Image

    frames = [Image.open(p).convert("RGB") for p in frame_paths]
    gif_path = os.path.join(out_dir, f"gif_seed{base_seed}.gif")
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)
    print(f"saved {gif_path}", flush=True)
    return gif_path


def gen_video(trigger, init_image_path, out_dir, seed, video_frames, fps, motion_bucket_id):
    """Animate an existing image (an anchor or a dataset variation) with SVD
    img2vid. Low-res/low-frame by default - see comfyui_client's VIDEO_* -
    this is a "does it move" pass, not a final-quality render."""
    get_character(trigger)  # validates trigger, keeps the same fail-fast shape as the other modes
    os.makedirs(out_dir, exist_ok=True)
    ref_filename = client.upload_reference_image(init_image_path)
    stem = f"video_seed{seed}"

    client.log_gpu_memory("before_video")
    raw_path = client.submit_img2vid_generation(
        init_image_filename=ref_filename,
        seed=seed,
        filename_prefix=stem,
        video_frames=video_frames,
        fps=fps,
        motion_bucket_id=motion_bucket_id,
    )
    out_path = os.path.join(out_dir, f"{stem}.webm")
    shutil.move(raw_path, out_path)  # not os.replace: out_dir may be on another drive
    print(f"saved {out_path}", flush=True)


def gen_video_animatediff(prompt, extra_negative, tier, trigger, face_ref_path, out_dir, seed,
                           ip_adapter_weight=client.IP_ADAPTER_WEIGHT, facedetailer_denoise=None,
                           frames=None, fps=None, width=None, height=None,
                           style_positive=None, style_negative=None, checkpoint=None,
                           motion_lora=None, motion_lora_strength=1.0,
                           hires=True, hires_scale=None, hires_denoise=None, upscale_to=None,
                           interp=None, use_facedetailer=True, lcm=False, lcm_preset="animatelcm",
                           faceid_v2_weight=None, faceid_lora_strength=None, motion_scale=None,
                           facedetailer_steps=None, face_report=False, hires_max_pixels=None):
    """AnimateDiff (SD1.5) txt2vid with IPAdapter-FaceID identity locking and
    a video-native face-fix pass - fixes the face warping that
    gen_video's plain SVD img2vid produces (SVD's temporal U-Net can't be
    IPAdapter-patched, so it has no way to hold identity/geometry steady
    across frames; AnimateDiff runs the motion module inside a normal SD1.5
    UNet, so FaceID and FaceDetailer both work on it exactly like the still-
    image paths in gen_custom).

    face_ref_path plays the same role anchor_path does in gen_custom - a
    fictional/AI-generated face image, never a real person's photo. Safety-
    negative and style-positive/negative composition mirrors gen_custom
    exactly (same AGE_SAFETY_NEGATIVE/SUGGESTIVE_NEGATIVE guarantee, same
    REALISTIC_STYLE/REALISTIC_NEGATIVE override mechanism).

    checkpoint (optional) picks a name from comfyui_client.ANIMATEDIFF_CHECKPOINTS
    (e.g. "realistic_vision", "cyberrealistic") instead of the default plain
    SD1.5 base - must be SD1.5 (same UNet shape the motion module patches into),
    NOT one of the SDXL/Pony names from comfyui_client.CHECKPOINTS.

    motion_lora (optional) picks a name from comfyui_client.ANIMATEDIFF_MOTION_LORAS
    (e.g. "zoom_in") - conditions the motion module for that specific CAMERA
    movement (zoom/pan/tilt/roll of the whole frame). This is NOT a control for
    body-part-specific physical effects (no "bounce"/"jiggle" knob exists -
    the motion module has no dedicated mechanism for that). motion_lora_strength
    scales its effect, typical useful range is 0-2.

    Quality/speed toggles (see comfyui_client.submit_generation_animatediff for the graph):
    hires (two-pass 1.5x, area-capped at 768^2; retried once without it if ComfyUI reports a
    VRAM OOM), upscale_to (per-frame ESRGAN to this long edge, 0 = off), interp (RIFE frame
    interpolation x2/x4 - needs the optional ComfyUI-Frame-Interpolation node; fps then
    defaults to 8 x interp), use_facedetailer, lcm + lcm_preset (8-step LCM sampling).

    Face stability (None = the comfyui_client ANIMATEDIFF_* defaults): faceid_v2_weight,
    faceid_lora_strength, motion_scale (lower = less motion, less face drift; 1.0 = full motion),
    facedetailer_steps. The default style negative is VIDEO_REALISTIC_NEGATIVE, which leaves out
    "symmetrical face". face_report=True scores every frame against face_ref_path with InsightFace
    and saves <stem>_faces.png next to the video (see face_similarity.py).

    Returns the path of the saved .mp4."""
    if checkpoint and checkpoint not in client.ANIMATEDIFF_CHECKPOINTS:
        raise UsageError(f"unknown animatediff checkpoint {checkpoint!r} - choices: {sorted(client.ANIMATEDIFF_CHECKPOINTS)}")
    if motion_lora and motion_lora not in client.ANIMATEDIFF_MOTION_LORAS:
        raise UsageError(f"unknown motion lora {motion_lora!r} - choices: {sorted(client.ANIMATEDIFF_MOTION_LORAS)}")
    if lcm and lcm_preset not in client.ANIMATEDIFF_LCM_PRESETS:
        raise UsageError(f"unknown lcm preset {lcm_preset!r} - choices: {sorted(client.ANIMATEDIFF_LCM_PRESETS)}")
    interp = int(interp or 1)
    if interp not in client.ANIMATEDIFF_INTERP_CHOICES:
        raise UsageError(f"interp must be one of {client.ANIMATEDIFF_INTERP_CHOICES}")
    if interp > 1 and not client.has_node(client.RIFE_NODE):
        raise UsageError(
            f"frame interpolation needs the '{client.RIFE_NODE}' node, which the running ComfyUI server "
            "doesn't have - install ComfyUI-Frame-Interpolation and restart ComfyUI (README: "
            "'2c. RIFE 補幀節點'), or drop --interp")
    if lcm and motion_lora and not client.ANIMATEDIFF_LCM_PRESETS[lcm_preset]["motion_lora_verified"]:
        print(f"[warn] camera motion LoRAs were trained for mm_sd_v15_v2 - their effect on the "
              f"{lcm_preset!r} motion module is unverified (use --lcm-preset lcm_lora if it does nothing)",
              flush=True)
    # Only the default style negative differs from the still-image paths; everything else -
    # and in particular the age/tier safety negatives - must come from the one shared builder.
    # checkpoint=None because this path is SD1.5 and must never get the Pony quality tags;
    # the gender weight is forced for the same reason the docstring there explains.
    style_negative = VIDEO_REALISTIC_NEGATIVE if style_negative is None else style_negative
    full_prompt, negative_prompt = _build_prompt_and_negative(
        prompt, extra_negative, tier, trigger, style_positive, style_negative, None,
        gender_weight=SD15_GENDER_WEIGHT)

    os.makedirs(out_dir, exist_ok=True)
    stem = f"animatediff_seed{seed}"
    ref_filename = client.upload_reference_image(face_ref_path)

    kwargs = {}
    if facedetailer_denoise is not None:
        kwargs["facedetailer_denoise"] = facedetailer_denoise
    if frames is not None:
        kwargs["frames"] = frames
    if fps is not None:
        kwargs["fps"] = fps
    if width is not None:
        kwargs["width"] = width
    if height is not None:
        kwargs["height"] = height
    if checkpoint:
        kwargs["checkpoint"] = client.ANIMATEDIFF_CHECKPOINTS[checkpoint]
    if motion_lora:
        kwargs["motion_lora_name"] = client.ANIMATEDIFF_MOTION_LORAS[motion_lora]
        kwargs["motion_lora_strength"] = motion_lora_strength
    kwargs["hires"] = hires
    if hires_scale is not None:
        kwargs["hires_scale"] = hires_scale
    if hires_denoise is not None:
        kwargs["hires_denoise"] = hires_denoise
    if upscale_to is not None:
        kwargs["upscale_to"] = upscale_to
    kwargs["interp_multiplier"] = interp
    kwargs["use_facedetailer"] = use_facedetailer
    if lcm:
        kwargs["lcm_preset"] = lcm_preset
    for name, value in (("faceid_v2_weight", faceid_v2_weight), ("faceid_lora_strength", faceid_lora_strength),
                        ("motion_scale", motion_scale), ("facedetailer_steps", facedetailer_steps),
                        ("hires_max_pixels", hires_max_pixels)):
        if value is not None:
            kwargs[name] = value

    def _submit(**override):
        return client.submit_generation_animatediff(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            face_ref_image_filename=ref_filename,
            filename_prefix=stem,
            ip_adapter_weight=ip_adapter_weight,
            **{**kwargs, **override},
        )

    client.log_gpu_memory("before_animatediff")
    try:
        raw_path = _submit()
    except RuntimeError as exc:
        msg = str(exc).lower()
        if not (hires and ("out of memory" in msg or "allocation on device" in msg)):
            raise
        print("[warn] hires pass ran out of VRAM - freeing ComfyUI's model cache and retrying once "
              "without hires (the final ESRGAN upscale still applies)", flush=True)
        client.free_vram()
        raw_path = _submit(hires=False)
    out_path = os.path.join(out_dir, f"{stem}.mp4")
    shutil.move(raw_path, out_path)  # not os.replace: out_dir may be on another drive
    print(f"saved {out_path}", flush=True)
    if face_report:
        import face_similarity  # light import; the heavy work runs in ComfyUI's venv
        sheet_path = os.path.join(out_dir, f"{stem}_faces.png")
        try:
            summary = face_similarity.run_report_subprocess(face_ref_path, out_path, sheet_path)
            print(face_similarity.format_summary(summary), flush=True)
            print(f"saved {sheet_path}", flush=True)
        except (RuntimeError, OSError, ValueError) as exc:
            print(f"[warn] face report skipped: {exc}", flush=True)
    client.log_gpu_memory("after_animatediff")
    return out_path


WAN_FRAME_RANGE = (17, 121)
WAN_SIDE_RANGE = (256, 1280)
WAN_MAX_PIXELS = 1280 * 704


def check_wan_params(width, height, frames, fps, steps, cfg, model):
    """Validate Wan I2V parameters, raising UsageError. Shared by gen_video_wan_i2v and the RunPod
    worker's job parser so the bounds exist in one place.

    cfg below SAFETY_MIN_CFG is REJECTED rather than quietly floored: a caller asking for cfg 1.0
    is almost always copying a lightning/distill recipe, and silently running it at 1.5 would give
    them a result that looks broken for no stated reason."""
    if model not in client.WAN_MODELS:
        raise UsageError(f"unknown wan model {model!r} - choices: {sorted(client.WAN_MODELS)}")
    for name, side in (("width", width), ("height", height)):
        if side % 32 or not WAN_SIDE_RANGE[0] <= side <= WAN_SIDE_RANGE[1]:
            raise UsageError(f"{name} must be a multiple of 32 between {WAN_SIDE_RANGE[0]} and "
                             f"{WAN_SIDE_RANGE[1]}, got {side}")
    if width * height > WAN_MAX_PIXELS:
        raise UsageError(f"width x height must be at most 1280x704 pixels in total, got {width}x{height}")
    if (frames - 1) % 4 or not WAN_FRAME_RANGE[0] <= frames <= WAN_FRAME_RANGE[1]:
        raise UsageError(f"frames must be 4n+1 between {WAN_FRAME_RANGE[0]} and {WAN_FRAME_RANGE[1]}, got {frames}")
    if not 8 <= fps <= 30:
        raise UsageError(f"fps must be between 8 and 30, got {fps}")
    if not 10 <= steps <= 50:
        raise UsageError(f"steps must be between 10 and 50, got {steps}")
    if not client.SAFETY_MIN_CFG <= cfg <= 10:
        floor = client.SAFETY_MIN_CFG
        raise UsageError(f"cfg must be between {floor} and 10 (below {floor} ComfyUI skips the negative "
                         f"prompt, including the mandatory safety terms), got {cfg}")


def build_wan_prompts(prompt, extra_negative, tier, trigger, character_overrides=None):
    """Wan's positive/negative prompt pair. Goes through _build_prompt_and_negative like every other
    path so the tier + age safety negatives are guaranteed, but passes the style terms explicitly:
    the SD defaults (REALISTIC_STYLE's "visible pores, film grain" and friends) are CLIP-era tags
    tuned for SD1.5/SDXL and have no business in Wan's umt5 prompt. checkpoint=None and no gender
    weight, since the "(man:1.3)" syntax is an SD CLIP convention umt5 doesn't parse. No trigger word
    either: Wan has no character LoRA here, and like Z-Image it can letter prompt words into the frame."""
    return _build_prompt_and_negative(prompt, extra_negative, tier, trigger, "", WAN_VIDEO_NEGATIVE, None,
                                      gender_weight=None, include_trigger=False,
                                      character_overrides=character_overrides)


def gen_video_wan_i2v(prompt, extra_negative, tier, trigger, first_frame_path, out_dir, seed, *,
                      model=client.WAN_DEFAULT_MODEL, width=None, height=None, frames=None, fps=None,
                      steps=None, cfg=None):
    """Wan 2.2 image-to-video: first_frame_path (a generated fictional-character image - an anchor or
    a picker-tab result, never a real person's photo) becomes frame 0 and the prompt describes the
    motion. Meant for a RunPod GPU; see comfyui_client.WAN_MODELS for why it's not a local path.

    Unlike gen_video_animatediff there is no FaceID here - identity is held only by the first frame,
    so check drift with face_similarity.py rather than by eye. Returns the saved .mp4 path."""
    width = client.WAN_WIDTH if width is None else int(width)
    height = client.WAN_HEIGHT if height is None else int(height)
    frames = client.WAN_FRAMES if frames is None else int(frames)
    fps = client.WAN_FPS if fps is None else int(fps)
    steps = client.WAN_STEPS if steps is None else int(steps)
    cfg = client.WAN_CFG if cfg is None else float(cfg)
    check_wan_params(width, height, frames, fps, steps, cfg, model)
    if not first_frame_path or not os.path.isfile(first_frame_path):
        raise UsageError(f"first frame image not found: {first_frame_path!r}")
    full_prompt, negative_prompt = build_wan_prompts(prompt, extra_negative, tier, trigger)

    os.makedirs(out_dir, exist_ok=True)
    stem = f"wan_i2v_seed{seed}"
    start_filename = client.upload_reference_image(first_frame_path)
    raw_path = client.submit_generation_wan_i2v(
        prompt=full_prompt, negative_prompt=negative_prompt, seed=seed,
        start_image_filename=start_filename, filename_prefix=stem, model=model,
        width=width, height=height, frames=frames, fps=fps, steps=steps, cfg=cfg,
    )
    out_path = os.path.join(out_dir, f"{stem}.mp4")
    shutil.move(raw_path, out_path)
    print(f"saved {out_path}", flush=True)
    return out_path


def build_parser():
    """The CLI surface, as a pure function so tests can assert the subcommands and flags
    without executing anything. tests/test_cli_surface.py pins them: they are the
    user-facing contract and must not change silently."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=list(client.VARIANT_CHOICES), default=None,
                        help="full or quant (fp8) for the SDXL/Pony checkpoints in this run; goes BEFORE the "
                             "subcommand (generate_character.py --variant quant custom ...). Overrides the "
                             "per-model choices in training/settings/model_variants.json and MODEL_VARIANT")
    parser.add_argument("--backend", choices=list(client.BACKEND_CHOICES), default=None,
                        help="where the ComfyUI workflow runs: local (default) or runpod (this repo's RunPod "
                             "worker, configured in training/settings/cloud.json + RUNPOD_API_KEY). Goes BEFORE "
                             "the subcommand. Overrides GENERATION_BACKEND")
    sub = parser.add_subparsers(dest="mode", required=True)

    sub.add_parser("list-characters")

    p_caps = sub.add_parser("list-capabilities",
                            help="what each checkpoint can be asked for, and the reason for anything it can't")
    p_caps.add_argument("--checkpoint", help="only this checkpoint (default: all of them)")
    p_caps.add_argument("--json", action="store_true", help="machine-readable, for a caller that renders its own UI")

    p_anchor = sub.add_parser("anchor")
    p_anchor.add_argument("--character", required=True, choices=sorted(CHARACTERS))
    p_anchor.add_argument("--out", default=None)
    p_anchor.add_argument("--seeds", type=int, nargs="+", default=[1001, 1002, 1003])

    p_var = sub.add_parser("variations")
    p_var.add_argument("--character", required=True, choices=sorted(CHARACTERS))
    p_var.add_argument("--anchor", required=True)
    p_var.add_argument("--out", default=None)
    p_var.add_argument("--count", type=int, default=100)
    p_var.add_argument("--ip-adapter-weight", type=float, default=client.IP_ADAPTER_WEIGHT)
    p_var.add_argument("--seed", type=int, default=2000)

    p_test_nsfw = sub.add_parser("test-suggestive")
    p_test_nsfw.add_argument("--character", required=True, choices=sorted(CHARACTERS))
    p_test_nsfw.add_argument("--anchor", required=True)
    p_test_nsfw.add_argument("--out", default=REFERENCE_CANDIDATES_DIR)
    p_test_nsfw.add_argument("--seed", type=int, default=5000)
    p_test_nsfw.add_argument("--ip-adapter-weight", type=float, default=client.IP_ADAPTER_WEIGHT)

    p_var_sugg = sub.add_parser("variations-suggestive")
    p_var_sugg.add_argument("--character", required=True, choices=sorted(CHARACTERS))
    p_var_sugg.add_argument("--anchor", required=True)
    p_var_sugg.add_argument("--out", default=None)
    p_var_sugg.add_argument("--count", type=int, default=20)
    p_var_sugg.add_argument("--ip-adapter-weight", type=float, default=client.IP_ADAPTER_WEIGHT)
    p_var_sugg.add_argument("--seed", type=int, default=7000)

    p_custom = sub.add_parser("custom")
    p_custom.add_argument("--prompt", required=True, help="free-form positive prompt; combined with the character's identity prompt if --character is given")
    p_custom.add_argument("--negative-prompt", default="", help="extra negative terms, appended on top of the mandatory safety negatives (never replaces them)")
    p_custom.add_argument("--tier", choices=["safe", "suggestive"], default="safe", help="'suggestive' allows swimwear/lingerie-level content, same ceiling as test-suggestive - explicit content stays blocked either way")
    p_custom.add_argument("--character", default=None, choices=sorted(CHARACTERS), help="optional - prepends this character's identity description")
    p_custom.add_argument("--anchor", default=None, help="optional - face-conditions via IP-Adapter on this image, independent of --character. Must be a fictional/AI-generated face, never a real person's photo")
    p_custom.add_argument("--out", default=REFERENCE_CANDIDATES_DIR)
    p_custom.add_argument("--seed", type=int, default=9000)
    p_custom.add_argument("--filename", default=None)
    p_custom.add_argument("--ip-adapter-weight", type=float, default=client.IP_ADAPTER_WEIGHT)
    p_custom.add_argument("--pose", default=None, choices=pose_skeletons.list_names() or None,
                          help="optional - use a pre-built skeleton from the training/poses/ library "
                               "(HQ path only). Fixes pose tags the checkpoint ignores from text alone "
                               "(e.g. lying down). Mutually exclusive with --pose-reference")
    p_custom.add_argument("--pose-reference", default=None, help="optional - skeleton-conditions the pose via ControlNet (OpenPose), extracted from this photo (the OpenposePreprocessor runs on it). Unlike --anchor, this can be any photo (only stick-figure joint positions are extracted, no face/identity data carries over). For a pre-built library skeleton use --pose instead")
    p_custom.add_argument("--controlnet-strength", type=float, default=None, help="0=ignored, 1=rigidly locked to the skeleton; defaults to comfyui_client.CONTROLNET_STRENGTH (0.8) if omitted")
    p_custom.add_argument("--width", type=int, default=None, help="defaults to 832 (portrait) if --pose-reference is given, else 1024 (square)")
    p_custom.add_argument("--height", type=int, default=None, help="defaults to 1216 (portrait) if --pose-reference is given, else 1024 (square)")
    p_custom.add_argument("--use-facedetailer", action="store_true", help="ADetailer-style face+hand fix-up pass after the base generation. Requires --anchor. Can't be combined with --pose-reference yet (separate workflow templates)")
    p_custom.add_argument("--facedetailer-denoise", type=float, default=None, help="0=no change, 1=fully re-generate the detected region; defaults to comfyui_client.FACEDETAILER_DENOISE (0.5) if omitted")
    p_custom.add_argument("--facedetailer-backend", choices=["yolo", "mediapipe"], default="yolo", help="face detector for --use-facedetailer's face pass: yolo (bbox, default) or mediapipe (face-mesh contour, needs the mediapipe package)")
    p_custom.add_argument("--style-positive", default=None, help="overrides REALISTIC_STYLE for this call only; omit to use the default")
    p_custom.add_argument("--style-negative", default=None, help="overrides REALISTIC_NEGATIVE for this call only; omit to use the default. Never touches the age-safety/explicit-content negative terms, those aren't overridable")
    p_custom.add_argument("--checkpoint", default=None, choices=sorted(client.CHECKPOINTS) + sorted(client.ZIMAGE_MODELS), help="swap the checkpoint for this call only; omit for the pipeline default. z_image_turbo = Z-Image Turbo, plain txt2img only (no --anchor/--pose/--pose-reference/--use-facedetailer), needs the files from README 'Z-Image Turbo'")
    p_custom.add_argument("--lora-strength", type=float, default=None, help="overrides the sdxl_photorealistic_slider LoRA strength (baked into every template at 2.5); pass 0.0 when using --checkpoint pony, since that LoRA was tuned for juggernaut's photoreal style")
    p_custom.add_argument("--zimage-lora", default=None, help="file name of a Z-Image LoRA in ComfyUI/models/loras, applied to the model only; needs --checkpoint z_image_turbo. Community LoRAs have their own licences - check before using the result commercially")
    p_custom.add_argument("--zimage-lora-strength", type=float, default=1.0, help="strength of --zimage-lora (default 1.0; 0 leaves the LoRA out)")
    p_custom.add_argument("--no-hq", action="store_true", help="disable the default HQ two-pass path (base -> ESRGAN hires -> face/hand FaceDetailer) and use the legacy single-pass workflow instead")
    p_custom.add_argument("--no-facedetailer", action="store_true", help="turn OFF the HQ path's face/hand FaceDetailer passes (on by default in HQ mode)")
    p_custom.add_argument("--character-lora-strength", type=float, default=None, help="strength for the per-character LoRA (HQ path); defaults to the CHARACTERS profile's value or 0.8. Only used when the character has a trained LoRA")
    p_custom.add_argument("--hires-denoise", type=float, default=None, help="HQ hires second-pass denoise; defaults to comfyui_client.HIRES_DENOISE (0.4). Higher restores more detail but risks identity drift")

    p_gif = sub.add_parser("gif", help="batch-generate frame_count independent stills (same prompt, incrementing seed) and stitch them into an animated GIF - a fast flipbook-style preview, NOT smooth motion like video-animatediff")
    p_gif.add_argument("--prompt", required=True, help="free-form positive prompt; combined with the character's identity prompt if --character is given")
    p_gif.add_argument("--negative-prompt", default="", help="extra negative terms, appended on top of the mandatory safety negatives (never replaces them)")
    p_gif.add_argument("--tier", choices=["safe", "suggestive"], default="safe")
    p_gif.add_argument("--character", default=None, choices=sorted(CHARACTERS), help="optional - prepends this character's identity description")
    p_gif.add_argument("--anchor", default=None, help="optional - face-conditions via IP-Adapter on this image. Must be a fictional/AI-generated face, never a real person's photo")
    p_gif.add_argument("--out", default=REFERENCE_CANDIDATES_DIR)
    p_gif.add_argument("--seed", type=int, default=9000, help="base seed - frame i uses seed + i")
    p_gif.add_argument("--frames", type=int, default=8, help="total frames in the GIF - frame 1 is a full txt2img generation, frames 2+ are low-denoise img2img 'wiggle' variations of frame 1 (see gen_gif's docstring)")
    p_gif.add_argument("--duration-ms", type=int, default=300, help="milliseconds each frame is shown for")
    p_gif.add_argument("--denoise", type=float, default=GIF_WIGGLE_DENOISE, help="how far each wiggle frame can drift from frame 1's composition; 0=identical/no motion, 1=fully independent resample. Measured: 0.3 reads as static (texture jitter only), 0.7 already shows the pose visibly drifting - default 0.45 is the untested midpoint")
    p_gif.add_argument("--ip-adapter-weight", type=float, default=client.IP_ADAPTER_WEIGHT)
    p_gif.add_argument("--width", type=int, default=None)
    p_gif.add_argument("--height", type=int, default=None)
    p_gif.add_argument("--style-positive", default=None, help="overrides REALISTIC_STYLE for this call only; omit to use the default")
    p_gif.add_argument("--style-negative", default=None, help="overrides REALISTIC_NEGATIVE for this call only; omit to use the default")
    p_gif.add_argument("--checkpoint", default=None, choices=sorted(client.CHECKPOINTS), help="swap the SDXL checkpoint for this call only; omit for the pipeline default (juggernaut)")
    p_gif.add_argument("--lora-strength", type=float, default=None, help="overrides the sdxl_photorealistic_slider LoRA strength; pass 0.0 when using a pony-family --checkpoint")

    p_video = sub.add_parser("video")
    p_video.add_argument("--character", required=True, choices=sorted(CHARACTERS))
    p_video.add_argument("--init-image", required=True, help="existing anchor or dataset image to animate")
    p_video.add_argument("--out", default=None)
    p_video.add_argument("--seed", type=int, default=6001)
    p_video.add_argument("--frames", type=int, default=client.VIDEO_FRAMES)
    p_video.add_argument("--fps", type=int, default=client.VIDEO_FPS)
    p_video.add_argument("--motion", type=int, default=client.MOTION_BUCKET_ID, help="motion_bucket_id - higher = more motion, less coherent")

    p_video_ad = sub.add_parser("video-animatediff", help="AnimateDiff (SD1.5) txt2vid with FaceID + FaceDetailer - fixes the face warping plain 'video' (SVD) produces")
    p_video_ad.add_argument("--prompt", required=True, help="free-form positive prompt; combined with the character's identity prompt if --character is given")
    p_video_ad.add_argument("--negative-prompt", default="", help="extra negative terms, appended on top of the mandatory safety negatives (never replaces them)")
    p_video_ad.add_argument("--tier", choices=["safe", "suggestive"], default="safe")
    p_video_ad.add_argument("--character", default=None, choices=sorted(CHARACTERS), help="optional - prepends this character's identity description")
    p_video_ad.add_argument("--face-ref", required=True, help="face image for IPAdapter-FaceID identity locking - must be a fictional/AI-generated face, never a real person's photo")
    p_video_ad.add_argument("--out", default=REFERENCE_VIDEOS_DIR)
    p_video_ad.add_argument("--seed", type=int, default=6001)
    p_video_ad.add_argument("--ip-adapter-weight", type=float, default=client.IP_ADAPTER_WEIGHT)
    p_video_ad.add_argument("--facedetailer-denoise", type=float, default=None, help=f"0=no change, 1=fully re-generate the detected face region; default {client.ANIMATEDIFF_FACEDETAILER_DENOISE}")
    p_video_ad.add_argument("--facedetailer-steps", type=int, default=None, help=f"video face-detailer steps, default {client.ANIMATEDIFF_FACEDETAILER_STEPS} (LCM presets use their own)")
    p_video_ad.add_argument("--faceid-v2-weight", type=float, default=None, help=f"FaceID face-structure weight (weight_faceidv2), default {client.ANIMATEDIFF_FACEID_V2_WEIGHT}; higher = steadier face but less motion (measured: 2.0 with LoRA 0.75 cut motion ~60%% with no identity gain)")
    p_video_ad.add_argument("--faceid-lora-strength", type=float, default=None, help=f"FaceID LoRA strength, default {client.ANIMATEDIFF_FACEID_LORA_STRENGTH}")
    p_video_ad.add_argument("--motion-scale", type=float, default=None, help=f"motion module strength, default {client.ANIMATEDIFF_MOTION_SCALE} (full motion); lower = less motion - 0.85 already freezes most of it")
    p_video_ad.add_argument("--face-report", action="store_true", help="after generating, score every frame's face against --face-ref (InsightFace) and save <name>_faces.png, a contact sheet of the face in each frame")
    p_video_ad.add_argument("--no-facedetailer", action="store_true", help="skip the video face-detailer pass (faster, but the face may drift/soften)")
    p_video_ad.add_argument("--frames", type=int, default=None, help="defaults to comfyui_client.ANIMATEDIFF_FRAMES (16, the motion module's trained context length)")
    p_video_ad.add_argument("--fps", type=int, default=None, help="OUTPUT fps; defaults to 8 x --interp (same ~2s duration, smoother). Lower it for a longer slow-motion clip, e.g. --interp 4 --fps 16 = 61 frames, ~3.8s")
    p_video_ad.add_argument("--width", type=int, default=None, help="defaults to comfyui_client.ANIMATEDIFF_WIDTH (512) if omitted")
    p_video_ad.add_argument("--height", type=int, default=None, help="defaults to comfyui_client.ANIMATEDIFF_HEIGHT (512) if omitted")
    p_video_ad.add_argument("--style-positive", default=None, help="overrides REALISTIC_STYLE for this call only; omit to use the default")
    p_video_ad.add_argument("--style-negative", default=None, help="overrides VIDEO_REALISTIC_NEGATIVE (REALISTIC_NEGATIVE minus 'symmetrical face') for this call only; omit to use the default. Never touches the age-safety/explicit-content negative terms, those aren't overridable")
    p_video_ad.add_argument("--checkpoint", default=None, choices=sorted(client.ANIMATEDIFF_CHECKPOINTS), help="swap the SD1.5 checkpoint AnimateDiff patches its motion module into; omit for the pipeline default (realistic_vision)")
    p_video_ad.add_argument("--motion-lora", default=None, choices=sorted(client.ANIMATEDIFF_MOTION_LORAS), help="camera-motion LoRA (zoom/pan/tilt/roll of the whole frame) - NOT a body-part physics control, no bounce/jiggle option exists. Requires the .ckpt downloaded to ComfyUI/models/animatediff_motion_lora/, see README")
    p_video_ad.add_argument("--motion-lora-strength", type=float, default=1.0, help="scales the motion LoRA's effect; typical useful range is 0-2, values much above 1 tend to distort the frame")
    p_video_ad.add_argument("--no-hires", action="store_true", help="skip the two-pass hires stage (sampled size stays at --width x --height)")
    p_video_ad.add_argument("--hires-scale", type=float, default=None, help=f"hires size / base size, default {client.ANIMATEDIFF_HIRES_SCALE}; always capped at {client.ANIMATEDIFF_HIRES_MAX_PIXELS} px area (768x768) for 8GB VRAM")
    p_video_ad.add_argument("--hires-denoise", type=float, default=None, help=f"hires second-pass denoise, default {client.ANIMATEDIFF_HIRES_DENOISE}")
    p_video_ad.add_argument("--upscale-to", type=int, default=None, choices=client.ANIMATEDIFF_UPSCALE_CHOICES, help=f"final long edge via per-frame ESRGAN, 0 = off; default {client.ANIMATEDIFF_UPSCALE_TO}")
    p_video_ad.add_argument("--interp", type=int, default=1, choices=client.ANIMATEDIFF_INTERP_CHOICES, help="RIFE frame interpolation multiplier (needs ComfyUI-Frame-Interpolation, see README)")
    p_video_ad.add_argument("--lcm", action="store_true", help="LCM fast mode: 8 steps instead of 20 (needs the preset's motion module + LoRA downloaded, see README)")
    p_video_ad.add_argument("--lcm-preset", default="animatelcm", choices=sorted(client.ANIMATEDIFF_LCM_PRESETS), help="animatelcm (default, AnimateLCM motion module + LoRA) or lcm_lora (mm_sd_v15_v2 + lcm-lora-sdv1-5; camera motion LoRAs still apply)")

    p_talk = sub.add_parser("talk", help="talking-head lip-sync video from one portrait + a voice clip (SadTalker, runs in its own venv - ComfyUI not needed)")
    p_talk.add_argument("--image", required=True, help="source portrait - must be a fictional/AI-generated face (e.g. an anchor), never a real person's photo")
    p_talk.add_argument("--audio", required=True, help="voice clip (.wav, or anything ffmpeg reads - converted to 16kHz mono wav)")
    p_talk.add_argument("--out", default=REFERENCE_VIDEOS_DIR)
    p_talk.add_argument("--size", type=int, default=512, choices=[256, 512], help="face render size: 256 faster/~2-3GB VRAM, 512 sharper/~4-6GB")
    p_talk.add_argument("--preprocess", default="crop", choices=["crop", "extcrop", "resize", "full", "extfull"], help="crop = animate the face crop only; full/extfull = paste back into the whole image (pair with --still)")
    p_talk.add_argument("--still", action="store_true", help="minimal head motion - recommended with --preprocess full for half/full-body images")
    p_talk.add_argument("--expression-scale", type=float, default=1.0, help="mouth/expression intensity, ~0.5-2.0")
    p_talk.add_argument("--enhancer", default="none", choices=["none", "gfpgan", "RestoreFormer"], help="face restoration on every frame (GFPGAN weights ~348MB download on first use)")
    p_talk.add_argument("--pose-style", type=int, default=0, help="head-pose style id, 0-45")

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.variant:
        client.set_variant_override(args.variant)
    if args.backend:
        client.set_backend_override(args.backend)
    if args.mode == "list-characters":
        for name, profile in sorted(CHARACTERS.items()):
            print(f"{name}: age {profile['age']}, {profile['appearance']}, {profile['style']}")
    elif args.mode == "list-capabilities":
        print(list_capabilities(args.checkpoint, as_json=args.json))
    elif args.mode == "anchor":
        out = args.out or os.path.join(REFERENCE_CANDIDATES_DIR, args.character)
        gen_anchors(args.character, out, args.seeds)
    elif args.mode == "variations":
        out = args.out or os.path.join(DATASETS_DIR, args.character)
        gen_variations(args.character, args.anchor, out, args.count, args.ip_adapter_weight, args.seed)
    elif args.mode == "variations-suggestive":
        out = args.out or os.path.join(DATASETS_DIR, args.character)
        gen_suggestive_variations(args.character, args.anchor, out, args.count, args.ip_adapter_weight, args.seed)
    elif args.mode == "video":
        out = args.out or os.path.join(REFERENCE_CANDIDATES_DIR, args.character, "videos")
        gen_video(args.character, args.init_image, out, args.seed, args.frames, args.fps, args.motion)
    elif args.mode == "video-animatediff":
        gen_video_animatediff(args.prompt, args.negative_prompt, args.tier, args.character, args.face_ref, args.out, args.seed,
                               ip_adapter_weight=args.ip_adapter_weight, facedetailer_denoise=args.facedetailer_denoise,
                               frames=args.frames, fps=args.fps, width=args.width, height=args.height,
                               style_positive=args.style_positive, style_negative=args.style_negative,
                               checkpoint=args.checkpoint,
                               motion_lora=args.motion_lora, motion_lora_strength=args.motion_lora_strength,
                               hires=not args.no_hires, hires_scale=args.hires_scale, hires_denoise=args.hires_denoise,
                               upscale_to=args.upscale_to, interp=args.interp,
                               use_facedetailer=not args.no_facedetailer,
                               lcm=args.lcm, lcm_preset=args.lcm_preset,
                               faceid_v2_weight=args.faceid_v2_weight, faceid_lora_strength=args.faceid_lora_strength,
                               motion_scale=args.motion_scale, facedetailer_steps=args.facedetailer_steps,
                               face_report=args.face_report)
    elif args.mode == "talk":
        import talking_head  # only this branch needs it; keeps the other modes' imports unchanged
        try:
            path = talking_head.generate_talking_head(
                args.image, args.audio, args.out, size=args.size, preprocess=args.preprocess,
                still=args.still, expression_scale=args.expression_scale,
                enhancer=None if args.enhancer == "none" else args.enhancer,
                pose_style=args.pose_style, echo=True)
        except RuntimeError as exc:
            raise SystemExit(str(exc))
        print(f"saved {path}", flush=True)
    elif args.mode == "custom":
        # use_facedetailer sentinel: None = auto (on for HQ, off for legacy);
        # explicit flags override. --use-facedetailer forces on, --no-facedetailer off.
        uf = None
        if args.use_facedetailer:
            uf = True
        if args.no_facedetailer:
            uf = False
        gen_custom(args.prompt, args.negative_prompt, args.tier, args.character, args.anchor, args.out, args.seed, args.filename, args.ip_adapter_weight,
                   pose_reference_path=args.pose_reference, controlnet_strength=args.controlnet_strength,
                   width=args.width, height=args.height,
                   use_facedetailer=uf, facedetailer_denoise=args.facedetailer_denoise,
                   facedetailer_backend=args.facedetailer_backend,
                   style_positive=args.style_positive, style_negative=args.style_negative,
                   checkpoint=args.checkpoint, lora_strength=args.lora_strength,
                   hq=not args.no_hq, character_lora_strength=args.character_lora_strength,
                   hires_denoise=args.hires_denoise, pose_name=args.pose,
                   zimage_lora=args.zimage_lora, zimage_lora_strength=args.zimage_lora_strength)
    elif args.mode == "gif":
        gen_gif(args.prompt, args.negative_prompt, args.tier, args.character, args.anchor, args.out, args.seed, args.frames,
                args.ip_adapter_weight, duration_ms=args.duration_ms, denoise=args.denoise,
                width=args.width, height=args.height,
                style_positive=args.style_positive, style_negative=args.style_negative,
                checkpoint=args.checkpoint, lora_strength=args.lora_strength)
    else:
        gen_test_suggestive(args.character, args.anchor, args.out, args.seed, args.ip_adapter_weight)


if __name__ == "__main__":
    # Run as a script this module is "__main__", so anything that later imports generate_character
    # by name (cloud_workflow, via the runpod backend) would load a SECOND copy whose UsageError is a
    # different class - and escape the except below as a traceback. Register this copy under its real
    # name first so there is only one.
    sys.modules.setdefault("generate_character", sys.modules[__name__])
    import cloud_video

    try:
        main()
    except cloud_video.CloudJobFailed as exc:
        raise SystemExit(f"雲端工作失敗：{exc}")
    except (UsageError, client.ComfyUIUnavailable) as exc:
        # Library code signals caller errors with UsageError and an unreachable server with
        # ComfyUIUnavailable; here both become exactly what `raise SystemExit(msg)` always did -
        # the message on stderr, exit code 1. Anything else still gets a traceback, because
        # anything else is a bug worth seeing in full.
        raise SystemExit(str(exc))
