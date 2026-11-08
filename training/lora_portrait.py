"""Type a prompt, get a Z-Image picture with the male-portrait LoRA applied. Double-click lora_portrait.bat, or:

    ComfyUI\\.venv\\Scripts\\python.exe training\\lora_portrait.py "your prompt" [--strength 0.6] [--count 2]

With no prompt on the command line it asks for one (empty line quits). It goes through gen_custom, so the age-safety
negatives and the cfg floor apply exactly as in every other path; ComfyUI is started if it is not running (and stopped
again afterwards if this script started it, so the 12 GB it holds is released); every picture waits for the card to be
at or below gpu_guard.IMAGE_START_MAX_C first.

The LoRA is a community file with an unknown licence: results are for internal testing until that is checked. Measured
2026-10-19: without a nationality word it pulls faces toward European/Mediterranean; "East Asian" in the prompt
overrides that at strength 0.6 and 1.0 (outputs/lora_test/compare_east_asian.png)."""

import argparse
import os
import random
import sys
import time

import comfyui_client as client
import generate_character as gc
import gpu_guard

LORA_FILE = "male_portrait_zimage.safetensors"
DEFAULT_STRENGTH = 0.6  # 0.6 already carries most of the effect; 1.0 only adds a little more
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "lora_portrait")
HINT = "提示：沒寫國籍／膚色時，這個 LoRA 會偏向歐洲臉；要亞洲臉請在 prompt 寫 East Asian。"


def make_pictures(prompt, count, strength, seed=None, out_dir=OUT_DIR, log=print):
    """Generate `count` pictures of one prompt (seed, seed+1, ...). Returns the saved paths."""
    seed = random.randint(1, 2**31 - 1) if seed is None else seed
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    paths = []
    for i in range(count):
        gpu_guard.wait_until_cool(log=log)
        stem = f"{stamp}_seed{seed + i}"
        t = time.time()
        gc.gen_custom(prompt, "", "safe", None, None, out_dir, seed + i, stem, client.IP_ADAPTER_WEIGHT,
                      checkpoint="z_image_turbo", zimage_lora=LORA_FILE, zimage_lora_strength=strength)
        path = os.path.join(out_dir, f"{stem}.png")
        log(f"  [{i + 1}/{count}] {path}  ({time.time() - t:.0f} 秒)")
        paths.append(path)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prompt", nargs="?", help="omit to be asked interactively")
    ap.add_argument("--strength", type=float, default=DEFAULT_STRENGTH, help=f"LoRA strength (default {DEFAULT_STRENGTH})")
    ap.add_argument("--count", type=int, default=1, help="pictures per prompt (seed, seed+1, ...)")
    ap.add_argument("--seed", type=int, default=None, help="default: random")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--no-open", action="store_true", help="do not open the pictures when done")
    args = ap.parse_args(argv)

    started = None
    try:
        if not client.is_server_running():
            print("ComfyUI 尚未啟動，正在啟動（第一次要等一下）...")
            started = client.start_server()
        print(HINT)
        prompt = args.prompt
        while True:
            if prompt is None:
                prompt = input("\nprompt（直接按 Enter 結束）> ").strip()
                if not prompt:
                    break
            try:
                paths = make_pictures(prompt, args.count, args.strength, args.seed, args.out)
            except (gc.UsageError, client.ComfyUIUnavailable, gpu_guard.GpuBusy, RuntimeError) as exc:
                print(f"失敗：{exc}")
                paths = []
            if not args.no_open:
                for p in paths:
                    os.startfile(p)
            if args.prompt is not None:
                break
            prompt = None
    finally:
        if started is not None and started.poll() is None:
            started.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
