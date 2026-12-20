"""Make a Z-Image LoRA dataset from an existing kohya one: copy the pictures and have the local Qwen write sentence
captions (the old ones are booru tags listing what was *asked for*, which is not always what was drawn).

    ComfyUI\\.venv\\Scripts\\python.exe training\\lora_captions.py datasets\\wanling datasets\\wanling_zimage --trigger wanling

The face is left out of the captions on purpose: what a caption does not name is what the LoRA learns as the trigger.
Pictures that already have a caption are skipped, so an interrupted run can simply be started again."""

import argparse
import base64
import io
import shutil
from pathlib import Path

import gpu_topology
import h3_idea
import requests
from PIL import Image

SYSTEM = (
    "You write training captions for an image model. Describe ONLY what is visible, in one or two plain English "
    "sentences, at most 55 words: framing (close-up, half-body, full body), viewing angle and pose, where the eyes look, "
    "hairstyle, clothing with colours, background, lighting. Do NOT describe the face, facial features, skin, age, "
    "ethnicity, body shape or attractiveness. Start with 'a woman'. No preamble, no quotes."
)


def caption(path, base, model):
    im = Image.open(path).convert("RGB")
    im.thumbnail((768, 768))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.2, "num_ctx": gpu_topology.llm_num_ctx()},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Caption this picture.", "images": [base64.b64encode(buf.getvalue()).decode()]},
        ],
    }
    r = requests.post(f"{base}/api/chat", json=body, timeout=300)
    r.raise_for_status()
    return " ".join(r.json()["message"]["content"].split()).strip(' "')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", type=Path)
    ap.add_argument("target", type=Path)
    ap.add_argument("--trigger", required=True, help="word that will call the character, put first in every caption")
    args = ap.parse_args(argv)

    model = h3_idea.current_model()
    started = None
    try:
        base, _ = h3_idea.find_ollama()
    except h3_idea.IdeaError:
        started = h3_idea.start_own_ollama(model)
        base, _ = h3_idea.find_ollama(url=h3_idea.own_url())
    args.target.mkdir(parents=True, exist_ok=True)
    try:
        pictures = sorted(args.source.glob("*.png"))
        for i, src in enumerate(pictures, 1):
            txt = args.target / f"{src.stem}.txt"
            if txt.exists():
                continue
            text = caption(src, base, model)
            if not text:
                raise SystemExit(f"Qwen 對 {src.name} 沒有回覆，停止。")
            shutil.copy2(src, args.target / src.name)
            txt.write_text(f"{args.trigger}, {text}\n", encoding="utf-8")
            print(f"[{i}/{len(pictures)}] {src.name}: {text}", flush=True)
    finally:
        if started is not None:
            started.terminate()


if __name__ == "__main__":
    main()
