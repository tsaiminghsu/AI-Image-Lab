"""Three more open picture models, tried next to the ones the GUI offers: Z-Image (the full model), FLUX.2 klein 4B
and HiDream-O1 Dev (downloaded 2026-11-28 from Hugging Face's Comfy-Org repos; Apache-2.0, Apache-2.0, MIT).

Local only, no gradio and no torch. The graphs follow ComfyUI's own templates with two differences: the negative
prompt is always a CLIPTextEncode wired to the sampler (the klein template zeroes it out), and cfg never goes below
client.SAFETY_MIN_CFG (both distilled recipes use 1.0, where ComfyUI drops the negative prompt and the age-safety
terms with it). klein and HiDream-O1 need samplers (CFGGuider, SamplerCustom) that workflow_safety deliberately does
not allow for cloud workflows, so these graphs are refused there; that stays as it is.

generate() is the only way in for callers: it screens the wording and builds the negative prompt itself.
"""

import chat_target
import comfyui_client as client
import generate_character as gc

WIDTH, HEIGHT = 832, 1216
TIMEOUT_SECONDS = 1800

MODELS = {
    "zimage_base": dict(
        label="Z-Image", unet="z_image_int8_convrot.safetensors", text_encoder="qwen_3_4b.safetensors",
        vae="ae.safetensors", steps=30, cfg=4.0, width=WIDTH, height=HEIGHT,
    ),
    "flux2_klein": dict(
        label="FLUX.2 klein 4B", unet="flux-2-klein-4b.safetensors", text_encoder="qwen_3_4b.safetensors",
        vae="flux2-vae.safetensors", steps=4, cfg=client.SAFETY_MIN_CFG, width=WIDTH, height=HEIGHT,
    ),
    # trained at about 4 megapixels, lower sizes go off its distribution: twice the others' width and height
    "hidream_o1": dict(
        label="HiDream-O1 Dev", checkpoint="hidream_o1_image_dev_fp8_scaled.safetensors", steps=28,
        cfg=client.SAFETY_MIN_CFG, noise_scale=7.6, width=2 * WIDTH, height=2 * HEIGHT,
    ),
}  # fmt: skip
# model key -> ((folder under ComfyUI/models, file), ...) that must all be there
FILE_FOLDERS = {"unet": "diffusion_models", "text_encoder": "text_encoders", "vae": "vae", "checkpoint": "checkpoints"}


def files(key):
    """(folder, name) of every file this model loads."""
    return tuple((folder, MODELS[key][field]) for field, folder in FILE_FOLDERS.items() if field in MODELS[key])


def _node(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


def _prompts(clip, prompt, negative):
    return {"6": _node("CLIPTextEncode", clip=clip, text=prompt), "7": _node("CLIPTextEncode", clip=clip, text=negative)}


def _loaders(spec, clip_type):
    return {
        "10": _node("UNETLoader", unet_name=spec["unet"], weight_dtype="default"),
        "11": _node("CLIPLoader", clip_name=spec["text_encoder"], type=clip_type, device="default"),
        "12": _node("VAELoader", vae_name=spec["vae"]),
    }


def build(key, prompt, negative_prompt, seed, filename_prefix, width=None, height=None, steps=None, cfg=None):
    """The filled graph for MODELS[key], no I/O beyond the Z-Image template. The negative prompt must carry the age
    safety terms; cfg is raised to the safety floor."""
    if gc.AGE_SAFETY_NEGATIVE not in negative_prompt:
        raise gc.UsageError("the negative prompt is missing the age safety terms")
    spec = MODELS[key]
    width, height = client._round16(width or spec["width"]), client._round16(height or spec["height"])
    steps = steps or spec["steps"]
    cfg = max(spec["cfg"] if cfg is None else cfg, client.SAFETY_MIN_CFG)
    save = _node("SaveImage", images=["8", 0], filename_prefix=filename_prefix)
    if key == "zimage_base":  # the Turbo graph with the full model's files, steps and cfg
        return client.build_zimage_txt2img_workflow(
            prompt, negative_prompt, seed, filename_prefix, spec, width=width, height=height, steps=steps, cfg=cfg
        )
    if key == "flux2_klein":
        return {
            **_loaders(spec, "flux2"),
            **_prompts(["11", 0], prompt, negative_prompt),
            "5": _node("EmptyFlux2LatentImage", width=width, height=height, batch_size=1),
            "20": _node("KSamplerSelect", sampler_name="euler"),
            "21": _node("Flux2Scheduler", steps=steps, width=width, height=height),
            "22": _node("RandomNoise", noise_seed=seed),
            "3": _node("CFGGuider", model=["10", 0], positive=["6", 0], negative=["7", 0], cfg=cfg),
            "23": _node("SamplerCustomAdvanced", noise=["22", 0], guider=["3", 0], sampler=["20", 0],
                        sigmas=["21", 0], latent_image=["5", 0]),
            "8": _node("VAEDecode", samples=["23", 0], vae=["12", 0]),
            "9": save,
        }  # fmt: skip
    return {
        "4": _node("CheckpointLoaderSimple", ckpt_name=spec["checkpoint"]),
        "13": _node("ModelNoiseScale", model=["4", 0], noise_scale=spec["noise_scale"]),
        **_prompts(["4", 1], prompt, negative_prompt),
        "5": _node("EmptyHiDreamO1LatentImage", width=width, height=height, batch_size=1),
        "20": _node("SamplerLCM", s_noise=1.0, s_noise_end=1.0, noise_clip_std=2.5),
        "21": _node("BasicScheduler", model=["13", 0], scheduler="normal", steps=steps, denoise=1.0),
        "3": _node("SamplerCustom", model=["13", 0], add_noise=True, noise_seed=seed, cfg=cfg, positive=["6", 0],
                   negative=["7", 0], sampler=["20", 0], sigmas=["21", 0], latent_image=["5", 0]),
        "8": _node("VAEDecode", samples=["3", 0], vae=["4", 2]),
        "9": save,
    }  # fmt: skip


def generate(key, prompt, seed, filename_prefix, **sizes):
    """One safe-tier picture on the local ComfyUI; returns the saved file's path. Raises gc.UsageError for wording the
    screen refuses."""
    chat_target.screen(prompt)
    full, negative = gc._build_prompt_and_negative(prompt, "", "safe", None, None, None, None)
    wf = build(key, full, negative, seed, filename_prefix, **sizes)
    return client._submit_and_wait(wf, timeout_seconds=TIMEOUT_SECONDS)
