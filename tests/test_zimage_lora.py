"""Optional model-only LoRA on the Z-Image txt2img graph (generate_character.py custom --zimage-lora), offline.

Pinned: with no LoRA the graph is the template untouched (no extra node), a LoRA sits between the loader and
ModelSamplingAuraFlow and nothing else moves, the age-safety negative still reaches the sampler, the graph passes
the shared checks the RunPod worker runs, a missing LoRA file fails with a message instead of a validation error,
and the flag is refused for every non-Z-Image checkpoint."""

import copy

import pytest

import comfyui_client as client
import generate_character as gc
import workflow_safety as ws

FILES = client.ZIMAGE_MODELS["z_image_turbo"]
NEG = f"lowres, {gc.AGE_SAFETY_NEGATIVE}"
LORA = "some_z_image_lora.safetensors"


def build(**kw):
    return client.build_zimage_txt2img_workflow("a portrait", NEG, 7, "stem", FILES, **kw)


def test_no_lora_leaves_the_template_graph_untouched():
    wf = build()
    assert "20" not in wf
    assert wf["13"]["inputs"]["model"] == ["10", 0]
    assert wf == build(lora=None) == build(lora=LORA, lora_strength=0)


def test_lora_is_wired_between_the_loader_and_the_sampling_shift():
    wf = build(lora=LORA, lora_strength=0.8)
    assert wf["20"] == {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {"model": ["10", 0], "lora_name": LORA, "strength_model": 0.8},
    }
    assert wf["13"]["inputs"]["model"] == ["20", 0]
    assert wf["3"]["inputs"]["model"] == ["13", 0]
    # everything except the one rewired link and the new node is the plain graph
    plain = build()
    rest = copy.deepcopy(wf)
    del rest["20"]
    rest["13"]["inputs"]["model"] = ["10", 0]
    assert rest == plain


def test_lora_graph_keeps_the_safety_negative_and_passes_the_worker_checks():
    wf = build(lora=LORA)
    ws.validate_graph(wf, "9")
    assert ws.check_negative_safety(wf, gc.AGE_SAFETY_NEGATIVE) == 1
    assert wf["3"]["inputs"]["cfg"] >= client.SAFETY_MIN_CFG


def test_cfg_floor_still_applies_with_a_lora():
    assert build(lora=LORA, cfg=1.0)["3"]["inputs"]["cfg"] == client.SAFETY_MIN_CFG


def test_submit_names_a_lora_file_comfyui_does_not_list(monkeypatch):
    monkeypatch.setattr(client, "zimage_missing_files", lambda model="z_image_turbo": [])
    monkeypatch.setattr(client, "_loader_options", lambda node, field: ["other.safetensors"])
    monkeypatch.setattr(client, "_submit_and_wait", lambda *a, **k: pytest.fail("must not submit"))
    with pytest.raises(RuntimeError, match=LORA):
        client.submit_txt2img_generation_zimage("p", NEG, 1, "stem", lora=LORA)


def test_submit_sends_the_lora_graph_when_the_file_is_listed(monkeypatch):
    sent = []
    monkeypatch.setattr(client, "zimage_missing_files", lambda model="z_image_turbo": [])
    monkeypatch.setattr(client, "_loader_options", lambda node, field: [LORA])
    monkeypatch.setattr(client, "_submit_and_wait", lambda wf, **k: sent.append(wf) or "out.png")
    assert client.submit_txt2img_generation_zimage("p", NEG, 1, "stem", lora=LORA, lora_strength=0.6) == "out.png"
    assert sent[0]["20"]["inputs"]["strength_model"] == 0.6


@pytest.mark.parametrize("checkpoint", ["pony", "juggernaut", "realistic_vision"])
def test_zimage_lora_is_refused_for_other_checkpoints(checkpoint, tmp_path):
    assert checkpoint in client.CHECKPOINTS
    with pytest.raises(gc.UsageError, match="z_image_turbo"):
        gc.gen_custom(
            "a portrait", None, "sfw", None, None, str(tmp_path), 1, None, 0.8, checkpoint=checkpoint, zimage_lora=LORA
        )
