"""Reference-picture img2img: FaceID nodes are removed (not zeroed), the sampler is fed from the LoRA."""

import pytest

import comfyui_client as client
import generate_character as gc


def test_plain_img2img_graph_has_no_faceid_and_is_fully_wired():
    wf = client.build_img2img_plain_workflow("p", "n", 7, "ref.png", 0.5, "out")
    assert not {"10", "11", "12"} & set(wf)
    assert not any("IPAdapter" in n["class_type"] for n in wf.values())
    assert wf["3"]["inputs"]["model"] == ["13", 0]
    assert wf["20"]["inputs"]["image"] == "ref.png"
    for node in wf.values():  # no dangling links to removed nodes
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert value[0] in wf


def test_denoise_is_clamped():
    assert client.build_img2img_plain_workflow("p", "n", 1, "r", 5, "o")["3"]["inputs"]["denoise"] == 1.0
    assert client.build_img2img_plain_workflow("p", "n", 1, "r", 0, "o")["3"]["inputs"]["denoise"] == 0.05


def test_sd15_and_zimage_are_refused(tmp_path):
    ref = tmp_path / "r.png"
    ref.write_bytes(b"x")
    for ckpt in (*client.SD15_CHECKPOINTS, *client.ZIMAGE_MODELS):
        with pytest.raises(gc.UsageError):
            gc.gen_reference_img2img("p", "", "safe", None, str(ref), str(tmp_path), 1, "s", 0.5, checkpoint=ckpt)


def test_inpaint_graph_masks_the_latent_and_composites_onto_the_original():
    wf = client.build_inpaint_workflow("p", "n", 7, "img.png", "mask.png", 0.75, 12, "out")
    assert wf["30"]["inputs"]["image"] == "mask.png"
    assert wf["31"]["inputs"]["expand"] == 12
    assert wf["3"]["inputs"]["latent_image"] == ["32", 0]
    assert wf["32"]["inputs"]["mask"] == ["31", 0]
    # the saved picture is the composite over the untouched original, not the raw VAE decode
    assert wf["9"]["inputs"]["images"] == ["33", 0]
    assert wf["33"]["inputs"]["destination"] == ["20", 0]
    assert not any("IPAdapter" in n["class_type"] for n in wf.values())
    for node in wf.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert value[0] in wf


def test_inpaint_refuses_non_sdxl_checkpoints(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    for ckpt in (*client.SD15_CHECKPOINTS, *client.ZIMAGE_MODELS):
        with pytest.raises(gc.UsageError):
            gc.gen_inpaint("p", "", "safe", None, str(img), str(img), str(tmp_path), 1, "s", checkpoint=ckpt)


def test_inpaint_feather_and_soften_add_nodes_only_when_on():
    plain = client.build_inpaint_workflow("p", "n", 1, "i", "m", 0.7, 12, "o")
    assert not {"34", "35", "36", "37"} & set(plain)
    assert plain["33"]["inputs"]["mask"] == ["31", 0] and plain["33"]["inputs"]["source"] == ["8", 0]
    soft = client.build_inpaint_workflow("p", "n", 1, "i", "m", 0.7, 12, "o", feather=8, soften=2)
    assert soft["33"]["inputs"]["mask"] == ["36", 0] and soft["33"]["inputs"]["source"] == ["37", 0]
    assert soft["32"]["inputs"]["mask"] == ["31", 0]  # sampling still sees the hard mask
    for node in soft.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert value[0] in soft


def test_inpaint_reshape_blanks_the_painted_pixels_and_samples_from_scratch():
    wf = client.build_inpaint_workflow("p", "n", 1, "i", "m", 0.5, 12, "o", reshape=True)
    assert wf["32"]["class_type"] == "VAEEncodeForInpaint"
    assert "21" not in wf and wf["3"]["inputs"]["denoise"] == 1.0
    assert wf["3"]["inputs"]["latent_image"] == ["32", 0]
    for node in wf.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert value[0] in wf


def test_fooocus_inpaint_graph_uses_the_patch_and_its_own_latent_and_conditioning():
    wf = client.build_inpaint_workflow("p", "n", 1, "i", "m", 0.7, 12, "o", fooocus=True)
    assert "21" not in wf and "32" not in wf  # the conditioning node encodes the picture itself
    assert wf["40"]["inputs"] == {"head": "fooocus_inpaint_head.pth", "patch": "inpaint_v26.fooocus.patch"}
    assert wf["41"]["inputs"]["mask"] == ["31", 0] and wf["41"]["inputs"]["pixels"] == ["20", 0]
    sampler = wf["3"]["inputs"]
    assert sampler["model"] == ["42", 0] and sampler["positive"] == ["41", 0] and sampler["negative"] == ["41", 1]
    assert sampler["latent_image"] == ["41", 3] and sampler["denoise"] == 0.7
    assert wf["9"]["inputs"]["images"] == ["33", 0]  # still pasted onto the untouched original
    assert (
        client.build_inpaint_workflow("p", "n", 1, "i", "m", 0.5, 12, "o", fooocus=True, reshape=True)["3"]["inputs"][
            "denoise"
        ]
        == 1.0
    )
    for node in wf.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert value[0] in wf


def test_fooocus_off_leaves_the_default_graph_alone():
    wf = client.build_inpaint_workflow("p", "n", 1, "i", "m", 0.7, 12, "o")
    assert not any(n["class_type"].startswith("INPAINT_") for n in wf.values())
    assert wf["3"]["inputs"]["model"] == ["13", 0] and wf["3"]["inputs"]["latent_image"] == ["32", 0]


def test_fooocus_inpaint_says_what_is_missing_before_any_work(tmp_path, monkeypatch):
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    monkeypatch.setattr(client, "fooocus_inpaint_missing", lambda: ["missing-file"])
    with pytest.raises(gc.UsageError, match="Fooocus 修補還缺"):
        gc.gen_inpaint("p", "", "safe", None, str(img), str(img), str(tmp_path), 1, "s", fooocus=True)
