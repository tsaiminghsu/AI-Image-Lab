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
