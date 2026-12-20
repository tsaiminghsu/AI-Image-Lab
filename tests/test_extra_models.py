"""extra_models: the graphs of the three tried models, offline. What is pinned is the project's safety rule - the negative
prompt with the age safety terms reaches the sampler and cfg stays at the floor, though both distilled recipes use 1.0 -
and that these graphs stay refused for cloud workflows."""

import chat_target as ct
import extra_models as em
import pytest

import comfyui_client as client
import generate_character as gc
import workflow_safety as ws

NEG = f"lowres, {gc.AGE_SAFETY_NEGATIVE}"


def sampler(wf):
    """The node that carries cfg, and the two text nodes its conditioning comes from."""
    node = wf["3"]["inputs"]
    return node["cfg"], wf[node["positive"][0]], wf[node["negative"][0]]


@pytest.mark.parametrize("key", sorted(em.MODELS))
def test_the_negative_prompt_reaches_the_sampler_at_the_cfg_floor(key):
    wf = em.build(key, "a woman by the sea", NEG, 7, "stem", cfg=1.0)
    cfg, positive, negative = sampler(wf)
    assert cfg == client.SAFETY_MIN_CFG
    assert positive["inputs"]["text"] == "a woman by the sea"
    assert negative["class_type"] == "CLIPTextEncode" and gc.AGE_SAFETY_NEGATIVE in negative["inputs"]["text"]
    assert not any(n["class_type"] == "ConditioningZeroOut" for n in wf.values())
    assert wf["9"]["class_type"] == "SaveImage" and client.enforce_min_cfg(wf) == []


@pytest.mark.parametrize("key", sorted(em.MODELS))
def test_every_link_points_at_a_node_and_the_sizes_are_set(key):
    wf = em.build(key, "p", NEG, 1, "stem")
    for node in wf.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert value[0] in wf
    assert (wf["5"]["inputs"]["width"], wf["5"]["inputs"]["height"]) == (em.MODELS[key]["width"], em.MODELS[key]["height"])


def test_a_negative_prompt_without_the_safety_terms_is_refused():
    with pytest.raises(gc.UsageError):
        em.build("flux2_klein", "p", "lowres", 1, "stem")


def test_generate_builds_the_safety_negative_and_screens_the_wording(captured_submit):
    em.generate("flux2_klein", "a woman reading in a library", 3, "stem")
    assert gc.AGE_SAFETY_NEGATIVE in captured_submit[-1]["wf"]["7"]["inputs"]["text"]
    with pytest.raises(gc.UsageError):
        em.generate("flux2_klein", "a nude portrait", 3, "stem")
    assert len(captured_submit) == 1


@pytest.mark.parametrize("key", ["flux2_klein", "hidream_o1"])
def test_the_new_samplers_stay_refused_for_cloud_workflows(key):
    with pytest.raises(ws.WorkflowRejected):
        ws.validate_graph(em.build(key, "p", NEG, 1, "stem"), "9")


def test_the_chat_knows_each_model_and_finds_its_files():
    for key in em.MODELS:
        assert key in ct.TARGETS and key in ct.LOCAL_SENTENCE_TARGETS
        assert ct.FILES[key][0] == em.files(key)[0]


def test_quotes_around_the_whole_block_are_removed_and_quoted_words_inside_are_kept():
    wrapped = '```prompt\n"A woman in a cafe."\n```'
    assert ct.clean(wrapped, "flux2_klein") == "```prompt\nAn East Asian woman in a cafe.\n```"
    signs = '```prompt\n"OPEN" is on the door and the cup says "TEA"\n```'
    assert '"OPEN"' in ct.clean(signs, "flux2_klein") and '"TEA"' in ct.clean(signs, "flux2_klein")


@pytest.mark.parametrize(
    ("said", "key"),
    [
        ("用 Z-Image Base 畫", "zimage_base"),
        ("Z-Image 完整版", "zimage_base"),
        ("Z-Image Turbo", "zimage"),
        ("給 flux.2 klein 的 prompt", "flux2_klein"),
        ("HiDream-O1", "hidream_o1"),
    ],
)
def test_a_message_names_the_model(said, key):
    assert ct.named_target(said) == key
