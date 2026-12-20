"""prompt_compare: old vs new chat rules on fixed scenes. No GPU, no Qwen, no ComfyUI."""

import json
import os

import chat_target as ct
import generate_character as gc
import prompt_compare as pcmp
import pytest

SCENES = pcmp.load_scenes()


def scene(ident):
    return next(s for s in SCENES if s["id"] == ident)


def test_the_scenes_are_many_and_cover_every_rule():
    assert len(SCENES) >= 15
    focus = {f for s in SCENES for f in s["focus"]}
    assert {"framing", "solo", "group", "nobody", "text", "layout", "looks", "local"} <= focus
    assert {ct.asked_framing(s["ask"]) for s in SCENES} >= {"portrait", "upper body", "cowboy shot", "full body"}
    assert {s["people"] for s in SCENES} == {0, 1, 2}


def test_every_scene_passes_the_screen():
    for s in SCENES:
        ct.screen(s["ask"])


def test_the_old_rules_are_put_back():
    before = dict(ct.TARGETS), ct._solo, ct._frame_tags, ct._frame_sentence
    with pcmp.old_rules():
        assert ct.TARGETS["pony"].wording == pcmp.OLD_WORDING["pony"]
        assert ct.TARGETS["sdxl"] == before[0]["sdxl"]  # only the three models compared change
    assert (dict(ct.TARGETS), ct._solo, ct._frame_tags, ct._frame_sentence) == before
    with pytest.raises(RuntimeError), pcmp.old_rules():
        raise RuntimeError
    assert dict(ct.TARGETS) == before[0]


def test_old_rules_have_no_solo_or_framing_and_new_rules_do():
    reply = "```prompt\n1woman, coat, half body, street\n```"
    with pcmp.old_rules():
        old = ct.clean(reply, "pony", asked="雨後台北，半身")
    new = ct.clean(reply, "pony", asked="雨後台北，半身")
    assert "solo" not in old and "half body" in old
    assert "1woman, solo, east asian, upper body" in new


def test_the_same_seed_for_both_rule_sets_and_every_model():
    seeds = {pcmp.seed_for(SCENES, s["id"]) for s in SCENES}
    assert len(seeds) == len(SCENES)
    ids = [s["id"] for s in SCENES]
    assert pcmp.qwen_seed(SCENES, ids[0], "pony") != pcmp.qwen_seed(SCENES, ids[0], "zimage")


def test_jobs_are_grouped_by_model():
    got = [m for _, m, _ in pcmp.jobs(SCENES[:3], list(pcmp.MODELS))]
    assert got == sorted(got, key=list(pcmp.MODELS).index)
    assert len(got) == 3 * 3 * 2


def test_unknown_names_are_errors():
    with pytest.raises(gc.UsageError):
        pcmp.pick(SCENES, ["nope"], None)
    with pytest.raises(gc.UsageError):
        pcmp.pick(SCENES, None, ["sdxl"])
    with pytest.raises(gc.UsageError):
        pcmp.run_dir("../x")


def test_the_seed_is_added_to_what_qwen_gets():
    sent = []
    post = pcmp.seeded_post(42, lambda url, json, timeout: sent.append(json))
    post("u", json={"options": {"temperature": 0.6, "num_ctx": 8192}}, timeout=1)
    assert sent[0]["options"] == {"temperature": 0.6, "num_ctx": 8192, "seed": 42}


def fake_chat(replies):
    """A stand-in for prompt_chat.chat that answers per target and records the system wording in use."""
    seen = []

    def chat(history, message, *, target, post):
        seen.append((target, ct.TARGETS[target].wording, message))
        return ct.clean(replies[target], target, asked=message)

    return chat, seen


REPLIES = {
    "pony": "```prompt\n1woman, coat, full body, street\n```",
    "zimage": "```prompt\nA woman in her twenties on a street.\n```",
    "qwen_image": "```prompt\nA realistic photograph of a woman on a street.\n```",
}


def test_prompts_are_asked_once_per_scene_model_and_rules_and_saved(tmp_path):
    chat, seen = fake_chat(REPLIES)
    chosen = [scene("halfbody_rain"), scene("two_friends_beach")]
    data = pcmp.make_prompts(
        chosen, list(pcmp.MODELS), str(tmp_path), chat=chat, sleep=lambda s: None, log=lambda m: None
    )
    assert len(data) == len(seen) == 2 * 3 * 2
    assert {w for t, w, _ in seen if t == "pony"} == {pcmp.OLD_WORDING["pony"], ct.TARGETS["pony"].wording}
    rain_old = data["halfbody_rain|pony|old"]
    rain_new = data["halfbody_rain|pony|new"]
    assert rain_old["checks"] == {"構圖": False, "solo": False}
    assert rain_new["checks"] == {"構圖": True, "solo": True}
    assert data["two_friends_beach|pony|new"]["checks"]["沒有 solo"]
    assert data["halfbody_rain|zimage|new"]["checks"] == {"構圖": True}
    saved = json.load(open(tmp_path / "prompts.json", encoding="utf-8"))
    assert saved.keys() == data.keys()
    again, seen_again = fake_chat(REPLIES)
    pcmp.make_prompts(chosen, list(pcmp.MODELS), str(tmp_path), chat=again, sleep=lambda s: None, log=lambda m: None)
    assert seen_again == []  # nothing asked twice


def test_a_failed_question_is_recorded_and_not_drawn(tmp_path):
    def chat(history, message, *, target, post):
        raise pcmp.pc.ChatError("Ollama 沒回應")

    pcmp.make_prompts([scene("empty_bookstore")], ["pony"], str(tmp_path), chat=chat, sleep=lambda s: None,
                      log=lambda m: None)  # fmt: skip
    prompts = json.load(open(tmp_path / "prompts.json", encoding="utf-8"))
    assert "Ollama" in prompts["empty_bookstore|pony|old"]["error"]
    assert pcmp.pending([scene("empty_bookstore")], ["pony"], str(tmp_path), prompts) == []


@pytest.mark.parametrize(
    ("ident", "model", "prompt", "expected"),
    [
        ("empty_bookstore", "pony", "no humans, scenery, bookstore", {"沒有人物字": True}),
        ("empty_bookstore", "zimage", "A bookstore where a woman reads.", {"沒有人物字": False}),
        ("sign_zh_cafe", "zimage", 'A cafe with a sign that reads "小日子".', {"沒有人物字": True, "字": True}),
        ("sign_zh_cafe", "zimage", "A cafe with a sign.", {"沒有人物字": True, "字": False}),
        (
            "sign_en_florist",
            "qwen_image",
            'A woman under a sign reading "BLOOM", waist up.',
            {"構圖": True, "字": True},
        ),
        ("product_coffee", "pony", "no humans, scenery, coffee, croissant", {"沒有人物字": True}),
    ],
)
def test_text_checks(ident, model, prompt, expected):
    assert pcmp.checks(scene(ident), model, prompt) == expected


def test_render_uses_the_shared_assembly_and_one_seed(tmp_path):
    chat, _ = fake_chat(REPLIES)
    chosen = [scene("halfbody_rain")]
    pcmp.make_prompts(chosen, ["pony", "zimage"], str(tmp_path), chat=chat, sleep=lambda s: None, log=lambda m: None)
    sent = []

    def send(model, req, prefix):
        sent.append((model, req))
        raw = tmp_path / f"{prefix}.png"
        raw.write_bytes(b"png")
        return str(raw)

    made = pcmp.render(chosen, ["pony", "zimage"], str(tmp_path), send=send, server_up=lambda: True, log=lambda m: None)
    assert len(made) == 4 and {r["seed"] for _, r in sent} == {pcmp.seed_for(SCENES, "halfbody_rain")}
    for model, req in sent:
        assert gc.AGE_SAFETY_NEGATIVE in req["negative_prompt"]
    assert any(m == "pony" and req["prompt"].startswith(gc.PONY_QUALITY_TAGS) for m, req in sent)
    assert os.path.isfile(pcmp.image_path(str(tmp_path), chosen[0], "pony", "new"))
    assert pcmp.render(chosen, ["pony", "zimage"], str(tmp_path), send=send, server_up=lambda: False) == []


def test_render_refuses_without_comfyui(tmp_path):
    chat, _ = fake_chat(REPLIES)
    pcmp.make_prompts([scene("halfbody_rain")], ["pony"], str(tmp_path), chat=chat, sleep=lambda s: None,
                      log=lambda m: None)  # fmt: skip
    with pytest.raises(gc.UsageError):
        pcmp.render([scene("halfbody_rain")], ["pony"], str(tmp_path), send=None, server_up=lambda: False)


def test_a_group_or_a_sign_lifts_only_the_quality_negatives():
    group = pcmp.build_request(scene("two_friends_beach"), "zimage", "two women walking", 1)
    one = pcmp.build_request(scene("halfbody_rain"), "zimage", "a woman", 1)
    assert gc.SOLO_NEGATIVE in one["negative_prompt"] and gc.SOLO_NEGATIVE not in group["negative_prompt"]
    assert gc.AGE_SAFETY_NEGATIVE in group["negative_prompt"]


def test_the_sheet_shows_both_rule_sets_side_by_side(tmp_path):
    chat, _ = fake_chat(REPLIES)
    chosen = [scene("halfbody_rain")]
    pcmp.make_prompts(chosen, ["pony"], str(tmp_path), chat=chat, sleep=lambda s: None, log=lambda m: None)
    page = pcmp.sheet_html(chosen, ["pony"], str(tmp_path))
    assert page.count("<figure>") == 2 and "舊規則" in page and "新規則" in page and "未生成" in page
    assert "腰部以上" in page and "✓ solo" in page and "✗ solo" in page


def test_dry_run_spends_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pcmp, "RUNS_DIR", str(tmp_path))
    pcmp.main(["--run", "t", "--models", "pony", "render", "--dry-run"])
    assert "未動用 GPU" in capsys.readouterr().out
    assert not (tmp_path / "t").exists()
