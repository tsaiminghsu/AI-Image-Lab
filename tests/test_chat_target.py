"""chat_target: the reply language and target model of the Qwen prompt chat."""

import chat_target as ct
import prompt_chat as pc
import pytest


class Reply:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": self.text}}


class Tags:
    status_code = 200

    def raise_for_status(self):
        pass

    def json(self):
        return {"models": [{"name": "m"}]}


def ask(message, history=(), reply="ok", **kw):
    sent = []

    def post(url, json, timeout):
        sent.append(json["messages"])
        return Reply(reply)

    out = pc.chat(list(history), message, model="m", post=post, get=lambda *a, **k: Tags(), starter=None, **kw)
    return out, sent[0]


def test_nothing_chosen_leaves_the_chat_as_it_was():
    _, messages = ask("幫我寫一個海邊的畫面")
    assert messages[0]["content"].startswith(pc.SYSTEM)
    assert messages[-1]["content"] == "幫我寫一個海邊的畫面"


@pytest.mark.parametrize("text", ["我要英文", "請用英文回答", "改用英文", "不要中文", "answer in English", "英文就好"])
def test_asking_for_english_is_heard(text):
    assert ct.asked_language(text) == "en"


@pytest.mark.parametrize("text", ["用中文回答", "不要英文", "別用英文"])
def test_asking_for_chinese_is_heard(text):
    assert ct.asked_language(text) == "zh"


def test_a_wish_holds_for_later_turns_until_changed():
    history = [{"role": "user", "content": "之後都用英文"}, {"role": "assistant", "content": "好"}]
    assert ct.resolve(history, "換成黃昏")[0] == "en"
    assert ct.resolve(history, "改用中文")[0] == "zh"


def test_a_dropdown_beats_the_words():
    assert ct.resolve([], "用中文，給 pony 的", lang="en", target="zimage") == ("en", "zimage")


def test_a_model_is_named_only_when_there_is_exactly_one():
    assert ct.named_target("用Pony模型畫") == "pony"
    assert ct.named_target("給 Z-Image 的 prompt") == "zimage"
    assert ct.named_target("pony 和 zimage 哪個好") is None
    assert ct.named_target("I want a swan on a lake") is None


def test_english_replaces_the_chinese_instruction_instead_of_adding_to_it():
    _, messages = ask("我要英文", lang="en")
    system = messages[0]["content"]
    assert "outside the block in English" in system and "Talk with the user in Traditional Chinese" not in system
    assert "Reply in English." in messages[-1]["content"]


@pytest.mark.parametrize("target", list(ct.TARGETS))
def test_every_model_gets_its_own_block_and_keeps_the_rules(target):
    system = ct.system_prompt(None, target)
    assert f"```{ct.TARGETS[target].kind}" in system and ct.TARGETS[target].wording in system
    assert "no nudity or sexual content; no real people" in system and "never a child or a teenager" in system


def test_a_model_that_cannot_read_chinese_gets_an_english_block():
    assert "inside the block is written in English" in ct.system_prompt("zh", "pony")
    assert "inside the block is written in Traditional Chinese" in ct.system_prompt("zh", "zimage")


@pytest.mark.parametrize("message", ["a nude woman on the beach", "two schoolgirls in a park"])
def test_the_targeted_path_screens_the_message(message):
    with pytest.raises(pc.ChatBlocked):
        ask(message, lang="en")


def test_the_targeted_path_screens_the_reply():
    with pytest.raises(pc.ChatBlocked):
        ask("海邊", reply="```prompt\nnude woman, beach\n```", target="pony")


def test_the_director_desk_format_is_left_alone():
    _, messages = ask("片頭用英文", format_text="DESK", lang="en")
    assert "DESK" in messages[0]["content"] and messages[-1]["content"] == "片頭用英文"


def test_clean_recovers_unclosed_quoted_sentence_block():
    raw = '```prompt\n"25-year-old man brewing coffee in a warm kitchen, medium shot"'
    cleaned = ct.clean(raw, "hidream_o1", asked="溫暖廚房裡手沖咖啡的成年男性，半身")
    assert cleaned.startswith("```prompt\n") and cleaned.endswith("\n```")
    assert "East Asian man" in cleaned and not cleaned.splitlines()[1].startswith('"')


def test_the_dropdown_lists_only_installed_models(tmp_path):
    assert ct.target_choices(str(tmp_path)) == [("目標模型：自動", "auto")]
    for key in ("qwen_image", "animatediff"):
        folder, name = ct.FILES[key][0]
        (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / folder / name).write_bytes(b"")
    assert sorted(ct.installed(str(tmp_path))) == ["animatediff", "qwen_image"]


def test_every_model_has_files_and_a_name():
    assert set(ct.FILES) == set(ct.TARGETS) == set(ct._NAMES)


@pytest.mark.parametrize(
    ("text", "key"),
    [("給 CyberRealistic Pony 的", "pony"), ("用 cyberrealistic 畫", "sd15"), ("Qwen-Image 的 prompt", "qwen_image")],
)
def test_installed_model_names_are_recognised(text, key):
    assert ct.named_target(text) == key


def test_a_block_is_the_whole_reply_and_the_repeat_around_it_goes():
    reply = "A woman by the sea.\n\n```prompt\nA woman by the sea.\n```\nWant another?"
    assert ask("海邊", reply=reply, lang="en", target="zimage")[0] == "```prompt\nAn East Asian woman by the sea.\n```"


def test_a_settings_reply_keeps_its_words():
    reply = "改好了\n```prompt\nA beach.\n```"
    assert ask("海邊", reply=reply, lang="en", system_extra="SETTINGS")[0] == reply
    assert ct.clean(reply + "\n```settings\n{}\n```", None).startswith("改好了")


def test_an_answer_without_a_block_is_untouched():
    assert ct.clean("CFG controls how strictly the prompt is followed.", "pony").startswith("CFG")


def test_a_tag_list_loses_quality_entries_and_what_is_past_the_limit():
    body = "1woman, 8k, photorealistic, highly detailed, detailed hands, " + ", ".join(f"tag{i} x" for i in range(30))
    out = pc.extract_block(ct.clean(f"```prompt\n{body}\n```", "pony"))
    assert (
        out.startswith("1woman, solo, east asian, detailed hands, tag0 x")
        and "8k" not in out
        and "realistic" not in out
    )
    assert len(out.split()) <= ct.TARGETS["pony"].max_words


def test_sentences_are_not_cut():
    text = "```prompt\n" + "A long quiet sentence, with commas, and more. " * 10 + "\n```"
    assert pc.extract_block(ct.clean(text, "zimage")).count("sentence") == 10


@pytest.mark.parametrize("message", ["一間沒有人的海邊書店", "an empty street with no people in it"])
def test_a_scene_without_people_is_said_again_at_the_end(message):
    _, messages = ask(message, lang="en", target="pony")
    assert "Nobody is in this picture" in messages[-1]["content"] and "no humans, scenery" in messages[-1]["content"]


def test_a_drone_is_not_an_empty_scene():
    assert "Nobody" not in ct.reminder("en", "pony", "一台無人機飛過海面")


def test_a_models_name_is_not_a_tag():
    out = ct.clean("```prompt\n1woman, SDXL, Pony, Juggernaut style, SDXL Juggernaut style, pony tail\n```", "pony")
    assert pc.extract_block(out) == "1woman, solo, east asian, pony tail"


def test_an_english_block_becomes_plain_ascii_and_a_chinese_one_does_not():
    assert pc.extract_block(ct.clean("```prompt\nA café — the barista’s cup.\n```", "zimage")) == (
        "A cafe - the barista's cup."
    )
    assert pc.extract_block(ct.clean("```prompt\n哖啡館，早晨。\n```", "zimage")) == ("哖啡館，早晨。")


def test_a_negation_or_a_resolution_is_not_a_tag():
    body = "no humans, scenery, no man, no woman, no people, 8k resolution, high resolution, window"
    assert pc.extract_block(ct.clean(f"```prompt\n{body}\n```", "pony")) == "no humans, scenery, window"


def test_counting_tags_say_adult():
    out = ct.clean("```prompt\n1girl, 25 years old, 1Boy, girlfriend jeans\n```", "sd15")
    assert pc.extract_block(out) == "1woman, east asian, 25 years old, 1man, girlfriend jeans"


def tags(body, target="pony", asked=""):
    return pc.extract_block(ct.clean(f"```prompt\n{body}\n```", target, asked=asked))


@pytest.mark.parametrize("target", ct.LOCAL_TARGETS)
def test_a_person_in_taipei_is_east_asian_on_a_taiwanese_street(target):
    solo = "solo, " if target == "pony" else ""
    assert tags("1woman, trench coat, Taipei street after rain", target) == (
        f"1woman, {solo}east asian, taiwanese street, chinese shop signs, trench coat, Taipei street after rain"
    )


def test_what_was_typed_names_the_place_too():
    assert tags("1man, coat, rainy night", asked="台北的巷子") == (
        "1man, solo, east asian, taiwanese street, chinese shop signs, coat, rainy night"
    )


def test_an_indoor_place_in_taiwan_gets_no_street():
    assert tags("1woman, cafe", asked="台南的咖啡廳") == "1woman, solo, east asian, taiwan, cafe"


def test_other_looks_that_were_asked_for_stay():
    assert "east asian" not in tags("1woman, coat", asked="金髮的外國女生")
    assert "east asian" not in tags("1woman, european, coat")
    assert tags("1woman, Asian woman, coat") == "1woman, solo, Asian woman, coat"


def test_a_scene_without_people_gets_the_place_and_no_face():
    assert tags("no humans, scenery, bookstore", asked="台灣的街角書店") == (
        "no humans, scenery, taiwanese street, chinese shop signs, bookstore"
    )
    assert tags("no humans, scenery, bookstore") == "no humans, scenery, bookstore"


def test_other_models_get_no_local_tags():
    assert tags("1woman, Taipei street", "sdxl") == "1woman, east asian, Taipei street"


def test_the_chat_passes_what_was_typed():
    out, _ = ask("台北街頭", reply="```prompt\n1woman, rain\n```", target="pony", lang="en")
    assert "east asian, taiwanese street" in out


# --- CyberRealistic Pony / Z-Image Turbo / Qwen-Image wording (2026-11-26) ---


@pytest.mark.parametrize("target", ["pony", "zimage", "qwen_image"])
def test_the_three_image_models_get_their_own_prompt_rules(target):
    wording = ct.TARGETS[target].wording
    if target == "pony":
        assert "CyberRealistic Pony" in wording and "solo" in wording and "upper body" in wording
    else:
        assert "double quotes" in wording and "only person there" in wording and "in her twenties" in wording
    assert "CyberRealistic Pony" in ct.TARGETS["pony"].label


def test_naming_cyberrealistic_pony_picks_the_pony_rules():
    assert ct.named_target("幫我把這段改成 CyberRealistic Pony 的提示詞") == "pony"


def test_one_person_on_pony_is_solo():
    assert tags("1woman, red coat, street") == "1woman, solo, east asian, red coat, street"


@pytest.mark.parametrize(
    ("body", "asked"),
    [
        ("1woman, 1man, park", ""),
        ("2women, park", ""),
        ("1woman, friends, cafe", ""),
        ("1woman, park", "兩個人在公園散步"),
        ("1woman, solo, park", ""),
    ],
)
def test_solo_is_not_added_for_a_group_or_twice(body, asked):
    assert tags(body, asked=asked).count("solo") == (1 if "solo" in body else 0)


def test_solo_is_only_for_pony():
    assert "solo" not in tags("1woman, coat", "sdxl") and "solo" not in tags("1woman, coat", "sd15")


@pytest.mark.parametrize(
    ("asked", "key"),
    [
        ("雨後台北，半身", "upper body"),
        ("上半身的照片", "upper body"),
        ("全身照，在公園", "full body"),
        ("臉部特寫", "portrait"),
        ("七分身", "cowboy shot"),
        ("a half-body shot in a cafe", "upper body"),
        ("站在全身鏡前", None),
        ("下半身穿牛仔褲", None),
        ("海邊的黃昏", None),
    ],
)
def test_the_asked_framing_is_read(asked, key):
    assert ct.asked_framing(asked) == key


@pytest.mark.parametrize("target", ct.FRAMING_TAG_TARGETS)
def test_a_tag_list_gets_the_asked_framing_after_the_person(target):
    out = tags("1woman, beige trench coat, full body, Taipei street after rain", target, asked="雨後台北，半身")
    assert "full body" not in out
    entries = out.split(", ")
    assert entries.index("upper body") < entries.index("beige trench coat")


def test_a_framing_tag_already_there_is_kept_once():
    assert tags("1woman, upper body shot, cafe", asked="半身").count("upper body") == 1


def test_a_framing_synonym_becomes_the_booru_tag_after_the_person():
    out = tags("1woman, coat, rainy street, half body, bokeh", asked="半身")
    assert out == "1woman, solo, east asian, upper body, coat, rainy street, bokeh"


def test_a_scene_without_people_gets_no_framing_tag():
    assert "upper body" not in tags("no humans, scenery, bookstore", asked="半身")


def test_the_framing_survives_the_word_limit():
    body = "1woman, " + ", ".join(f"tag{i} x" for i in range(40))
    assert "upper body" in tags(body, "sd15", asked="半身")


def sentences(body, target="zimage", asked=""):
    return pc.extract_block(ct.clean(f"```prompt\n{body}\n```", target, asked=asked))


@pytest.mark.parametrize("target", ct.FRAMING_SENTENCE_TARGETS)
def test_sentences_get_the_asked_framing_when_they_miss_it(target):
    out = sentences("A woman in her twenties stands on a wet street.", target, asked="半身")
    assert (
        out
        == "An East Asian woman in her twenties stands on a wet street. An upper-body shot, framed from the waist up."
    )
    assert sentences("一位二十多歲的女性站在街上。", target, asked="全身") == (
        "一位二十多歲的東亞女性站在街上。全身構圖，從頭到腳完整入鏡。"
    )


def test_sentences_that_say_the_framing_are_left_alone():
    body = "An East Asian woman in her twenties on a wet street, a medium shot at eye level."
    assert sentences(body, asked="半身") == body
    assert sentences(body) == body


def test_the_chat_puts_the_framing_in_for_pony():
    out, _ = ask(
        "雨後台北的女生，半身", reply="```prompt\n1woman, trench coat, full body, street\n```", target="pony", lang="en"
    )
    assert pc.extract_block(out).startswith("1woman, solo, east asian, upper body, taiwanese street")


def test_the_latest_word_about_the_snapshot_look_holds():
    assert ct.wants_lifestyle(["拍成生活照", "改成黃昏"])
    assert not ct.wants_lifestyle(["拍成生活照", "不要生活照"])
    assert not ct.wants_lifestyle(["海邊"])


def test_snapshot_tags_go_in_after_the_local_ones():
    out = pc.extract_block(ct.clean("```prompt\n1woman, trench coat\n```", "pony", lifestyle=True))
    assert out == "1woman, solo, east asian, candid snapshot, light makeup, natural skin texture, trench coat"


def test_an_empty_scene_gets_no_makeup():
    out = pc.extract_block(ct.clean("```prompt\nno humans, scenery, bookstore\n```", "sdxl", lifestyle=True))
    assert "candid snapshot" in out and "makeup" not in out


@pytest.mark.parametrize(
    ("body", "words"),
    [
        ("A woman in a park.", "very light makeup"),
        ("An empty bookstore.", "phone snapshot"),
        ("一位女性在公園。", "淡妝"),
    ],
)
def test_sentence_models_get_a_sentence(body, words):
    assert words in pc.extract_block(ct.clean(f"```prompt\n{body}\n```", "zimage", lifestyle=True))


def test_a_motion_block_is_not_changed():
    text = "```motion\nShe nods.\n```"
    assert ct.clean(text, "h3", lifestyle=True) == text


def test_the_chat_adds_the_look_when_asked_earlier():
    history = [{"role": "user", "content": "之後都拍成生活照"}, {"role": "assistant", "content": "好"}]
    out, _ = ask("公園", history=history, reply="```prompt\nA woman in a park.\n```", target="zimage", lang="en")
    assert "phone snapshot" in out


def test_the_snapshot_look_keeps_the_asked_framing():
    out = pc.extract_block(ct.clean("```prompt\nA woman in a park.\n```", "zimage", asked="半身", lifestyle=True))
    assert "from the waist up" in out and "phone snapshot" in out


@pytest.mark.parametrize("text", ["隨機場景", "場景要隨機生成", "換個場景", "不同的場景", "random scene please"])
def test_asking_for_a_random_scene_is_heard(text):
    assert ct.wants_random_scene(text)


@pytest.mark.parametrize("text", ["換場景到咖啡廳", "這個場景很好", "隨機 seed"])
def test_other_talk_does_not_draw_a_scene(text):
    assert not ct.wants_random_scene(text)


def test_a_drawn_scene_is_safe_and_not_one_drawn_lately():
    scenes = ct.scene_library.list_all("safe")
    recent = [s["slug"] for s in scenes[:-1]]
    assert ct.pick_scene(recent) == scenes[-1]
    assert recent[-1] == scenes[-1]["slug"]
    assert ct.pick_scene([s["slug"] for s in scenes]) in scenes


def test_a_drawn_scene_does_not_carry_the_earlier_picture():
    history = [
        {"role": "user", "content": "健身房的女生"},
        {"role": "assistant", "content": "```prompt\nA woman in a sports top.\n```"},
    ]
    _, messages = ask("隨機場景", history=history, reply="```prompt\nA woman.\n```", target="zimage")
    assert "sports top" not in str(messages) and "健身房的女生" in str(messages)


def test_the_drawn_scene_reaches_the_model_and_replaces_the_place():
    info = {}
    out, messages = ask(
        "台北街頭的女生", reply="```prompt\n1woman, coat\n```", target="pony", random_scene=True, info=info
    )
    assert "replacing any place named before" in messages[-1]["content"] and info["scene"]
    assert "taiwanese street" not in out


def test_a_random_scene_alone_takes_the_screened_path():
    with pytest.raises(pc.ChatBlocked):
        ask("海邊", reply="```prompt\nnude woman\n```", random_scene=True)


def test_ages_are_asked_for_in_digits():
    assert "Write any age in digits" in ct.reminder("en", "zimage")


def local_sentences(body, target="zimage", **kw):
    return pc.extract_block(ct.clean(f"```prompt\n{body}\n```", target, **kw))


@pytest.mark.parametrize("target", ct.LOCAL_SENTENCE_TARGETS)
def test_a_person_with_no_looks_given_is_east_asian(target):
    assert local_sentences("A woman stands in a library.", target).startswith("An East Asian woman stands")
    assert local_sentences("A 30-year-old man reads.", target).startswith("A 30-year-old East Asian man reads")
    assert local_sentences("一位二十五歲的女性站在圖書館。", target).startswith("一位二十五歲的東亞女性")


@pytest.mark.parametrize(
    ("body", "kw"),
    [
        ("A blonde woman reads.", {}),
        ("An Asian woman reads.", {}),
        ("A woman reads.", {"asked": "歐美臉孔"}),
        ("A woman reads.", {"said": "金髮的女生"}),
        ("An empty bookstore with a man-made pond.", {}),
        ("一位亞洲女性在看書。", {}),
    ],
)
def test_given_looks_and_empty_scenes_are_left_alone(body, kw):
    assert local_sentences(body, **kw) == body


def test_only_the_first_person_word_changes_and_sdxl_is_not_touched():
    assert local_sentences("A woman waves at a man.").count("East Asian") == 1
    assert "East Asian" not in local_sentences("A woman reads.", "sdxl")


def test_the_chat_remembers_looks_asked_for_earlier():
    history = [{"role": "user", "content": "金髮的女生"}, {"role": "assistant", "content": "好"}]
    out, _ = ask("換到公園", history=history, reply="```prompt\nA woman in a park.\n```", target="zimage", lang="en")
    assert "East Asian" not in out


AQUARIUM = ct.scene_library.get_any("aquarium_tunnel")


def staged(body, target="pony", **kw):
    return pc.extract_block(ct.clean(f"```prompt\n{body}\n```", target, scene=AQUARIUM, **kw))


@pytest.mark.parametrize("target", ["pony", "sdxl", "sd15"])
def test_a_drawn_scene_comes_right_after_the_person(target):
    out = staged("1woman, red coat, brown hair, aquarium tunnel with fish swimming overhead", target)
    assert out.index("(aquarium tunnel with fish swimming overhead:1.3)") < out.index("red coat")
    assert out.count("aquarium tunnel") == 1 and "detailed background" in out


def test_what_blurs_or_floods_the_scene_goes():
    out = staged("1woman, wet hair, wet swimwear, underwater, shallow depth of field, 85mm lens, f/1.8, smile")
    for word in ("wet", "underwater", "depth of field", "85mm", "f/1.8"):
        assert word not in out
    assert "smile" in out


def test_swimming_stays_when_asked_for():
    assert "wet hair" in staged("1woman, wet hair", asked="剛游泳完")


def test_the_word_limit_cuts_other_entries_before_the_scene():
    body = "1woman, " + ", ".join(f"tag{i} word word" for i in range(30))
    assert "aquarium tunnel" in staged(body)


def test_sdxl_gets_the_face_default_but_no_street_words():
    assert tags("woman, Taipei street", "sdxl") == "woman, east asian, Taipei street"
    assert "east asian" not in tags("woman, coat", "sdxl", asked="歐美臉孔")


def test_the_chat_stages_the_scene_it_drew():
    info = {}
    out, _ = ask("女生", reply="```prompt\n1woman, coat\n```", target="sdxl", random_scene=True, info=info)
    assert ":1.3)" in out


def test_a_hard_scene_says_what_must_be_visible_and_hints_name_real_scenes():
    for slug in ct.SCENE_HINTS:
        ct.scene_library.get_any(slug)
    out = staged("1woman, red coat")
    assert out.index("curved glass:1.3)") < out.index("red coat")
    again = staged(out)
    assert again.count("curved glass") == 1


def test_no_weighted_group_holds_a_comma():
    for scene in ct.scene_library.list_all("safe"):
        out = pc.extract_block(ct.clean("```prompt\n1woman\n```", "pony", scene=scene))
        for entry in out.split(", "):
            assert entry.count("(") == entry.count(")"), (scene["slug"], out)
