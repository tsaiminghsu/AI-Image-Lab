"""chat_settings: Qwen may change the generator's settings from the chat, but only the whitelisted ones, only inside their
ranges, and never below the cfg safety floor. Nothing here starts Ollama or ComfyUI."""

import re

import pytest

import chat_settings as cs
import comfyui_client as client
import pony_zimage_batch
import prompt_chat as pc

CURRENT = {
    "denoise": 0.2, "pony_steps": 24, "pony_cfg": 6.0, "zimage_steps": 8, "zimage_cfg": 2.0,
    "resolution": "auto", "skip_refine": False, "per_prompt": 2, "use_qwen": True,
}  # fmt: skip


def block(body):
    return f"好的，我調一下。\n```settings\n{body}\n```\n"


def test_a_valid_block_gives_typed_values_snapped_to_the_slider_step():
    changes, notes = cs.parse_settings(
        block('{"denoise": 0.33, "pony_steps": 30.0, "resolution": "portrait", "skip_refine": true}')
    )
    assert changes == {"denoise": 0.35, "pony_steps": 30, "resolution": "portrait", "skip_refine": True}
    assert isinstance(changes["pony_steps"], int) and notes == []


def test_only_the_last_block_counts_and_no_block_means_no_change():
    text = block('{"denoise": 0.3}') + "不對，改成\n" + block('{"denoise": 0.25}')
    assert cs.parse_settings(text)[0] == {"denoise": 0.25}
    assert cs.parse_settings("沒有區塊") == ({}, []) and cs.parse_settings(None) == ({}, [])


def test_unknown_keys_cannot_reach_anything_the_user_did_not_list():
    changes, notes = cs.parse_settings(
        block('{"tier": "suggestive", "seed": 1, "negative_prompt": "", "denoise": 0.3}')
    )
    assert changes == {"denoise": 0.3}
    assert len(notes) == 3 and all("已忽略" in n for n in notes)
    assert not {"tier", "seed", "negative_prompt", "character"} & set(cs.SETTINGS)


def test_a_value_outside_its_range_is_dropped_not_clamped_and_cfg_keeps_its_floor():
    changes, notes = cs.parse_settings(block('{"pony_cfg": 1.0, "zimage_cfg": 1.4, "denoise": 0.9, "per_prompt": 25}'))
    assert changes == {} and len(notes) == 4 and all("超出範圍" in n for n in notes)
    assert cs.limits("pony_cfg")[0] == cs.limits("zimage_cfg")[0] == client.SAFETY_MIN_CFG
    assert cs.parse_settings(block(f'{{"pony_cfg": {client.SAFETY_MIN_CFG}}}'))[0] == {
        "pony_cfg": client.SAFETY_MIN_CFG
    }


def test_wrong_types_and_broken_json_are_refused_with_a_reason():
    changes, notes = cs.parse_settings(
        block('{"denoise": "high", "skip_refine": "yes", "resolution": "wide", "pony_steps": true}')
    )
    assert changes == {} and len(notes) == 4
    assert cs.parse_settings(block("{nope")) == ({}, ["設定區塊不是正確的 JSON，沒有套用"])
    assert cs.parse_settings(block("[1, 2]"))[0] == {}


def test_diff_keeps_only_real_changes_in_a_stable_order_and_the_summary_says_old_to_new():
    changed = cs.diff({"resolution": "portrait", "denoise": 0.3, "use_qwen": True}, CURRENT)
    assert [k for k, _, _ in changed] == ["denoise", "resolution"]  # use_qwen is already True
    text = cs.summary(changed, ["x"])
    assert "Z-Image 重畫強度 0.2 → 0.3" in text and "畫布比例 自動 → 直向" in text and "⚠️ x" in text
    assert "按「套用 Qwen 的設定建議」" in cs.summary(changed, applied=False)
    assert "沒有變動" in cs.summary([], [])


def test_qwen_is_told_every_setting_its_range_and_the_current_values():
    text = cs.system_extra(CURRENT)
    for key in cs.ORDER:
        assert f"- {key}" in text
    assert '"denoise": 0.2' in text and "```settings" in text and "cannot change the content tier" in text
    assert f"({client.SAFETY_MIN_CFG:g}-12)" in text


def test_the_chat_sends_the_settings_text_with_the_system_prompt(monkeypatch):
    seen = []

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "好"}}

    class Models:
        status_code = 200

        def json(self):
            return {"models": [{"name": "m"}]}

    def post(url, json=None, timeout=None):
        seen.append(json)
        return Reply()

    pc.chat([], "臉想要更像底圖", model="m", post=post, get=lambda url, timeout=None: Models(), starter=None,
            system_extra="EXTRA-SETTINGS")  # fmt: skip
    system = seen[0]["messages"][0]
    assert system["role"] == "system" and system["content"].endswith("EXTRA-SETTINGS")
    pc.chat([], "你好", model="m", post=post, get=lambda url, timeout=None: Models(), starter=None)
    assert "EXTRA-SETTINGS" not in seen[1]["messages"][0]["content"]  # nothing extra unless asked for


def test_the_sliders_are_built_from_the_same_table_as_the_validator():
    import ast
    import os

    src = open(os.path.join(os.path.dirname(__file__), "..", "training", "gui.py"), encoding="utf-8").read()
    ast.parse(src)
    for key, var in (("denoise", "pz_denoise"), ("pony_steps", "pz_pony_steps"), ("pony_cfg", "pz_pony_cfg"),
                     ("zimage_steps", "pz_zimage_steps"), ("zimage_cfg", "pz_zimage_cfg")):  # fmt: skip
        assert re.search(rf'{var} = gr\.Slider\(\*chat_settings\.limits\("{key}"\)', src), var
    assert cs.limits("per_prompt") == (1, pony_zimage_batch.MAX_PER_PROMPT)
    for key in ("pony_steps", "zimage_steps", "denoise", "pony_cfg", "zimage_cfg"):
        lo, hi = cs.limits(key)
        assert lo < hi


@pytest.mark.parametrize("key", list(cs.SETTINGS))
def test_every_setting_has_a_meaning_for_the_model(key):
    assert key in cs.MEANING and cs.SETTINGS[key][0]


def test_the_settings_text_is_secondary_and_a_prompt_request_is_not_a_settings_request():
    text = cs.system_extra(CURRENT)
    assert text.startswith("SETTINGS (secondary: ignore this whole section unless the user explicitly asks")
    assert "NOT a settings request" in text and "never write a settings block for it" in text


def test_the_block_format_is_added_only_when_the_system_prompt_does_not_describe_it(monkeypatch):
    sent = []

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "好"}}

    class Models:
        status_code = 200

        def json(self):
            return {"models": [{"name": "m"}]}

    def post(url, json=None, timeout=None):
        sent.append(json["messages"][0]["content"])
        return Reply()

    def ask():
        pc.chat([], "你好", model="m", post=post, get=lambda url, timeout=None: Models(), starter=None,
                system_extra="EXTRA")  # fmt: skip

    monkeypatch.setattr(pc, "SYSTEM", "")
    ask()
    assert sent[-1] == pc.BLOCK_FORMAT + "\n\nEXTRA"  # an empty SYSTEM must not leave the extra text as the only role
    monkeypatch.setattr(pc, "SYSTEM", "Be nice. Use ```prompt blocks.")
    ask()
    assert sent[-1] == "Be nice. Use ```prompt blocks.\n\nEXTRA"  # the system prompt already says it


@pytest.mark.parametrize(
    "message",
    [
        "請幫我強化特寫，讓臉部和手部更清楚，改好的提示詞給我",
        "幫我改寫成更有電影感",
        "皮膚毛孔細節多一點",
        "一張桌子上放著咖啡",
        "你好",
    ],
)
def test_talk_about_the_prompt_never_opens_the_settings_section(message):
    assert not cs.wants_settings(message)


@pytest.mark.parametrize(
    "message",
    ["臉想要更像底圖", "把重畫強度調低一點", "這張畫布改直向", "Steps 多一點", "CFG 調高", "多生成 4 張", "還原設定"],
)
def test_a_request_about_the_settings_opens_it(message):
    assert cs.wants_settings(message)


def test_the_gui_sends_the_settings_text_only_for_a_settings_request():
    import os

    src = open(os.path.join(os.path.dirname(__file__), "..", "training", "gui.py"), encoding="utf-8").read()
    flat = re.sub(r"\s+", " ", src)
    assert 'extra = chat_settings.system_extra(current) if chat_settings.wants_settings(text) else ""' in flat
    assert "if chat_tune.wants_tune(text):" in flat and "system_extra=extra" in flat


def test_an_old_settings_block_is_not_repeated_to_the_model_either():
    history = [{"role": "assistant", "content": '好。\n```settings\n{"denoise": 0.3}\n```\n\n⚙️ 已調整：x'}]
    assert pc.clean_history(history) == [{"role": "assistant", "content": "好。"}]


def test_the_tools_settings_note_is_not_sent_back_to_the_model_as_history():
    history = [
        {"role": "user", "content": "質感更明顯"},
        {"role": "assistant", "content": "好，我調高。\n```settings\n{}\n```\n\n⚙️ 已調整：Z-Image 重畫強度 0.2 → 0.3"},
        {"role": "assistant", "content": "只有一般回覆"},
    ]
    cleaned = pc.clean_history(history)
    assert "⚙️" not in cleaned[1]["content"] and cleaned[1]["content"].startswith("好，我調高。")
    assert cleaned[2]["content"] == "只有一般回覆"


def test_the_chat_box_sends_on_enter_and_breaks_the_line_on_ctrl_enter():
    import os

    src = open(os.path.join(os.path.dirname(__file__), "..", "training", "gui.py"), encoding="utf-8").read()
    js = src.split('CHAT_KEYS_JS = r"""', 1)[1].split('"""', 1)[0]
    assert "e.isComposing || e.keyCode === 229" in js  # confirming a Chinese input-method candidate must not send
    assert "e.ctrlKey || e.shiftKey" in js and "setRangeText('\\n'" in js and "#pz-chat-send" in js
    assert 'elem_id="pz-chat-msg"' in src and 'elem_id="pz-chat-send"' in src and "Ctrl+Enter 換行" in src


def test_the_direction_of_the_strength_is_said_in_words():
    """Told only that 0.2 keeps the face closest, every build raised it for 臉想要更像底圖."""
    assert cs.DENOISE_DIRECTION in cs.MEANING["denoise"]
    assert "LOWER" in cs.DENOISE_DIRECTION and "底圖" in cs.DENOISE_DIRECTION
