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
    changes, notes = cs.parse_settings(block('{"pony_cfg": 1.0, "zimage_cfg": 1.4, "denoise": 0.9, "per_prompt": 9}'))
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
