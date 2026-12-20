"""Qwen Assistant UI behavior & page-control wiring tests (offline, without importing gradio)."""

import ast
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import chat_settings  # noqa: E402
import persona_roll  # noqa: E402
import persona_templates  # noqa: E402
import prompt_chat  # noqa: E402

GUI_PATH = os.path.join(os.path.dirname(__file__), "..", "training", "gui.py")


def _load_qwen_handlers():
    """Compile the Qwen Assistant UI helper and page-control handlers out of training/gui.py with a fake gradio."""
    src = open(GUI_PATH, encoding="utf-8").read()
    tree = ast.parse(src, filename=GUI_PATH)

    class FakeError(Exception):
        pass

    infos, warnings = [], []
    fake_gr = types.SimpleNamespace(
        Error=FakeError,
        Info=lambda msg: infos.append(msg),
        Warning=lambda msg: warnings.append(msg),
        update=lambda **kw: {"__update__": kw},
    )

    wanted_assigns = {
        "QWEN_MODE_CHAT",
        "QWEN_MODE_AGENT",
        "QWEN_MODE_CHOICES",
        "QWEN_MODE_HINTS",
        "QWEN_QUICK_ACTIONS",
        "EMPTY_CHAT_BOX",
    }
    wanted_funcs = {
        "_chat_current",
        "_chat_setting_updates",
        "_last_settings",
        "pz_chat_mode_change",
        "pz_chat_quick_fill",
        "pz_chat_apply",
        "pz_chat_restore",
        "_chat_block",
        "pz_chat_use_prompt",
        "pz_chat_use_motion",
        "persona_chat_add",
        "colab_chat_fill",
    }

    res_map = {
        "auto": "自動",
        "square": "方形 1024×1024",
        "portrait": "直式 832×1216",
        "landscape": "橫式 1216×832",
    }
    scope = {
        "gr": fake_gr,
        "chat_settings": chat_settings,
        "prompt_chat": prompt_chat,
        "persona_templates": persona_templates,
        "persona_roll": persona_roll,
        "CHAT_RESOLUTIONS": res_map,
        "_NO_SETTINGS": [fake_gr.update() for _ in chat_settings.ORDER],
    }

    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in wanted_assigns for t in targets):
                nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            nodes.append(node)
    mod = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, GUI_PATH, "exec"), scope)  # noqa: S102
    scope["_infos"] = infos
    scope["_warnings"] = warnings
    return scope


def test_mode_switcher_toggles_agent_state_hint_and_control_visibility():
    s = _load_qwen_handlers()
    fn = s["pz_chat_mode_change"]

    is_agent, hint, chat_opts, stop_btn, agent_acc = fn(s["QWEN_MODE_CHAT"])
    assert is_agent is False
    assert "絕不會啟動生圖" in hint
    assert chat_opts == {"__update__": {"visible": True}}
    assert stop_btn == {"__update__": {"visible": False}}
    assert agent_acc == {"__update__": {"visible": False}}

    is_agent, hint, chat_opts, stop_btn, agent_acc = fn(s["QWEN_MODE_AGENT"])
    assert is_agent is True
    assert "Agent 模式" in hint
    assert chat_opts == {"__update__": {"visible": False}}
    assert stop_btn == {"__update__": {"visible": True}}
    assert agent_acc == {"__update__": {"visible": True}}


@pytest.mark.parametrize("action_key", ["analyze", "prompt", "settings"])
def test_quick_actions_without_forced_mode_preserve_current_mode(action_key):
    s = _load_qwen_handlers()
    msg, mode, is_agent, *_ = s["pz_chat_quick_fill"](action_key, s["QWEN_MODE_CHAT"])
    assert msg["text"].strip() and msg["files"] == []
    assert mode == s["QWEN_MODE_CHAT"] and is_agent is False


@pytest.mark.parametrize("action_key", ["status", "draw"])
def test_agent_quick_actions_automatically_switch_to_agent_mode(action_key):
    s = _load_qwen_handlers()
    msg, mode, is_agent, hint, chat_opts, stop_btn, agent_acc = s["pz_chat_quick_fill"](
        action_key, s["QWEN_MODE_CHAT"]
    )
    assert msg["text"].strip() and msg["files"] == []
    assert mode == s["QWEN_MODE_AGENT"] and is_agent is True
    assert chat_opts == {"__update__": {"visible": False}}
    assert stop_btn == {"__update__": {"visible": True}}
    assert agent_acc == {"__update__": {"visible": True}}


def test_qwen_fill_buttons_push_prompt_motion_and_persona_into_page_controls():
    s = _load_qwen_handlers()
    history = [
        {"role": "user", "content": "寫提示詞和動作"},
        {
            "role": "assistant",
            "content": "好的\n```prompt\n成年女性站在海邊日落沙灘上\n```\n```motion\n她微笑轉頭看向鏡頭\n```",
        },
    ]
    assert s["pz_chat_use_prompt"](history) == "成年女性站在海邊日落沙灘上"
    assert s["pz_chat_use_motion"](history) == "她微笑轉頭看向鏡頭"
    updated_lines = s["persona_chat_add"](history, "原本第一行")
    assert "原本第一行" in updated_lines and "成年女性站在海邊日落沙灘上" in updated_lines
    c_prompt, c_motion = s["colab_chat_fill"](history)
    assert c_prompt == "成年女性站在海邊日落沙灘上" and c_motion == "她微笑轉頭看向鏡頭"
    assert s["colab_chat_fill"]([]) == ({"__update__": {}}, {"__update__": {}})


def test_qwen_apply_and_restore_control_generator_settings_and_prompt():
    s = _load_qwen_handlers()
    history = [
        {"role": "user", "content": "重畫強度改 0.3，畫布改直向"},
        {
            "role": "assistant",
            "content": '好，我建議這樣調：\n```settings\n{"denoise": 0.3, "resolution": "portrait"}\n```',
        },
    ]
    result = s["pz_chat_apply"](history, 0.2, 24, 6.0, 8, 2.0, "自動", False, 2, True)
    updates, prev = result[:-1], result[-1]
    by_key = dict(zip(chat_settings.ORDER, updates, strict=True))
    assert by_key["denoise"] == {"__update__": {"value": 0.3}}
    assert by_key["resolution"] == {"__update__": {"value": "直式 832×1216"}}
    assert by_key["pony_steps"] == {"__update__": {}}  # untouched controls stay untouched
    assert prev["denoise"] == 0.2 and prev["resolution"] == "auto"

    # Undo restores both previous settings and a previous prompt changed by an agent task
    restored = s["pz_chat_restore"]({**prev, "_prompt": "原本的提示詞"})
    r_updates, r_prev, r_prompt = restored[:-2], restored[-2], restored[-1]
    r_by_key = dict(zip(chat_settings.ORDER, r_updates, strict=True))
    assert r_by_key["denoise"] == {"__update__": {"value": 0.2}}
    assert r_by_key["resolution"] == {"__update__": {"value": "自動"}}
    assert r_prev is None and r_prompt == "原本的提示詞"


def test_qwen_panel_ui_controls_are_wired_to_their_page_targets():
    flat = " ".join(open(GUI_PATH, encoding="utf-8").read().split())
    assert "pz_chat_mode.change( pz_chat_mode_change," in flat
    assert "pz_chat_quick_fill," in flat
    assert "pz_chat_prompt_btn.click(pz_chat_use_prompt, inputs=[pz_chat], outputs=[pz_prompt])" in flat
    assert "pz_chat_motion_btn.click(pz_chat_use_motion, inputs=[pz_chat], outputs=[pz_v_idea])" in flat
    assert "pr_chat_add_btn.click(persona_chat_add, inputs=[pz_chat, pr_prompts], outputs=pr_prompts)" in flat
    assert "colab_chat_fill_btn.click(colab_chat_fill, inputs=[pz_chat], outputs=[colab_prompt, colab_desc])" in flat
    assert "pz_chat_apply_btn.click( pz_chat_apply," in flat
    assert "pz_chat_undo_btn.click( pz_chat_restore," in flat
    assert "pz_chat_clear_btn.click(pz_chat_new," in flat
    assert "pz_chat_open_btn.click(pz_chat_open," in flat


def test_fresh_adult_style_preset_preserves_age_safety_and_blocks_aging_terms():
    import content_gate
    import generate_character as gc

    assert not content_gate.found_terms(gc.FRESH_ADULT_STYLE)
    assert not content_gate.found_terms(gc.FRESH_ADULT_NEGATIVE)
    pos, neg = gc._build_prompt_and_negative(
        "smiling in a bright cafe",
        "",
        "safe",
        "xinyi",
        gc.FRESH_ADULT_STYLE,
        gc.FRESH_ADULT_NEGATIVE,
        "cyberrealistic_pony",
    )
    assert gc.AGE_SAFETY_NEGATIVE in neg
    assert "wrinkles" in neg and "nasolabial folds" in neg
    assert "visible pores" not in pos
    assert "smooth skin" not in neg
