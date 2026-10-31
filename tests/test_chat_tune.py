"""chat_tune: Qwen may only PROPOSE an auto-tune run; the plan is validated, and only the user's button click starts it."""

import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import chat_tune as ct  # noqa: E402
import prompt_chat as pc  # noqa: E402
import prompt_tune  # noqa: E402

GOOD = '```tune\n{"goal": "穿居家服的女人站在客廳窗邊", "framing": "full", "rounds": 3, "per_round": 2}\n```'


def _gui_source():
    path = os.path.join(os.path.dirname(__file__), "..", "training", "gui.py")
    return re.sub(r"\s+", " ", open(path, encoding="utf-8").read())


def test_a_good_plan_is_parsed():
    proposal, notes = ct.parse_tune(f"可以跑嗎？\n{GOOD}")
    assert notes == []
    assert proposal == {"goal": "穿居家服的女人站在客廳窗邊", "framing": "full", "rounds": 3, "per_round": 2}


def test_no_block_is_no_proposal():
    assert ct.parse_tune("只是聊天") == (None, [])
    assert ct.parse_tune(None) == (None, [])


def test_the_defaults_are_three_rounds_of_two():
    proposal, _ = ct.parse_tune('```tune\n{"goal": "站在窗邊的女人", "framing": "half"}\n```')
    assert (proposal["rounds"], proposal["per_round"]) == (3, 2)


@pytest.mark.parametrize(
    "body",
    [
        "not json",
        "[1, 2]",
        '{"framing": "full"}',
        '{"goal": "  ", "framing": "full"}',
        '{"goal": "女人", "framing": "wide"}',
        '{"goal": "女人", "framing": "full", "rounds": 99}',
        '{"goal": "女人", "framing": "full", "per_round": 4}',
        '{"goal": "女人", "framing": "full", "rounds": 4, "per_round": 4}',
        '{"goal": "女人", "framing": "full", "rounds": 2.5}',
        '{"goal": "女人", "framing": "full", "rounds": true}',
        '{"goal": "' + "女" * (ct.MAX_GOAL_CHARS + 1) + '", "framing": "full"}',
    ],
)
def test_a_bad_plan_is_refused_with_a_note(body):
    proposal, notes = ct.parse_tune(f"```tune\n{body}\n```")
    assert proposal is None and len(notes) == 1 and notes[0].endswith("沒有提議")


def test_the_content_gate_applies_to_the_goal(monkeypatch):
    seen = []

    def gate(*texts):
        seen.extend(texts)
        raise ct.content_gate.gc.UsageError("含有被擋的字（x）")

    monkeypatch.setattr(ct.content_gate, "check", gate)
    proposal, notes = ct.parse_tune('```tune\n{"goal": "站在窗邊的女人", "framing": "full"}\n```')
    assert proposal is None and "被擋的字" in notes[0] and seen == ["站在窗邊的女人"]


def test_only_the_last_block_counts_and_a_renamed_block_is_not_a_proposal():
    two = GOOD + '\n再想想\n```tune\n{"goal": "站著的女人", "framing": "close", "rounds": 1, "per_round": 1}\n```'
    assert ct.parse_tune(two)[0]["framing"] == "close"
    assert ct.parse_tune(GOOD.replace("```tune", ct.RAN_MARK)) == (None, [])


def test_the_summary_says_it_does_not_run_until_the_button():
    proposal, _ = ct.parse_tune(GOOD)
    text = ct.summary(proposal)
    assert text.startswith(pc.TUNE_NOTE.strip()) and "不按就不會跑" in text and "最多 6 張" in text
    assert ct.summary(None, ["x"]) == "⚠️ x"


def test_the_tune_text_is_sent_only_for_a_tune_request():
    for message in ("幫我自動調整這張", "用多輪試畫看看", "幫我跑一次", "auto-tune please"):
        assert ct.wants_tune(message)
    for message in ("你好", "臉要更像底圖", "改寫成更有電影感"):
        assert not ct.wants_tune(message)
    text = ct.system_extra()
    assert "PROPOSE" in text and "You cannot start it yourself" in text
    for key in prompt_tune.FRAMINGS:
        assert key in text


def test_an_old_plan_and_the_tools_note_are_not_repeated_to_the_model():
    history = [{"role": "assistant", "content": f"可以跑嗎？\n{GOOD}\n\n🔁 Qwen 想跑自動調整：x"}]
    assert pc.clean_history(history) == [{"role": "assistant", "content": "可以跑嗎？"}]
    ran = GOOD.replace("```tune", ct.RAN_MARK)
    assert pc.clean_history([{"role": "assistant", "content": f"好\n{ran}\n\n🔁 已按確認"}])[0]["content"] == "好"


def test_the_run_only_follows_the_confirm_button_and_only_when_filling_succeeded():
    flat = _gui_source()
    click = flat.split("pz_chat_tune_btn.click(", 1)[1].split('concurrency_id="gpu")', 1)[0]
    assert "pz_chat_tune_fill" in click and ").success( pony_zimage_tune," in click  # .then would run after a refusal
    assert flat.count("pony_zimage_tune,") == 2  # the original button and the confirmed one, nothing else starts it
    send = flat.split("def pz_chat_send(", 1)[1].split("def _last_settings", 1)[0]
    assert "pony_zimage_tune" not in send and "prompt_tune" not in send  # the chat reply itself never starts a run


def _fill_handler():
    """pz_chat_tune_fill compiled out of gui.py with a stand-in gradio (no gradio in the dev venv; importing gui builds the page)."""
    import ast
    import types

    path = os.path.join(os.path.dirname(__file__), "..", "training", "gui.py")
    tree = ast.parse(open(path, encoding="utf-8").read())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pz_chat_tune_fill")
    fake_gr = types.SimpleNamespace(
        Error=type("Error", (Exception,), {}), Info=lambda msg: None, update=lambda **kw: kw
    )
    scope = {"gr": fake_gr, "prompt_chat": pc, "chat_tune": ct}
    exec(compile(ast.Module([node], []), path, "exec"), scope)
    return scope["pz_chat_tune_fill"], fake_gr.Error


def test_the_fill_handler_refuses_without_a_fresh_proposal():
    fill, error = _fill_handler()
    with pytest.raises(error):
        fill([])
    with pytest.raises(error):  # the conversation moved past the proposal
        fill([{"role": "assistant", "content": GOOD}, {"role": "assistant", "content": "另一則"}])
    history = [{"role": "user", "content": "幫我自動調整"}, {"role": "assistant", "content": f"可以跑嗎？\n{GOOD}"}]
    goal, framing, rounds, per_round, _, new_history = fill(history)
    assert (goal, framing, rounds, per_round) == ("穿居家服的女人站在客廳窗邊", "full", 3, 2)
    assert ct.RAN_MARK in new_history[-1]["content"] and ct.parse_tune(new_history[-1]["content"])[0] is None
    assert "```tune\n" in history[-1]["content"]  # the caller's list is not edited in place
    with pytest.raises(error):  # a second click cannot start the same plan again
        fill(new_history)
