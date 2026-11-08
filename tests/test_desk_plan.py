"""desk_plan: Qwen's cut plan is checked before it is shown and applied only to the timeline it was made for."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import desk_plan as dp  # noqa: E402
import director  # noqa: E402
import generate_character as gc  # noqa: E402

CUT, SHORT = "硬切", "疊化 0.25 秒"


def clips(tmp_path, n=3):
    items = []
    for i in range(n):
        path = tmp_path / f"clip{i}.mp4"
        path.write_bytes(b"")
        items.append({"name": path.name, "path": str(path), "kind": "video", "transition": CUT, "source_seconds": 5.0})
    return items


def answer(order, transitions, title=(), ending=(), why="開場先放最有張力的一支"):
    return json.dumps({"order": order, "transitions": transitions, "title": list(title), "ending": list(ending), "why": why},
                      ensure_ascii=False)  # fmt: skip


def test_qwen_is_told_each_clip_with_its_spoken_line_and_every_transition(tmp_path):
    timeline = clips(tmp_path)
    (tmp_path / "clip1.json").write_text(
        json.dumps({"description_used": "她在咖啡店轉頭微笑 <d>[Chinese] 你來啦</d>"}, ensure_ascii=False),
        encoding="utf-8",
    )
    system, user = (m["content"] for m in dp.messages_for("結尾溫馨", timeline))
    assert all(f'"{label}"' in system for label in director.TRANSITIONS)
    assert "2. clip1.mp4 | 5.0 s | video | spoken: 你來啦 | shows: 她在咖啡店轉頭微笑" in user
    assert "1. clip0.mp4 | 5.0 s | video" in user and "結尾溫馨" in user


def test_a_good_answer_becomes_a_zero_based_plan():
    plan = dp.parse(answer([3, 1, 2], [SHORT, CUT], ["三個地方", "三種心情"], ["下載 App"]), 3)
    assert plan == {"order": [2, 0, 1], "transitions": [SHORT, CUT], "title": ["三個地方", "三種心情"],
                    "ending": ["下載 App"], "why": "開場先放最有張力的一支"}  # fmt: skip


@pytest.mark.parametrize(
    ("reply", "says"),
    [
        ("not json", "JSON"),
        (answer([1, 2, 2], [CUT, CUT]), "exactly once"),
        (answer([1, 2], [CUT]), "exactly once"),
        (answer([1, 2, 3], [CUT]), "2 labels"),
        (answer([1, 2, 3], [CUT, "淡出"]), "not a transition"),
        (answer([1, 2, 3], [CUT, CUT], title=["一", "二", "三"]), "at most 2"),
        (answer([1, 2, 3], [CUT, CUT], ending=["這一行字真的太長了超過十八個字一定放不下"]), "characters"),
        (answer(["1", 2, 3], [CUT, CUT]), "clip numbers"),
    ],
)
def test_an_answer_that_breaks_a_rule_names_the_rule(reply, says):
    with pytest.raises(dp.PlanError, match=says):
        dp.parse(reply, 3)


def test_a_bad_answer_is_sent_back_with_the_reason_and_the_repair_is_used(tmp_path):
    seen = []

    def chat(messages, seed):
        seen.append(messages)
        return answer([1, 1, 2], [CUT, CUT]) if seed == 0 else answer([2, 3, 1], [CUT, SHORT])

    plan = dp.ask("", clips(tmp_path), chat=chat, log=lambda *_: None)
    assert plan["order"] == [1, 2, 0]
    assert "exactly once" in seen[1][-1]["content"] and seen[1][-2]["role"] == "assistant"


def test_after_the_repairs_run_out_nothing_is_changed_and_the_reason_is_given(tmp_path):
    calls = []

    def chat(messages, seed):
        calls.append(seed)
        return "{}"

    with pytest.raises(gc.UsageError, match="時間軸沒有改"):
        dp.ask("", clips(tmp_path), chat=chat, log=lambda *_: None)
    assert calls == list(range(dp.REPAIRS + 1))


def test_card_lines_with_a_refused_word_stop_the_plan_instead_of_being_shown(tmp_path):
    def chat(messages, seed):
        return answer([1, 2, 3], [CUT, CUT], title=["schoolgirl 的一天"])

    with pytest.raises(gc.UsageError):
        dp.ask("", clips(tmp_path), chat=chat, log=lambda *_: None)


def test_a_refused_goal_never_reaches_qwen(tmp_path):
    def chat(messages, seed):
        raise AssertionError("asked Qwen")

    with pytest.raises(gc.UsageError):
        dp.ask("a teen schoolgirl", clips(tmp_path), chat=chat)


def test_one_clip_or_too_many_is_refused_before_asking(tmp_path):
    with pytest.raises(gc.UsageError, match="至少要有 2"):
        dp.ask("", clips(tmp_path, 1), chat=None)
    with pytest.raises(gc.UsageError, match="最多"):
        dp.ask("", clips(tmp_path, dp.MAX_CLIPS + 1), chat=None)


def test_apply_reorders_keeps_trims_and_sets_only_the_joins(tmp_path):
    timeline = clips(tmp_path)
    timeline[2]["trim_in"], timeline[0]["transition"] = 1.0, SHORT
    plan = {**dp.parse(answer([3, 1, 2], [SHORT, CUT]), 3), "keys": dp.keys(timeline)}
    new = dp.apply(timeline, plan)
    assert [i["name"] for i in new] == ["clip2.mp4", "clip0.mp4", "clip1.mp4"]
    assert new[0]["trim_in"] == 1.0 and new[0]["transition"] == CUT  # the first keeps its own
    assert [i["transition"] for i in new[1:]] == [SHORT, CUT]
    assert timeline[0]["name"] == "clip0.mp4"  # the input is not changed


def test_a_plan_is_not_applied_to_a_timeline_edited_since(tmp_path):
    timeline = clips(tmp_path)
    plan = {**dp.parse(answer([2, 1, 3], [CUT, CUT]), 3), "keys": dp.keys(timeline)}
    timeline[1]["trim_out"] = 3.0
    with pytest.raises(gc.UsageError, match="又改過"):
        dp.apply(timeline, plan)
    with pytest.raises(gc.UsageError):
        dp.apply(timeline, None)


def test_the_summary_shows_the_order_the_joins_the_cards_and_the_reason(tmp_path):
    timeline = clips(tmp_path)
    plan = dp.parse(answer([3, 1, 2], [SHORT, CUT], ending=["下載 App"]), 3)
    text = dp.summary(timeline, plan)
    assert "1. clip2.mp4（原本第 3）" in text and "← 疊化 0.25 秒" in text
    assert "**片頭**：不改" in text and "**片尾**：下載 App" in text and "開場先放" in text
