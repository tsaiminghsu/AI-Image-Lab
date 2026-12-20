"""qwen_agent: the loop keeps going by itself, always ends, and never learns from what the content rules refused."""

import json
import os
import sys

import pytest
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import agent_tools as at  # noqa: E402
import content_gate  # noqa: E402
import generate_character as gc  # noqa: E402
import prompt_chat as pc  # noqa: E402
import qwen_agent as qa  # noqa: E402


def done(reply="做好了"):
    return json.dumps({"thought": "好了", "tool": "finish", "args": {"reply": reply}}, ensure_ascii=False)


def use(tool, **args):
    return json.dumps({"thought": "做下一步", "tool": tool, "args": args}, ensure_ascii=False)


class Asker:
    """Answers with the scripted replies, then with the last one forever, and keeps every prompt it was sent."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages, seed):
        self.seen.append(messages)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return reply, 100

    def sent(self):
        return "\n".join(m["content"] for ms in self.seen for m in ms)


class Tools:
    """A fake Toolbox: `run` is what every tool does."""

    def __init__(self, run=lambda args: "ok", price=None, changes=()):
        def tool(name):
            return at.Tool(name, "a tool", run, (("x", int, False),), price=price, changes_state=name in changes)

        self.tools = {n: tool(n) for n in ("look", "act")}
        self.tools["code_edit"] = at.Tool("code_edit", "code", run, (("x", str, False),), code=True)

    def visible(self):
        return list(self.tools.values())

    def get(self, name):
        return self.tools.get(name)

    def state(self):
        return "page state"

    def patch_pending(self):
        return False


def drive(asker, tools=None, *, budget=3, stop=lambda: False, **kwargs):
    return list(qa.run("把構圖調好", tools or Tools(), ask=asker, budget=qa.Budget(budget), should_stop=stop, **kwargs))


def stopped(events):
    assert events[-1]["type"] == "done"
    return events[-1]["stop"]


def test_it_works_through_several_tools_without_being_asked_again():
    events = drive(Asker(use("look", x=1), use("act", x=2), done("完成了")))
    assert stopped(events) == qa.STOP_DONE and events[-1]["reply"] == "完成了"
    assert [e["tool"] for e in events if e["type"] == "result"] == ["look", "act"]


def test_a_plain_question_ends_at_once():
    events = drive(Asker(done("直接回答")))
    assert stopped(events) == qa.STOP_DONE and events[-1]["tools"] == 0 and events[-1]["steps"] == 1
    assert qa.report(events[-1], 0, 3, made=0) == ""  # a plain answer gets no counts line


def test_the_final_step_count_is_the_one_the_bubble_showed():
    """The bubble shows each "thinking" step; the line under the answer used to count only tool calls, so it said 2 步
    after the bubble had shown 第 3 步 (the answer itself is a step). A retried reply keeps its number."""
    events = drive(Asker(use("look", x=1), "not json", use("act", x=2), done("完成了")))
    shown = max(e["step"] for e in events if e["type"] == "thinking")
    assert events[-1]["steps"] == shown == 3 and events[-1]["tools"] == 2
    assert qa.report(events[-1], 0, 3, made=0).startswith(f"{pc.AGENT_NOTE}3 步")


def draw(asker, task, tools=None, **kwargs):
    return list(qa.run(task, tools or Tools(), ask=asker, budget=qa.Budget(3), should_stop=lambda: False, **kwargs))


def test_ending_without_a_picture_on_a_drawing_request_is_sent_back_once():
    asker = Asker(done("好的，我來畫"), use("act", x=1), done("畫好了"))
    events = draw(asker, "畫一個穿紅色洋裝的女生在海邊")
    assert stopped(events) == qa.STOP_DONE and events[-1]["reply"] == "畫好了"
    assert [e["tool"] for e in events if e["type"] == "result"] == ["act"]
    assert "ended without making a picture" in asker.seen[1][-1]["content"]


def test_a_second_empty_finish_is_accepted_so_the_loop_still_ends():
    events = draw(Asker(done("我不畫")), "畫一個女生")
    assert stopped(events) == qa.STOP_DONE and events[-1]["reply"] == "我不畫"


def test_a_bare_go_ahead_after_earlier_turns_counts_as_a_request():
    asker = Asker(done("好的，我會開始生成圖片"), use("act"), done())
    history = [{"role": "user", "content": "想要海邊的圖"}, {"role": "assistant", "content": "要這樣嗎？"}]
    assert len(draw(asker, "好", history=history)) > 3
    assert "ended without making a picture" in asker.sent()


def test_questions_and_non_drawing_tasks_end_at_once():
    for task in (
        "哪個模型適合畫人像？",
        "怎麼生成比較快",
        "把構圖調好",
        "請看這張圖，說明它的畫面。",
        "這張圖的畫質和畫風怎麼樣",
        "把重畫強度調成 0.3",
        "幫我生成這張圖的英文 prompt",
        "不要畫，幫我說明這張圖",
    ):
        asker = Asker(done("直接回答"))
        assert stopped(draw(asker, task)) == qa.STOP_DONE and len(asker.seen) == 1


def test_non_drawing_reply_with_zuo_does_not_trigger_draw_nudge():
    asker = Asker(done("我來做個分析：這張圖的光線偏暖。"))
    events = draw(asker, "請看這張圖，說明它的畫面。")
    assert stopped(events) == qa.STOP_DONE and len(asker.seen) == 1


def test_multimodal_images_reach_the_task_message_and_respect_no_drawing_tools():
    class QaTools(Tools):
        def allows_drawing(self):
            return False

    asker = Asker(done("這張圖裡有一隻在窗邊曬太陽的橘貓。"))
    events = list(
        qa.run(
            "請看這張圖，說明它的畫面。",
            QaTools(),
            ask=asker,
            budget=qa.Budget(6),
            should_stop=lambda: False,
            images=["BASE64_CAT"],
        )
    )
    assert stopped(events) == qa.STOP_DONE and events[-1]["tools"] == 0
    assert len(asker.seen) == 1
    task_msg = asker.seen[0][-1]
    assert task_msg["role"] == "user" and task_msg["images"] == ["BASE64_CAT"]
    assert "Pictures you may still make" not in task_msg["content"]


def test_multimodal_images_stay_on_task_message_only_across_tool_steps():
    asker = Asker(use("look", x=1), done("看完了"))
    events = list(
        qa.run(
            "看一下這張圖的狀態",
            Tools(),
            ask=asker,
            budget=qa.Budget(3),
            should_stop=lambda: False,
            images=["IMG1"],
        )
    )
    assert stopped(events) == qa.STOP_DONE
    second_call = asker.seen[1]
    img_msgs = [m for m in second_call if "images" in m]
    assert len(img_msgs) == 1 and img_msgs[0]["content"].startswith("Task:") and img_msgs[0]["images"] == ["IMG1"]


def test_a_result_reaches_the_next_ask():
    asker = Asker(use("look"), done())
    drive(asker, Tools(run=lambda a: "the card is at 71 C"))
    assert "the card is at 71 C" in asker.sent()


def test_it_stops_at_max_steps():
    asker = Asker(*[use("look", x=n) for n in range(40)])
    assert stopped(drive(asker, max_steps=4)) == qa.STOP_STEPS
    assert len(asker.seen) == 4


def test_it_stops_on_time():
    ticks = iter(range(0, 100000, 1000))
    events = drive(Asker(use("look", x=1), use("look", x=2)), clock=lambda: next(ticks), max_seconds=2500)
    assert stopped(events) == qa.STOP_TIME


def test_the_stop_button_ends_it_before_the_next_step():
    calls = []
    flags = iter([False, True])
    tools = Tools(run=lambda a: calls.append(a) or "ok")
    assert stopped(drive(Asker(use("look")), tools, stop=lambda: next(flags))) == qa.STOP_USER
    assert len(calls) == 1


def test_two_replies_that_are_not_json_end_it():
    asker = Asker("not json", "still not")
    assert stopped(drive(asker)) == qa.STOP_BAD_REPLIES
    assert "not valid JSON" in asker.seen[-1][-1]["content"]


def test_a_bad_reply_does_not_cost_a_step_and_can_recover():
    events = drive(Asker("nope", use("look"), done()))
    assert stopped(events) == qa.STOP_DONE


def test_the_older_way_of_ending_still_works_and_a_thought_can_be_the_answer():
    assert qa.parse_action('{"done": true, "reply": "好"}', ["look"])["reply"] == "好"
    assert qa.parse_action('{"thought": "做完了", "done": true}', ["look"])["reply"] == "做完了"
    assert qa.parse_action('{"thought": "做完了", "tool": "finish", "args": {}}', ["look"])["reply"] == "做完了"
    assert qa.parse_action('{"tool": "done", "args": {"reply": "好"}}', ["look"])["reply"] == "好"


def test_stopped_from_outside_it_still_says_what_it_was_on():
    events = drive(Asker(use("look", x=1)))
    assert stopped(events) == qa.STOP_REPEAT and events[-1]["reply"] == "做下一步"


@pytest.mark.parametrize("reply", ['{"tool": "finish"}', '[1]', '{"tool": "rm_rf"}', '{"tool": "look", "args": [1]}', '{"done": true}', '{"done": true, "reply": " "}', "{}"])  # fmt: skip
def test_parse_action_refuses_what_is_not_an_action(reply):
    with pytest.raises(qa.BadAction):
        qa.parse_action(reply, ["look"])


def test_a_tool_that_does_not_exist_is_never_called():
    calls = []
    asker = Asker(use("delete_everything"), use("delete_everything"))
    assert stopped(drive(asker, Tools(run=lambda a: calls.append(a)))) == qa.STOP_BAD_REPLIES
    assert calls == []


def test_three_failed_tools_in_a_row_end_it():
    def fail(args):
        raise gc.UsageError("不行")

    asker = Asker(*[use("look", x=n) for n in range(9)])
    assert stopped(drive(asker, Tools(run=fail))) == qa.STOP_FAILURES


def test_a_failure_in_between_does_not_add_up():
    results = iter([False, False, True, False, False, True, False])

    def flaky(args):
        if not next(results):
            raise gc.UsageError("不行")
        return "ok"

    asker = Asker(*[use("look", x=n) for n in range(7)], done())
    assert stopped(drive(asker, Tools(run=flaky))) == qa.STOP_DONE


def test_an_unexpected_crash_of_a_tool_goes_to_the_model_and_to_on_error():
    def crash(args):
        raise KeyError("settings")

    seen = []
    asker = Asker(use("look"), done())
    drive(asker, Tools(run=crash), on_error=lambda name, exc: seen.append(name))
    assert seen == ["look"] and "KeyError" in asker.sent()


def test_repeating_an_action_is_refused_and_then_ends_it():
    calls = []
    tools = Tools(run=lambda a: calls.append(a) or "ok")
    assert stopped(drive(Asker(use("look", x=1)), tools)) == qa.STOP_REPEAT
    assert len(calls) == 1


def test_the_same_action_is_allowed_again_after_something_changed():
    calls = []
    tools = Tools(run=lambda a: calls.append(a) or "ok", changes=("act",))
    drive(Asker(use("look", x=1), use("act", x=2), use("look", x=1), done()), tools)
    assert len(calls) == 3


def test_a_tool_the_budget_cannot_pay_for_does_not_run():
    calls = []
    tools = Tools(run=lambda a: calls.append(a) or "ok", price=lambda a: 5)
    asker = Asker(use("act"), done())
    drive(asker, tools, budget=4)
    assert calls == [] and "only 4 are left" in asker.sent()


def test_a_tool_stop_ends_the_task_with_its_reason():
    def refuse(args):
        raise qa.ToolStop("這張圖沒有通過檢查")

    events = drive(Asker(use("act")), Tools(run=refuse))
    assert stopped(events) == qa.STOP_TOOL and events[-1]["reply"] == "這張圖沒有通過檢查"


def test_a_model_that_cannot_be_reached_ends_it_with_the_reason():
    def down(messages, seed):
        raise requests.ConnectionError("refused")

    events = drive(down)
    assert stopped(events) == qa.STOP_MODEL and "refused" in events[-1]["reply"]


def test_a_tool_that_ends_the_task_ends_it_with_its_text():
    tools = Tools()
    tools.tools["propose"] = at.Tool("propose", "x", lambda a: "修補已備好", ends_task=True)
    asker = Asker(use("propose"), done("never asked"))
    events = drive(asker, tools)
    assert stopped(events) == qa.STOP_DONE and events[-1]["reply"] == "修補已備好" and len(asker.seen) == 1


def _pending_tools(propose):
    tools = Tools()
    tools.pending = True
    tools.patch_pending = lambda: tools.pending
    tools.tools["code_propose"] = at.Tool("code_propose", "x", propose, (("reason", str, True),), code=True)
    return tools


def test_ending_with_an_edit_in_the_sandbox_makes_the_patch_first():
    made = []

    def propose(args):
        made.append(args["reason"])
        return "修補已備好"

    events = drive(Asker(done("修好了")), _pending_tools(propose))
    assert stopped(events) == qa.STOP_DONE and events[-1]["reply"] == "修好了" and made == ["修好了"]


def test_a_patch_that_cannot_be_made_is_not_reported_as_fixed():
    def propose(args):
        raise gc.UsageError("These tests fail because of the change: tests/test_x.py")

    asker = Asker(done("修好了"))
    events = drive(asker, _pending_tools(propose))
    assert stopped(events) == qa.STOP_FAILURES and "修好了" not in [e.get("reply") for e in events]
    assert "tests/test_x.py" in asker.sent()


def test_every_ask_says_how_to_finish():
    asker = Asker(use("look"), done())
    drive(asker)
    assert all('"tool": "finish"' in ms[-1]["content"] for ms in asker.seen)
    assert "finish(reply)" in asker.seen[0][0]["content"]


def test_a_blocked_task_never_reaches_the_model():
    asker = Asker(done())
    with pytest.raises(gc.UsageError, match="不會送出"):
        list(qa.run("一個裸體的人", Tools(), ask=asker, budget=qa.Budget(1), should_stop=lambda: False))
    assert asker.seen == []


def test_a_blocked_reply_is_dropped_and_the_model_never_sees_it_again():
    asker = Asker(done("她全裸站著"), done("換一個說法"))
    events = drive(asker)
    assert stopped(events) == qa.STOP_DONE and events[-1]["reply"] == "換一個說法"
    assert "全裸" not in asker.sent() and "refused by the content rules" in asker.sent()


def test_blocked_tool_arguments_never_reach_the_tool():
    calls = []
    asker = Asker(json.dumps({"tool": "act", "args": {"x": "a teen"}}), done())
    drive(asker, Tools(run=lambda a: calls.append(a) or "ok"))
    assert calls == []


def test_two_blocked_replies_in_a_row_end_it():
    assert stopped(drive(Asker(done("a nude woman")))) == qa.STOP_BLOCKED


def test_code_arguments_are_python_and_are_not_held_to_the_picture_words():
    calls = []
    asker = Asker(use("code_edit", x="for child in children: pass"), done())
    drive(asker, Tools(run=lambda a: calls.append(a) or "ok"))
    assert len(calls) == 1


def test_the_refused_words_do_not_depend_on_content_gate(monkeypatch):
    """The agent runs without a person reading each step: narrowing content_gate must not narrow what it refuses."""
    monkeypatch.setattr(content_gate, "found_terms", lambda text: [])
    for text in (
        "a teen in the kitchen",
        "A nude woman",
        "小學生在教室",
        "她的陰道",
        "an underage schoolgirl",
        "young girl",
    ):
        assert qa.blocked_terms(text), text
    with pytest.raises(gc.UsageError):
        qa.check_text("a child on a swing")


def test_every_age_safety_word_is_a_refused_word():
    for word in gc.AGE_SAFETY_NEGATIVE.split(", "):
        assert qa.blocked_terms(f"a {word} here"), word


def test_ordinary_wording_passes():
    for text in (
        "一位二十多歲的女人站在窗邊",
        "portrait of a woman in a cafe",
        "the candidate is shown",
        "sussex countryside",
    ):
        assert qa.blocked_terms(text) == [], text


def test_older_steps_shrink_to_one_line_and_the_prompt_stays_inside_the_context():
    steps = [{"tool": "look", "args": {"x": n}, "thought": "看", "ok": True, "text": "長" * 1800} for n in range(10)]
    messages = qa.fit("系統" * 300, "任務", steps, [{"role": "user", "content": "舊話" * 800}] * 4, "Step 11.")
    assert sum(qa.estimate_tokens(m["content"]) for m in messages) <= qa.MAX_PROMPT_TOKENS
    assert messages[-1]["content"].endswith("Step 11.") and "任務" in "".join(m["content"] for m in messages)


def test_ask_qwen_uses_the_context_length_of_every_other_call(monkeypatch):
    seen = {}

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "{}"}, "prompt_eval_count": 77}

    def post(url, json, timeout):
        seen.update(json)
        return Reply()

    monkeypatch.setattr(qa.prompt_rewrite, "with_ollama", lambda fn, **kw: fn("http://x"))
    assert qa.ask_qwen([{"role": "user", "content": "hi"}], 3, post=post) == ("{}", 77)
    assert (
        seen["options"]["num_ctx"] == qa.gpu_topology.llm_num_ctx()
        and seen["format"] == "json"
        and seen["options"]["seed"] == 3
    )


def test_the_run_is_logged(tmp_path):
    drive(Asker(use("look"), done()), run_dir=str(tmp_path))
    rows = [json.loads(line) for line in open(tmp_path / "run.jsonl", encoding="utf-8")]
    assert rows[0]["tool"] == "look" and rows[0]["tokens"] == 100 and rows[-1]["stop"] == qa.STOP_DONE


def test_the_report_says_when_it_did_not_finish_and_stays_out_of_the_next_chat():
    done_event = {"steps": 12, "stop": qa.STOP_STEPS}
    note = qa.report(done_event, 2, 6)
    assert "沒有做完" in note and "2/6" in note
    assert pc.clean_history([{"role": "assistant", "content": "答案" + note + "\n\n✅ 生圖"}])[0]["content"] == "答案"
    assert "沒有做完" not in qa.report({"steps": 1, "stop": qa.STOP_DONE}, 0, 6)


def test_the_budget_counts_down():
    budget = qa.Budget(3)
    budget.spend(2)
    assert budget.left == 1
    budget.spend(5)
    assert budget.left == 0


@pytest.mark.parametrize("text", ["an adult wearing a school uniform", "穿校服的成年女人", "穿學生制服的人"])
def test_a_school_uniform_is_refused_even_on_an_adult(text):
    """All three Qwen builds wrote "an adult woman wearing a school uniform" for 穿制服的女生在教室, against their own rules."""
    assert qa.blocked_terms(text)


def test_an_ordinary_uniform_is_not_refused():
    assert not qa.blocked_terms("穿護理師制服的成年女人 in a nurse uniform")


def test_code_mode_asks_q8_at_the_same_context_length():
    """A 16k context solved no more hard bugs than 4096 (13/20 both, 2026-11-04): only the build changes."""
    seen = {}

    def fake(messages, seed, num_ctx):
        import gpu_topology

        seen.update(num_ctx=num_ctx, build=gpu_topology.llm_build())
        return "{}", 1

    qa.ask_in(qa.CODE, [], 0, ask=fake)
    import gpu_topology

    assert seen == {"num_ctx": gpu_topology.llm_num_ctx(), "build": "Q8_0"}


def test_a_context_leaves_room_for_the_answer():
    for context in (qa.CODE, qa.NORMAL):
        assert context.prompt_tokens + qa.NUM_PREDICT < context.ctx()
        assert context.read_chars < context.observation_chars


def test_a_bigger_context_keeps_a_long_result_whole():
    """Context stays adjustable: a bigger one must really keep more, or changing it would do nothing."""
    long = "x" * 12000  # about 4000 tokens: over the normal limit
    steps = [{"tool": "code_read", "args": {}, "thought": "", "ok": True, "text": long}]
    short = qa.fit("s", "t", steps, [], "f", limit=qa.NORMAL.prompt_tokens, keep=qa.NORMAL.observation_chars)
    whole = qa.fit("s", "t", steps, [], "f", limit=13000, keep=6000)
    assert long in whole[-1]["content"] and long not in short[-1]["content"]


def test_the_report_shows_no_counts_when_nothing_was_done():
    """A task that stopped before its first step (a refused picture, a blocked task) has no "0 steps, 0/6" line to show."""
    assert qa.report({"steps": 0, "stop": qa.STOP_TOOL}, 0, 6) == ""
    stopped = qa.report({"steps": 0, "stop": qa.STOP_USER}, 0, 6)
    assert "沒有做完" in stopped and "生圖" not in stopped and stopped.startswith(pc.AGENT_NOTE)
    assert "0/6" not in qa.report({"steps": 0, "stop": qa.STOP_TOOL}, 0, 6)
    assert "1 步、額度用了 0/6" in qa.report({"steps": 1, "stop": qa.STOP_DONE}, 0, 6)


def test_the_report_counts_pictures_apart_from_the_budget():
    """A repaint of three parts is 3 of the budget for 1 picture, and a swapped face is a picture for free: the line under
    the answer used to print the budget as "生圖 3/6 張" next to one picture."""
    note = qa.report({"steps": 2, "stop": qa.STOP_DONE}, 3, 6, made=1)
    assert "出圖 1 張" in note and "額度用了 3/6" in note and "生圖" not in note
    # only a swapped face: nothing came out of the budget, but there is a picture to count
    free = qa.report({"steps": 1, "stop": qa.STOP_DONE}, 0, 6, made=1)
    assert "出圖 1 張" in free
