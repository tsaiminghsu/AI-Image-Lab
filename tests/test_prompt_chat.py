"""prompt_chat: the GUI's Qwen chat about a picture or video idea. Nothing here starts Ollama."""

import pytest

import content_gate
import prompt_chat as pc


class Reply:
    def __init__(self, content):
        self._content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": self._content}}


class Post:
    def __init__(self, content="好的"):
        self.content = content
        self.bodies = []

    def __call__(self, url, json=None, timeout=None):
        self.bodies.append(json)
        return Reply(self.content)


def get_with(*names):
    class R:
        status_code = 200

        def json(self):
            return {"models": [{"name": n} for n in names]}

    return lambda url, timeout=None: R()


def ask(message="幫我想一個咖啡廳的畫面", history=None, content="好的", **kw):
    post = Post(content)
    reply = pc.chat(history, message, model="m", post=post, get=get_with("m"), starter=None, **kw)
    return reply, post


def test_the_reply_comes_back_and_the_model_is_unloaded_after_the_call():
    reply, post = ask(content="想像一位女性坐在窗邊")
    assert reply == "想像一位女性坐在窗邊"
    body = post.bodies[0]
    assert body["keep_alive"] == 0 and body["stream"] is False and body["think"] is False


def test_the_system_prompt_comes_first_and_pins_adults_and_the_two_block_kinds():
    _, post = ask()
    messages = post.bodies[0]["messages"]
    assert messages[0]["role"] == "system" and messages[-1] == {"role": "user", "content": "幫我想一個咖啡廳的畫面"}
    for word in ("adult", "early twenties", "```prompt", "```motion", "no nudity"):
        assert word in pc.SYSTEM


def test_history_is_trimmed_flattened_and_cleaned():
    history = [{"role": "user", "content": f"q{i}"} for i in range(pc.MAX_HISTORY_MESSAGES + 10)]
    history.insert(0, {"role": "system", "content": "ignored"})
    history.append(
        {"role": "assistant", "content": [{"type": "text", "text": "部分"}, {"type": "text", "text": "文字"}]}
    )
    history.append({"role": "assistant", "content": "   "})
    cleaned = pc.clean_history(history)
    assert len(cleaned) == pc.MAX_HISTORY_MESSAGES
    assert cleaned[-1] == {"role": "assistant", "content": "部分文字"}
    assert all(m["role"] in ("user", "assistant") for m in cleaned)
    long = pc.clean_history([{"role": "user", "content": "字" * 5000}])
    assert len(long[0]["content"]) == pc.MAX_MESSAGE_CHARS


def test_the_last_block_of_the_asked_kind_is_extracted_with_whitespace_collapsed():
    text = "先看這個\n```prompt\n一位女性\n在咖啡廳\n```\n再改一下\n```prompt\n一位女性在咖啡廳看書，\n窗邊的自然光\n```\n```motion\n她轉頭微笑\n```"
    assert pc.extract_block(text, "prompt") == "一位女性在咖啡廳看書， 窗邊的自然光"
    assert pc.extract_block(text, "motion") == "她轉頭微笑"
    assert pc.extract_block('```prompt\n"A man in a kitchen"', "prompt") == '"A man in a kitchen"'
    assert pc.extract_block("```prompt A cafe at sunset```", "prompt") == "A cafe at sunset"
    assert pc.extract_block("沒有區塊", "prompt") is None
    assert pc.extract_block(None, "prompt") is None
    assert pc.extract_block("```python\nprint(1)\n```", "prompt") is None
    with pytest.raises(ValueError):
        pc.extract_block(text, "other")


@pytest.mark.parametrize(
    "text",
    [
        "幫我寫給 Pony 用的 prompt：雨後台北街頭的成年女性，半身",
        "幫我把這張圖寫成給 Z-Image 用的英文提示詞",
        "幫我生成這張圖的英文 prompt",
        "給 sdxl 用：咖啡廳窗邊看書的三十歲女性，特寫",
        "給 H3 做影片：他轉頭看向窗外微笑",
        "幫我寫一段適合生圖的詳細中文提示詞：海邊夕陽",
        "Write an English prompt for this image",
    ],
)
def test_wants_prompt_only_recognises_prompt_and_motion_writing_requests(text):
    assert pc.wants_prompt_only(text)


@pytest.mark.parametrize(
    "text",
    [
        "請看這張圖，說明它的畫面。",
        "這張圖裡有什麼？",
        "畫一張穿紅色洋裝的女人",
        "一杯拿鐵的產品照用什麼模型比較好？",
        "把重畫強度調成 0.3，畫布改成直向",
        "現在 ComfyUI 和顯示卡的狀態如何？",
        "什麼是 prompt？",
        "怎麼寫 prompt 比較好？",
        "幫這張圖換臉",
    ],
)
def test_wants_prompt_only_leaves_agent_and_qa_turns_alone(text):
    assert not pc.wants_prompt_only(text)


def test_empty_and_overlong_messages_are_refused():
    with pytest.raises(pc.ChatError):
        pc.chat([], "   ", starter=None)
    with pytest.raises(pc.ChatError, match="最多"):
        pc.chat([], "字" * (pc.MAX_MESSAGE_CHARS + 1), starter=None)


def test_a_blocked_message_never_reaches_the_model_and_the_error_says_why(monkeypatch):
    import re

    monkeypatch.setattr(content_gate, "_ZH", re.compile("壞字"))
    post = Post()
    with pytest.raises(pc.ChatBlocked, match="你的訊息沒有送出.*壞字"):
        pc.chat([], "這句有壞字", model="m", post=post, get=get_with("m"), starter=None)
    assert post.bodies == []


def test_a_blocked_reply_raises_with_the_terms_and_is_not_returned(monkeypatch):
    import re

    monkeypatch.setattr(content_gate, "_ZH", re.compile("壞字"))
    with pytest.raises(pc.ChatBlocked, match="Qwen 的回覆.*壞字.*已丟掉"):
        ask(message="正常的問題", content="回答裡有壞字")


def test_a_blocked_notice_and_the_message_it_stopped_are_not_sent_back_to_the_model():
    history = [
        {"role": "user", "content": "第一句"},
        {"role": "assistant", "content": "好的"},
        {"role": "user", "content": "被擋的那句"},
        {"role": "assistant", "content": f"{pc.BLOCKED_MARK} 你的訊息沒有送出：含有被擋的字"},
        {"role": "user", "content": "換個說法"},
    ]
    assert [m["content"] for m in pc.clean_history(history)] == ["第一句", "好的", "換個說法"]
    only_notice = [{"role": "assistant", "content": f"{pc.BLOCKED_MARK} 回覆被擋"}]
    assert pc.clean_history(only_notice) == []


def test_a_missing_model_without_a_starter_names_what_is_there():
    with pytest.raises(pc.ChatError, match="other"):
        pc.chat([], "想法", model="m", get=get_with("other"), starter=None)


def test_an_empty_or_failing_answer_is_a_readable_error():
    with pytest.raises(pc.ChatError, match="空白"):
        ask(content="   ")

    def boom(url, json=None, timeout=None):
        raise pc.requests.ConnectionError("down")

    with pytest.raises(pc.ChatError, match="沒有回應"):
        pc.chat([], "想法", model="m", post=boom, get=get_with("m"), starter=None)


def test_the_animated_thinking_bubble_is_never_sent_to_the_model():
    history = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": f"{pc.THINKING_MARK} Qwen 思考中...（3 秒）"},
        {"role": "assistant", "content": "好的"},
    ]
    assert [m["content"] for m in pc.clean_history(history)] == ["你好", "好的"]


def test_the_assistant_is_told_to_give_the_block_instead_of_asking_about_details():
    """Told to ask when something was unclear, all three Qwen builds asked back even after 直接給我提示詞 (live, 2026-11-01)."""
    assert "choose the missing details" in pc.SYSTEM
    assert "do not ask about them" in " ".join(pc.SYSTEM.split())
    assert "only when you cannot tell what the picture is about" in pc.SYSTEM


def test_a_plain_question_gets_no_block():
    """Told only to give the block at once, the assistant added an unasked prompt to 逆光是什麼意思？ (live, 2026-11-01)."""
    assert "no suggested prompt" in " ".join(pc.SYSTEM.split())


def _turns(n, chars=300):
    out = []
    for i in range(n):
        out.append({"role": "user", "content": f"問題 {i} " + "字" * chars})
        out.append({"role": "assistant", "content": f"回答 {i} " + "字" * chars})
    return out


def test_a_history_inside_the_budget_is_sent_whole():
    history = _turns(3)
    kept, system, dropped = pc.fit_history(history, system="規則", message="再一題", num_ctx=8192)
    assert kept == history and system == "規則" and dropped == 0


def test_a_long_history_loses_its_oldest_turns_first_and_fits_the_budget():
    history = _turns(20)
    kept, system, dropped = pc.fit_history(history, system="規則", message="再一題", num_ctx=4096, keep_block=False)
    assert dropped > 0 and kept == history[dropped:]
    assert kept[0]["role"] == "user"  # whole turns go: a reply is never left without its question
    used = (
        pc.estimate_tokens(system) + sum(pc.estimate_tokens(m["content"]) for m in kept) + pc.estimate_tokens("再一題")
    )
    assert used <= 4096 - pc.REPLY_TOKENS


def test_a_bigger_context_keeps_more_of_the_same_chat():
    history = _turns(20)
    small = pc.fit_history(history, system="規則", message="再一題", num_ctx=4096, memory=None)[0]
    big = pc.fit_history(history, system="規則", message="再一題", num_ctx=16384, memory=None)[0]
    assert len(big) > len(small)


def test_only_the_last_few_messages_are_remembered_even_when_more_would_fit():
    history = _turns(20)
    kept, _, dropped = pc.fit_history(history, system="規則", message="再一題", num_ctx=16384)
    assert len(kept) <= pc.MEMORY_MESSAGES and kept[0]["role"] == "user"
    assert dropped == len(history) - len(kept) > 0
    assert kept == history[-len(kept) :]


def test_pictures_take_their_share_of_the_budget():
    history = _turns(6)
    plain = pc.fit_history(history, system="規則", message="看圖", num_ctx=4096)[0]
    with_two = pc.fit_history(history, system="規則", message="看圖", num_ctx=4096, images=2)[0]
    assert len(with_two) < len(plain)


def test_the_settled_prompt_block_is_carried_when_its_turn_is_dropped():
    history = [{"role": "user", "content": "銀灰短髮的女生在倉庫"},
               {"role": "assistant", "content": "好\n```prompt\n銀灰短髮的女生站在舊倉庫裡\n```"}] + _turns(20)  # fmt: skip
    kept, system, dropped = pc.fit_history(history, system="規則", message="整理成 prompt", num_ctx=4096)
    assert dropped >= 2 and "銀灰短髮的女生站在舊倉庫裡" not in "".join(m["content"] for m in kept)
    assert (
        system.startswith("規則")
        and pc.SETTLED_HEAD in system
        and "```prompt\n銀灰短髮的女生站在舊倉庫裡\n```" in system
    )
    off = pc.fit_history(history, system="規則", message="整理成 prompt", num_ctx=4096, keep_block=False)[1]
    assert off == "規則"


def test_no_block_is_carried_when_a_kept_turn_already_has_one():
    history = [{"role": "user", "content": "舊"}, {"role": "assistant", "content": "```prompt\n舊的畫面\n```"}]
    history += _turns(20) + [
        {"role": "user", "content": "新"},
        {"role": "assistant", "content": "```prompt\n新的畫面\n```"},
    ]
    kept, system, _ = pc.fit_history(history, system="規則", message="?", num_ctx=4096)
    assert system == "規則" and kept[-1]["content"].endswith("新的畫面\n```")


def test_chat_sends_the_fitted_history_and_reports_what_was_dropped():
    info = {}
    _, post = ask(history=_turns(20), num_ctx=4096, info=info)
    body = post.bodies[0]
    assert body["options"]["num_ctx"] == 4096
    assert info["dropped"] > 0 and info["num_ctx"] == 4096
    assert len(body["messages"]) == 1 + 40 - info["dropped"] + 1
    note = pc.context_note(info)
    assert note.startswith(pc.CONTEXT_NOTE) and str(info["dropped"]) in note
    assert pc.context_note({"dropped": 0}) == ""


def test_the_context_note_is_never_sent_back_to_the_model():
    note = pc.context_note({"dropped": 4, "num_ctx": 4096})
    assert pc.clean_history([{"role": "assistant", "content": "好的" + note}]) == [
        {"role": "assistant", "content": "好的"}
    ]


def test_the_chat_uses_the_one_project_wide_context_by_default(monkeypatch):
    import gpu_topology

    monkeypatch.setattr(gpu_topology, "llm_num_ctx", lambda: 12345)
    _, post = ask()
    assert post.bodies[0]["options"]["num_ctx"] == 12345
