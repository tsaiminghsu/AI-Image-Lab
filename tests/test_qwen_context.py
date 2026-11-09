"""qwen_context: the context-size bench. Only the parts that need no card: the test chat, the scoring, the summary."""

import pytest

import prompt_chat as pc
import qwen_context as qc


@pytest.fixture(scope="module")
def answers():
    return qc.filler_answers()


def test_the_filler_never_holds_a_fact_word_or_a_code_fence(answers):
    assert len(answers) >= 8
    for text in answers:
        assert "```" not in text
        for _, _, _, words in qc.FACTS:
            assert not any(w in text for w in words), text[:80]


@pytest.mark.parametrize("style", ["ack", "blocks"])
def test_the_chat_says_every_fact_once_at_its_position_and_has_about_the_asked_size(answers, style):
    history, where = qc.build_chat(10000, 1, style, answers)
    said = [m["content"] for m in history if m["role"] == "user" and any(m["content"] == f[1] for f in qc.FACTS)]
    assert sorted(said) == sorted(f[1] for f in qc.FACTS)
    assert sorted(where.values()) == sorted(list(qc.POSITIONS) * 2)
    size = sum(pc.estimate_tokens(m["content"]) for m in history)
    assert 10000 <= size <= 12500
    assert [m["role"] for m in history[:2]] == ["user", "assistant"]
    first_fact = next(i for i, m in enumerate(history) if any(m["content"] == f[1] for f in qc.FACTS))
    last_fact = max(i for i, m in enumerate(history) if any(m["content"] == f[1] for f in qc.FACTS))
    assert first_fact < len(history) * 0.2 and last_fact > len(history) * 0.6


def test_the_block_style_answers_each_fact_with_the_whole_prompt_so_far(answers):
    history, _ = qc.build_chat(10000, 0, "blocks", answers)
    blocks = [
        pc.extract_block(m["content"]) for m in history if m["role"] == "assistant" and "```prompt" in m["content"]
    ]
    assert len(blocks) == len(qc.FACTS)
    assert all(f[2] in blocks[-1] for f in qc.FACTS)


def test_over_three_seeds_every_fact_is_said_early_in_the_middle_and_late(answers):
    seen = {f[0]: set() for f in qc.FACTS}
    for seed in qc.SEEDS:
        for key, pos in qc.build_chat(4000, seed, "ack", answers)[1].items():
            seen[key].add(pos)
    assert all(v == set(qc.POSITIONS) for v in seen.values())


def test_the_score_counts_only_the_block_and_checks_the_format():
    where = {f[0]: "early" for f in qc.FACTS}
    reply = "銀灰色短髮很好看（這句不算）\n```prompt\n墨綠色燈芯絨外套，舊倉庫，橘色逆光\n```"
    s = qc.score(reply, where)
    assert s["kept"] == {"hair": False, "outfit": True, "place": True, "light": True, "prop": False, "framing": False}
    assert s["recall"] == 0.5 and s["format_ok"] and s["by_position"] == {"early": 0.5}
    assert not qc.score(reply + "\n```prompt\n第二個\n```", where)["format_ok"]
    assert qc.score("沒有區塊", where)["recall"] == 0


def test_the_bench_sends_what_the_panel_sends(answers, monkeypatch):
    sent = []
    monkeypatch.setattr(qc, "chat", lambda model, messages, num_ctx, seed: sent.append(messages) or {"reply": ""})
    history, _ = qc.build_chat(26000, 0, "blocks", answers)
    res = qc.ask_chat("m", history, 4096, 1, "fit_block")
    expected, system, dropped = pc.fit_history(history, system=pc.SYSTEM, message=qc.ASK, num_ctx=4096)
    assert sent[0] == [{"role": "system", "content": system}, *expected, {"role": "user", "content": qc.ASK}]
    assert res["dropped"] == dropped > 0 and res["carried"]
    qc.ask_chat("m", history, 4096, 1, "raw")
    assert len(sent[1]) == len(history) + 2 and sent[1][0]["content"] == pc.SYSTEM


def test_the_summary_has_a_line_per_cell():
    cell = {"gpu": "NVIDIA GeForce RTX 2070", "build": "Q4_K_M", "num_ctx": 8192,
            "fit": {"vram_share": 1.0, "mem_after_mib": 6900, "free_mib": 1292, "load_s": 4.2},
            "speed": [{"fill": 0.9, "prompt_tok_s": 1200, "first_word_s": 6.1, "reply_tok_s": 50}],
            "memory": [{"style": "ack", "mode": "fit", "chat_tokens": 10000, "score": {"recall": 0.5, "format_ok": True}}],
            "gpu_stats": {"peak_temp_c": 70}}  # fmt: skip
    text = qc.summarize([cell, {"gpu": "x", "build": "Q8_0", "error": "no such card or build"}])
    assert "RTX 2070" in text and "8192" in text and "0.50" in text and "format 1/1" in text
    assert "no such card" in text.splitlines()[1]
