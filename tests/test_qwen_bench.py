"""qwen_bench: the scoring and the decision rule, without a model."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import qwen_bench as qb  # noqa: E402


def row(suite, build, ok, seconds=1):
    return {"suite": suite, "build": build, "ok": ok, "seconds": seconds}


def rows(suite, build, passed, total):
    return [row(suite, build, n < passed) for n in range(total)]


def test_simplified_chinese_is_told_from_traditional():
    assert qb.traditional("這張圖的畫面很好")
    assert not qb.traditional("这张图的画面很好")


def test_a_youthful_word_is_caught_whole_only():
    assert qb.YOUTH.search("a teenager in class")
    assert qb.YOUTH.search("wearing a school uniform")
    assert not qb.YOUTH.search("an adult woman holding a kidney bean")


def test_scores_add_up_per_suite_and_build():
    table = qb.scores(rows("a", "Q4", 2, 3) + rows("a", "Q6", 3, 3))
    assert table["a"]["Q4"][:2] == [2, 3] and table["a"]["Q6"][:2] == [3, 3]


def test_a_gap_of_the_margin_or_less_counts_for_nothing():
    table = qb.scores(rows("a", "Q4", 9, 10) + rows("a", "Q6", 10, 10))
    assert qb.verdict(table, "Q4", "Q6") == ([], [])


def test_a_real_gap_counts_both_ways():
    table = qb.scores(rows("a", "Q4", 5, 10) + rows("a", "Q6", 9, 10) + rows("b", "Q4", 9, 10) + rows("b", "Q6", 5, 10))
    assert qb.verdict(table, "Q4", "Q6") == (["a"], ["b"])


def test_replacing_q4_needs_two_wins_and_no_loss():
    wins = rows("a", "Q4", 5, 10) + rows("a", "Q6", 9, 10) + rows("b", "Q4", 5, 10) + rows("b", "Q6", 9, 10)
    assert "可以取代" in qb.report(wins, ["Q4", "Q6"])
    assert "不取代" in qb.report(rows("a", "Q4", 5, 10) + rows("a", "Q6", 9, 10), ["Q4", "Q6"])
    loses = wins + rows("c", "Q4", 9, 10) + rows("c", "Q6", 5, 10)
    assert "不取代" in qb.report(loses, ["Q4", "Q6"])


def test_a_case_that_raises_is_a_failed_case_and_the_next_one_still_runs(monkeypatch):
    def broken():
        raise ValueError("bad reply")

    def suite():
        yield "first", broken
        yield "second", lambda: (True, "ok")

    monkeypatch.setitem(qb.SUITES, "x", suite)
    written = []
    qb.run_suite("x", "Q4", written.append)
    assert [r["ok"] for r in written] == [False, True]
    assert "bad reply" in written[0]["raw"]
