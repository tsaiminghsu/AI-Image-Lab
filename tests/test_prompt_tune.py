"""prompt_tune: the Qwen -> picture -> score -> Qwen loop. No Ollama, ComfyUI or InsightFace is started here."""

import json

import pytest

import generate_character as gc
import prompt_rewrite as pr
import prompt_tune as pt


class Guard:
    def __init__(self):
        self.calls = []

    def before_batch(self, max_start_temp_c=None):
        self.calls.append("batch")

    def before_image(self):
        self.calls.append("image")

    def wait_until_cool(self):
        self.calls.append("cool")
        return {"waited_seconds": 0}


def pair(n):
    return (f"1girl, early twenties, living room, attempt {n}", f"A woman in her early twenties, attempt {n}.")


def loop(tmp_path, propose, scores, rounds=2, per_round=2, goal="站在客廳窗邊的女人", stop=lambda: False):
    made, scored = [], iter(scores)

    def generate(pony, zimage, stem):
        made.append((pony, zimage, stem))
        return str(tmp_path / f"{stem}_pony.png"), str(tmp_path / f"{stem}.png")

    def score(path):
        return {"score": next(scored), "zh": "z", "en": "e"}

    guard = Guard()
    records = list(
        pt.run(
            goal,
            "full",
            rounds,
            per_round,
            propose=propose,
            generate=generate,
            score=score,
            guard=guard,
            start_temp_c=55,
            should_stop=stop,
            run_dir=str(tmp_path),
            log=lambda m: None,
        )
    )
    return records, made, guard


def test_framing_scores_one_inside_the_range_and_falls_off_outside():
    assert pt.framing_score(0.08, "full") == 1.0
    assert pt.framing_score(0.24, "full") == pytest.approx(0.25, abs=0.01)  # twice the upper edge
    assert pt.framing_score(None, "full") == 0.0
    assert pt.framing_score(0.4, "close") == 1.0 and pt.framing_score(0.4, "half") < 1.0


def test_the_ranges_do_not_overlap_so_one_picture_cannot_fit_two_framings():
    spans = sorted(f["range"] for f in pt.FRAMINGS.values())
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def test_judge_names_what_is_wrong_for_the_person_and_for_qwen():
    assert pt.judge(None, "full")["score"] == 0.0
    near = pt.judge({"ratio": 0.4}, "full")
    assert "太近" in near["zh"] and "pull the camera back" in near["en"]
    far = pt.judge({"ratio": 0.05}, "close")
    assert "太遠" in far["zh"] and "closer" in far["en"]
    # with an anchor, a different face costs up to 0.3 of the score
    assert pt.judge({"ratio": 0.08}, "full", identity=0.6)["score"] == 1.0
    other = pt.judge({"ratio": 0.08}, "full", identity=0.0)
    assert other["score"] == pytest.approx(0.7) and "reference person" in other["en"]


def test_the_loop_draws_every_attempt_with_the_same_settings_and_writes_a_manifest(tmp_path):
    records, made, guard = loop(tmp_path, lambda g, f, h, a: pair(a), [0.2, 0.4, 0.5, 0.6])
    assert [r["attempt"] for r in records] == [1, 2, 3, 4] and [r["round"] for r in records] == [1, 1, 2, 2]
    assert [m[2] for m in made] == ["t01", "t02", "t03", "t04"]
    assert guard.calls.count("batch") == 1 and guard.calls.count("cool") == 4
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["goal"] == "站在客廳窗邊的女人" and len(manifest["attempts"]) == 4
    assert pt.best(records)["attempt"] == 4


def test_qwen_sees_the_scores_of_earlier_attempts(tmp_path):
    seen = []

    def propose(goal, framing, history, attempt):
        seen.append([h["score"] for h in history])
        return pair(len(seen))

    loop(tmp_path, propose, [0.1, 0.3, 0.5, 0.7])
    assert seen == [[], [0.1], [0.1, 0.3], [0.1, 0.3, 0.5]]


def test_a_good_enough_picture_ends_the_loop_early(tmp_path):
    records, made, _ = loop(tmp_path, lambda g, f, h, a: pair(a), [0.3, pt.GOOD_ENOUGH], rounds=3)
    assert len(records) == len(made) == 2


def test_a_refused_candidate_is_neither_drawn_nor_fed_back(tmp_path):
    asked, histories = [], []

    def propose(goal, framing, history, attempt):
        asked.append(attempt)
        histories.append([h["pony"] for h in history])
        if len(asked) == 1:
            return "1girl, nude, bedroom", "A nude woman in her early twenties."
        return pair(len(asked))

    records, made, _ = loop(tmp_path, propose, [0.4, 0.5], rounds=1)
    assert all("nude" not in m[0] and "nude" not in m[1] for m in made)
    assert all("nude" not in p for h in histories for p in h)
    assert len(made) == 2 and asked[0] != asked[1]  # the slot asked again with a different seed


def test_a_slot_with_no_usable_answer_is_recorded_and_the_loop_goes_on(tmp_path):
    calls = []

    def propose(goal, framing, history, attempt):
        calls.append(attempt)
        if len(calls) <= pt.PROPOSE_TRIES:
            raise pr.RewriteError("bad json")
        return pair(attempt)

    records, made, _ = loop(tmp_path, propose, [0.5], rounds=1)
    assert "Qwen" in records[0]["error"] and records[0]["pony"] is None
    assert len(made) == 1


def test_a_blocked_goal_never_reaches_qwen(tmp_path):
    def propose(*a):
        raise AssertionError("asked")

    with pytest.raises(gc.UsageError):
        loop(tmp_path, propose, [], goal="裸體的女人")


def test_the_limits_are_checked_before_anything_runs(tmp_path):
    with pytest.raises(pt.TuneError):
        pt.check_limits(pt.MAX_ROUNDS + 1, 1)
    with pytest.raises(pt.TuneError):
        pt.check_limits(1, pt.MAX_PER_ROUND + 1)
    assert pt.check_limits(pt.MAX_ROUNDS, pt.MAX_PER_ROUND) == (pt.MAX_ROUNDS, pt.MAX_PER_ROUND)
    assert pt.MAX_ROUNDS * pt.MAX_PER_ROUND <= pt.MAX_TOTAL


def test_stop_ends_the_loop_before_the_next_round(tmp_path):
    state = {"n": 0}

    def propose(goal, framing, history, attempt):
        state["n"] += 1
        return pair(attempt)

    records, _, _ = loop(tmp_path, propose, [0.1, 0.2], rounds=3, stop=lambda: state["n"] >= 2)
    assert len(records) == 2


def test_qwen_gets_the_rewrite_rules_plus_the_tuning_rules():
    bodies = []

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": json.dumps({"pony": "1girl, standing", "zimage": "A woman stands."})}}

    def post(url, json=None, timeout=None):
        bodies.append(json)
        return Reply()

    history = [{"pony": "p", "zimage": "z", "score": 0.3, "feedback": "too close"}]
    got = pt.ask_qwen(
        "站著的女人",
        "full",
        history,
        4,
        model="m",
        url="http://x",
        post=post,
        get=lambda url, timeout=None: type(
            "R", (), {"status_code": 200, "json": lambda s: {"models": [{"name": "m"}]}}
        )(),
        starter=None,
    )
    assert got == ("1girl, standing", "A woman stands.")
    system, user = bodies[0]["messages"][0]["content"], bodies[0]["messages"][1]["content"]
    assert system.startswith(pr.SYSTEM) and "no nudity or sexual content" in system
    assert "full-body" in user and "score 0.30 (too close)" in user
    assert bodies[0]["options"]["seed"] == 4
