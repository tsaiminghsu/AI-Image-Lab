"""model_picker: which model, whether a picture came out as asked, and how few pictures it takes."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import comfyui_client as client  # noqa: E402
import generate_character as gc  # noqa: E402
import model_picker as mp  # noqa: E402
import prompt_rewrite  # noqa: E402
import qwen_agent as qa  # noqa: E402


def brief(**changes):
    return {**mp.plain_brief(), "must_have": ["a woman", "a window"], **changes}


def good(**changes):
    return {"score": 1.0, "passed": True, "only_parts": False, "seen": "", "zh": [], "en": [], **changes}


def bad(score=0.5, **changes):
    return {
        "score": score,
        "passed": False,
        "only_parts": False,
        "seen": "",
        "zh": ["沒畫出：x"],
        "en": ["missing: x"],
        **changes,
    }


def keys(order):
    return [row["route"].key for row in order]


class Studio:
    """The handed-in work of run(): draw() spends and records, `grades` says what each picture scores, in order."""

    def __init__(self, grades, pictures=6, should_stop=lambda: False):
        self.grades, self.budget, self.should_stop = list(grades), qa.Budget(pictures), should_stop
        self.drawn, self.kept, self.written, self.repairs, self.notes = [], [], [], [], []

    def write(self, history, attempt):
        self.written.append(list(history))
        return f"tags {attempt}", f"sentence {attempt}"

    def draw(self, route, pair, stem, draft, shift):
        self.budget.spend(1)
        self.drawn.append((route.key, draft, shift, pair[1]))
        return f"{stem}.png"

    def judge(self, path, draft):
        return self.grades.pop(0)

    def repair(self, path):
        self.repairs.append(path)
        self.budget.spend(1)
        return "fixed.png"

    def keep(self, *row):
        self.kept.append(row)

    def go(self, order, the_brief=None):
        return mp.run("目標", the_brief or brief(), order, write=self.write, draw=self.draw, judge=self.judge, repair=self.repair,
                      budget=self.budget, should_stop=self.should_stop, note=self.notes.append, keep=self.keep)  # fmt: skip


def order_of(*names, runs=0):
    return [
        {"route": mp.ROUTES[name], "score": 0.9 - n / 5, "runs": runs, "why": "預設"} for n, name in enumerate(names)
    ]


def test_only_local_models_that_can_be_loaded_are_routes():
    for key in mp.ROUTES:
        assert key in client.CHECKPOINTS or key in client.ZIMAGE_MODELS
    assert not set(mp.ROUTES) & set(client.SD15_CHECKPOINTS)
    assert "qwen_image_2_1" not in mp.ROUTES  # non-commercial licence: internal tests only, never picked by itself
    assert [r.key for r in mp.ROUTES.values() if r.commercial] == ["z_image_turbo"]


def test_every_route_has_a_guess_for_every_kind():
    for route in mp.ROUTES.values():
        assert set(route.fits) == set(mp.KINDS)


def test_words_in_the_picture_go_to_the_model_that_can_write():
    assert keys(mp.rank(brief(text="早安")))[0] == "z_image_turbo"


def test_a_drawn_style_goes_to_the_illustration_model():
    assert keys(mp.rank(brief(style="illustration")))[0] == "pony"


def test_a_place_without_people_does_not_go_to_a_character_model():
    assert keys(mp.rank(brief(subject="scene")))[:2] == ["z_image_turbo", "juggernaut"]


def test_a_locked_face_or_a_pose_rules_out_what_cannot_do_it():
    assert "z_image_turbo" not in keys(mp.rank(brief(), needs_lock=True))


def test_commercial_work_only_gets_a_model_licensed_for_it():
    assert keys(mp.rank(brief(), goal="客戶的廣告圖")) == ["z_image_turbo"]


def test_commercial_work_with_a_locked_face_says_why_it_cannot_be_done():
    with pytest.raises(mp.PickError, match="授權不能商用"):
        mp.rank(brief(), goal="商用", needs_lock=True)


def test_a_model_that_is_not_installed_is_not_offered():
    assert keys(mp.rank(brief(), installed=["juggernaut"])) == ["juggernaut"]


def test_the_user_can_name_the_model():
    assert keys(mp.rank(brief(), only="pony")) == ["pony"]


def test_measured_runs_outweigh_the_table_after_a_few_pictures():
    record = [{"kind": "person", "route": "juggernaut", "score": 1.0}] * 3
    record += [{"kind": "person", "route": "z_image_turbo", "score": 0.3}] * 3
    order = mp.rank(brief(), record=record)
    assert keys(order)[0] == "juggernaut"
    assert order[0]["runs"] == 3


def test_runs_on_another_kind_of_picture_do_not_count():
    record = [{"kind": "scene", "route": "pony", "score": 1.0}] * 9
    assert mp.rank(brief(), record=record)[-1]["route"].key == "pony"


def test_a_draft_is_skipped_only_with_one_choice_or_a_clear_lead():
    assert mp.is_sure(order_of("juggernaut"))
    assert not mp.is_sure(order_of("juggernaut", "pony"))
    assert mp.is_sure(order_of("juggernaut", "pony", runs=mp.SURE_RUNS))
    close = order_of("juggernaut", "pony", runs=mp.SURE_RUNS)
    close[1]["score"] = close[0]["score"] - mp.SURE_GAP / 2
    assert not mp.is_sure(close)


def test_a_brief_keeps_what_is_valid_and_falls_back_on_the_rest():
    parsed = mp.parse_brief(
        json.dumps({"subject": "dragon", "style": "photo", "framing": "half", "text": 5, "must_have": ["a", "", "b"]})
    )
    assert parsed == {"subject": "person", "style": "photo", "framing": "half", "text": "5", "must_have": ["a", "b"]}
    assert mp.parse_brief('{"must_have": "not a list"}')["must_have"] == []
    assert len(mp.parse_brief(json.dumps({"must_have": list("abcdefgh")}))["must_have"]) == mp.MAX_ITEMS


def test_one_person_is_not_a_group_whatever_qwen_says():
    reply = json.dumps({"subject": "people", "framing": "half"})
    assert mp.parse_brief(reply, "成年男性廚師雙手捧著一盤義大利麵，半身")["subject"] == "person"
    assert mp.parse_brief(reply, "動漫風格的成年女劍士站在櫻花樹下")["subject"] == "person"
    assert mp.parse_brief(reply, "兩個成年朋友在海邊散步")["subject"] == "people"
    assert mp.parse_brief(reply, "two friends on a beach")["subject"] == "people"


def test_a_framing_needs_someone_to_frame():
    assert mp.parse_brief(json.dumps({"subject": "scene", "framing": "full"}))["framing"] == "any"


def test_only_the_words_of_the_person_name_a_model():
    assert mp.named_route("用 Juggernaut 畫") == "juggernaut"
    assert mp.named_route("改用 cyberrealistic pony") == "cyberrealistic_pony"
    assert mp.named_route("pony realism 的圖") == "pony_realism"
    assert mp.named_route("Z-Image 跑一張") == "z_image_turbo"
    assert (
        mp.named_route("一隻 pony 小馬") == "pony"
    )  # a word that happens to be a model name: the person can still reword it
    assert mp.named_route("畫一張貓") is None


def test_a_refused_word_never_stays_in_a_brief():
    parsed = mp.parse_brief(json.dumps({"must_have": ["a nude woman", "a window"], "text": "nude"}))
    assert parsed["must_have"] == ["a window"]
    assert parsed["text"] == ""


def test_a_reply_that_is_not_json_is_an_error_but_never_stops_the_picture(monkeypatch):
    with pytest.raises(mp.PickError):
        mp.parse_brief("sure!")
    monkeypatch.setattr(mp, "_ask", lambda *a, **k: "sure!")
    assert mp.ask_brief("目標", log=lambda text: None) == mp.plain_brief()


def test_the_checklist_covers_the_words_and_the_style():
    assert mp.items_of(brief(text="早安")) == ["a woman", "a window", "the words 早安 written legibly", mp.PHOTO_ITEM]
    assert mp.items_of(brief(style="illustration")) == ["a woman", "a window", mp.DRAWN_ITEM]


def test_anything_but_a_clear_true_counts_as_not_seen():
    seen, shown = mp.parse_check('{"seen": "a room", "items": [true, "yes", 1]}', 4)
    assert seen == "a room"
    assert shown == [True, False, False, False]
    assert mp.parse_check('{"items": [true, true, true]}', 2)[1] == [True, True]
    with pytest.raises(mp.PickError):
        mp.parse_check("nope", 1)


def test_all_seen_passes():
    assert mp.verdict(brief(), ["a"], "", [True])["passed"]


def test_a_missing_item_fails_and_says_what():
    v = mp.verdict(brief(), ["a", "b"], "", [True, False])
    assert not v["passed"] and not v["only_parts"]
    assert v["en"] == ["missing: b"]
    assert v["score"] == 0.5


def test_a_wrong_framing_fails_when_a_framing_was_asked_for():
    v = mp.verdict(brief(framing="full"), ["a"], "", [True], face={"ratio": 0.3}, measured=True)
    assert not v["passed"]
    assert "too close" in v["en"][0]


def test_a_framing_nobody_asked_for_is_not_held_against_a_picture():
    assert mp.verdict(brief(), ["a"], "", [True], face=None, measured=True)["passed"]


def test_no_face_found_fails_a_framing_that_was_asked_for():
    assert not mp.verdict(brief(framing="half"), ["a"], "", [True], face=None, measured=True)["passed"]


def test_a_different_person_fails():
    v = mp.verdict(brief(), ["a"], "", [True], identity=0.1)
    assert not v["passed"]
    assert "reference person" in v["en"][0]


def test_only_bad_hands_are_marked_as_repairable():
    v = mp.verdict(brief(), ["a"], "", [True], parts=[{"what": "left hand"}])
    assert v["only_parts"] and not v["passed"]
    assert not mp.verdict(brief(), ["a"], "", [False], parts=[{"what": "left hand"}])["only_parts"]


def test_a_draft_is_not_judged_on_its_hands():
    assert mp.verdict(brief(), ["a"], "", [True], parts=None)["passed"]


def test_a_model_that_needs_no_draft_can_be_done_in_one_picture():
    studio = Studio([good()])
    outcome = studio.go(order_of("z_image_turbo", "juggernaut"))
    assert outcome["passed"]
    assert studio.drawn == [("z_image_turbo", False, 0, "sentence 0")]


def test_a_draft_that_passes_goes_to_the_finished_picture_without_comparing():
    studio = Studio([good(), good()])
    outcome = studio.go(order_of("juggernaut", "z_image_turbo"))
    assert [(k, d) for k, d, _, _ in studio.drawn] == [("juggernaut", True), ("juggernaut", False)]
    assert outcome["passed"] and outcome["best"]["path"].startswith("juggernaut_02")


def test_the_next_model_is_compared_only_when_the_first_misses():
    studio = Studio([bad(0.4), bad(0.8), good()])
    outcome = studio.go(order_of("juggernaut", "pony", "z_image_turbo"))
    assert [(k, d) for k, d, _, _ in studio.drawn] == [("juggernaut", True), ("pony", True), ("pony", False)]
    assert outcome["route"].key == "pony"
    assert "草稿比較" in outcome["why"]


def test_what_was_wrong_goes_into_the_next_prompt():
    studio = Studio([bad(0.4), bad(0.3), good()])
    studio.go(order_of("juggernaut", "pony"))
    assert studio.written[1][0]["feedback"] == "missing: x"
    assert studio.drawn[-1][3] != "sentence 0"


def test_a_clear_favourite_skips_the_draft():
    studio = Studio([good()])
    studio.go(order_of("juggernaut", "pony", runs=mp.SURE_RUNS))
    assert [d for _, d, _, _ in studio.drawn] == [False]


def test_a_budget_of_one_is_not_spent_on_a_draft():
    studio = Studio([good()], pictures=1)
    outcome = studio.go(order_of("juggernaut", "pony"))
    assert outcome["passed"]
    assert [d for _, d, _, _ in studio.drawn] == [False]


def test_the_budget_is_never_overspent_and_the_best_is_kept():
    studio = Studio([bad(0.2), bad(0.3), bad(0.6), bad(0.5)], pictures=4)
    outcome = studio.go(order_of("juggernaut", "pony"))
    assert studio.budget.used == 4
    assert not outcome["passed"]
    assert outcome["best"]["score"] == 0.6


def test_a_bad_hand_is_repainted_instead_of_drawn_again():
    studio = Studio([good(), good(score=0.8, passed=False, only_parts=True, zh=["畫壞的部位 1 處"], en=["x"]), good()])
    outcome = studio.go(order_of("juggernaut", "pony"))
    assert studio.repairs == ["juggernaut_02.png"]
    assert len(studio.drawn) == 2
    assert outcome["passed"] and outcome["best"]["path"] == "fixed.png"


def test_bad_hands_on_a_finished_first_picture_are_repainted_without_trying_another_model():
    hands = good(score=0.8, passed=False, only_parts=True, zh=["畫壞的部位 1 處"], en=["x"])
    studio = Studio([hands, good()])
    outcome = studio.go(order_of("z_image_turbo", "juggernaut"))
    assert [k for k, _, _, _ in studio.drawn] == ["z_image_turbo"]
    assert studio.repairs == ["z_image_turbo_01.png"]
    assert outcome["passed"]


def test_a_route_that_stops_improving_is_left():
    grades = [good(), bad(0.5), bad(0.5), bad(0.5), good()]
    studio = Studio(grades)
    outcome = studio.go(order_of("juggernaut", "pony"))
    assert [k for k, d, _, _ in studio.drawn if not d] == ["juggernaut", "juggernaut", "juggernaut", "pony"]
    assert outcome["route"].key == "pony"


def test_the_seed_moves_on_only_when_the_same_seed_stopped_helping():
    studio = Studio([bad(0.5), bad(0.6), bad(0.6), good()], pictures=6)
    studio.go(order_of("z_image_turbo"))
    assert [shift for _, _, shift, _ in studio.drawn] == [0, 0, 0, 1]


def test_the_stop_button_is_heard_between_pictures():
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 2

    studio = Studio([bad(0.4), bad(0.5), bad(0.5), bad(0.5)], should_stop=stop)
    studio.go(order_of("z_image_turbo"))
    assert len(studio.drawn) < 4


def test_each_picture_goes_into_the_record():
    studio = Studio([bad(0.4), good()])
    studio.go(order_of("z_image_turbo"), brief(subject="scene"))
    assert studio.kept == [("scene", "z_image_turbo", 0.4, False, False), ("scene", "z_image_turbo", 1.0, True, False)]


def test_the_record_keeps_no_prompt_and_survives_a_bad_line(tmp_path):
    path = str(tmp_path / "sub" / "record.jsonl")
    mp.remember("person", "pony", 0.5, False, True, path=path)
    assert set(mp.load_record(path)[0]) == {"at", "kind", "route", "score", "passed", "draft"}
    with open(path, "a", encoding="utf-8") as f:
        f.write("broken\n")
    assert mp.load_record(path) == []  # one bad line is not worth guessing around: the table still works
    assert mp.load_record(str(tmp_path / "missing.jsonl")) == []


def test_a_refused_prompt_is_dropped_and_asked_again():
    answers = iter([("a nude woman", "fine"), ("a woman", "A woman.")])
    seen = []

    def propose(goal, the_brief, history, attempt):
        seen.append(list(history))
        return next(answers)

    assert mp.next_prompts("目標", brief(), [], 0, propose, lambda text: None) == ("a woman", "A woman.")
    assert seen == [[], []]


def test_a_model_that_keeps_failing_ends_as_a_usage_error():
    def propose(*args):
        raise prompt_rewrite.RewriteError("bad")

    with pytest.raises(gc.UsageError):
        mp.next_prompts("目標", brief(), [], 0, propose, lambda text: None)


def test_asking_again_gets_a_different_answer(monkeypatch):
    used = []

    def fake(messages, **kwargs):
        used.append(kwargs["temperature"])
        return '{"pony": "a woman", "zimage": "A woman."}'

    monkeypatch.setattr(mp, "_ask", fake)
    mp.ask_prompts("目標", brief(), [], 0)
    mp.ask_prompts("目標", brief(), [], 1)
    assert used[0] == 0 and used[1] > 0


def test_a_place_is_asked_for_without_people_and_words_without_their_wording():
    text = mp.prompt_request("目標", brief(subject="scene", text="早安"), [])
    assert "no people" in text and "leave their wording out" in text
    assert "no people" not in mp.prompt_request("目標", brief(), [])


def test_asked_for_words_are_added_by_the_program():
    pair = mp.next_prompts("目標", brief(text="早安"), [], 0, lambda *a: ("sign", "A sign."), lambda text: None)
    assert '"早安"' in pair[1]


@pytest.mark.parametrize(
    "the_brief", [brief(subject="people"), brief(text="早安"), brief(style="illustration"), brief(subject="scene")]
)
@pytest.mark.parametrize("key", list(mp.ROUTES))
def test_no_style_of_any_brief_takes_the_safety_negatives_away(the_brief, key):
    style = mp.style_of(the_brief)
    negative = gc._build_prompt_and_negative("a place", None, "safe", None, style.get("style_positive"), style.get("style_negative"),
                                             key, solo=style["solo"], allow_text=style["allow_text"])[1]  # fmt: skip
    assert gc.AGE_SAFETY_NEGATIVE in negative


def test_a_group_and_written_words_are_not_fought_by_the_negatives():
    style = mp.style_of(brief(subject="people", text="早安"))
    negative = gc._build_prompt_and_negative("two people", None, "safe", None, None, None, "juggernaut", solo=style["solo"],
                                             allow_text=style["allow_text"])[1]  # fmt: skip
    assert gc.SOLO_NEGATIVE not in negative
    assert ", text," not in negative


def test_the_canvas_fits_the_subject():
    wide, tall = gc.FULL_BODY_RESOLUTION
    assert mp.canvas(brief()) == (wide, tall)
    assert mp.canvas(brief(subject="scene")) == (tall, wide)
    assert mp.canvas(brief(subject="people")) == (tall, wide)
    assert mp.canvas(brief(subject="people", framing="full")) == (
        wide,
        tall,
    )  # the framing ranges are measured on the portrait
    assert mp.canvas(brief(subject="object")) == (1024, 1024)


def test_the_summary_says_what_is_not_solved():
    row = {**bad(0.6), "route": mp.ROUTES["pony"], "draft": False}
    text = mp.summary({"best": row, "tried": [row], "route": row["route"], "passed": False, "why": "預設"}, 1)
    assert "沒有達標" in text and "沒畫出：x" in text
    assert "沒有完成" in mp.summary({"best": None, "tried": [], "route": None, "passed": False, "why": ""}, 2)


def test_the_summary_counts_pictures_not_the_budget():
    """One picture and its repaint of three hands: 2 pictures, 4 of the budget (it used to say 共 4 張)."""
    row = {**bad(0.6), "route": mp.ROUTES["pony"], "draft": False}
    text = mp.summary({"best": row, "tried": [row, row], "route": row["route"], "passed": False, "why": "預設"}, 4)
    assert "共 2 張" in text and "額度用了 4" in text
    plain = mp.summary({"best": row, "tried": [row], "route": row["route"], "passed": False, "why": "預設"}, 1)
    assert "共 1 張" in plain and "額度" not in plain.split("。")[0]


def test_a_place_is_checked_for_people_too():
    assert mp.NO_PEOPLE_ITEM in mp.items_of(brief(subject="scene"))
    assert mp.NO_PEOPLE_ITEM in mp.items_of(brief(subject="object"))
    assert mp.NO_PEOPLE_ITEM not in mp.items_of(brief())


def test_a_model_that_cannot_do_the_kind_is_not_tried_by_itself():
    assert "cyberrealistic_pony" not in keys(mp.rank(brief(text="早安")))
    assert "pony" not in keys(mp.rank(brief(subject="scene")))
    assert keys(mp.rank(brief(text="早安"), only="pony")) == ["pony"]  # named by the person: that is their call


def test_the_words_of_a_sign_are_kept_out_of_what_qwen_rereads():
    """Qwen copied them from the feedback, the English field then held Chinese, and three refused answers ended the run."""
    history = [
        {
            "score": 0.8,
            "feedback": "missing: the words 早安 written legibly",
            "pony": "sign",
            "zimage": 'A sign reads "早安".',
        }
    ]
    assert not prompt_rewrite.CJK.search(
        mp.prompt_request("目標", brief(text=""), history).split("Earlier attempts:")[1]
    )


def test_a_failed_rewrite_keeps_the_pictures_and_moves_the_seed():
    studio = Studio([bad(0.5), good()])
    calls = []

    def write(history, attempt):
        calls.append(attempt)
        if history:
            raise mp.PickError("no usable prompt")
        return "tags", "sentence"

    studio.write = write
    outcome = studio.go(order_of("z_image_turbo"))
    assert outcome["passed"]
    assert [shift for _, _, shift, _ in studio.drawn] == [0, 1]
