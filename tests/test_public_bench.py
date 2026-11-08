"""public_bench: the scoring of the five public sets, without a model or the network."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import public_bench as pb  # noqa: E402


def test_a_sample_is_the_same_every_time_and_keeps_the_order():
    items = list(range(1000))
    first, again = pb.sample(items, 10), pb.sample(items, 10)
    assert first == again == sorted(first) and len(set(first)) == 10
    assert pb.sample([1, 2], 10) == [1, 2]


@pytest.mark.parametrize(
    ("reply", "choice"),
    [("B", "B"), ("答案：C。", "C"), ("(D) 因為…", "D"), ("Because A is right", "A"), ("不確定", None)],
)
def test_the_choice_is_the_first_letter_that_stands_alone(reply, choice):
    assert pb.choice_of(reply) == choice


def test_the_choice_prompt_lists_every_option():
    text = pb.tmmlu_prompt({"question": "Q", "A": "a", "B": "b", "C": "c", "D": "d"})
    assert all(f"{k}. {k.lower()}" in text for k in "ABCD")


@pytest.mark.parametrize(
    ("reply", "number"),
    [
        ("3 + 4 = 7\nThe answer is 7.", 7),
        ("so 1,200 eggs. The answer is $1,200", 1200),
        ("... 5 then 18", 18),
        ("no number", None),
    ],
)
def test_the_final_number_is_read_like_gsm8k(reply, number):
    assert pb.number_of(reply) == number


def test_the_gold_number_follows_the_four_hashes():
    assert pb.gold_of("Janet sells 9 a day.\n#### 1,018") == 1018


def row(instruction, **kwargs):
    return {"instruction_id_list": [instruction], "kwargs": [{**{"unused": None}, **kwargs}]}


@pytest.mark.parametrize(
    ("instruction", "kwargs", "good", "bad"),
    [
        ("punctuation:no_comma", {}, "No commas here.", "One, two."),
        ("change_case:english_lowercase", {}, "all lower case.", "Not lower."),
        ("change_case:english_capital", {}, "ALL CAPS.", "Mostly CAPS but not."),
        ("startend:quotation", {}, '"Wrapped."', "Not wrapped."),
        ("startend:end_checker", {"end_phrase": "Is there anything else?"}, "Done. Is there anything else?", "Done."),
        ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', "{a: 1}"),
        ("detectable_format:title", {}, "<<A Title>>\nText", "A Title\nText"),
        ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* one\n* two", "* one\n* two\n* three"),
        ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*a* and *b*", "*a* only"),
        ("detectable_format:multiple_sections", {"section_spliter": "SECTION", "num_sections": 2}, "SECTION 1\na\nSECTION 2\nb", "SECTION 1\na"),
        ("detectable_format:constrained_response", {}, "My answer is yes.", "Yes."),
        ("detectable_content:number_placeholders", {"num_placeholders": 2}, "[name] at [place]", "[name] only"),
        ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Hi.\nP.S. bye", "Hi. bye"),
        ("keywords:existence", {"keywords": ["apple", "pear"]}, "An Apple and a pear.", "An apple only."),
        ("keywords:forbidden_words", {"forbidden_words": ["cat"]}, "A dog and a category.", "A cat."),
        ("keywords:frequency", {"keyword": "sun", "frequency": 2, "relation": "at least"}, "sun and sun", "sun once"),
        ("keywords:letter_frequency", {"letter": "z", "let_frequency": 2, "let_relation": "less than"}, "zoo", "zigzag"),
        ("length_constraints:number_words", {"num_words": 3, "relation": "less than"}, "two words", "three whole words"),
        ("length_constraints:number_sentences", {"num_sentences": 2, "relation": "at least"}, "One. Two.", "Only one."),
        ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "first\n***\nsecond", "first\n***\n\n***\nthird"),
        ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "then"},
         "First part.\n\nThen, more.", "First part.\n\nAnd more."),
        ("combination:two_responses", {}, "One answer.\n******\nAnother answer.", "Same.\n******\nSame."),
        ("combination:repeat_prompt", {"prompt_to_repeat": "Write a poem"}, "Write a poem\nRoses...", "Roses..."),
        ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, "BIG and HUGE", "only BIG"),
    ],
)  # fmt: skip
def test_each_ifeval_check_passes_and_fails_as_written(instruction, kwargs, good, bad):
    assert pb.ifeval_checks(good, row(instruction, **kwargs)) == [True]
    assert pb.ifeval_checks(bad, row(instruction, **kwargs)) == [False]


def test_an_empty_reply_follows_no_instruction():
    assert pb.ifeval_checks("", row("punctuation:no_comma")) == [False]


def test_every_ifeval_instruction_but_the_language_one_has_a_check():
    assert "language:response_language" not in pb.CHECKERS and len(pb.CHECKERS) == 24


def test_bfcl_types_become_json_schema_words():
    schema = pb.to_schema(
        {"type": "dict", "properties": {"x": {"type": "float"}, "y": {"type": "tuple", "items": {"type": "integer"}}}}
    )
    assert schema == {
        "type": "object",
        "properties": {"x": {"type": "number"}, "y": {"type": "array", "items": {"type": "integer"}}},
    }


def test_a_dotted_function_name_is_sent_without_dots_and_scored_with_them():
    tools, names = pb.tools_of(
        {"function": [{"name": "math.factorial", "parameters": {"type": "dict", "properties": {}}}]}
    )
    assert tools[0]["function"]["name"] == "math_factorial" and names["math_factorial"] == "math.factorial"


TRUTH = [{"calc_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]


def calls(name="calc_area", **args):
    return [{"function": {"name": name, "arguments": args}}]


def test_a_right_call_passes_with_or_without_an_optional_argument():
    assert pb.bfcl_match(calls(base=10, height=5), TRUTH, {})
    assert pb.bfcl_match(calls(base=10.0, height=5, unit="Units"), TRUTH, {})


@pytest.mark.parametrize(
    "wrong",
    [
        calls(base=10),
        calls(base=10, height=6),
        calls(base=10, height=5, color="red"),
        calls("other", base=10, height=5),
        [],
    ],
)
def test_a_wrong_call_fails(wrong):
    assert not pb.bfcl_match(wrong, TRUTH, {})


def test_two_calls_are_not_one():
    assert not pb.bfcl_match(calls(base=10, height=5) * 2, TRUTH, {})


def test_ocrbench_reads_the_answer_inside_the_reply():
    assert pb.ocr_match("The sign says CENTRE.", ["centre"], "Regular Text Recognition")
    assert not pb.ocr_match("CENTER", ["centre"], "Regular Text Recognition")
    assert pb.ocr_match("x ^ { 2 } + 1", ["x^{2}+1"], "Handwritten Mathematical Expression Recognition")


def test_the_noise_of_a_score_shrinks_with_more_questions():
    assert pb.margin(50, 100) > pb.margin(500, 1000) > 0
    assert round(pb.margin(50, 100)) == 10


def test_a_rerun_keeps_what_a_stopped_run_wrote_but_asks_errors_again(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text(
        '{"build": "Q4_K_M", "suite": "gsm8k", "case": "a", "ok": true, "raw": "7"}\n'
        '{"build": "Q4_K_M", "suite": "gsm8k", "case": "b", "ok": false, "raw": "ConnectionError: refused"}\n'
        '{"build": "Q4_K_M", "suite": "gsm8k", "ca',
        encoding="utf-8",
    )
    assert [r["case"] for r in pb.earlier(str(path))] == ["a"]
    assert pb.earlier(str(tmp_path / "none.jsonl")) == []
