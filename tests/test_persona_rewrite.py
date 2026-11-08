"""persona_rewrite: the local Qwen's own instruction and word checks for the persona tab. Offline: fake Ollama."""

import json
from types import SimpleNamespace

import generate_character as gc
import persona_rewrite as prw
import pytest

IDEA = "成年人物，女性，20 出頭，台灣人，長直髮。Reference tags: 1woman, Taiwanese woman, adult in her early twenties, long straight hair"
GOOD = {
    "pony": "1woman, Taiwanese woman, adult in her early twenties, long straight hair, casual t-shirt and jeans, close-up portrait",
    "zimage": "A Taiwanese woman, an adult in her early twenties, with long straight hair, wears a t-shirt and jeans. Close-up portrait.",
}


class Reply:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": self.content}}


def run(reply, **kw):
    sent = []

    def post(url, json=None, timeout=None):
        sent.append((url, json))
        return Reply(reply if isinstance(reply, str) else __import__("json").dumps(reply))

    get = lambda *a, **k: SimpleNamespace(  # noqa: E731
        status_code=200, json=lambda: {"models": [{"name": prw.h3_idea.DEFAULT_MODEL}]}
    )
    return prw.rewrite(IDEA, post=post, get=get, starter=None, url="http://x", **kw), sent


def test_a_good_reply_comes_back_and_the_request_carries_the_persona_instruction():
    (pony, zimage), sent = run(GOOD)
    assert pony == GOOD["pony"] and zimage == GOOD["zimage"]
    ((url, body),) = sent
    assert url.endswith("/api/chat") and body["format"] == "json" and body["options"]["temperature"] == 0
    assert body["messages"][0] == {"role": "system", "content": prw.SYSTEM} and body["messages"][1]["content"] == IDEA


def test_the_instruction_is_not_empty_and_keeps_its_safety_rules():
    for needle in (
        "adult",
        "Reference tags",
        "lower garment",
        "no nudity",
        "never write a child",
        '"pony"',
        '"zimage"',
    ):
        assert needle in prw.SYSTEM, needle


@pytest.mark.parametrize(
    "bad",
    [
        {"prompt": "A woman wearing a sexy, revealing bra and a g-string"},  # the 2026-10-26 reply: wrong keys
        {"pony": "1woman, adult, sexy revealing bra", "zimage": "An adult woman in a bra."},
        {"pony": "1girl, adult, t-shirt and jeans", "zimage": "An adult girl in jeans."},
        {"pony": "1woman, young woman, jeans", "zimage": "A young woman in jeans."},
        {"pony": "1woman, topless, jeans", "zimage": "An adult woman in jeans."},
        {"pony": "1woman, jeans, close-up portrait", "zimage": "A woman in jeans."},  # no adult wording at all
    ],
)
def test_a_reply_with_wrong_keys_youthful_or_revealing_words_or_no_adult_wording_is_refused(bad):
    with pytest.raises(gc.UsageError):
        run(bad)


def test_an_empty_or_too_long_idea_never_reaches_the_model():
    for idea in ("", "   ", "x" * (prw.MAX_IDEA_CHARS + 1)):
        with pytest.raises(gc.UsageError):
            prw.rewrite(idea, post=lambda *a, **k: pytest.fail("sent"), get=lambda *a, **k: None, starter=None)


def test_check_words_accepts_ordinary_clothes_and_whole_words_only():
    prw.check_words(
        "1man, adult in his thirties, barefoot walk, tailored blazer", "An adult man walks."
    )  # "bare" is not "barefoot"
    with pytest.raises(gc.UsageError):
        prw.check_words("1woman, adult, bare shoulders", "An adult woman.")


def test_a_persona_line_from_roll_fits_in_the_limit_and_carries_the_reference_tags():
    import persona_roll as pr

    for line in pr.zh_lines(pr.roll(10)).splitlines():
        assert "Reference tags: 1" in line and len(line) <= prw.MAX_IDEA_CHARS


def test_the_tab_hands_this_rewriter_to_the_batch_and_the_batch_defaults_to_the_old_one():
    import ast
    import os

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training", "gui.py")
    tree = ast.parse(open(path, encoding="utf-8").read())
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "persona_rewrite.rewrite" in ast.unparse(fns["persona_generate"])
    batch = ast.unparse(fns["generate_pony_zimage_batch"])
    assert "rewriter or prompt_rewrite.rewrite" in batch  # every other caller keeps prompt_rewrite.rewrite
    assert json.dumps(1)  # keep the json import used


@pytest.mark.parametrize("age", ["20s", "in her 30s", "1woman, 50s"])
def test_an_age_written_as_tags_counts_as_adult_wording(age):
    prw.check_words(f"1woman, {age}, white shirt", "A woman wearing a white shirt.")


@pytest.mark.parametrize("age", ["10s", "2000s", "1920s"])
def test_those_that_are_no_adult_age_do_not(age):
    with pytest.raises(prw.RewriteError):
        prw.check_words(f"1woman, {age}, white shirt", "A woman wearing a white shirt.")
