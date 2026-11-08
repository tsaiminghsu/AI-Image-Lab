"""persona_roll: random fictional adults from common traits. Everything is offline and seeded."""

import random
import re

import generate_character as gc
import persona_roll as pr
import pytest

# wording that reads as a minor or youth-coded; test_safety_invariants pins the same idea for the project's characters
YOUTH_WORDS = re.compile(
    r"\b(girl|boy|child|children|kid|minor|teen\w*|underage|young|youth\w*|petite|baby|school\w*|loli\w*|cute)\b", re.I
)


def all_phrases():
    return [phrase for _key, _name, choices, _only in pr.TRAITS for _label, phrase in choices]


def test_no_phrase_reads_as_a_minor_and_every_age_says_adult():
    for phrase in all_phrases():
        assert not YOUTH_WORDS.search(phrase), phrase
    for label, phrase in pr.AGES:
        assert "adult" in phrase and "twenties" in phrase or "adult" in phrase, (label, phrase)
    assert gc.MINIMUM_AGE >= 18
    for term in (t.strip() for t in gc.AGE_SAFETY_NEGATIVE.split(",")):
        assert not any(term in phrase.split() for phrase in all_phrases()), (
            term
        )  # the negative's words never appear in a phrase


def test_no_age_below_early_twenties_is_offered():
    assert [label for label, _ in pr.AGES][0] == "20 出頭"
    assert not any("teen" in p or "eighteen" in p for _label, p in pr.AGES)


def test_every_person_says_adult_and_a_gender_and_the_prompts_differ():
    people = pr.roll(10, rng=random.Random(1))
    assert len(people) == 10 and len({p["prompt"] for p in people}) == 10
    for p in people:
        assert p["prompt"].startswith(("1woman,", "1man,")) and "adult" in p["prompt"]
        assert p["prompt"].count("woman") + p["prompt"].count("man") >= 2


def test_a_man_gets_his_not_her_and_only_his_own_hair_and_build_pools():
    men = pr.roll(10, genders=["男性"], rng=random.Random(2))
    for p in men:
        assert " his " in p["prompt"] and " her " not in p["prompt"]
        assert "hair_style_f" not in p["traits"] and "build_f" not in p["traits"] and "hair_style_m" in p["traits"]
    women = pr.roll(10, genders=["女性"], rng=random.Random(3))
    assert all(" her " in p["prompt"] and "build_m" not in p["traits"] for p in women)


def test_narrowing_a_trait_limits_the_draw_and_empty_means_any():
    people = pr.roll(
        6, {"age": ["30 代"], "extra_f": ["戴眼鏡"], "extra_m": ["戴眼鏡"], "shot": ["全身"]}, rng=random.Random(4)
    )
    for p in people:
        assert (
            "thirties" in p["prompt"]
            and "wearing glasses" in p["prompt"]
            and p["prompt"].endswith(dict(pr.SHOTS)["全身"])
        )
    assert len({p["traits"]["expression"] for p in pr.roll(10, {"age": []}, rng=random.Random(5))}) > 1


def test_hair_eyes_and_skin_follow_the_origin_unless_the_user_picked_them():
    for p in pr.roll(10, {"origin": ["台灣人"]}, rng=random.Random(6)):
        assert p["traits"]["eyes"] in ("深褐色", "淺褐色") and p["traits"]["hair_color"] in ("黑色", "深棕色", "栗色")
        assert p["traits"]["skin"] in ("白皙", "自然膚色")
    picked = pr.roll(3, {"origin": ["台灣人"], "eyes": ["藍色"]}, rng=random.Random(7))
    assert all("blue eyes" in p["prompt"] for p in picked)  # the user's word beats the default


def test_a_typo_or_stale_option_is_an_error_not_anything():
    with pytest.raises(gc.UsageError):
        pr.roll(2, {"age": ["十歲"]})
    with pytest.raises(gc.UsageError):
        pr.roll(2, {"no_such_trait": ["x"]})
    with pytest.raises(gc.UsageError):
        pr.roll(2, genders=["其他"])


def test_the_count_is_limited_and_a_pool_too_narrow_for_it_says_so():
    for bad in (0, pr.MAX_PEOPLE + 1):
        with pytest.raises(gc.UsageError):
            pr.roll(bad)
    narrow = {k: [pr.labels(k)[0]] for k in pr.POOLS}
    with pytest.raises(gc.UsageError, match="太少"):
        pr.roll(3, narrow, genders=["女性"])
    assert len(pr.roll(1, narrow, genders=["女性"])) == 1


def test_the_batch_box_and_the_table_have_one_row_per_person():
    people = pr.roll(4, rng=random.Random(8))
    assert len(pr.prompt_lines(people).splitlines()) == 4
    table = pr.summary_table(people).splitlines()
    assert len(table) == 2 + 4 and table[2].startswith("| 1 |")


def test_the_limit_matches_the_batch_box():
    import pony_zimage_batch

    assert pr.MAX_PEOPLE <= pony_zimage_batch.MAX_PROMPTS and pr.MAX_PEOPLE <= pony_zimage_batch.MAX_TOTAL


def test_the_tab_is_wired_to_the_batch_with_fixed_safe_settings():
    import ast
    import os

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training", "gui.py")
    tree = ast.parse(open(path, encoding="utf-8").read())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "persona_generate")
    calls = [
        n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "generate_pony_zimage_batch"
    ]
    assert len(calls) == 1 and len(calls[0].args) == 23  # the batch's 22 parameters plus progress


def test_the_chinese_lines_are_adult_descriptions_one_per_person():
    people = pr.roll(3, rng=random.Random(9))
    lines = pr.zh_lines(people).splitlines()
    assert len(lines) == 3 and all(line.startswith("成年人物，") and "、" not in line for line in lines)


def test_every_outfit_names_something_for_the_lower_body():
    # a top alone lets a wider shot draw bare legs (2026-10-26 run: "cowboy shot, thighs visible" + a jacket, safe tier)
    lower = re.compile(r"jeans|pants|trousers|skirt|leggings|dress|gown|tuxedo")
    for label, phrase in pr.OUTFITS:
        assert lower.search(phrase), (label, phrase)


def test_the_tab_sends_the_persona_negative_and_it_only_adds_terms():
    import ast
    import os

    assert all(term in pr.PERSONA_NEGATIVE for term in ("bottomless", "underwear", "topless"))
    assert not any(
        term in pr.PERSONA_NEGATIVE.split(", ") for term in ("child", "adult", "clothed")
    )  # nothing that could contradict a safety term
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training", "gui.py")
    fn = next(
        n
        for n in ast.walk(ast.parse(open(path, encoding="utf-8").read()))
        if getattr(n, "name", "") == "persona_generate"
    )
    assert "PERSONA_NEGATIVE" in ast.unparse(fn)


def test_a_man_is_never_dressed_in_a_dress_or_a_gown_and_a_woman_may_be():
    for p in pr.roll(10, genders=["男性"], rng=random.Random(11)):
        assert not re.search(r"dress|gown|skirt", p["prompt"].replace("dressed", "")), p["prompt"]
    assert any(
        re.search(r"dress|gown|skirt", p["prompt"])
        for p in pr.roll(10, {"outfit_f": ["洋裝"]}, genders=["女性"], rng=random.Random(12))
    )


def test_makeup_and_stubble_follow_the_gender_and_nobody_wears_leggings_by_default_for_men():
    for p in pr.roll(10, genders=["男性"], rng=random.Random(13)):
        assert "makeup" not in p["prompt"] and "leggings" not in p["prompt"]
    for p in pr.roll(10, genders=["女性"], rng=random.Random(14)):
        assert "stubble" not in p["prompt"]
