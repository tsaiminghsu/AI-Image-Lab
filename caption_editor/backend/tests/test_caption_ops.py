import pytest

from app.caption_ops import Op, OpError, apply_op, count_matches, normalize


def test_add_appends_and_prepends():
    assert apply_op("a, b", Op("add", "c")) == "a, b, c"
    assert apply_op("a, b", Op("add", "c", position="start")) == "c, a, b"


def test_add_skips_existing_tag_case_insensitively_and_leaves_text_untouched():
    original = "Photo of ruoxi,  1girl"
    assert apply_op(original, Op("add", "photo of RUOXI")) == original


def test_add_multiple_tags_dedupes_within_input():
    assert apply_op("a", Op("add", "b, b, a, c")) == "a, b, c"


def test_add_to_empty_caption():
    assert apply_op("", Op("add", "trigger")) == "trigger"


def test_remove_exact_tag_only():
    assert apply_op("smile, smiley face, 1girl", Op("remove", "smile")) == "smiley face, 1girl"


def test_remove_case_sensitive_flag():
    assert apply_op("Smile, a", Op("remove", "smile", case_sensitive=True)) == "Smile, a"
    assert apply_op("Smile, a", Op("remove", "smile")) == "a"


def test_remove_missing_tag_returns_original():
    assert apply_op("a,b", Op("remove", "zzz")) == "a,b"


def test_replace_is_literal_and_normalizes():
    assert apply_op("1girl, red dress, smile", Op("replace", "red dress, ", "")) == "1girl, smile"
    assert apply_op("a.b", Op("replace", ".", "\\1")) == "a\\1b"  # no regex semantics
    assert apply_op("Red, red", Op("replace", "red", "blue")) == "blue, blue"
    assert apply_op("Red, red", Op("replace", "red", "blue", case_sensitive=True)) == "Red, blue"


def test_replace_without_match_returns_original():
    assert apply_op("a ,, b", Op("replace", "zzz", "y")) == "a ,, b"


@pytest.mark.parametrize("op", [Op("add", " , "), Op("remove", ""), Op("replace", "", "x")])
def test_empty_op_text_is_rejected(op):
    with pytest.raises(OpError):
        apply_op("a", op)


def test_normalize_and_count():
    assert normalize(" , a ,, b , ") == "a, b"
    assert count_matches("Red red RED", "red", False) == 3
    assert count_matches("Red red RED", "red", True) == 1
