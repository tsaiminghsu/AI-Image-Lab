"""face_realism: faces are cut out, re-rendered at a low denoise, checked against the old face and pasted back.
No Z-Image, ComfyUI or InsightFace is started here."""

import pytest

import face_realism as fr
import generate_character as gc


def test_crop_is_a_square_around_the_face_kept_inside_the_picture():
    left, top, right, bottom = fr.crop_box((400, 300, 500, 420), (1000, 1000))
    assert right - left == bottom - top == int(120 * fr.CROP_FACTOR)
    assert left <= 400 and right >= 500 and top <= 300 and bottom >= 420
    # a face at the corner shifts the square inside instead of shrinking it
    assert fr.crop_box((0, 0, 100, 100), (1000, 1000)) == (0, 0, 220, 220)
    assert fr.crop_box((900, 900, 1000, 1000), (1000, 1000)) == (780, 780, 1000, 1000)
    # a picture smaller than the square gives the largest square that fits
    assert fr.crop_box((10, 10, 90, 90), (150, 120)) == (0, 0, 120, 120)


def test_render_size_is_a_multiple_of_16_and_never_below_the_target_for_a_small_crop():
    assert fr.render_size(220) == fr.TARGET_SIDE
    assert fr.render_size(1500) == 1504 and fr.render_size(1500) % 16 == 0


def test_only_big_enough_faces_are_kept_largest_first_and_capped():
    faces = [{"bbox": (0, 0, 40, 40)}, {"bbox": (100, 100, 200, 220)}, {"bbox": (300, 100, 500, 400)}]
    assert fr.pick_faces(faces, (1000, 1000)) == [(300, 100, 500, 400), (100, 100, 200, 220)]
    many = [{"bbox": (i * 60, 0, i * 60 + 55, 55)} for i in range(9)]
    assert len(fr.pick_faces(many, (1000, 1000))) == fr.MAX_FACES


def test_the_prompts_keep_the_age_safety_negatives_and_the_realism_words():
    positive, negative = fr.prompts("safe")
    assert gc.AGE_SAFETY_NEGATIVE in negative and "visible pores" in positive and "airbrushed" in negative


def test_strengths_are_ordered_and_start_inside_the_allowed_range():
    values = [fr.STRENGTHS[k] for k in ("light", "medium", "strong")]
    assert values == sorted(values) and all(fr.MIN_DENOISE < v <= 0.5 for v in values)


def _setup(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    src = tmp_path / "src.png"
    Image.new("RGB", (400, 400), (200, 160, 140)).save(src)
    return src


def _refine_factory(tmp_path, calls, color=(190, 150, 130)):
    from PIL import Image

    def refine(crop_path, stem, denoise):
        calls.append(denoise)
        path = tmp_path / f"{stem}_out.png"
        with Image.open(crop_path) as crop:
            Image.new("RGB", crop.size, color).save(path)
        return str(path)

    return refine


def test_a_face_that_stays_the_same_person_is_applied_at_the_first_denoise(tmp_path):
    src, calls = _setup(tmp_path), []
    result = fr.run(
        str(src),
        str(tmp_path / "out.png"),
        str(tmp_path / "work"),
        "medium",
        detect=lambda p: [{"bbox": (150, 150, 250, 270)}],
        refine=_refine_factory(tmp_path, calls),
        similarity=lambda a, b: 0.8,
        log=lambda m: None,
    )
    assert calls == [fr.STRENGTHS["medium"]]
    face = result["faces"][0]
    assert face["applied"] and face["denoise"] == fr.STRENGTHS["medium"] and face["similarity"] == 0.8
    from PIL import Image

    with Image.open(result["path"]) as out:
        assert out.getpixel((5, 5)) == (200, 160, 140)  # far from the face: untouched


def test_a_changed_face_is_retried_with_less_denoise_and_then_left_alone(tmp_path):
    src, calls = _setup(tmp_path), []
    result = fr.run(
        str(src),
        str(tmp_path / "out.png"),
        str(tmp_path / "work"),
        "strong",
        detect=lambda p: [{"bbox": (150, 150, 250, 270)}],
        refine=_refine_factory(tmp_path, calls),
        similarity=lambda a, b: 0.2,
        log=lambda m: None,
    )
    assert calls == [0.45, 0.35, 0.25, 0.15]  # down to MIN_DENOISE, then given up
    face = result["faces"][0]
    assert not face["applied"] and "維持原樣" in face["note"]
    from PIL import Image

    with Image.open(result["path"]) as out, Image.open(src) as original:
        assert list(out.getdata()) == list(original.getdata())


def test_a_retry_that_gets_back_to_the_same_person_is_used(tmp_path):
    src, calls = _setup(tmp_path), []
    scores = iter([0.3, 0.6])
    result = fr.run(
        str(src),
        str(tmp_path / "out.png"),
        str(tmp_path / "work"),
        "medium",
        detect=lambda p: [{"bbox": (150, 150, 250, 270)}],
        refine=_refine_factory(tmp_path, calls),
        similarity=lambda a, b: next(scores),
        log=lambda m: None,
    )
    assert calls == [0.35, 0.25] and result["faces"][0]["denoise"] == 0.25


def test_no_usable_face_or_a_bad_strength_is_refused_before_any_render(tmp_path):
    src, calls = _setup(tmp_path), []
    with pytest.raises(fr.FaceRealismError, match="沒有偵測到"):
        fr.run(
            str(src),
            str(tmp_path / "o.png"),
            str(tmp_path / "w"),
            "medium",
            detect=lambda p: [],
            refine=_refine_factory(tmp_path, calls),
            similarity=lambda a, b: 1.0,
        )
    with pytest.raises(fr.FaceRealismError, match="強度"):
        fr.run(
            str(src),
            str(tmp_path / "o.png"),
            str(tmp_path / "w"),
            "max",
            detect=lambda p: [],
            refine=_refine_factory(tmp_path, calls),
            similarity=lambda a, b: 1.0,
        )
    assert calls == []


def test_a_face_the_quality_check_calls_worse_is_retried_with_less_denoise(tmp_path):
    src, calls = _setup(tmp_path), []
    reasons = iter(["臉變模糊", None])
    result = fr.run(
        str(src),
        str(tmp_path / "out.png"),
        str(tmp_path / "work"),
        "medium",
        detect=lambda p: [{"bbox": (150, 150, 250, 270)}],
        refine=_refine_factory(tmp_path, calls),
        similarity=lambda a, b: 0.9,
        quality=lambda a, b: next(reasons),
        log=lambda m: None,
    )
    assert calls == [0.35, 0.25]
    face = result["faces"][0]
    assert face["applied"] and face["denoise"] == 0.25 and face["note"] == ""


def test_a_face_that_stays_worse_keeps_the_reason_in_its_note(tmp_path):
    src, calls = _setup(tmp_path), []
    result = fr.run(
        str(src),
        str(tmp_path / "out.png"),
        str(tmp_path / "work"),
        "light",
        detect=lambda p: [{"bbox": (150, 150, 250, 270)}],
        refine=_refine_factory(tmp_path, calls),
        similarity=lambda a, b: 0.9,
        quality=lambda a, b: "臉變模糊",
        log=lambda m: None,
    )
    face = result["faces"][0]
    assert not face["applied"] and "臉變模糊" in face["note"] and "維持原樣" in face["note"]


def test_match_color_moves_mean_back_but_caps_the_shift():
    pil = pytest.importorskip("PIL.Image")
    original = pil.new("RGB", (64, 64), (200, 150, 130))
    result = pil.new("RGB", (64, 64), (190, 150, 135))
    mask = pil.new("L", (64, 64), 255)
    fixed = fr.match_color(original, result, mask)
    assert fixed.getpixel((32, 32)) == (200, 150, 130)
    far = pil.new("RGB", (64, 64), (100, 150, 130))
    assert fr.match_color(original, far, mask).getpixel((32, 32))[0] == 100 + fr.MAX_COLOR_SHIFT
