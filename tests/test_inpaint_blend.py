"""inpaint_blend: the repainted patch is softened only as much as the surrounding picture needs."""

import random

import pytest

Image = pytest.importorskip("PIL.Image")

import inpaint_blend  # noqa: E402

SIZE = (96, 96)
BOX = (30, 30, 66, 66)


def _noise(seed, amplitude):
    rng = random.Random(seed)
    img = Image.new("L", SIZE)
    img.putdata([128 + rng.randint(-amplitude, amplitude) for _ in range(SIZE[0] * SIZE[1])])
    return img.convert("RGB")


def _mask():
    mask = Image.new("L", SIZE, 0)
    mask.paste(255, BOX)
    return mask


def test_a_crisp_patch_in_a_soft_picture_is_softened_and_the_far_background_is_untouched():
    original = _noise(1, 2)  # soft picture
    result = original.copy()
    result.paste(_noise(2, 40).crop(BOX), BOX[:2])  # much crisper patch
    out, info = inpaint_blend.adapt(original, result, _mask(), grow=4, use_seamless=False)
    assert info["sigma"] > 0
    assert inpaint_blend.detail(out, _mask()) < inpaint_blend.detail(result, _mask())
    assert out.getpixel((2, 2)) == original.getpixel((2, 2))


def test_a_patch_as_crisp_as_its_surroundings_is_left_alone():
    original = _noise(3, 30)
    result = original.copy()
    result.paste(_noise(4, 30).crop(BOX), BOX[:2])
    _, info = inpaint_blend.adapt(original, result, _mask(), grow=4)
    assert info["sigma"] == 0


def test_the_seam_width_follows_the_mask_size():
    small, big = Image.new("L", (400, 400), 0), Image.new("L", (400, 400), 0)
    small.paste(255, (10, 10, 40, 40))
    big.paste(255, (10, 10, 390, 390))
    assert inpaint_blend.feather_for(small) < inpaint_blend.feather_for(big)
    assert inpaint_blend.FEATHER_MIN <= inpaint_blend.feather_for(small) <= inpaint_blend.FEATHER_MAX


def _flat(color):
    return Image.new("RGB", SIZE, color)


def test_a_patch_with_another_skin_tone_is_shifted_to_the_surrounding_tone():
    original = _flat((200, 150, 130))
    result = original.copy()
    result.paste(Image.new("RGB", (BOX[2] - BOX[0], BOX[3] - BOX[1]), (170, 130, 120)), BOX[:2])  # paler, greyer patch
    out, info = inpaint_blend.adapt(original, result, _mask(), grow=4, use_seamless=False)
    assert info["tone"] is not None
    centre = out.getpixel((48, 48))
    assert all(abs(centre[i] - (200, 150, 130)[i]) <= 3 for i in range(3))
    assert out.getpixel((2, 2)) == (200, 150, 130)


def test_a_patch_of_a_different_surface_is_not_pulled_toward_the_ring():
    original = _flat((200, 150, 130))
    result = original.copy()
    result.paste(Image.new("RGB", (BOX[2] - BOX[0], BOX[3] - BOX[1]), (20, 40, 200)), BOX[:2])  # blue: nothing similar
    _, info = inpaint_blend.adapt(original, result, _mask(), grow=4, use_seamless=False)
    assert info["tone"] is None


def test_a_patch_that_already_matches_gets_no_tone_shift():
    original = _flat((200, 150, 130))
    _, info = inpaint_blend.adapt(original, original.copy(), _mask(), grow=4, use_seamless=False)
    assert info["tone"] is None


def test_the_tone_comes_from_the_old_part_not_from_the_darker_surroundings():
    original = _flat((110, 75, 50))  # dark table all around
    original.paste(Image.new("RGB", (BOX[2] - BOX[0], BOX[3] - BOX[1]), (215, 165, 145)), BOX[:2])  # pale hand
    result = original.copy()
    result.paste(
        Image.new("RGB", (BOX[2] - BOX[0], BOX[3] - BOX[1]), (185, 140, 120)), BOX[:2]
    )  # patch came out browner
    out, info = inpaint_blend.adapt(original, result, _mask(), grow=4, use_seamless=False)
    centre = out.getpixel((48, 48))
    assert info["tone"] is not None and all(abs(centre[i] - (215, 165, 145)[i]) <= 3 for i in range(3))


def test_seamless_blending_takes_the_tone_from_the_edge_and_keeps_the_far_picture():
    pytest.importorskip("cv2")
    original = _flat((110, 75, 50))
    original.paste(Image.new("RGB", (BOX[2] - BOX[0], BOX[3] - BOX[1]), (215, 165, 145)), BOX[:2])  # pale hand
    result = original.copy()
    result.paste(Image.new("RGB", (BOX[2] - BOX[0], BOX[3] - BOX[1]), (150, 105, 85)), BOX[:2])  # much browner patch
    out, info = inpaint_blend.adapt(original, result, _mask(), grow=4)
    assert info["tone"] == "seamless"
    centre = out.getpixel((48, 48))
    assert all(abs(centre[i] - (215, 165, 145)[i]) <= 8 for i in range(3))
    assert out.getpixel((2, 2)) == (110, 75, 50)


def test_without_opencv_the_skin_tone_shift_is_used(monkeypatch):
    monkeypatch.setattr(inpaint_blend, "seamless", lambda *a, **k: None)
    original = _flat((200, 150, 130))
    result = original.copy()
    result.paste(Image.new("RGB", (BOX[2] - BOX[0], BOX[3] - BOX[1]), (170, 130, 120)), BOX[:2])
    _, info = inpaint_blend.adapt(original, result, _mask(), grow=4)
    assert info["tone"] not in (None, "seamless")
