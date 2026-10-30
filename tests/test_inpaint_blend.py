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
    out, info = inpaint_blend.adapt(original, result, _mask(), grow=4)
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
