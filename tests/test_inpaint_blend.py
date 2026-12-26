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
    assert info["tone"] is not None or info["skin"] is not None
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
    assert (info["tone"] or info["skin"]) is not None and all(
        abs(centre[i] - (215, 165, 145)[i]) <= 3 for i in range(3)
    )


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
    monkeypatch.setattr(inpaint_blend, "match_skin", lambda original, image, *a: (image, None))
    original = _flat((200, 150, 130))
    result = original.copy()
    result.paste(Image.new("RGB", (BOX[2] - BOX[0], BOX[3] - BOX[1]), (170, 130, 120)), BOX[:2])
    _, info = inpaint_blend.adapt(original, result, _mask(), grow=4)
    assert info["tone"] not in (None, "seamless")


def test_skin_is_brought_back_to_the_original_colour_whatever_the_mask_edge_holds():
    pytest.importorskip("cv2")
    skin, off, cloth = (205, 160, 140), (180, 130, 128), (40, 60, 120)
    size = (BOX[2] - BOX[0], BOX[3] - BOX[1])
    original = _flat(cloth)  # the mask is wider than the arm: its edge lies on clothes
    original.paste(Image.new("RGB", size, skin), BOX[:2])
    result = original.copy()
    result.paste(Image.new("RGB", size, off), BOX[:2])  # repainted arm came out a different colour
    mask = Image.new("L", SIZE, 0)
    mask.paste(255, (20, 20, 76, 76))
    out, info = inpaint_blend.adapt(original, result, mask, grow=4)
    assert info["skin"] is not None
    assert all(abs(out.getpixel((48, 48))[i] - skin[i]) <= 4 for i in range(3))
    assert all(abs(out.getpixel((24, 48))[i] - cloth[i]) <= 4 for i in range(3))  # clothes are not recoloured
    assert out.getpixel((2, 2)) == cloth


def test_no_skin_in_the_repaint_means_no_skin_correction():
    pytest.importorskip("cv2")
    original = _flat((40, 60, 120))
    out, info = inpaint_blend.adapt(original, original.copy(), _mask(), grow=4)
    assert info["skin"] is None


@pytest.mark.parametrize("skin", [(235, 195, 175), (150, 100, 75), (62, 40, 32)])
def test_the_persons_own_complexion_finds_skin_of_any_tone_and_leaves_other_colours_alone(skin):
    pytest.importorskip("cv2")
    wall = (180, 130, 60)  # inside the fixed skin range, but not this person's colour
    face = (4, 4, 24, 24)
    original = _flat(wall)
    original.paste(Image.new("RGB", (20, 20), skin), face[:2])
    original.paste(Image.new("RGB", (36, 36), skin), BOX[:2])  # the arm that gets repainted
    result = original.copy()
    result.paste(Image.new("RGB", (36, 36), (skin[0] - 6, skin[1] + 2, skin[2] + 8)), BOX[:2])
    mask = Image.new("L", SIZE, 0)
    mask.paste(255, (26, 26, 76, 76))
    region = inpaint_blend._grow(inpaint_blend._binary(mask), 2)
    out, shift = inpaint_blend.match_skin(original, result, region, inpaint_blend._grow(region, 8), [face])
    assert shift is not None
    assert all(abs(out.getpixel((48, 48))[i] - skin[i]) <= 4 for i in range(3))
    assert all(abs(out.getpixel((25, 48))[i] - wall[i]) <= 1 for i in range(3))  # past the soft edge of the arm


def test_a_face_box_with_no_usable_colour_falls_back_to_the_fixed_range():
    pytest.importorskip("cv2")
    original = _flat((200, 150, 130))
    result = original.copy()
    result.paste(Image.new("RGB", (36, 36), (180, 140, 128)), BOX[:2])
    _, shift = inpaint_blend.match_skin(original, result, _mask(), _mask(), [(0, 0, 2, 2)])
    assert shift is not None


def test_the_skin_correction_leaves_pixels_the_repaint_was_not_pasted_on():
    pytest.importorskip("cv2")
    original = _flat((200, 150, 130))
    result = original.copy()
    result.paste(Image.new("RGB", (36, 36), (180, 140, 128)), BOX[:2])
    region = inpaint_blend._grow(_mask(), 12)
    out, _ = inpaint_blend.match_skin(original, result, region, region, fade=_mask())
    assert out.getpixel((BOX[0] - 4, 48)) == (200, 150, 130)  # inside the region, outside the paste


@pytest.mark.parametrize("new", [(220, 20, 20), (235, 200, 60), (15, 15, 15)])
def test_a_new_colour_is_not_solved_back_to_the_old_one(new):
    pytest.importorskip("cv2")
    original = _flat((60, 76, 90))  # a grey-blue shirt that goes on past the mask on every side
    result = original.copy()
    result.paste(Image.new("RGB", (BOX[2] - BOX[0], BOX[3] - BOX[1]), new), BOX[:2])
    out, info = inpaint_blend.adapt(original, result, _mask(), grow=4)
    assert info["tone"] == "seamless"
    assert all(abs(out.getpixel((48, 48))[i] - new[i]) <= 4 for i in range(3))


@pytest.mark.parametrize("wall", [(222, 218, 205), (200, 196, 182), (170, 165, 150)])
def test_the_wall_painted_where_a_face_was_is_not_tinted_like_the_face(wall):
    pytest.importorskip("cv2")
    skin = (190, 135, 115)  # the last two walls are about as light as this face
    size = (BOX[2] - BOX[0], BOX[3] - BOX[1])
    original = _flat(wall)
    original.paste(Image.new("RGB", size, skin), BOX[:2])
    out, info = inpaint_blend.adapt(original, _flat(wall), _mask(), grow=4)
    assert info["skin"] is None
    assert all(abs(out.getpixel((48, 48))[i] - wall[i]) <= 4 for i in range(3))


def test_a_removed_persons_wall_is_not_tinted_when_a_neighbours_skin_is_inside_the_mask():
    pytest.importorskip("cv2")
    skin, wall = (205, 160, 140), (222, 218, 205)
    face = (8, 20, 40, 60)  # the person who is removed
    neighbour = (44, 8, 90, 88)  # more skin than the face, and the loose mask holds it too
    original = _flat(wall)
    original.paste(Image.new("RGB", (32, 40), skin), face[:2])
    original.paste(Image.new("RGB", (46, 80), skin), neighbour[:2])
    result = original.copy()
    result.paste(Image.new("RGB", (32, 40), wall), face[:2])
    mask = Image.new("L", SIZE, 0)
    mask.paste(255, (4, 4, 92, 92))
    out, shift = inpaint_blend.match_skin(original, result, mask, mask, [face])
    assert shift is None
    assert out.getpixel((24, 40)) == wall
