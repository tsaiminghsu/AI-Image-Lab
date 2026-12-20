"""Tests for mosaic-region inpainting helpers (snapping, pre-fill, crop-and-stitch, and blend)."""

import random

import pytest

Image = pytest.importorskip("PIL.Image")
np = pytest.importorskip("numpy")

import comfyui_client as client  # noqa: E402
import generate_character as gc  # noqa: E402
import inpaint_blend  # noqa: E402
import inpaint_mosaic  # noqa: E402


def _make_mosaic_scene(size=(240, 240), box=(60, 60, 156, 156), block=12, seed=7):
    """Smooth gradient background with a crisp `block` x `block` mosaic square inside `box`."""
    w, h = size
    rng = random.Random(seed)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    # Natural-looking smooth gradient background (no periodic grid)
    xs = np.linspace(40, 180, w, dtype=np.float32)
    ys = np.linspace(50, 190, h, dtype=np.float32)
    arr[..., 0] = np.clip(xs[None, :] * 0.8 + ys[:, None] * 0.2, 0, 255).astype(np.uint8)
    arr[..., 1] = np.clip(xs[None, :] * 0.3 + ys[:, None] * 0.6, 0, 255).astype(np.uint8)
    arr[..., 2] = np.clip(220 - xs[None, :] * 0.5, 0, 255).astype(np.uint8)

    x0, y0, x1, y1 = box
    for by in range(y0, y1, block):
        for bx in range(x0, x1, block):
            color = (rng.randint(20, 235), rng.randint(20, 235), rng.randint(20, 235))
            arr[by : min(by + block, y1), bx : min(bx + block, x1)] = color
    return Image.fromarray(arr, mode="RGB")


def test_detect_and_snap_mask_expands_rough_stroke_to_cover_full_mosaic():
    pytest.importorskip("cv2")
    mosaic_box = (60, 60, 156, 156)  # 8 x 8 cells of 12 x 12 px
    img = _make_mosaic_scene(box=mosaic_box, block=12)

    # User only roughly brushed the central portion of the mosaic
    rough_mask = Image.new("L", img.size, 0)
    rough_mask.paste(255, (84, 84, 132, 132))

    snapped, info = inpaint_mosaic.detect_and_snap_mask(img, rough_mask)
    assert info["detected"] is True
    assert info["block_size"] == 12

    # Every corner of the mosaic box must now be covered by the snapped mask
    snapped_arr = np.array(snapped) > 127
    x0, y0, x1, y1 = mosaic_box
    assert snapped_arr[y0:y1, x0:x1].all()
    # Far background must remain untouched
    assert not snapped_arr[0:20, 0:20].any()


def test_different_rough_strokes_over_same_mosaic_snap_to_the_same_region():
    pytest.importorskip("cv2")
    mosaic_box = (60, 60, 156, 156)
    img = _make_mosaic_scene(box=mosaic_box, block=12)

    mask_a = Image.new("L", img.size, 0)
    mask_a.paste(255, (72, 72, 120, 120))  # upper-left swipe

    mask_b = Image.new("L", img.size, 0)
    mask_b.paste(255, (96, 96, 144, 144))  # lower-right swipe

    snapped_a, info_a = inpaint_mosaic.detect_and_snap_mask(img, mask_a)
    snapped_b, info_b = inpaint_mosaic.detect_and_snap_mask(img, mask_b)
    assert info_a["detected"] and info_b["detected"]
    assert snapped_a.getbbox() == snapped_b.getbbox()


def test_detect_and_snap_mask_does_not_expand_onto_plain_wall():
    pytest.importorskip("cv2")
    img = Image.new("RGB", (200, 200), (150, 140, 130))
    mask = Image.new("L", img.size, 0)
    mask.paste(255, (70, 70, 130, 130))

    snapped, info = inpaint_mosaic.detect_and_snap_mask(img, mask)
    assert info["detected"] is False
    # Only dilated by the small default margin (4 px)
    assert snapped.getbbox() == (66, 66, 134, 134)


def test_prefill_erases_mosaic_blocks_and_keeps_exterior_byte_identical():
    mosaic_box = (60, 60, 156, 156)
    img = _make_mosaic_scene(box=mosaic_box, block=12)
    mask = Image.new("L", img.size, 0)
    mask.paste(255, mosaic_box)

    prefilled = inpaint_mosaic.prefill_masked(img, mask)
    orig_arr = np.array(img)
    pre_arr = np.array(prefilled)
    mask_bool = np.array(mask) > 127

    # Outside mask: 100% byte-identical
    assert np.array_equal(pre_arr[~mask_bool], orig_arr[~mask_bool])
    # Inside mask: periodic mosaic grid is completely erased and sharp block jumps disappear
    assert inpaint_mosaic.detect_block_size(pre_arr, mask_bool) is None
    assert inpaint_blend.detail(prefilled, mask) < inpaint_blend.detail(img, mask) * 0.25


def test_crop_and_paste_for_small_mask_upscales_and_restores_exact_geometry():
    img = Image.new("RGB", (1200, 1600), (100, 120, 140))
    mask = Image.new("L", img.size, 0)
    mask.paste(255, (520, 720, 620, 820))  # 100 x 100 mask on a 1200 x 1600 image

    crop_img, crop_mask, meta = inpaint_mosaic.crop_for_inpaint(img, mask)
    assert meta is not None
    assert crop_img.size == crop_mask.size
    assert max(crop_img.size) >= inpaint_mosaic.CROP_TARGET_SIDE
    assert crop_img.size[0] % 8 == 0 and crop_img.size[1] % 8 == 0

    painted_crop = Image.new("RGB", crop_img.size, (200, 160, 140))
    stitched = inpaint_mosaic.paste_crop(img, painted_crop, meta)
    assert stitched.size == img.size
    assert stitched.getpixel((570, 770)) == (200, 160, 140)
    assert stitched.getpixel((10, 10)) == (100, 120, 140)


def test_adapt_ignore_original_inside_keeps_painted_area_100_percent_replaced_and_samples_ring_skin():
    pytest.importorskip("cv2")
    skin = (205, 160, 140)
    off_skin = (175, 130, 120)
    mosaic_green = (20, 220, 30)  # garish corrupted pixels inside the mask

    size = (160, 160)
    box = (40, 40, 120, 120)
    original = Image.new("RGB", size, skin)
    original.paste(Image.new("RGB", (80, 80), mosaic_green), box[:2])

    result = original.copy()
    result.paste(Image.new("RGB", (110, 110), off_skin), (25, 25))

    mask = Image.new("L", size, 0)
    mask.paste(255, box)

    # grow=12 is smaller than feather for an 80x80 mask; ignore_original_inside must still replace 100% of `box`
    out, info = inpaint_blend.adapt(original, result, mask, grow=12, ignore_original_inside=True)
    # Corner just inside `box` must NOT leak the green mosaic pixel
    corner = out.getpixel((41, 41))
    assert corner[1] < 185, f"mosaic leaked at mask border: {corner}"
    # Skin tone should align toward the clean surrounding `skin` ring, not green
    centre = out.getpixel((80, 80))
    assert all(abs(centre[i] - skin[i]) <= 12 for i in range(3)), f"unexpected centre colour: {centre}"
    assert info["skin"] is not None


def test_gen_inpaint_mosaic_mode_allows_empty_prompt_prefills_and_appends_mosaic_negatives(tmp_path, monkeypatch):
    mosaic_box = (60, 60, 156, 156)
    img = _make_mosaic_scene(box=mosaic_box, block=12)
    mask = Image.new("L", img.size, 0)
    mask.paste(255, (84, 84, 132, 132))

    src_path = tmp_path / "src.png"
    mask_path = tmp_path / "mask.png"
    img.save(src_path)
    mask.convert("RGB").save(mask_path)

    captured = {}

    def fake_upload(path):
        captured.setdefault("uploads", []).append(path)
        with Image.open(path) as im:
            captured.setdefault("uploaded_arrays", []).append(np.array(im.convert("RGB")))
        return "uploaded.png"

    def fake_submit(prompt, negative, seed, img_name, mask_name, denoise, grow, stem, **kwargs):
        captured["prompt"] = prompt
        captured["negative"] = negative
        captured["denoise"] = denoise
        captured["grow"] = grow
        captured["kwargs"] = kwargs
        raw = tmp_path / f"{stem}_raw.png"
        Image.new("RGB", img.size, (160, 140, 130)).save(raw)
        return str(raw)

    monkeypatch.setattr(client, "fooocus_inpaint_missing", lambda: [])
    monkeypatch.setattr(client, "upload_reference_image", fake_upload)
    monkeypatch.setattr(client, "submit_inpaint", fake_submit)
    monkeypatch.setattr(gc, "_face_boxes", lambda _p: [])

    out = gc.gen_inpaint(
        "",
        "",
        "safe",
        None,
        str(src_path),
        str(mask_path),
        str(tmp_path),
        42,
        "mosaic_test",
        denoise=0.5,
        grow=12,
        mosaic=True,
    )
    assert out.endswith("mosaic_test.png")
    assert inpaint_mosaic.MOSAIC_DEFAULT_PROMPT in captured["prompt"]
    assert "mosaic" in captured["negative"]
    assert "pixelated" in captured["negative"]
    assert captured["denoise"] >= 0.95
    assert captured["kwargs"]["fooocus"] is True
    # Temp files must be cleaned up
    assert not list(tmp_path.glob(".*.png"))
