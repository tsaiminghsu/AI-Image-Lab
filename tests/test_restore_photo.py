"""restore_photo: faded colour comes back, healthy pictures keep theirs, and the input is never written over."""

import pytest

import generate_character as gc
import restore_photo as rp


def _picture(low, high, cast=(0, 0, 0)):
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    ramp = np.linspace(low, high, 64 * 64).reshape(64, 64)
    channels = [ramp + cast[0], ramp[::-1] + cast[1], ramp.T + cast[2]]
    return np.clip(np.dstack(channels), 0, 255).astype(np.uint8)


def test_a_faded_picture_gets_black_and_white_back():
    faded = _picture(60, 190, cast=(-20, 0, 15))
    assert rp.is_faded(faded)
    fixed = rp.correct_color(faded, 1.0)
    assert fixed.min() < faded.min() and fixed.max() > faded.max()


def test_auto_leaves_a_healthy_picture_alone():
    np = pytest.importorskip("numpy")
    healthy = np.repeat(_picture(0, 255)[..., :1], 3, axis=2)  # real black and real white
    out, notes = rp.restore(healthy, scale=1, color="auto", face="none")
    assert (out == healthy).all() and "沒有褪色" in notes[0]


def test_a_black_and_white_picture_stays_neutral():
    np = pytest.importorskip("numpy")
    gray = np.repeat(_picture(70, 180)[..., :1], 3, axis=2)
    fixed = rp.correct_color(gray, 1.0).astype(int)
    assert fixed.max() > gray.max()
    assert np.abs(fixed[..., 0] - fixed[..., 2]).max() <= 2


def test_tiles_are_stitched_back_in_place():
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    picture = (np.arange(500 * 430 * 3) % 251).astype(np.uint8).reshape(500, 430, 3)

    def up(im):
        return cv2.resize(im, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)

    assert (rp.tiled(up, picture) == up(picture)).all()


def test_the_restored_copy_never_overwrites(tmp_path):
    cv = rp.cv
    source = tmp_path / "old.png"
    cv.write(str(source), _picture(60, 190))
    before = source.read_bytes()
    first, _ = rp.restore_file(str(source), str(tmp_path), scale=1, face="none")
    second, _ = rp.restore_file(str(source), str(tmp_path), scale=1, face="none")
    assert first != second and source.read_bytes() == before


@pytest.mark.parametrize("options", [{"scale": 3}, {"color": "vivid"}, {"face": "magic"}])
def test_wrong_options_are_refused(options):
    with pytest.raises(gc.UsageError):
        rp.restore(_picture(0, 255), **options)


class _Face:
    def __init__(self, width):
        self.bbox = (0, 0, width, width)


def _gray_ramp(low, high):
    np = pytest.importorskip("numpy")
    return np.repeat(_picture(low, high)[..., :1], 3, axis=2)


def test_an_underexposed_picture_is_brightened_and_a_lit_one_is_not():
    dim = _gray_ramp(0, 80)
    out, gain = rp.brighten(dim)
    assert gain > 2 and out.max() > 200
    lit = _gray_ramp(0, 200)
    assert rp.brighten(lit)[1] == 1.0
    assert rp.restore(dim, scale=1, face="none", color="off", exposure="off")[0].max() == dim.max()


def test_a_face_too_small_in_the_original_is_left_alone(monkeypatch):
    restored = []
    monkeypatch.setattr(rp.face_restore, "restore_faces", lambda image, faces, *a: restored.extend(faces) or image)
    picture = _picture(0, 255)
    big, small = _Face(rp.MIN_FACE_PX * 4), _Face(rp.MIN_FACE_PX * 4 - 4)  # sizes after a four times upscale
    cv2 = pytest.importorskip("cv2")

    def up(im):
        return cv2.resize(im, None, fx=4, fy=4)

    _, notes = rp.restore(picture, scale=4, color="off", upscaler=up, detect=lambda im: [big, small], log=print)
    assert restored == [big] and any("沒有做臉部修復" in n for n in notes)
    restored.clear()
    rp.restore(picture, scale=4, color="off", upscaler=up, detect=lambda im: [big, small], min_face=0, log=print)
    assert restored == [big, small]


def test_a_black_and_white_picture_stays_gray_after_a_face_restorer_tints_it(monkeypatch):
    def tint(image, faces, *a):
        out = image.copy()
        out[:10, :10] = (40, 20, 200)
        return out

    monkeypatch.setattr(rp.face_restore, "restore_faces", tint)
    out, notes = rp.restore(_gray_ramp(0, 255), scale=1, detect=lambda im: [_Face(60)], log=print)
    assert (out[..., 0] == out[..., 2]).all() and any("黑白" in n for n in notes)


def test_a_very_dark_colour_picture_is_not_taken_for_black_and_white():
    dim = (_picture(0, 255).astype(float) * 0.04).astype("uint8")
    for exposure in ("auto", "off"):
        out, notes = rp.restore(dim, scale=1, face="none", color="off", exposure=exposure)
        assert not any("黑白" in n for n in notes)
        assert (out[..., 0] != out[..., 2]).any()


def test_a_grey_scene_with_one_coloured_object_keeps_its_colour():
    scene = _gray_ramp(0, 255)
    scene[:12, :12] = (30, 30, 210)  # 3.5 % of the picture
    assert not rp.is_mono(scene) and rp.is_mono(_gray_ramp(0, 255))
