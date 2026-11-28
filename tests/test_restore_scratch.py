"""restore_scratch: scratches and dust are found and filled; real picture content is left alone."""

import pytest

import generate_character as gc
import restore_photo as rp
import restore_scratch as rs

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")


def _plain():
    ramp = np.tile(np.linspace(90, 150, 400, dtype=np.float32), (400, 1))
    return np.repeat(ramp[..., None], 3, axis=2).astype(np.uint8)


def _damaged():
    picture, truth = _plain(), np.zeros((400, 400), np.uint8)
    for target, colour in ((picture, (240, 240, 240)), (truth, 255)):
        cv2.line(target, (60, 20), (90, 380), colour, 2)
        cv2.circle(target, (300, 120), 2, colour, -1)
    return picture, truth


def test_a_scratch_and_a_speck_are_found_and_filled():
    bad, truth = _damaged()
    mask = rs.detect(bad)
    assert (mask[truth > 0] > 0).mean() > 0.9
    fixed, _, note = rs.remove(bad)
    assert np.abs(fixed.astype(int) - _plain()).max() < 20 and "修補了" in note


def test_an_undamaged_picture_and_a_coloured_line_are_left_alone():
    picture = _plain()
    cv2.line(picture, (200, 20), (210, 380), (30, 30, 230), 2)  # a red wire
    out, mask, note = rs.remove(picture)
    assert not mask.any() and (out == picture).all() and "沒有找到" in note


def test_a_painted_mask_is_repaired_exactly_and_a_huge_one_refused():
    bad, truth = _damaged()
    out, used, note = rs.remove(bad, mask=cv2.cvtColor(truth, cv2.COLOR_GRAY2BGR))
    assert (used == truth).all() and "手動遮罩" in note
    assert (out[truth == 0] == bad[truth == 0]).all()
    everything = np.full((400, 400), 255, np.uint8)
    same, _, note = rs.remove(bad, mask=everything)
    assert (same == bad).all() and "沒有修" in note


def test_scratch_removal_is_off_unless_asked_and_saves_its_mask(tmp_path):
    bad, _ = _damaged()
    source = tmp_path / "old.png"
    rp.cv.write(str(source), bad)
    plain, _ = rp.restore_file(str(source), str(tmp_path), scale=1, face="none", color="off")
    assert not (tmp_path / "old_restored_mask.png").exists() and (rp.cv.read(plain) == bad).all()
    fixed, notes = rp.restore_file(str(source), str(tmp_path), scale=1, face="none", color="off", scratches="normal")
    assert rp.cv.read(rp.mask_path_for(fixed)).any() and any("刮痕" in n for n in notes)


def test_an_unknown_level_is_refused():
    with pytest.raises(gc.UsageError):
        rs.detect(_plain(), "extreme")
    with pytest.raises(gc.UsageError):
        rp.restore(_plain(), scratches="extreme")
