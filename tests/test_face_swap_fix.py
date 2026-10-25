"""face_swap_fix: the repairs after a swap (colour match, the inside of an open mouth, closed eyes put back). The decisions are
plain Python and run everywhere; the pixel work needs numpy and cv2 (ComfyUI's venv has them, the dev venv does not) and is
skipped without them."""

import json
import math
from types import SimpleNamespace

import face_swap as fs
import face_swap_fix as fx
import pytest


def eye_points(cx, cy, width, amplitude, n=12):
    """Landmarks around an eye: n points on an ellipse of the given width and vertical amplitude (fraction of width)."""
    return [
        (cx + width / 2 * math.cos(2 * math.pi * i / n), cy + amplitude * width * math.sin(2 * math.pi * i / n))
        for i in range(n)
    ]


def landmarks_68(width=40.0):
    """A 68-point list with only the eye corners meaningful: eyes at (100, 100) and (200, 100), both `width` wide."""
    lm = [(0.0, 0.0)] * 68
    for start, cx in ((36, 100.0), (42, 200.0)):
        corners = [(cx - width / 2, 100.0), (cx - width / 4, 95.0), (cx + width / 4, 95.0), (cx + width / 2, 100.0),
                   (cx + width / 4, 105.0), (cx - width / 4, 105.0)]  # fmt: skip
        lm[start : start + 6] = corners
    return lm


def landmarks_106(amplitude, width=40.0):
    far = [(1000.0 + i, 1000.0) for i in range(20)]  # the other 100-odd points are nowhere near the eyes
    return far + eye_points(100.0, 100.0, width, amplitude) + eye_points(200.0, 100.0, width, amplitude)


def test_the_eyes_openness_tells_open_from_closed_and_is_none_without_eyes():
    open_eyes = fx.eye_openness(landmarks_68(), landmarks_106(0.20))
    closed = fx.eye_openness(landmarks_68(), landmarks_106(0.05))
    assert (
        open_eyes > fx.EYES_CLOSED_AUTO + 0.1 and closed <= fx.EYES_CLOSED_AUTO
    )  # the measured gap: 0.21-0.25 vs 0.38-0.43
    assert fx.eye_openness(landmarks_68(), [(1000.0, 1000.0)] * 30) is None  # no landmark near the eyes
    assert fx.eye_openness([(0.0, 0.0)] * 68, landmarks_106(0.2)) is None  # eye corners on one point: no width


@pytest.mark.parametrize(
    ("mode", "measure", "expected"),
    [
        (fx.KEEP, None, True), (fx.KEEP, 0.0, True), (fx.SWAP, 0.9, False), (fx.AUTO, 0.9, True), (fx.AUTO, 0.1, False),
        (fx.AUTO, None, False),  # nothing measured: nothing is put back on its own
    ],
)  # fmt: skip
def test_auto_follows_the_measure_and_the_users_word_beats_it(mode, measure, expected):
    assert fx.decide(mode, measure, lambda v: v > 0.5) is expected
    with pytest.raises(ValueError):
        fx.decide("maybe", 0.3, lambda v: True)


def test_the_plan_puts_the_inside_of_an_open_mouth_and_closed_eyes_back_and_says_why():
    p = fx.plan({}, mouth_open=0.17, eye_open=0.22)
    assert p["color"] and p["mouth"] == fx.MOUTH_INSIDE and p["eyes"] is True
    assert (
        any("嘴張開度 0.17" in n for n in p["notes"])
        and any("眼睛張開度 0.22" in n for n in p["notes"])
        and "膚色校正" in p["notes"]
    )
    calm = fx.plan({}, mouth_open=0.02, eye_open=0.38)
    assert calm["mouth"] == fx.MOUTH_NONE and calm["eyes"] is False and calm["notes"] == ["膚色校正"]
    edge = fx.plan(
        {}, mouth_open=fx.MOUTH_OPEN_AUTO, eye_open=fx.EYES_CLOSED_AUTO
    )  # the limits count as "open" / "closed"
    assert edge["mouth"] == fx.MOUTH_INSIDE and edge["eyes"] is True


def test_the_users_choices_override_auto_in_both_directions():
    forced = fx.plan({"mouth": "keep", "eyes": "keep", "color": False}, mouth_open=0.01, eye_open=0.4)
    assert (
        forced["mouth"] == fx.MOUTH_WHOLE
        and forced["eyes"]
        and not forced["color"]
        and all("你指定" in n for n in forced["notes"])
    )
    off = fx.plan({"mouth": "swap", "eyes": "swap"}, mouth_open=0.2, eye_open=0.2)
    assert off["mouth"] == fx.MOUTH_NONE and off["eyes"] is False
    unknown = fx.plan({}, mouth_open=0.2, eye_open=None)  # eyes could not be measured: left alone
    assert unknown["eyes"] is False and unknown["mouth"] == fx.MOUTH_INSIDE


def test_the_limits_agree_with_the_advice_and_the_defaults_are_the_measured_ones():
    assert fx.MOUTH_OPEN_AUTO == fs.MOUTH_CAUTION  # the page warns about an open mouth exactly where the repair starts
    assert fx.DEFAULT_OPTIONS == {"color": True, "mouth": "auto", "eyes": "auto"}


# --- swap() with the repairs, using fakes ------------------------------------------------------------------------------


class FakeFixer:
    """Records what swap() asks of the repair module."""

    MOUTH_INSIDE = fx.MOUTH_INSIDE
    plan = staticmethod(fx.plan)

    def __init__(self):
        self.applied = []

    @staticmethod
    def eye_openness(lm68, lm106):
        return 0.22

    def apply(self, original, swapped, landmarks, the_plan):
        self.applied.append((str(original), str(swapped), landmarks, the_plan))
        return type(swapped)(str(swapped) + "+fixed")


def pose_face(x, size=300, gap=50.0):
    landmarks = [(0.0, 0.0, 0.0)] * 68
    landmarks[62], landmarks[66] = (0.0, 0.0, 0.0), (0.0, gap, 0.0)  # mouth gap 50 on a 300 px face: 0.167, open
    return SimpleNamespace(bbox=(x, 0, x + size, size), landmark_3d_68=landmarks, landmark_2d_106=[], pose=(0, 0, 0),
                           det_score=0.9, normed_embedding=(1.0, 0.0))  # fmt: skip


def test_swap_applies_the_repairs_after_the_swap_and_before_saving_and_records_them(tmp_path, monkeypatch):
    import test_face_swap as base

    folders = SimpleNamespace(mine=tmp_path / "mine", other=tmp_path / "uploads")
    folders.mine.mkdir()
    monkeypatch.setattr(fs, "TRUSTED_ROOTS", (str(folders.mine),))
    monkeypatch.setattr(fs, "OUT_DIR", str(folders.mine / "face_swap"))
    fixer, lines = FakeFixer(), []
    target_faces = [base.face(0, 0, 100, 100), base.face(300, 0, 340, 40)]
    pose = base.Analyser({"target": [pose_face(0, 100, gap=17.0), pose_face(300, 40, gap=1.0)]})
    result, _, _, written, target, source = base.run(
        folders, (target_faces, [base.face(10, 10, 90, 90)], [base.face(0, 0, 100, 100, emb=(0.8, 0.6))]),
        which="all", log=lines.append, fix=dict(fx.DEFAULT_OPTIONS), pose_analyser=pose, fixer=fixer)  # fmt: skip
    assert len(fixer.applied) == 2  # one repair per swapped face, each with its own landmarks
    assert (
        fixer.applied[0][3]["mouth"] == fx.MOUTH_INSIDE and fixer.applied[1][3]["mouth"] == fx.MOUTH_NONE
    )  # 0.17 open, 0.025 shut
    assert all(a[0] == "target" for a in fixer.applied)  # always repaired against the ORIGINAL picture
    assert written[result["output"]].endswith("+fixed+fixed") or "+fixed" in written[result["output"]]
    assert "膚色校正" in result["fixes"] and any("嘴裡面" in f for f in result["fixes"])
    record = json.loads(open(result["record"], encoding="utf-8").read())
    assert record["fixes"] == result["fixes"]
    assert any(line.startswith("修正第 1 張臉") for line in lines) and any(
        line.startswith("修正第 2 張臉") for line in lines
    )


def test_without_the_fix_option_swap_does_nothing_more_than_before(tmp_path, monkeypatch):
    import test_face_swap as base

    folders = SimpleNamespace(mine=tmp_path / "mine", other=tmp_path / "uploads")
    folders.mine.mkdir()
    monkeypatch.setattr(fs, "TRUSTED_ROOTS", (str(folders.mine),))
    monkeypatch.setattr(fs, "OUT_DIR", str(folders.mine / "face_swap"))
    result, *_ = base.run(folders, base.STANDARD)
    assert result["fixes"] == []


def test_a_face_the_pose_analyser_cannot_find_is_skipped_with_a_note(tmp_path, monkeypatch):
    import test_face_swap as base

    folders = SimpleNamespace(mine=tmp_path / "mine", other=tmp_path / "uploads")
    folders.mine.mkdir()
    monkeypatch.setattr(fs, "TRUSTED_ROOTS", (str(folders.mine),))
    monkeypatch.setattr(fs, "OUT_DIR", str(folders.mine / "face_swap"))
    lines = []
    result, *_ = base.run(folders, base.STANDARD, log=lines.append, fix=dict(fx.DEFAULT_OPTIONS),
                          pose_analyser=base.Analyser({}), fixer=FakeFixer())  # fmt: skip
    assert result["fixes"] == [] and any("找不到關鍵點" in line for line in lines)


# --- the pixel work, on a synthetic face -------------------------------------------------------------------------------


def close(pixel, want, tolerance=2):
    """Blending in float and casting back is off by one now and then."""
    return all(abs(int(a) - int(b)) <= tolerance for a, b in zip(pixel, want, strict=True))


def synthetic_landmarks():
    """68 landmarks for a 400 x 400 picture: a round face, two eyes, a mouth with an inner opening."""
    cx, cy = 200.0, 200.0
    lm = [(cx, cy, 0.0)] * 68
    for i in range(17):  # jaw, left to right along the lower half of an ellipse
        a = math.pi * i / 16
        lm[i] = (cx - 130 * math.cos(a), cy + 20 + 150 * math.sin(a), 0.0)
    for i in range(10):  # brows
        lm[17 + i] = (cx - 100 + 22 * i, 105.0, 0.0)
    for start, ex in ((36, 140.0), (42, 260.0)):
        lm[start : start + 6] = [(ex - 25, 150.0, 0.0), (ex - 10, 140.0, 0.0), (ex + 10, 140.0, 0.0), (ex + 25, 150.0, 0.0),
                                 (ex + 10, 160.0, 0.0), (ex - 10, 160.0, 0.0)]  # fmt: skip
    for i in range(12):  # outer lips: an ellipse 120 wide, 60 high
        a = 2 * math.pi * i / 12
        lm[48 + i] = (cx + 60 * math.cos(a), 300 + 30 * math.sin(a), 0.0)
    for i in range(8):  # inner lips: an ellipse 70 wide, 24 high
        a = 2 * math.pi * i / 8
        lm[60 + i] = (cx + 35 * math.cos(a), 300 + 12 * math.sin(a), 0.0)
    return lm


@pytest.fixture
def pictures():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    original = np.full((400, 400, 3), 40, np.uint8)  # dark room
    original[60:380, 70:330] = (120, 150, 200)  # the face skin (BGR)
    original[285:315, 160:240] = (30, 30, 200)  # the lips
    original[294:306, 175:225] = (255, 255, 255)  # the teeth inside the mouth
    swapped = original.copy()
    swapped[60:380, 70:330] = (200, 170, 120)  # the swapped face came out in another colour
    swapped[294:306, 175:225] = (10, 10, 10)  # and a dark hole where the mouth opening is
    return np, original, swapped


def test_the_skin_colour_of_the_swapped_face_moves_toward_the_original_and_the_room_stays(pictures):
    np, original, swapped = pictures
    fixed = fx.match_skin_color(original, swapped, synthetic_landmarks())
    point = (120, 200)  # a skin pixel on the cheek, outside eyes and mouth
    before, after, want = (int(x) for x in (swapped[point][0], fixed[point][0], original[point][0]))
    assert abs(after - want) < abs(before - want) / 2  # at least half of the colour difference is gone
    assert (fixed[5, 5] == swapped[5, 5]).all() and (
        fixed[395, 395] == swapped[395, 395]
    ).all()  # outside the face: untouched


def test_the_inside_of_the_mouth_comes_back_from_the_original_and_the_lips_stay_swapped(pictures):
    np, original, swapped = pictures
    lm = synthetic_landmarks()
    fixed = fx.apply(original, swapped, lm, {"color": False, "mouth": fx.MOUTH_INSIDE, "eyes": False})
    assert close(fixed[300, 200], (255, 255, 255))  # the teeth are back
    lips = (300, 140)  # on the cheek beside the mouth, outside the inner opening and its soft edge
    assert close(fixed[lips], swapped[lips])
    assert (fixed[50, 50] == swapped[50, 50]).all()


def test_the_whole_mouth_option_also_brings_the_lips_back(pictures):
    np, original, swapped = pictures
    swapped[285:315, 160:240] = (90, 90, 90)  # the swapped lips
    fixed = fx.apply(original, swapped, synthetic_landmarks(), {"color": False, "mouth": fx.MOUTH_WHOLE, "eyes": False})
    assert close(fixed[300, 165], original[300, 165])


def test_the_eyes_come_back_only_when_asked_for(pictures):
    np, original, swapped = pictures
    original[150, 140] = (5, 250, 5)
    swapped[150, 140] = (250, 5, 5)
    lm = synthetic_landmarks()
    kept = fx.apply(original, swapped, lm, {"color": False, "mouth": fx.MOUTH_NONE, "eyes": True})
    assert close(kept[150, 140], (5, 250, 5))
    left = fx.apply(original, swapped, lm, {"color": False, "mouth": fx.MOUTH_NONE, "eyes": False})
    assert close(left[150, 140], (250, 5, 5))


def test_a_face_with_too_little_skin_to_measure_is_left_alone(pictures):
    np, original, swapped = pictures
    tiny = [(200.0, 200.0, 0.0)] * 68  # every landmark on one point
    assert (fx.match_skin_color(original, swapped, tiny) == swapped).all()
