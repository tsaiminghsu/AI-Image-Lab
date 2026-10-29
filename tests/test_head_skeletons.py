"""head_skeletons: the keypoint geometry of a turned head (no rendering, no torch)."""

import head_skeletons as hs
import pytest


def test_frontal_head_is_symmetric_and_shows_both_ears():
    p = hs.head_keypoints(0)
    assert p[0][0] == pytest.approx(0.5)
    assert p[14][0] + p[15][0] == pytest.approx(1.0)
    assert p[16][2] and p[17][2]


@pytest.mark.parametrize("yaw", [30, 50, 70, 90])
def test_turning_right_moves_the_nose_right_and_hides_the_far_ear(yaw):
    p = hs.head_keypoints(yaw)
    assert p[0][0] > 0.5
    assert not p[17][2]  # the subject's left ear goes behind the head when the face turns to the right
    assert p[16][2]


def test_turning_left_mirrors_turning_right():
    left, right = hs.head_keypoints(-45), hs.head_keypoints(45)
    assert left[0][0] == pytest.approx(1.0 - right[0][0])
    assert left[16][2] != left[17][2]


def test_pitch_moves_the_face_not_the_ears():
    down, up = hs.head_keypoints(0, -25), hs.head_keypoints(0, 25)
    assert down[0][1] > up[0][1]
    assert down[16][1] == up[16][1]


def test_body_keypoints_are_a_flat_18_triplet_list_with_hidden_legs():
    flat = hs.body_keypoints(40)
    assert len(flat) == 54
    assert flat[8 * 3 + 2] == 0.0 and flat[13 * 3 + 2] == 0.0
    assert all(0.0 <= v <= 1.0 for v in flat)
