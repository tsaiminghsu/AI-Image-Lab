"""training/frame_check.py - pre-video picture check - judging and ranking only (no images, no insightface).

The measuring half needs cv2 / insightface from ComfyUI's venv; here the metrics are handed in."""

import frame_check as fc
import pytest


def good(**kw):
    m = {
        "width": 720,
        "height": 1280,
        "sharpness": 120.0,
        "luma": 120.0,
        "clipped": 0.01,
        "faces": 1,
        "det_score": 0.9,
        "face_height_frac": 0.2,
        "yaw": 0.05,
        "embedding": [1.0, 0.0, 0.0],
    }
    m.update(kw)
    return m


def codes(report, i=0):
    return {x["code"] for x in report["images"][i]["issues"]}


def check(metrics, **kw):
    return fc.check_set([f"p{i}.png" for i in range(len(metrics))], measure=lambda paths: metrics, **kw)


def test_a_clean_picture_passes():
    r = check([good()])
    assert r["ok"] and r["images"][0]["verdict"] == "pass" and r["images"][0]["issues"] == []
    assert "embedding" not in r["images"][0]["metrics"]  # 512 floats don't belong in a report


@pytest.mark.parametrize(
    "change,code",
    [
        ({"width": 400}, "too_small"),
        ({"sharpness": 3.0}, "blurry"),
        ({"luma": 10.0}, "exposure"),
        ({"luma": 250.0}, "exposure"),
    ],
)
def test_hard_problems_fail(change, code):
    r = check([good(**change)])
    assert not r["ok"] and code in codes(r) and r["images"][0]["score"] == 0.0


@pytest.mark.parametrize(
    "change,code",
    [
        ({"sharpness": 20.0}, "soft"),
        ({"clipped": 0.5}, "clipped"),
        ({"faces": 2}, "multi_face"),
        ({"face_height_frac": 0.03}, "tiny_face"),
        ({"yaw": 0.8}, "profile"),
        ({"det_score": 0.3}, "weak_face"),
    ],
)
def test_soft_problems_warn_but_do_not_block(change, code):
    r = check([good(**change)])
    assert r["ok"] and code in codes(r) and r["images"][0]["verdict"] == "warn"


def test_no_face_is_fine_because_h3_frames_may_be_empty_scenes():
    r = check([good(faces=0, det_score=0.0, face_height_frac=0.0, embedding=None)])
    assert r["ok"] and r["images"][0]["issues"] == []


def test_an_unreadable_picture_fails():
    r = check([{"error": "can't read image p0.png"}])
    assert not r["ok"] and codes(r) == {"unreadable"}


def test_the_last_frame_of_another_person_fails_against_the_first_frame():
    r = check([good(), good(embedding=[0.1, 1.0, 0.0])], anchor="p0.png")
    assert not r["ok"] and "other_person" in codes(r, 1) and r["images"][0]["verdict"] == "pass"
    assert "p0.png" in fc.failures_text(r) or "p1.png" in fc.failures_text(r)


def test_borderline_identity_only_warns():
    r = check([good(), good(embedding=[0.35, 0.94, 0.0])], anchor="p0.png")
    assert r["ok"] and "identity_drift" in codes(r, 1)


def test_without_an_anchor_the_medoid_of_a_multi_angle_set_is_the_reference():
    front, three_q, side, stranger = [1, 0, 0], [0.9, 0.43, 0], [0.8, 0.6, 0], [0, 0, 1]
    r = check([good(embedding=e) for e in (side, front, three_q, stranger)])
    assert r["anchor"] == "p2.png"  # three-quarter sits between front and side, so agrees with both most
    assert "other_person" in codes(r, 3) and r["images"][0]["verdict"] == "pass"


def test_a_lone_face_has_nothing_to_compare_with():
    r = check([good(), good(faces=0, embedding=None)])
    assert r["anchor"] is None and r["ok"]


def test_ranking_prefers_sharp_frontal_large_faces():
    sharp = fc.quality_score(good(), None)
    assert sharp > fc.quality_score(good(sharpness=40.0), None)
    assert sharp > fc.quality_score(good(yaw=0.6), None)
    assert sharp > fc.quality_score(good(face_height_frac=0.05), None)
    assert sharp < fc.quality_score(good(), 1.0)


def test_the_report_tells_the_user_whether_to_spend_compute():
    ok = fc.format_report(check([good()]))
    bad = fc.format_report(check([good(sharpness=1.0)]))
    assert "可以送去生影片" in ok and "先換圖" in bad and "FAIL" in bad
