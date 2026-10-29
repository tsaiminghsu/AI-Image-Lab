"""face_swap_bench: the pure helpers (angle binning, target and source picking, summaries). The model runs need insightface and
are not tested here."""

import face_swap_bench as fb
import pytest


def m(yaw=0, pitch=0, size=300, mouth=0.02):
    return {"yaw": yaw, "pitch": pitch, "size": size, "mouth_open": mouth, "roll": 0, "score": 0.9}


@pytest.mark.parametrize("yaw,index", [(0, 0), (-14, 0), (15, 1), (-44, 2), (59, 3), (60, 4), (90, 4), (120, 4)])
def test_yaw_bin_ignores_sign_and_clamps(yaw, index):
    assert fb.yaw_bin(yaw) == index


def test_pick_targets_takes_biggest_per_bin_and_skips_small():
    rows = [(f"a{i}", m(yaw=5, size=200 + i)) for i in range(5)] + [("tiny", m(yaw=5, size=90)), ("side", m(yaw=70))]
    picked = [p for p, _ in fb.pick_targets(rows, per_bin=2)]
    assert picked == ["a4", "a3", "side"]


def test_pick_targets_adds_pitched_pictures_only_when_past_the_caution_limit():
    rows = [("flat", m()), ("down", m(pitch=-35)), ("slight", m(pitch=-10))]
    assert "down" in [p for p, _ in fb.pick_targets(rows, per_bin=1)]
    assert "slight" not in [p for p, _ in fb.pick_targets([("flat", m()), ("slight", m(pitch=-10))], per_bin=1)]


def test_pick_sources_drops_lookalikes_and_unusable_faces():
    rows = [("a", m(size=400)), ("a2", m(size=390)), ("b", m(size=380)), ("turned", m(yaw=30)), ("open", m(mouth=0.2))]
    emb = {"a": [1.0, 0.0], "a2": [0.99, 0.1], "b": [0.0, 1.0], "turned": [-1.0, 0.0], "open": [0.7, 0.7]}
    assert [p for p, _ in fb.pick_sources(rows, emb, count=4)] == ["a", "b"]


def test_summarise_ignores_missing_values():
    assert fb.summarise([None, 0.5, 0.7, 0.9]) == {"n": 3, "mean": 0.7, "min": 0.5, "median": 0.7}
    assert fb.summarise([None]) == {"n": 0}
