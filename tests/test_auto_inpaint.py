"""auto_inpaint: Qwen finds the wrong parts, each is repainted in several variants. No Ollama, ComfyUI or GPU here."""

import json

import pytest

import auto_inpaint as ai
import content_gate


class Guard:
    def __init__(self):
        self.calls = []

    def before_batch(self, max_start_temp_c=None):
        self.calls.append("batch")

    def before_image(self):
        self.calls.append("image")

    def wait_until_cool(self):
        self.calls.append("cool")
        return {"waited_seconds": 0}


def reply(*regions):
    return json.dumps({"regions": list(regions)})


def hand(box=(100, 200, 300, 400), fix="a relaxed hand with five fingers"):
    return {"part": "hand", "box": list(box), "fix": fix}


def test_parse_scales_boxes_to_fractions_and_keeps_the_worst_first():
    found = ai.parse_regions(reply(hand(), {"part": "foot", "box": [500, 800, 700, 1000], "fix": "a bare foot"}))
    assert [r["part"] for r in found] == ["hand", "foot"]
    assert found[0]["box"] == (0.1, 0.2, 0.3, 0.4)


def test_parse_drops_bad_regions_one_by_one_and_caps_the_count():
    junk = [
        {"part": "hand"},  # no box
        hand(box=(10, 10, 20, 20)),  # 1% of the picture: noise
        hand(fix="一隻手"),  # Chinese
        hand(fix='a "hand"'),  # quotes
        hand(box=(300, 300, 100, 100)),  # corners swapped: kept
        hand(box=(-50, 0, 2000, 400)),  # clamped into the picture: kept
    ]
    found = ai.parse_regions(reply(*junk))
    assert len(found) == 2 and found[0]["box"] == (0.1, 0.1, 0.3, 0.3) and found[1]["box"][0] == 0.0
    assert found[1]["box"][2] == 1.0
    assert len(ai.parse_regions(reply(*[hand()] * 9))) == ai.MAX_REGIONS
    assert ai.parse_regions(reply()) == []


def test_parse_drops_a_region_the_content_gate_refuses_and_rejects_non_json(monkeypatch):
    # the gate's own word list is pinned by its own tests; here only that its verdict is obeyed
    monkeypatch.setattr(content_gate, "found_terms", lambda text: ["blockedword"] if "blockedword" in text else [])
    assert ai.parse_regions(reply(hand(fix="a blockedword hand"), hand())) == ai.parse_regions(reply(hand()))
    assert len(ai.parse_regions(reply(hand(fix="a blockedword hand"), hand()))) == 1
    with pytest.raises(ai.AutoInpaintError):
        ai.parse_regions("not json")
    with pytest.raises(ai.AutoInpaintError):
        ai.parse_regions(json.dumps({"regions": "hand"}))


def test_pixel_box_grows_by_the_pad_and_stays_inside_the_picture():
    assert ai.pixel_box((0.4, 0.4, 0.6, 0.6), (1000, 1000), pad=0.5) == (300, 300, 700, 700)
    assert ai.pixel_box((0.0, 0.9, 1.0, 1.0), (100, 200), pad=0.5) == (0, 170, 100, 200)


def test_a_model_without_vision_is_refused_before_any_picture_is_sent():
    posted = []

    class Resp:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    def post(url, json=None, timeout=None):
        posted.append(url)
        return Resp({"capabilities": ["completion"]})

    class Got:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": "m"}]}

    with pytest.raises(ai.AutoInpaintError, match="視覺"):
        ai.ask_qwen(
            "x.png",
            model="m",
            url="http://o",
            post=post,
            get=lambda *a, **k: Got(),
            starter=None,
            encode=lambda p: "b64",
        )
    assert posted == ["http://o/api/show"]


def test_the_system_prompt_forbids_the_face_and_requires_adult_safe_wording():
    assert "never the face" in ai.SYSTEM and "nudity" in ai.SYSTEM
    assert "holding" in ai.SYSTEM and '{"regions": []}' in ai.SYSTEM


def test_parse_accepts_optional_defect_field_and_preserves_shape():
    found = ai.parse_regions(
        reply(
            {
                "part": "hand",
                "defect": "twisted floating claw hand",
                "box": [240, 400, 440, 540],
                "fix": "right hand with five natural fingers holding the white ceramic coffee cup",
            }
        )
    )
    assert found == [
        {
            "part": "hand",
            "box": (0.24, 0.4, 0.44, 0.54),
            "fix": "right hand with five natural fingers holding the white ceramic coffee cup",
        }
    ]


def run(tmp_path, regions, variants=2, fail=(), stop=lambda: False, monkeypatch=None):
    (tmp_path / "src.png").write_bytes(b"x")
    calls, guard = [], Guard()

    def repaint(src, mask, fix, seed, stem):
        calls.append((src, mask, fix, seed, stem))
        if stem in fail:
            raise RuntimeError("boom")
        return str(tmp_path / f"{stem}.png")

    monkeypatch.setattr(ai, "write_mask", lambda path, size, box: path)
    records = list(
        ai.run(
            str(tmp_path / "src.png"),
            variants,
            100,
            propose=lambda p: regions,
            repaint=repaint,
            guard=guard,
            start_temp_c=55,
            should_stop=stop,
            run_dir=str(tmp_path),
            log=lambda m: None,
            image_size=(512, 512),
        )
    )
    return records, calls, guard


def two_regions():
    return [
        {"part": "hand", "box": (0.1, 0.1, 0.3, 0.3), "fix": "a hand"},
        {"part": "foot", "box": (0.5, 0.5, 0.7, 0.9), "fix": "a foot"},
    ]


def test_each_variant_repaints_every_part_on_the_previous_result_with_its_own_seed(tmp_path, monkeypatch):
    records, calls, guard = run(tmp_path, two_regions(), monkeypatch=monkeypatch)
    assert [(c[4], c[3]) for c in calls] == [("v01_p1", 100), ("v01_p2", 101), ("v02_p1", 1100), ("v02_p2", 1101)]
    assert calls[0][0].endswith("src.png") and calls[1][0].endswith("v01_p1.png")  # chained
    assert calls[2][0].endswith("src.png")  # a new variant starts from the original again
    assert [r["path"] for r in records] == [str(tmp_path / "v01_p2.png"), str(tmp_path / "v02_p2.png")]
    assert guard.calls.count("batch") == 1 and guard.calls.count("cool") == 4
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["variants"]) == 2 and manifest["regions"][0]["part"] == "hand"


def test_a_failed_variant_is_recorded_and_the_next_one_still_runs(tmp_path, monkeypatch):
    records, _, _ = run(tmp_path, two_regions(), fail=("v01_p2",), monkeypatch=monkeypatch)
    assert records[0]["path"] is None and "boom" in records[0]["error"] and records[1]["path"]


def test_no_wrong_part_means_nothing_is_drawn(tmp_path, monkeypatch):
    records, calls, _ = run(tmp_path, [], monkeypatch=monkeypatch)
    assert records == [] and calls == []


def test_stop_ends_the_run_before_the_next_variant(tmp_path, monkeypatch):
    seen = []
    records, _, _ = run(
        tmp_path, two_regions(), variants=3, stop=lambda: len(seen.append(1) or seen) > 3, monkeypatch=monkeypatch
    )
    assert len(records) < 3


def test_the_number_of_repaints_is_capped(tmp_path, monkeypatch):
    four = two_regions() * 2
    _, calls, _ = run(tmp_path, four, variants=6, monkeypatch=monkeypatch)
    assert len(calls) <= ai.MAX_TOTAL
    with pytest.raises(ai.AutoInpaintError):
        ai.check_limits(ai.MAX_VARIANTS + 1)


def test_write_mask_is_white_inside_the_box_only(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    path = ai.write_mask(str(tmp_path / "m.png"), (100, 100), (0.4, 0.4, 0.6, 0.6))
    with Image.open(path) as mask:
        assert mask.mode == "RGB" and mask.getpixel((50, 50)) == (255, 255, 255) and mask.getpixel((5, 5)) == (0, 0, 0)
