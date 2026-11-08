"""face_realism_batch: which pictures are processed, how a worse face is judged, resume and failure handling.
face_realism.run is replaced here: no PIL, ComfyUI or GPU is needed."""

import json

import face_realism as fr
import face_realism_batch as fb


class Guard:
    def __init__(self):
        self.calls = []

    def before_batch(self, max_start_temp_c=None):
        self.calls.append("batch")

    def before_image(self):
        self.calls.append("image")

    def wait_until_cool(self):
        self.calls.append("cool")


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_collect_takes_current_anchors_and_datasets_only(tmp_path):
    anchors, datasets = tmp_path / "ref", tmp_path / "ds"
    touch(anchors / "ruoxi" / "anchor_seed3001.png")
    touch(anchors / "ruoxi" / "notes.txt")
    touch(anchors / "ruoxi" / "retired_2026-09-28" / "anchor_seed3002.png")  # a sub folder: not current
    touch(datasets / "wanling" / "var_0000.png")
    touch(datasets / "wanling" / "var_0000.txt")
    touch(datasets / "wanling_old_anchor" / "var_0001.png")  # retired set
    touch(datasets / "style" / "readme.md")
    keys = [i["key"] for i in fb.collect(str(anchors), str(datasets))]
    assert keys == ["anchor/ruoxi/anchor_seed3001.png", "dataset/wanling/var_0000.png"]
    assert [i["key"] for i in fb.collect(str(anchors), str(datasets), characters={"wanling"})] == [
        "dataset/wanling/var_0000.png"
    ]


def test_a_face_is_worse_when_the_detector_loses_it_or_it_gets_blurry_or_is_gone():
    before = {"det": 0.9, "sharp": 100.0}
    assert fb.worse_reason(before, {"det": 0.88, "sharp": 140.0}) is None
    assert "偵測信心" in fb.worse_reason(before, {"det": 0.7, "sharp": 140.0})
    assert "模糊" in fb.worse_reason(before, {"det": 0.9, "sharp": 55.0})
    assert fb.worse_reason(before, None) and fb.worse_reason(None, before)


def _items(tmp_path, n=3):
    items = []
    for i in range(n):
        path = touch(tmp_path / "src" / f"p{i}.png")
        items.append({"character": "c", "kind": "dataset", "path": str(path), "key": f"dataset/c/p{i}.png"})
    return items


def _fake_run(monkeypatch, calls, fail=(), no_face=()):
    def fake(path, out_path, work_dir, strength, **kw):
        calls.append(path)
        if path.endswith(tuple(fail)):
            raise RuntimeError("boom")
        if path.endswith(tuple(no_face)):
            raise fr.FaceRealismError("沒有偵測到夠大的臉")
        return {
            "path": out_path,
            "faces": [{"box": (1, 2, 3, 4), "applied": True, "denoise": 0.35, "similarity": 0.7, "note": ""}],
        }

    monkeypatch.setattr(fr, "run", fake)


def go(tmp_path, items, **kw):
    guard = Guard()
    done = list(
        fb.run(
            items,
            str(tmp_path / "run"),
            "medium",
            detect=None,
            refine_for=lambda w: None,
            similarity=None,
            quality=None,
            guard=guard,
            start_temp_c=55,
            log=lambda m: None,
            **kw,
        )
    )
    return done, guard


def test_every_picture_waits_for_the_card_and_is_recorded(tmp_path, monkeypatch):
    calls = []
    _fake_run(monkeypatch, calls)
    done, guard = go(tmp_path, _items(tmp_path))
    assert len(done) == 3 and guard.calls.count("batch") == 1 and guard.calls.count("cool") == 3
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["items"]) == {i["key"] for i in _items(tmp_path)}
    assert fb.summarize(manifest) == {"done": 3, "applied": 3, "kept_original": 0, "no_face": 0, "error": 0}


def test_a_failed_or_faceless_picture_is_recorded_and_the_batch_goes_on(tmp_path, monkeypatch):
    calls = []
    _fake_run(monkeypatch, calls, fail=("p1.png",), no_face=("p2.png",))
    go(tmp_path, _items(tmp_path))
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text(encoding="utf-8"))
    statuses = {k.split("/")[-1]: v["status"] for k, v in manifest["items"].items()}
    assert statuses == {"p0.png": "done", "p1.png": "error", "p2.png": "no_face"}


def test_a_second_call_resumes_and_only_redoes_what_failed(tmp_path, monkeypatch):
    calls = []
    _fake_run(monkeypatch, calls, fail=("p1.png",), no_face=("p2.png",))
    go(tmp_path, _items(tmp_path))
    calls.clear()
    _fake_run(monkeypatch, calls)  # the failure is gone
    go(tmp_path, _items(tmp_path))
    assert [c.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] for c in calls] == ["p1.png"]  # done and no_face are kept


def test_stop_ends_the_batch_before_the_next_picture(tmp_path, monkeypatch):
    calls = []
    _fake_run(monkeypatch, calls)
    seen = []
    done, _ = go(tmp_path, _items(tmp_path, 4), should_stop=lambda: len(seen.append(1) or seen) > 2)
    assert 0 < len(done) < 4


def test_the_originals_are_never_a_write_target(tmp_path, monkeypatch):
    calls = []
    _fake_run(monkeypatch, calls)
    items = _items(tmp_path, 1)
    done, _ = go(tmp_path, items)
    _, record = done[0]
    assert record["out"].startswith(str(tmp_path / "run")) and record["out"] != items[0]["path"]
