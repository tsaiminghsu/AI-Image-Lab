"""Unit tests for training/wan_local.py (offline, no GPU required)."""

import json
import os
import struct
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import generate_character as gc  # noqa: E402
import wan_local as wl  # noqa: E402


def _png(path, width, height):
    ihdr = struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + b"\0\0\0\0")
    return str(path)


class _FakeResp:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class _QuietGuard:
    def before_image(self):
        pass

    def wait_until_cool(self):
        pass


def test_seconds_to_frames_snaps_to_4k_plus_1_grid():
    assert wl.seconds_to_frames(5.0) == 121
    assert wl.seconds_to_frames(2.0) == 49
    assert wl.seconds_to_frames(8.0) == 193
    for s in (1.0, 9.0):
        with pytest.raises(gc.UsageError):
            wl.seconds_to_frames(s)


def test_validate_size_and_auto_size_follow_wan_constraints():
    assert wl.validate_size(384, 672) == (384, 672)
    assert wl.validate_size(480, 864) == (480, 864)
    for bad in ((224, 224), (300, 300), (1280, 800)):
        with pytest.raises(gc.UsageError):
            wl.validate_size(*bad)
    w, h = wl.auto_size(1024, 1024)
    assert w == h and w % 32 == 0 and w * h <= wl.MAX_PIXELS


def test_build_graph_uses_builtin_nodes_and_enforces_cfg_floor():
    graph = wl.build_graph(
        "She smiles", "bad things", "first.png", seed=7, width=384, height=672, frames=121, tag="t", cfg=1.0
    )
    assert graph["1"]["class_type"] == "UNETLoader" and graph["1"]["inputs"]["unet_name"] == wl.UNET
    assert graph["2"]["class_type"] == "CLIPLoader" and graph["2"]["inputs"]["type"] == "wan"
    assert graph["3"]["class_type"] == "VAELoader" and graph["3"]["inputs"]["vae_name"] == wl.VAE
    assert graph["8"]["class_type"] == "Wan22ImageToVideoLatent"
    assert (graph["8"]["inputs"]["width"], graph["8"]["inputs"]["height"], graph["8"]["inputs"]["length"]) == (
        384,
        672,
        121,
    )
    assert graph["9"]["inputs"]["cfg"] >= wl.client.SAFETY_MIN_CFG
    assert graph["11"]["class_type"] == "CreateVideo" and "audio" not in graph["11"]["inputs"]
    assert graph["12"]["class_type"] == "SaveVideo"


def test_generate_runs_with_mocked_comfyui_and_keeps_safety_negatives(tmp_path, monkeypatch):
    video_dir = tmp_path / "comfy" / "output" / "video"
    video_dir.mkdir(parents=True)
    (video_dir / "wanlocal_t_00001_.mp4").write_bytes(b"mp4")
    monkeypatch.setattr(wl.client, "COMFYUI_DIR", str(tmp_path / "comfy"))
    monkeypatch.setattr(wl, "missing_files", lambda: [])
    monkeypatch.setattr(wl, "POLL_SECONDS", 0)
    monkeypatch.setattr(wl.client, "upload_reference_image", lambda p: "first.png")
    posted = []

    def post(url, json=None, timeout=None):
        posted.append(json["prompt"])
        return _FakeResp({"prompt_id": "p1"})

    def get(url, timeout=None):
        return _FakeResp({"p1": {"status": {"completed": True, "status_str": "success", "messages": []}}})

    meta = wl.generate(
        _png(tmp_path / "p.png", 384, 672),
        "She smiles softly in the park.",
        seconds=5.0,
        seed=42,
        tag="t",
        out_dir=str(tmp_path / "out"),
        guard=_QuietGuard(),
        post=post,
        get=get,
        server_up=lambda: True,
    )
    assert (meta["width"], meta["height"], meta["frames"]) == (384, 672, 121)
    assert os.path.isfile(meta["output"])
    neg = posted[0]["7"]["inputs"]["text"]
    assert all(t in neg for t in ("child", "minor", "underage", "teen"))
    assert posted[0]["9"]["inputs"]["cfg"] >= wl.client.SAFETY_MIN_CFG
    saved = json.loads((tmp_path / "out" / "wan_local_t.json").read_text(encoding="utf-8"))
    assert saved["model"] == "wan2.2_ti2v_5b"
