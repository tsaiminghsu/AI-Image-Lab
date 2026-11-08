"""The machine-readable AI label (training/ai_label.py): what it adds, and that it never hurts."""

import struct
import zlib

import ai_label
import comfyui_client as client
import pytest
from test_output_check import make_png


def _chunk_kinds(data):
    return [data[start + 4 : start + 8] for _k, start, _e in ai_label._chunks(data)]


def test_a_png_gets_the_three_label_fields_before_iend():
    out = ai_label.stamp_png_bytes(make_png(8, 8))
    assert ai_label.is_labelled(out)
    kinds = _chunk_kinds(out)
    assert kinds[-1] == b"IEND" and kinds.count(b"tEXt") == 3
    assert ai_label.read_label(out)["DigitalSourceType"].endswith("trainedAlgorithmicMedia")


def test_every_added_chunk_has_a_valid_crc():
    out = ai_label.stamp_png_bytes(make_png(8, 8))
    for _kind, start, end in ai_label._chunks(out):
        body = out[start + 4 : end - 4]
        assert zlib.crc32(body) & 0xFFFFFFFF == struct.unpack(">I", out[end - 4 : end])[0]


def test_stamping_is_idempotent():
    once = ai_label.stamp_png_bytes(make_png(8, 8))
    assert ai_label.stamp_png_bytes(once) == once


def test_the_image_itself_is_untouched():
    original = make_png(8, 8)
    out = ai_label.stamp_png_bytes(original)
    strip = lambda d: b"".join(d[s:e] for k, s, e in ai_label._chunks(d) if k != b"tEXt")  # noqa: E731
    assert strip(out) == strip(original)


@pytest.mark.parametrize("data", [b"", b"not a png", b"\x00" * 64, make_png(8, 8)[:-20]])
def test_anything_that_is_not_a_whole_png_is_returned_unchanged(data):
    assert ai_label.stamp_png_bytes(data) == data
    assert not ai_label.is_labelled(data)


def test_stamp_file_labels_in_place_and_reports_failure_without_raising(tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(make_png(8, 8))
    assert ai_label.stamp_file(path) is True
    assert ai_label.is_labelled(path.read_bytes())
    assert ai_label.stamp_file(tmp_path / "missing.png") is False


def test_every_comfyui_download_is_labelled(monkeypatch, tmp_path):
    """_download_output is the single point all results pass; a video must come through unchanged."""
    monkeypatch.setenv("COMFYUI_RAW_OUTPUT_DIR", str(tmp_path))

    class Resp:
        status_code = 200

        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            pass

    for name, body in (("a.png", make_png(8, 8)), ("v.mp4", b"\x00\x00\x00 ftypmp42")):
        monkeypatch.setattr(client.requests, "get", lambda *a, _b=body, **k: Resp(_b))
        path = client._download_output({"filename": name})
        data = open(path, "rb").read()
        assert ai_label.is_labelled(data) == name.endswith(".png")
        if name.endswith(".mp4"):
            assert data == body
