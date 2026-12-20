"""h3_local: the video size follows the first frame's shape. A fixed 576x1024 used to be applied to every picture, which
stretched squares and landscapes into tall frames. Images are written as raw PNG / JPEG headers: no Pillow needed."""

import json
import struct

import pytest

import h3_local as hl


def png(path, width, height):
    ihdr = struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + b"\0\0\0\0")
    return str(path)


def jpeg(path, width, height):
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\0" + b"\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof = (
        b"\xff\xc0"
        + struct.pack(">H", 17)
        + b"\x08"
        + struct.pack(">HH", height, width)
        + b"\x03"
        + b"\x01\x22\x00" * 3
    )
    path.write_bytes(b"\xff\xd8" + app0 + sof + b"\xff\xd9")
    return str(path)


@pytest.mark.parametrize(
    ("shape", "size"),
    [
        ((576, 1024), (576, 1024)),  # what every picture used to get
        ((720, 1280), (576, 1024)),
        ((1024, 1024), (768, 768)),  # a square stays a square
        ((400, 400), (768, 768)),
        ((1920, 1080), (1024, 576)),
        ((1536, 1024), (864, 576)),
        ((1000, 1500), (576, 864)),
        ((1216, 832), (896, 608)),  # exact 19:13 only fits tiny sizes: a close shape that is larger wins
        ((832, 1216), (608, 896)),
    ],
)
def test_the_size_follows_the_shape_of_the_first_frame(shape, size):
    assert hl.auto_size(*shape) == size


def test_every_size_is_a_multiple_of_32_inside_the_pixel_budget_and_close_to_the_shape():
    for w, h in [(a, b) for a in range(300, 2200, 137) for b in range(300, 2200, 151)]:
        aspect = w / h
        if not 9 / 16 / 1.1 <= aspect <= 16 / 9 * 1.1:
            continue
        sw, sh = hl.auto_size(w, h)
        assert sw % 32 == 0 and sh % 32 == 0 and sw * sh <= hl.DEFAULT_MEGAPIXELS * 1_000_000
        assert abs((sw / sh) / aspect - 1) <= 0.03, (w, h, sw, sh)  # never stretches by more than a few %


def test_an_impossible_shape_falls_back_to_the_default_size():
    assert hl.auto_size(3000, 300) == hl.DEFAULT_SIZE


def test_the_header_reader_gives_the_size_of_png_and_jpeg_files(tmp_path):
    assert hl._header_size(png(tmp_path / "a.png", 1248, 1248)) == (1248, 1248)
    assert hl._header_size(jpeg(tmp_path / "a.jpg", 270, 480)) == (270, 480)
    junk = tmp_path / "x.png"
    junk.write_bytes(b"\x89PNG fake")
    assert hl._header_size(str(junk)) is None and hl._header_size(str(tmp_path / "missing.png")) is None
    cut = tmp_path / "cut.jpg"
    cut.write_bytes(b"\xff\xd8\xff\xe0\x00")
    assert hl._header_size(str(cut)) is None  # a damaged file is not an error here


class FakeResp:
    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


class QuietGuard:
    def before_image(self):
        pass

    def wait_until_cool(self):
        pass


def run_generate(tmp_path, monkeypatch, image, **kw):
    video_dir = tmp_path / "comfy" / "output" / "video"
    video_dir.mkdir(parents=True, exist_ok=True)
    (video_dir / "h3local_t_00001_.mp4").write_bytes(b"mp4")
    monkeypatch.setattr(hl.client, "COMFYUI_DIR", str(tmp_path / "comfy"))
    monkeypatch.setattr(hl, "missing_files", lambda: [])
    monkeypatch.setattr(hl, "free_vram_mib", lambda: 15000)
    monkeypatch.setattr(hl, "POLL_SECONDS", 0)
    monkeypatch.setattr(hl.client, "upload_reference_image", lambda p: "first.png")
    posted, lines = [], []

    def post(url, json=None, timeout=None):
        posted.append(json["prompt"])
        return FakeResp({"prompt_id": "abc"})

    def get(url, timeout=None):
        return FakeResp({"abc": {"status": {"completed": True, "status_str": "success", "messages": []}}})

    meta = hl.generate(
        image, "She smiles at the viewer.", tag="t", seed=1, out_dir=str(tmp_path / "out"), guard=QuietGuard(),
        post=post, get=get, server_up=lambda: True, log=lines.append, **kw,
    )  # fmt: skip
    return meta, posted[0], lines


def test_a_square_first_frame_gives_a_square_video(tmp_path, monkeypatch):
    meta, graph, lines = run_generate(tmp_path, monkeypatch, png(tmp_path / "sq.png", 1248, 1248))
    assert (graph["7"]["inputs"]["width"], graph["7"]["inputs"]["height"]) == (768, 768)
    assert (meta["width"], meta["height"]) == (768, 768)
    assert any("影片 768×768" in line and "依首幀 1248×1248" in line for line in lines)


def test_a_portrait_first_frame_still_gets_the_old_size(tmp_path, monkeypatch):
    _, graph, _ = run_generate(tmp_path, monkeypatch, png(tmp_path / "p.png", 720, 1280))
    assert (graph["7"]["inputs"]["width"], graph["7"]["inputs"]["height"]) == (576, 1024)


def test_an_unreadable_picture_falls_back_to_the_default_size_and_says_so(tmp_path, monkeypatch):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"\x89PNG fake")
    _, graph, lines = run_generate(tmp_path, monkeypatch, str(bad))
    assert (graph["7"]["inputs"]["width"], graph["7"]["inputs"]["height"]) == hl.DEFAULT_SIZE
    assert any("讀不到圖片尺寸" in line for line in lines)


def test_an_explicit_size_is_used_as_given_and_a_wrong_shape_is_warned_about(tmp_path, monkeypatch):
    _, graph, lines = run_generate(tmp_path, monkeypatch, png(tmp_path / "sq.png", 1024, 1024), width=576, height=1024)
    assert (graph["7"]["inputs"]["width"], graph["7"]["inputs"]["height"]) == (576, 1024)
    assert any("拉伸" in line for line in lines)
    _, _, quiet = run_generate(tmp_path, monkeypatch, png(tmp_path / "ok.png", 1024, 1024), width=768, height=768)
    assert not any("拉伸" in line for line in quiet)


def test_the_saved_record_carries_the_size_that_was_used(tmp_path, monkeypatch):
    run_generate(tmp_path, monkeypatch, png(tmp_path / "sq.png", 1000, 1000))
    record = json.loads((tmp_path / "out" / "h3_local_t.json").read_text(encoding="utf-8"))
    assert (record["width"], record["height"]) == (768, 768)


def test_still_sizes_include_h3_minimum_runnable_resolutions():
    lo, hi = hl.SIZE_RANGE
    for key in ("704x1248", "576x1024", "480x864", "384x672", "256x256", "256x448", "448x256"):
        w, h = hl.STILL_SIZES[key][1]
        assert lo <= w <= hi and lo <= h <= hi
        assert w % hl.SIZE_STEP == 0 and h % hl.SIZE_STEP == 0
        assert hl.h3.resolve_resolution(f"{w}x{h}", w, h, {"short_side": 256, "max_megapixels": 1.2}) == (w, h)
    assert hl.STILL_SIZES["256x256"][1] == (lo, lo)


@pytest.mark.parametrize("size", [(384, 672), (256, 256), (256, 448), (448, 256)])
def test_generate_still_accepts_h3_minimum_sizes(tmp_path, size):
    raw = tmp_path / "raw.png"
    raw.write_bytes(b"\x89PNG fake")
    calls = []

    meta = hl.generate_still(
        "A young adult woman smiling in a kitchen",
        "z_image",
        seed=7,
        width=size[0],
        height=size[1],
        out_dir=str(tmp_path / "stills"),
        guard=QuietGuard(),
        submit=lambda **kw: calls.append(kw) or str(raw),
        server_up=lambda: True,
    )
    assert (calls[0]["width"], calls[0]["height"]) == size
    assert (meta["width"], meta["height"]) == size


@pytest.mark.parametrize(
    ("width", "height"),
    [(224, 224), (256, 2080), (256, 272), (256, None), (None, 256)],
)
def test_generate_still_rejects_invalid_sizes(tmp_path, width, height):
    with pytest.raises(hl.gc.UsageError):
        hl.generate_still(
            "A young adult woman smiling in a kitchen",
            "z_image",
            width=width,
            height=height,
            out_dir=str(tmp_path / "stills"),
            guard=QuietGuard(),
            submit=lambda **kw: pytest.fail("ran"),
            server_up=lambda: True,
        )
