"""Tests for training/director_pro.py and FFmpeg 9 / ffprobe upgrades in drama_compose & director."""

import json
import subprocess

import director as d
import director_pro as dp
import drama_compose as dc
import generate_character as gc
import pytest


def test_find_ffmpeg_prefers_env_then_system_path(tmp_path, monkeypatch):
    explicit = tmp_path / "custom_ffmpeg.exe"
    explicit.write_bytes(b"")
    system = str(tmp_path / "sys_ffmpeg.exe")
    monkeypatch.setattr(dc.shutil, "which", lambda name: system if name == "ffmpeg" else None)
    assert dc.find_ffmpeg({"DRAMA_FFMPEG": str(explicit)}) == str(explicit)
    assert dc.find_ffmpeg({}) == system


def test_probe_media_parses_ffprobe_json(tmp_path):
    clip = tmp_path / "sample.mp4"
    clip.write_bytes(b"x")
    payload = {
        "format": {"duration": "12.500"},
        "streams": [
            {"codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080, "r_frame_rate": "30000/1001"},
            {"codec_type": "audio", "codec_name": "aac"},
        ],
    }

    def run(cmd, **kw):
        assert cmd[0] == "ffprobe"
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

    info = dc.probe_media(str(clip), ffprobe="ffprobe", run=run)
    assert info["duration"] == 12.5
    assert info["width"] == 1920 and info["height"] == 1080
    assert info["fps"] == pytest.approx(29.97, abs=0.01)
    assert info["has_video"] and info["has_audio"]
    assert info["video_codec"] == "h264" and info["audio_codec"] == "aac"


def test_atempo_chain_covers_full_speed_range():
    assert dp.atempo_chain(1.0) == []
    assert dp.atempo_chain(0.25) == ["atempo=0.5000", "atempo=0.5000"]
    assert dp.atempo_chain(0.5) == ["atempo=0.5000"]
    assert dp.atempo_chain(2.0) == ["atempo=2.0000"]
    assert dp.atempo_chain(4.0) == ["atempo=2.0000", "atempo=2.0000"]
    assert dp.atempo_chain(1.5) == ["atempo=1.5000"]


def test_item_seconds_accounts_for_speed():
    clip = {"name": "a.mp4", "kind": "video", "source_seconds": 6.0, "trim_in": 0.0, "trim_out": None, "speed": 2.0}
    assert d.item_seconds(clip) == 3.0
    slow = dict(clip, speed=0.5)
    assert d.item_seconds(slow) == 12.0


def test_pro_video_segment_command_includes_fx_color_speed_and_audio():
    item = {
        "speed": 1.5,
        "reverse": True,
        "fit": "模糊背景留邊",
        "hflip": True,
        "color_preset": "電影暖陽",
        "brightness": 0.1,
        "contrast": 1.2,
        "saturation": 1.1,
        "sharpen": 0.8,
        "vignette": True,
        "denoise": True,
        "volume_db": -3.0,
        "fade_in": 0.2,
        "fade_out": 0.3,
    }
    cmd = dp.pro_video_segment_command(
        "ffmpeg", "in.mp4", "out.mkv", 4.0, item, width=1080, height=1920, fps=30, gain_db=-2.0, has_audio=True
    )
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "reverse" in graph and "setpts=" in graph and "hflip" in graph
    assert "boxblur=24:2" in graph and "colorbalance=" in graph and "eq=" in graph
    assert "unsharp=" in graph and "vignette=PI/4" in graph and "hqdn3d=" in graph
    assert "areverse" in graph and "atempo=1.5000" in graph and "volume=-5.00dB" in graph
    assert "afade=t=in:st=0:d=0.200" in graph and "afade=t=out:st=3.700:d=0.300" in graph


def test_pro_video_segment_command_mute_uses_anullsrc():
    cmd = dp.pro_video_segment_command(
        "ffmpeg", "in.mp4", "out.mkv", 2.0, {"mute": True, "fit": "黑邊完整保留"}, has_audio=True
    )
    assert "anullsrc=r=48000:cl=stereo" in " ".join(cmd)
    assert "pad=1080:1920:" in cmd[cmd.index("-filter_complex") + 1]


def test_xfade_commands_builds_single_pass_graph():
    cmd = dp.xfade_commands(
        "ffmpeg",
        ["a.mkv", "b.mkv", "c.mkv"],
        [5.0, 4.0, 3.0],
        "out.mkv",
        ["黑場淡入 0.5 秒", "平滑左滑 0.5 秒"],
        [0.5, 0.5],
        fps=30,
    )
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "xfade=transition=fadeblack:duration=0.500:offset=4.500" in graph
    assert "xfade=transition=smoothleft:duration=0.500:offset=8.000" in graph
    assert "acrossfade=d=0.500" in graph
    with pytest.raises(ValueError):
        dp.xfade_commands("ffmpeg", ["a.mkv", "b.mkv"], [0.3, 0.3], "out.mkv", ["疊化 0.5 秒"], [0.5])


def test_music_duck_command_uses_sidechaincompress():
    cmd = dp.music_duck_command("ffmpeg", "body.mkv", "bgm.mp3", "out.mkv", 10.0, -20.0, 1.5)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "sidechaincompress=" in graph and "afade=t=out:st=8.500:d=1.500" in graph


def test_parse_srt_extracts_cues_and_strips_tags():
    srt = "\ufeff1\r\n00:00:00,500 --> 00:00:02,250\r\n<i>你好</i>\r\n世界\r\n\r\n2\r\n00:00:03.000 --> 00:00:05.000\r\n第二句\r\n"
    entries = dp.parse_srt(srt, position="下方", size="大")
    assert len(entries) == 2
    assert entries[0] == {"text": "你好 世界", "start": 0.5, "end": 2.25, "position": "下方", "size": "大"}
    assert entries[1]["start"] == 3.0 and entries[1]["end"] == 5.0
    with pytest.raises(gc.UsageError):
        dp.parse_srt("   ")
    with pytest.raises(gc.UsageError):
        dp.parse_srt("not a valid srt file")


def test_project_save_and_load_roundtrip(tmp_path):
    tl = [{"name": "a.mp4", "path": "D:/a.mp4", "transition": "平滑左滑 0.5 秒", "speed": 1.25}]
    tr = {"texts": [{"text": "Hi", "start": 0, "end": 1}], "overlays": [], "sfx": []}
    st = {"export_preset": "16:9 橫式（YouTube / 展示）", "loudness_label": "-16 LUFS（YouTube / Podcast）"}
    p = tmp_path / "demo.desk.json"
    dp.save_project(str(p), tl, tr, st)
    loaded = dp.load_project(str(p))
    assert loaded["timeline"] == tl
    assert loaded["tracks"] == tr
    assert loaded["settings"] == st


def test_timeline_fx_helpers_and_badges():
    tl = [
        {"name": "a.mp4", "transition": "硬切", "kind": "video", "source_seconds": 6.0},
        {"name": "b.mp4", "transition": "平滑左滑 0.5 秒", "kind": "video", "source_seconds": 5.0},
    ]
    tl = d.timeline_set_fx(tl, 0, speed=1.5, reverse=True, mute=True)
    tl = d.timeline_apply_color_all(tl, color_preset="電影暖陽", vignette=True)
    assert tl[0]["speed"] == 1.5 and tl[0]["reverse"] is True and tl[0]["mute"] is True
    assert tl[0]["color_preset"] == "電影暖陽" and tl[1]["color_preset"] == "電影暖陽"
    segs, total = d.layout(tl, {})
    html = d.timeline_html(segs, total, waveforms={})
    assert "1.5×" in html and "⇄" in html and "🎨" in html and "🔇" in html
    assert 'data-css-filter="' in html and 'class="dk-snap"' in html
    assert "平滑左滑 0.5 秒" in html


def test_waveform_svg_output():
    assert dp.waveform_svg([]) == ""
    svg = dp.waveform_svg([0.2, 0.8, 0.5, 1.0])
    assert "<svg" in svg and svg.count("<rect ") == 4
