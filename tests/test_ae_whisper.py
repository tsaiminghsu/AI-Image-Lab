"""Unit tests for training/ae_motion.py and training/whisper_subtitle.py."""

import os
import subprocess

import ae_motion as ae
import director as d
import generate_character as gc
import pytest
import whisper_subtitle as ws


def test_build_keyframe_expr_all_easings():
    kfs = [{"t": 0.0, "x": 100.0}, {"t": 2.0, "x": 300.0}]
    assert ae.build_keyframe_expr([], "x", 42.0) == "42.0000"
    assert ae.build_keyframe_expr([{"t": 1.0, "x": 55.0}], "x") == "55.0000"
    for easing in ae.EASINGS:
        expr = ae.build_keyframe_expr(kfs, "x", easing=easing)
        assert "if(lte(t,0.0000),100.0000" in expr and "300.0000" in expr


def test_text_drawtext_filters_cover_every_animation_and_style(tmp_path):
    lf = str(tmp_path / "line0.txt")
    open(lf, "w", encoding="utf-8").write("你好世界")

    def writer(li, si, txt):
        p = str(tmp_path / f"tw_{li}_{si}.txt")
        open(p, "w", encoding="utf-8").write(txt)
        return p

    for anim in ae.TEXT_ANIMATIONS:
        for style in ae.TEXT_STYLE_PRESETS:
            filters = ae.text_drawtext_filters(
                [lf],
                "font.ttc",
                60,
                1200,
                1.0,
                4.0,
                anim=anim,
                style=style,
                write_text_file=writer,
                raw_lines=["你好世界"],
            )
            assert filters and all("drawtext=" in f for f in filters)
            if style == "半透黑底條":
                assert all("box=1" in f for f in filters)
            if anim == "打字機":
                assert len(filters) == 4


def test_overlay_filter_fragment_animations():
    for anim in ae.OVERLAY_ANIMATIONS:
        frag = ae.overlay_filter_fragment(
            "0:v", 1, "v0", "ov0", "W-w-40", "200", 1.0, 4.0, 240, anim=anim, canvas_w=1080, canvas_h=1920
        )
        assert "scale=240:-2" in frag and "overlay=" in frag and "between(t,1.000,4.000)" in frag
        if anim == "淡入淡出":
            assert "fade=t=in" in frag and "fade=t=out" in frag
        if anim == "懸浮呼吸":
            assert "sin(" in frag


def test_video_motion_filter_presets():
    assert ae.video_motion_filter("無", 4.0, 1080, 1920, 24) == ""
    for motion in ae.CAMERA_KEYFRAMES[1:]:
        vf = ae.video_motion_filter(motion, 4.0, 1080, 1920, 24)
        assert "zoompan=" in vf and "s=1080x1920:fps=24" in vf


def test_check_tracks_validates_anim_and_style(tmp_path):
    png = tmp_path / "logo.png"
    png.write_bytes(b"x")
    texts, overlays, _ = d.check_tracks(
        [{"text": "嗨", "start": 0, "end": 2, "anim": "彈性放大", "style": "半透黑底條"}],
        [{"path": str(png), "start": 0.5, "end": 3.0, "anim": "從左滑入"}],
        [],
    )
    assert texts[0]["anim"] == "彈性放大" and texts[0]["style"] == "半透黑底條"
    assert overlays[0]["anim"] == "從左滑入"
    with pytest.raises(gc.UsageError):
        d.check_tracks([{"text": "x", "start": 0, "end": 1, "anim": "不存在動畫"}], [], [])
    with pytest.raises(gc.UsageError):
        d.check_tracks([{"text": "x", "start": 0, "end": 1, "style": "不存在樣式"}], [], [])
    with pytest.raises(gc.UsageError):
        d.check_tracks([], [{"path": str(png), "start": 0, "end": 1, "anim": "亂飛"}], [])


def test_layers_command_emits_ae_expressions(tmp_path):
    png = tmp_path / "logo.png"
    png.write_bytes(b"x")
    work = tmp_path / "work"
    work.mkdir()
    cmd = d.layers_command(
        "ffmpeg",
        "body.mkv",
        "out.mkv",
        [
            {
                "text": "測試動態字幕",
                "start": 1.0,
                "end": 4.0,
                "position": "下方",
                "size": "中",
                "anim": "上滑淡入",
                "style": "半透黑底條",
            }
        ],
        [{"path": str(png), "start": 0.5, "end": 3.0, "position": "右上", "scale": 20, "anim": "從右滑入"}],
        str(work),
        "font.ttc",
    )
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "box=1" in graph and "alpha='" in graph and "drawtext=" in graph
    assert "overlay=" in graph and "1080*0.35" in graph


def test_whisper_format_srt_and_ffmpeg_cmd():
    srt = ws.format_srt([{"text": "第一句", "start": 0.5, "end": 2.25}, {"text": "第二句", "start": 3.0, "end": 5.1}])
    assert "00:00:00,500 --> 00:00:02,250" in srt and "第一句" in srt
    assert "00:00:03,000 --> 00:00:05,100" in srt and "第二句" in srt
    cmd = ws.ffmpeg_whisper_command(
        "ffmpeg", "a.wav", r"D:\m\ggml-small.bin", r"D:\o\out.srt", language="zh", max_len=14
    )
    af = cmd[cmd.index("-af") + 1]
    assert af.startswith("whisper=") and "language=zh" in af and "format=srt" in af and "max_len=14" in af


def test_whisper_transcribe_media_rejects_silent_video(tmp_path):
    clip = tmp_path / "silent.mp4"
    clip.write_bytes(b"x")

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Duration: 00:00:04.00\n")

    with pytest.raises(gc.UsageError, match="沒有聲音軌"):
        ws.transcribe_media(str(clip), ffmpeg="ffmpeg", run=fake_run)


def test_whisper_transcribe_media_via_ffmpeg_backend(tmp_path):
    clip = tmp_path / "talk.mp4"
    clip.write_bytes(b"x")
    model = tmp_path / "ggml-small.bin"
    model.write_bytes(b"m")

    def fake_run(cmd, **kw):
        if "-af" in cmd and "whisper=" in cmd[cmd.index("-af") + 1]:
            af = cmd[cmd.index("-af") + 1]
            # Extract destination path (escaped colon on Windows)
            dest = af.split("destination='", 1)[1].split("'", 1)[0].replace(r"\:", ":")
            open(dest, "w", encoding="utf-8").write("1\n00:00:00,000 --> 00:00:02,000\n大家好\n")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[-1].endswith(".wav"):
            open(cmd[-1], "wb").write(b"RIFF")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(
            cmd, 0, stdout="", stderr="Duration: 00:00:03.00\n  Stream #0:1: Audio: aac\n"
        )

    res = ws.transcribe_media(
        str(clip),
        model_path=str(model),
        backend="FFmpeg 9 whisper（ggml）",
        time_offset=5.0,
        speed=2.0,
        anim="彈性放大",
        style="半透黑底條",
        ffmpeg="ffmpeg",
        run=fake_run,
    )
    assert res["backend"] == "ffmpeg_whisper"
    assert res["entries"][0]["text"] == "大家好"
    assert res["entries"][0]["start"] == 5.0 and res["entries"][0]["end"] == 6.0
    assert res["entries"][0]["anim"] == "彈性放大" and res["entries"][0]["style"] == "半透黑底條"
    assert os.path.basename(model) in str(model)
