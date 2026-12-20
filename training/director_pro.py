"""Pro editing, color grading, audio mixing, xfade transitions, and FFmpeg 9 export helpers for Director's Desk.

Everything here is pure command/filter building (or lightweight ffprobe/ffmpeg inspection) inspired by
Adobe Premiere Pro, After Effects, and DaVinci Resolve, designed to run cleanly on modern FFmpeg 5–9
while keeping fallbacks for older builds.
"""

import json
import os
import re
import struct
import subprocess

import ae_motion as ae
import drama_compose as dc
import generate_character as gc

# ---------------------------------------------------------------- transitions (PR / DaVinci / FFmpeg xfade)

CUT = "硬切"
XFADE_MAP = {
    CUT: None,
    "疊化 0.25 秒": ("fade", 0.25),
    "疊化 0.5 秒": ("fade", 0.5),
    "黑場淡入 0.5 秒": ("fadeblack", 0.5),
    "白場閃白 0.4 秒": ("fadewhite", 0.4),
    "左推 0.4 秒": ("slideleft", 0.4),
    "右推 0.4 秒": ("slideright", 0.4),
    "平滑左滑 0.5 秒": ("smoothleft", 0.5),
    "左擦 0.4 秒": ("wipeleft", 0.4),
    "上擦 0.4 秒": ("wipeup", 0.4),
    "縮放 0.4 秒": ("zoomin", 0.4),
    "圓形展開 0.5 秒": ("circleopen", 0.5),
}

# ---------------------------------------------------------------- export presets (Premiere Export / DaVinci Deliver)

EXPORT_PRESETS = {
    "9:16 直式（Reels / TikTok / Shorts）": {"width": 1080, "height": 1920, "fps": 24},
    "9:16 直式 60fps（流暢動態）": {"width": 1080, "height": 1920, "fps": 60},
    "16:9 橫式（YouTube / 展示）": {"width": 1920, "height": 1080, "fps": 30},
    "1:1 方形（IG 貼文）": {"width": 1080, "height": 1080, "fps": 30},
}
DEFAULT_EXPORT_PRESET = "9:16 直式（Reels / TikTok / Shorts）"

EXPORT_QUALITIES = {
    "高速草稿 (CRF 24)": 24,
    "標準 (CRF 18)": 18,
    "高品質 (CRF 15)": 15,
}
DEFAULT_QUALITY = "標準 (CRF 18)"

ENCODERS = ("CPU libx264（最相容）", "RTX NVENC 硬體加速")
DEFAULT_ENCODER = ENCODERS[0]

LOUDNESS_TARGETS = {
    "-14 LUFS（社群短影音）": -14.0,
    "-16 LUFS（YouTube / Podcast）": -16.0,
    "-23 LUFS（廣播標準 EBU R128）": -23.0,
}
DEFAULT_LOUDNESS_LABEL = "-14 LUFS（社群短影音）"

# ---------------------------------------------------------------- transform / color / FX (Lumetri / DaVinci Color)

FIT_MODES = ("填滿裁切", "模糊背景留邊", "黑邊完整保留")
DEFAULT_FIT = FIT_MODES[0]

COLOR_PRESETS = {
    "無": "",
    "電影暖陽": "colorbalance=rs=0.06:gs=0.01:bs=-0.06:rh=0.05:gh=0.02:bh=-0.05,eq=contrast=1.08:saturation=1.12",
    "冷調賽博": "colorbalance=rs=-0.07:gs=0.02:bs=0.10:rh=-0.04:gh=0.03:bh=0.08,eq=contrast=1.14:saturation=1.22",
    "復古底片": "colorbalance=rs=0.05:gs=0.02:bs=-0.04:rm=0.03:bm=-0.02,eq=contrast=0.96:brightness=0.03:saturation=0.82",
    "高對比黑白": "hue=s=0,eq=contrast=1.22:brightness=-0.02",
    "柔光日系": "eq=contrast=0.92:brightness=0.06:saturation=0.90,colorbalance=rs=-0.02:gs=0.02:bs=0.04",
    "鮮豔社群": "eq=contrast=1.10:saturation=1.30:brightness=0.02",
}
DEFAULT_COLOR_PRESET = "無"

# Approximate CSS filter strings so the browser monitor previews grading immediately with zero ffmpeg wait.
COLOR_PRESET_CSS = {
    "無": "",
    "電影暖陽": "contrast(1.08) saturate(1.12) sepia(0.14)",
    "冷調賽博": "contrast(1.14) saturate(1.22) hue-rotate(12deg)",
    "復古底片": "contrast(0.96) brightness(1.04) saturate(0.82) sepia(0.22)",
    "高對比黑白": "grayscale(1) contrast(1.22) brightness(0.98)",
    "柔光日系": "contrast(0.92) brightness(1.06) saturate(0.90)",
    "鮮豔社群": "contrast(1.10) saturate(1.30) brightness(1.02)",
}

TEXT_FADE_SECONDS = 0.25

DEFAULT_FX = {
    "speed": 1.0,
    "reverse": False,
    "fit": DEFAULT_FIT,
    "hflip": False,
    "color_preset": DEFAULT_COLOR_PRESET,
    "brightness": 0.0,
    "contrast": 1.0,
    "saturation": 1.0,
    "sharpen": 0.0,
    "vignette": False,
    "denoise": False,
    "volume_db": 0.0,
    "mute": False,
    "fade_in": 0.0,
    "fade_out": 0.0,
    "motion": ae.DEFAULT_CAMERA_KEYFRAME,
}

# ---------------------------------------------------------------- engine status


def engine_summary(ffmpeg=None, ffprobe=None, run=subprocess.run):
    """Readable one-line summary of the active FFmpeg backend and capabilities."""
    ff = ffmpeg or dc.find_ffmpeg()
    if not ff:
        return "⚠️ 找不到 FFmpeg（請安裝 FFmpeg 或設定 DRAMA_FFMPEG）"
    caps = dc.ffmpeg_capabilities(ff, run)
    ver_match = re.search(r"ffmpeg version\s+(\S+)", caps["version"])
    ver = ver_match.group(1) if ver_match else f"v{caps['major']}"
    feats = []
    if caps["ffprobe"] or ffprobe:
        feats.append("ffprobe")
    if caps["xfade"]:
        feats.append("xfade 轉場")
    if caps["nvenc"]:
        feats.append("RTX NVENC")
    if caps["sidechain"]:
        feats.append("自動閃避")
    if caps["libass"]:
        feats.append("libass 字幕")
    return f"FFmpeg `{ver}`（{' · '.join(feats) if feats else '基礎模式'}）"


# ---------------------------------------------------------------- codecs


def video_codec_args(quality=DEFAULT_QUALITY, encoder=DEFAULT_ENCODER, ffmpeg=None, run=subprocess.run):
    """Return ffmpeg video encoder arguments for intermediate/final video encoding."""
    crf = EXPORT_QUALITIES.get(quality, 18)
    use_nvenc = "NVENC" in str(encoder)
    if use_nvenc:
        ff = ffmpeg or dc.find_ffmpeg()
        caps = dc.ffmpeg_capabilities(ff, run) if ff else {"nvenc": False}
        if caps.get("nvenc"):
            return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(crf), "-b:v", "0",
                    "-pix_fmt", "yuv420p"]  # fmt: skip
    return ["-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p"]


def export_spec(preset_label=DEFAULT_EXPORT_PRESET):
    spec = EXPORT_PRESETS.get(preset_label) or EXPORT_PRESETS[DEFAULT_EXPORT_PRESET]
    return int(spec["width"]), int(spec["height"]), int(spec["fps"])


def loudness_value(label=DEFAULT_LOUDNESS_LABEL):
    return float(LOUDNESS_TARGETS.get(label, dc.LOUDNESS_TARGET))


# ---------------------------------------------------------------- per-clip FX helpers


def _clamp(value, lo, hi, default):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def normalize_clip_fx(item):
    """Return a clean dict of per-clip FX parameters with safe bounds."""
    src = item or {}
    fit = src.get("fit") if src.get("fit") in FIT_MODES else DEFAULT_FIT
    color = src.get("color_preset") if src.get("color_preset") in COLOR_PRESETS else DEFAULT_COLOR_PRESET
    return {
        "speed": round(_clamp(src.get("speed", 1.0), 0.25, 4.0, 1.0), 2),
        "reverse": bool(src.get("reverse", False)),
        "fit": fit,
        "hflip": bool(src.get("hflip", False)),
        "color_preset": color,
        "brightness": round(_clamp(src.get("brightness", 0.0), -0.5, 0.5, 0.0), 2),
        "contrast": round(_clamp(src.get("contrast", 1.0), 0.5, 2.0, 1.0), 2),
        "saturation": round(_clamp(src.get("saturation", 1.0), 0.0, 2.5, 1.0), 2),
        "sharpen": round(_clamp(src.get("sharpen", 0.0), 0.0, 2.0, 0.0), 2),
        "vignette": bool(src.get("vignette", False)),
        "denoise": bool(src.get("denoise", False)),
        "volume_db": round(_clamp(src.get("volume_db", 0.0), -40.0, 12.0, 0.0), 1),
        "mute": bool(src.get("mute", False)),
        "fade_in": round(_clamp(src.get("fade_in", 0.0), 0.0, 3.0, 0.0), 2),
        "fade_out": round(_clamp(src.get("fade_out", 0.0), 0.0, 3.0, 0.0), 2),
        "motion": src.get("motion") if src.get("motion") in ae.CAMERA_KEYFRAMES else ae.DEFAULT_CAMERA_KEYFRAME,
    }


def has_custom_color(fx):
    return (
        fx["color_preset"] != DEFAULT_COLOR_PRESET
        or abs(fx["brightness"]) > 1e-4
        or abs(fx["contrast"] - 1.0) > 1e-4
        or abs(fx["saturation"] - 1.0) > 1e-4
        or fx["sharpen"] > 1e-4
        or fx["vignette"]
        or fx["denoise"]
    )


def has_custom_fx(item):
    fx = normalize_clip_fx(item)
    return fx != DEFAULT_FX


def css_filter_for_fx(item):
    """CSS filter string approximating a clip's grading for live monitor preview."""
    fx = normalize_clip_fx(item)
    parts = []
    preset_css = COLOR_PRESET_CSS.get(fx["color_preset"], "")
    if preset_css:
        parts.append(preset_css)
    if abs(fx["brightness"]) > 1e-4:
        parts.append(f"brightness({1.0 + fx['brightness']:.2f})")
    if abs(fx["contrast"] - 1.0) > 1e-4:
        parts.append(f"contrast({fx['contrast']:.2f})")
    if abs(fx["saturation"] - 1.0) > 1e-4:
        parts.append(f"saturate({fx['saturation']:.2f})")
    return " ".join(parts)


def atempo_chain(speed):
    """Chain `atempo` filters within [0.5, 2.0] so any speed in [0.25, 4.0] preserves pitch safely."""
    s = _clamp(speed, 0.25, 4.0, 1.0)
    if abs(s - 1.0) < 1e-3:
        return []
    factors = []
    while s < 0.5 - 1e-6:
        factors.append(0.5)
        s /= 0.5
    while s > 2.0 + 1e-6:
        factors.append(2.0)
        s /= 2.0
    if abs(s - 1.0) >= 1e-3:
        factors.append(s)
    return [f"atempo={f:.4f}" for f in factors]


def _grading_filters(fx):
    parts = []
    if fx["denoise"]:
        parts.append("hqdn3d=1.5:1.5:6:6")
    preset = COLOR_PRESETS.get(fx["color_preset"], "")
    if preset:
        parts.append(preset)
    if abs(fx["brightness"]) > 1e-4 or abs(fx["contrast"] - 1.0) > 1e-4 or abs(fx["saturation"] - 1.0) > 1e-4:
        parts.append(f"eq=brightness={fx['brightness']:.2f}:contrast={fx['contrast']:.2f}:saturation={fx['saturation']:.2f}")
    if fx["sharpen"] > 1e-4:
        amt = min(fx["sharpen"], 2.0)
        parts.append(f"unsharp=5:5:{amt:.2f}:5:5:0.0")
    if fx["vignette"]:
        parts.append("vignette=PI/4")
    return parts


def fit_filter_graph(in_label, out_label, fit, width, height):
    """Build filtergraph fragment mapping [in_label] -> [out_label] at exact (width, height)."""
    if fit == "模糊背景留邊":
        return (
            f"[{in_label}]split=2[_bg][_fg];"
            f"[_bg]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height},boxblur=24:2,eq=brightness=-0.12[_bgb];"
            f"[_fg]scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos[_fgc];"
            f"[_bgb][_fgc]overlay=(W-w)/2:(H-h)/2,setsar=1[{out_label}]"
        )
    if fit == "黑邊完整保留":
        return (
            f"[{in_label}]scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1[{out_label}]"
        )
    return (
        f"[{in_label}]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height},setsar=1[{out_label}]"
    )


def pro_video_segment_command(
    ffmpeg, src, out, duration, item, *, width=dc.OUT_W, height=dc.OUT_H, fps=dc.FPS,
    gain_db=0.0, has_audio=True, tag=None, codec_args=None, trim_in=None, trim_span=None,
):
    """Build an FFmpeg command turning one video clip into a normalised segment with FX, color, speed, and audio."""
    fx = normalize_clip_fx(item)
    codec = list(codec_args or dc.VIDEO_CODEC)
    dur = f"{duration:.3f}"
    in_opts = []
    if trim_in is not None and trim_span is not None:
        in_opts = ["-ss", f"{trim_in:.3f}", "-t", f"{trim_span:.3f}"]

    # Pre-fit transforms (reverse, speed PTS, fps, flip)
    pre = []
    if fx["reverse"]:
        pre.append("reverse")
    if abs(fx["speed"] - 1.0) >= 1e-3:
        pre.append(f"setpts={1.0 / fx['speed']:.5f}*PTS")
    pre.append(f"fps={fps}")
    if fx["hflip"]:
        pre.append("hflip")

    # Post-fit color/FX/pad/trim
    post = _grading_filters(fx)
    motion_vf = ae.video_motion_filter(fx["motion"], duration, width, height, fps)
    if motion_vf:
        post.append(motion_vf)
    post += [f"tpad=stop_mode=clone:stop_duration={dur}", f"trim=duration={dur}", "setpts=PTS-STARTPTS"]
    if tag:
        post.append(tag)
    post.append("format=yuv420p")

    pre_str = ",".join(pre)
    post_str = ",".join(post)
    v_graph = f"[0:v]{pre_str}[_pre];" + fit_filter_graph("_pre", "_fit", fx["fit"], width, height) + f";[_fit]{post_str}[v]"

    if has_audio and not fx["mute"]:
        af = ["aresample=48000", "aformat=channel_layouts=stereo"]
        if fx["reverse"]:
            af.append("areverse")
        af += atempo_chain(fx["speed"])
        total_gain = float(gain_db or 0.0) + fx["volume_db"]
        if abs(total_gain) > 1e-3:
            af.append(f"volume={total_gain:.2f}dB")
        if fx["fade_in"] > 0:
            af.append(f"afade=t=in:st=0:d={min(fx['fade_in'], duration):.3f}")
        if fx["fade_out"] > 0:
            fd = min(fx["fade_out"], duration)
            af.append(f"afade=t=out:st={max(duration - fd, 0.0):.3f}:d={fd:.3f}")
        af += ["apad", f"atrim=0:{dur}", "asetpts=PTS-STARTPTS"]
        a_inputs = []
        a_graph = f"[0:a]{','.join(af)}[a]"
    else:
        a_inputs = ["-f", "lavfi", "-t", dur, "-i", "anullsrc=r=48000:cl=stereo"]
        a_graph = f"[1:a]aresample=48000,atrim=0:{dur}[a]"

    return [
        ffmpeg, *dc.QUIET, *in_opts, "-i", src, *a_inputs,
        "-filter_complex", f"{v_graph};{a_graph}",
        "-map", "[v]", "-map", "[a]", "-t", dur, "-r", str(fps),
        *codec, *dc.SEGMENT_AUDIO_CODEC, out,
    ]


def pro_still_segment_command(
    ffmpeg, src, out, duration, item, *, width=dc.OUT_W, height=dc.OUT_H, fps=dc.FPS,
    camera="push_in", tag=None, codec_args=None,
):
    """Turn an image clip into a normalised segment with Ken Burns move, fit mode, and color grading."""
    fx = normalize_clip_fx(item)
    codec = list(codec_args or dc.VIDEO_CODEC)
    dur = f"{duration:.3f}"
    cam_map = {
        "慢速推近（Zoom In）": "push_in",
        "慢速拉遠（Zoom Out）": "pull_out",
        "左搖鏡（Pan Left）": "pan_left",
        "右搖鏡（Pan Right）": "pan_right",
    }
    camera = cam_map.get(fx["motion"], camera)
    frames = max(int(round(duration * fps)), 1)
    z, x, y = dc.camera_expressions(camera, frames)
    work_h = max(height * 2, 2160)
    pre_move = [
        f"scale=-2:{work_h}:flags=lanczos",
        f"zoompan=z='{z}':x='{x}':y='{y}':d=1:s={width}x{height}:fps={fps}",
    ]
    if fx["hflip"]:
        pre_move.append("hflip")
    post = _grading_filters(fx)
    if tag:
        post.append(tag)
    post.append("format=yuv420p")
    v_graph = f"[0:v]{','.join(pre_move)},{','.join(post)}[v]"
    a_graph = f"[1:a]aresample=48000,atrim=0:{dur}[a]"
    return [
        ffmpeg, *dc.QUIET, "-loop", "1", "-framerate", str(fps), "-t", dur, "-i", src,
        "-f", "lavfi", "-t", dur, "-i", "anullsrc=r=48000:cl=stereo",
        "-filter_complex", f"{v_graph};{a_graph}",
        "-map", "[v]", "-map", "[a]", "-t", dur, "-r", str(fps),
        *codec, *dc.SEGMENT_AUDIO_CODEC, out,
    ]


def sized_card_command(
    ffmpeg, out, duration, blocks, font, background=None, *,
    width=dc.OUT_W, height=dc.OUT_H, fps=dc.FPS, tag=None, codec_args=None,
):
    """Build a title/end card scaled to any target resolution (9:16, 16:9, 1:1)."""
    if not font:
        raise ValueError("a card needs a font")
    codec = list(codec_args or dc.VIDEO_CODEC)
    dur = f"{duration:.3f}"
    scale_factor = min(width / dc.OUT_W, height / dc.OUT_H)
    if background:
        picture_in = ["-loop", "1", "-framerate", str(fps), "-t", dur, "-i", background]
        vchain = (f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
                  f"crop={width}:{height},boxblur=28:2,eq=brightness=-0.32")
    else:
        picture_in = ["-f", "lavfi", "-t", dur, "-i", f"color=c={dc.CARD_BACKGROUND}:s={width}x{height}:r={fps}"]
        vchain = "setsar=1"

    filtered_blocks = [(name, files) for name, files in blocks if files]
    sizes = [max(24, int(round(dc.CARD_BLOCKS[name][0] * scale_factor))) for name, _ in filtered_blocks]
    gap = int(round(dc.CARD_BLOCK_GAP * scale_factor))
    line_gap = int(round(dc.LINE_GAP * scale_factor))
    heights = [len(files) * sz + max(len(files) - 1, 0) * line_gap for (_, files), sz in zip(filtered_blocks, sizes)]
    total_h = sum(heights) + gap * max(len(filtered_blocks) - 1, 0)
    band_top = int(height * 0.12)
    band_bottom = int(height * 0.78) if height > width else int(height * 0.90)
    top = band_top + max((band_bottom - band_top - total_h) // 2, 0)

    draws = []
    for (name, files), sz, blk_h in zip(filtered_blocks, sizes, heights):
        color = dc.CARD_BLOCKS[name][1]
        for i, line_file in enumerate(files):
            y = top + i * (sz + line_gap)
            draws.append(
                f"drawtext=fontfile='{dc.filter_path(font)}':textfile='{dc.filter_path(line_file)}'"
                f":fontsize={sz}:fontcolor={color}:borderw=3:bordercolor=black@0.85"
                f":x=(w-text_w)/2:y={y}"
            )
        top += blk_h + gap
    if draws:
        vchain += "," + ",".join(draws)
    if tag:
        vchain += f",{tag}"
    v_graph = f"[0:v]{vchain},format=yuv420p[v]"
    a_graph = f"[1:a]aresample=48000,atrim=0:{dur}[a]"
    return [
        ffmpeg, *dc.QUIET, *picture_in,
        "-f", "lavfi", "-t", dur, "-i", "anullsrc=r=48000:cl=stereo",
        "-filter_complex", f"{v_graph};{a_graph}",
        "-map", "[v]", "-map", "[a]", "-t", dur, "-r", str(fps),
        *codec, *dc.SEGMENT_AUDIO_CODEC, out,
    ]


# ---------------------------------------------------------------- FFmpeg 5–9 native xfade + acrossfade


def xfade_commands(ffmpeg, segments, seconds, out, labels, overlaps, *, fps=dc.FPS, codec_args=None):
    """Join N segments using native FFmpeg `xfade` and `acrossfade` (one single pass!)."""
    if len(segments) < 2:
        raise ValueError("xfade_commands needs at least two segments")
    if len(overlaps) != len(segments) - 1 or len(labels) != len(segments) - 1:
        raise ValueError("one transition label and overlap per boundary")
    codec = list(codec_args or dc.VIDEO_CODEC)

    inputs = []
    graph = []
    for i, seg in enumerate(segments):
        inputs += ["-i", seg]
        graph.append(f"[{i}:v]settb=AVTB,fps={fps},format=yuv420p[sv{i}]")
        graph.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo[sa{i}]")

    cur_v, cur_a = "sv0", "sa0"
    running = float(seconds[0])
    for i in range(1, len(segments)):
        d = float(overlaps[i - 1])
        if d <= 0 or d >= min(running, float(seconds[i])):
            raise ValueError(f"overlap {d}s is invalid for segment lengths {running:.2f}s / {seconds[i]:.2f}s")
        info = XFADE_MAP.get(labels[i - 1])
        xname = info[0] if info else "fade"
        offset = max(0.0, running - d)
        nxt_v, nxt_a = f"xv{i}", f"xa{i}"
        graph.append(f"[{cur_v}][sv{i}]xfade=transition={xname}:duration={d:.3f}:offset={offset:.3f}[{nxt_v}]")
        graph.append(f"[{cur_a}][sa{i}]acrossfade=d={d:.3f}:c1=tri:c2=tri[{nxt_a}]")
        cur_v, cur_a = nxt_v, nxt_a
        running = offset + float(seconds[i])

    graph.append(f"[{cur_v}]format=yuv420p[vout]")
    return [
        ffmpeg, *dc.QUIET, *inputs,
        "-filter_complex", ";".join(graph),
        "-map", "[vout]", "-map", f"[{cur_a}]",
        "-r", str(fps), *codec, *dc.SEGMENT_AUDIO_CODEC, out,
    ]


# ---------------------------------------------------------------- music auto-ducking (sidechaincompress)


def music_duck_command(ffmpeg, body, music, out, seconds, gain_db, fade=1.5):
    """Mix background music under speech/SFX using sidechaincompress so BGM ducks automatically during sound."""
    fade_start = max(seconds - fade, 0.0)
    graph = (
        f"[0:a]asplit=2[voice][sc];"
        f"[1:a]aresample=48000,aformat=channel_layouts=stereo,volume={gain_db:.2f}dB,"
        f"atrim=0:{seconds:.3f},afade=t=out:st={fade_start:.3f}:d={fade:.3f}[mraw];"
        f"[mraw][sc]sidechaincompress=threshold=0.02:ratio=6:attack=80:release=450:makeup=1[m];"
        f"[voice][m]amix=inputs=2:duration=first:normalize=0,aresample=48000[a]"
    )
    return [
        ffmpeg, *dc.QUIET, "-i", body, "-stream_loop", "-1", "-i", music,
        "-filter_complex", graph,
        "-map", "0:v", "-map", "[a]", "-c:v", "copy", *dc.SEGMENT_AUDIO_CODEC,
        "-t", f"{seconds:.3f}", out,
    ]


# ---------------------------------------------------------------- audio waveform peaks for timeline UI

_WAVE_CACHE = {}


def audio_waveform_peaks(path, bars=64, ffmpeg=None, run=subprocess.run):
    """Return a list of normalized RMS/peak floats in [0.05, 1.0] sampled evenly across `path` (cached)."""
    try:
        key = (os.path.abspath(path), os.path.getmtime(path), int(bars))
    except OSError:
        return []
    if key in _WAVE_CACHE:
        return _WAVE_CACHE[key]
    ff = ffmpeg or dc.find_ffmpeg()
    if not ff:
        return []
    try:
        done = run(
            [ff, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "4000", "-f", "s16le", "-"],
            capture_output=True,
        )
        raw = done.stdout or b""
        if done.returncode != 0 or len(raw) < 4:
            _WAVE_CACHE[key] = []
            return []
        count = len(raw) // 2
        samples = struct.unpack(f"<{count}h", raw[: count * 2])
        bars = max(8, int(bars))
        step = max(1, count // bars)
        peaks = []
        for i in range(bars):
            chunk = samples[i * step : (i + 1) * step]
            if not chunk:
                peaks.append(0.05)
                continue
            mx = max(abs(v) for v in chunk) / 32768.0
            peaks.append(mx)
        top = max(peaks) or 1.0
        norm = [round(max(0.06, min(1.0, p / top)), 2) for p in peaks]
        _WAVE_CACHE[key] = norm
        return norm
    except Exception:
        return []


def waveform_svg(peaks, color="rgba(255,255,255,0.65)"):
    """Compact inline SVG waveform overlay for a timeline audio block."""
    if not peaks:
        return ""
    n = len(peaks)
    bars = []
    w = 100.0 / n
    for i, p in enumerate(peaks):
        h = max(8.0, p * 92.0)
        y = (100.0 - h) / 2.0
        bars.append(f'<rect x="{i * w:.2f}" y="{y:.1f}" width="{max(0.4, w * 0.68):.2f}" height="{h:.1f}" rx="0.4"/>')
    return (
        '<svg class="dk-wf" viewBox="0 0 100 100" preserveAspectRatio="none" '
        f'fill="{color}" aria-hidden="true">{"".join(bars)}</svg>'
    )


# ---------------------------------------------------------------- SRT subtitle import

_SRT_TIME = re.compile(r"(\d+):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d+):(\d{2}):(\d{2})[,.](\d{3})")
_HTML_TAG = re.compile(r"<[^>]+>")


def _ts_seconds(h, m, s, ms):
    return round(int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0, 3)


def parse_srt(content, position="下方", size="中"):
    """Parse SRT subtitle text into Director Desk text-track entries."""
    raw = (content or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        raise gc.UsageError("SRT 字幕內容是空的")
    blocks = re.split(r"\n{2,}", raw)
    entries = []
    for blk in blocks:
        lines = [ln.strip() for ln in blk.split("\n") if ln.strip()]
        if len(lines) < 2:
            continue
        match = None
        idx = 0
        for i, ln in enumerate(lines[:2]):
            match = _SRT_TIME.search(ln)
            if match:
                idx = i
                break
        if not match:
            continue
        start = _ts_seconds(*match.groups()[:4])
        end = _ts_seconds(*match.groups()[4:])
        text = " ".join(_HTML_TAG.sub("", ln).strip() for ln in lines[idx + 1 :])
        text = " ".join(text.split())
        if text and end > start:
            entries.append({"text": text, "start": start, "end": end, "position": position, "size": size})
    if not entries:
        raise gc.UsageError("讀不到有效的 SRT 時間軸字幕（格式應為 00:00:00,000 --> 00:00:02,000）")
    return entries


# ---------------------------------------------------------------- frame snapshot


def extract_frame_png(path, at_seconds, out_path, ffmpeg=None, run=subprocess.run):
    """Export a single full-resolution PNG frame from `path` at `at_seconds`."""
    if not os.path.isfile(path):
        raise gc.UsageError(f"找不到影片檔：{path}")
    ff = ffmpeg or dc.find_ffmpeg()
    if not ff:
        raise gc.UsageError("找不到 ffmpeg")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cmd = [ff, *dc.QUIET, "-ss", f"{max(0.0, float(at_seconds)):.3f}", "-i", path, "-frames:v", "1", out_path]
    done = run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode != 0 or not os.path.isfile(out_path):
        raise gc.UsageError(f"擷取影格失敗：{(done.stderr or '').strip()[-240:]}")
    return out_path


# ---------------------------------------------------------------- project save / load (.desk.json)


def serialize_project(timeline, tracks, settings):
    """Pack a Director Desk editing session into a JSON-serializable dict."""
    return {
        "schema": "ai_image_lab.director_desk.v2",
        "timeline": [dict(x) for x in timeline or []],
        "tracks": {k: [dict(e) for e in v] for k, v in (tracks or {"texts": [], "overlays": [], "sfx": []}).items()},
        "settings": dict(settings or {}),
    }


def save_project(path, timeline, tracks, settings):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(serialize_project(timeline, tracks, settings), f, ensure_ascii=False, indent=2)
    return path


def load_project(path):
    if not os.path.isfile(path):
        raise gc.UsageError(f"找不到專案檔：{path}")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        raise gc.UsageError(f"讀不到專案檔（{exc}）") from None
    if not isinstance(data, dict) or "timeline" not in data:
        raise gc.UsageError("專案檔格式不正確（缺少 timeline）")
    tracks = data.get("tracks") or {}
    return {
        "timeline": list(data.get("timeline") or []),
        "tracks": {
            "texts": list(tracks.get("texts") or []),
            "overlays": list(tracks.get("overlays") or []),
            "sfx": list(tracks.get("sfx") or []),
        },
        "settings": dict(data.get("settings") or {}),
    }
