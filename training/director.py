"""The director's desk of the GUI's picture/video tab: join local H3 clips into one 9:16 cut with ffmpeg.

Order, a transition into each clip (hard cut or a short dissolve), an optional title card and end card, optional
background music and ambience bed, every clip levelled to the same voice loudness and the whole cut finished at
-14 LUFS. It only puts together ffmpeg commands that the promo cut (activity_promo.compose) already uses and tests:
shot_command (fill to 1080x1920, PCM segment), dissolve_commands (the bundled ffmpeg 4.2 has no xfade), card_command
(drawtext on a blurred frame, Microsoft JhengHei), bed_command, loudness_command / loudness_filter / finish_command.

The one new piece is the music mix: drama_compose.bgm_command uses `amix ... normalize=0`, an option the bundled
ffmpeg 4.2.2 does not have, so music_command uses the same amix + volume=2 pattern as bed_command.
"""

import datetime
import glob
import json
import os
import re
import shutil
import subprocess

import activity_promo as ap
import ae_motion as ae
import concept_cut as cc
import director_pro as dp
import drama_compose as dc
import generate_character as gc
import output_dir as od  # the output folder is a setting now, read when it is needed

CUT = "硬切"
TRANSITIONS = {
    CUT: ap.CUT_SECONDS,
    **{label: spec[1] for label, spec in dp.XFADE_MAP.items() if spec is not None},
}
DEFAULT_TRANSITION = CUT
END_TRANSITION = 0.25  # into the end card: the card's background is the last clip's own last frame
MUSIC_BELOW_DB = 18.0  # music sits this far under the voice reference (-23 LUFS)
MUSIC_FADE_SECONDS = 1.5
_LINE = re.compile(r"<d>\[Chinese\]\s*(.*?)</d>", re.S)


# ---------------------------------------------------------------- the clips on disk


def list_clips(directory=None):
    """Every local H3 clip, newest first: path, file name, seconds (from its record), the spoken line(s)."""
    directory = directory or od.clips_dir()
    rows = []
    for path in glob.glob(os.path.join(directory, "*.mp4")):
        meta = {}
        record = os.path.splitext(path)[0] + ".json"
        if os.path.isfile(record):
            try:
                with open(record, encoding="utf-8") as f:
                    meta = json.load(f)
            except (OSError, ValueError):
                meta = {}
        frames = meta.get("frames")
        text = meta.get("description_used") or meta.get("prompt") or ""
        rows.append(
            {
                "path": path,
                "name": os.path.basename(path),
                "seconds": round(frames / dc.FPS, 2) if frames else None,
                "line": " / ".join(m.strip() for m in _LINE.findall(text)),
                "mtime": os.path.getmtime(path),
            }
        )
    return sorted(rows, key=lambda r: r["mtime"], reverse=True)


def transition_seconds(label):
    if label not in TRANSITIONS:
        raise gc.UsageError(f"沒有這種轉場：{label}（可用：{'、'.join(TRANSITIONS)}）")
    return TRANSITIONS[label]


# ---------------------------------------------------------------- commands


def music_command(ffmpeg, body, music, out, seconds, gain_db, fade=MUSIC_FADE_SECONDS):
    """The cut's sound with `music` under it at a fixed gain, looped to length and faded out at the end; the picture is
    copied. 4.2-safe: amix halves each of its two inputs and has no `normalize` option, so volume=2 restores the cut's
    own sound exactly (as in activity_promo.bed_command)."""
    fade_start = max(seconds - fade, 0.0)
    graph = (
        f"[1:a]aresample=48000,aformat=channel_layouts=stereo,volume={gain_db:.2f}dB,atrim=0:{seconds:.3f},"
        f"afade=t=out:st={fade_start:.3f}:d={fade:.3f}[m];"
        f"[0:a][m]amix=inputs=2:duration=first,volume=2,aresample=48000[a]"
    )
    return [ffmpeg, *dc.QUIET, "-i", body, "-stream_loop", "-1", "-i", music, "-filter_complex", graph,
            "-map", "0:v", "-map", "[a]", "-c:v", "copy", *dc.SEGMENT_AUDIO_CODEC, "-t", f"{seconds:.3f}", out]  # fmt: skip


def music_gain_db(measured, below_db=MUSIC_BELOW_DB):
    """Fixed gain that puts the music `below_db` under the voice reference; 0 dB shift from -below_db when unmeasurable."""
    target = dc.VOICE_REFERENCE - below_db
    if measured is None or measured < dc.SILENT_BELOW:
        return -below_db
    return target - measured


def card_command(ffmpeg, out, seconds, blocks, font, background, tag=None):
    cmd = dc.card_command(ffmpeg, out=out, duration=seconds, blocks=blocks, font=font, background=background)
    if tag:
        i = cmd.index("-filter_complex") + 1
        tagged = cmd[i].replace(",format=yuv420p[v]", f",{tag},format=yuv420p[v]")
        if tagged == cmd[i]:
            raise RuntimeError("card_command's graph changed; the AI tag could not be added")
        cmd[i] = tagged
    return cmd


def _card_blocks(work, name, lines):
    """(block name, line files) for up to two lines: the first large, the second smaller."""
    blocks = []
    for key, text in zip(("phrase", "note"), lines):
        text = (text or "").strip()
        if text:
            size = dc.CARD_BLOCKS[key]
            blocks.append((key, ap._lines(work, f"{name}_{key}", text, size[2], size[3])))
    return blocks


# ---------------------------------------------------------------- media: generated clips, imported files

VIDEO_EXT = (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")
AUDIO_EXT = (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac")
IMAGE_SECONDS = 3.0


def media_kind(path):
    ext = os.path.splitext(str(path))[1].lower()
    return "video" if ext in VIDEO_EXT else "image" if ext in IMAGE_EXT else "audio" if ext in AUDIO_EXT else None


CLIP_SECONDS = 5.17  # a 5 s H3 clip, used while a video's own length is unknown
MIN_PIECE_SECONDS = 0.5  # the shortest piece a trim or a split may leave


def as_item(clip):
    """A main-track entry: a path, or {"path", "kind"?, "seconds"?, "trim_in"?, "trim_out"?}. Images need a length
    (default IMAGE_SECONDS); a video may use only trim_in..trim_out seconds of itself (default: all of it)."""
    item = {"path": clip} if isinstance(clip, str) else dict(clip)
    item.setdefault("kind", media_kind(item["path"]))
    if item["kind"] not in ("video", "image"):
        raise gc.UsageError(f"主影片軌只放影片或圖片：{os.path.basename(str(item['path']))}")
    if item["kind"] == "image":
        item["seconds"] = float(item.get("seconds") or IMAGE_SECONDS)
        if not 0.5 <= item["seconds"] <= 30:
            raise gc.UsageError("圖片片段的秒數要在 0.5～30 秒")
    else:
        try:
            tin = float(item.get("trim_in") or 0)
            tout = None if item.get("trim_out") is None else float(item["trim_out"])
        except (TypeError, ValueError):
            raise gc.UsageError("片段的入點／出點要是數字") from None
        if tin < 0 or (tout is not None and tout - tin < MIN_PIECE_SECONDS):
            raise gc.UsageError(f"片段的入點不能是負的，出點要比入點晚至少 {MIN_PIECE_SECONDS} 秒（{tin:g}～{tout}）")
    return item


def source_seconds(item, clip_seconds=None):
    """The whole length of a main-track video: measured when it was added, else looked up by name, else CLIP_SECONDS."""
    return float(item.get("source_seconds") or (clip_seconds or {}).get(item.get("name")) or CLIP_SECONDS)


def item_span(item, clip_seconds=None):
    """(in, out): the part of a video the cut uses, clamped into the video's own length."""
    whole = source_seconds(item, clip_seconds)
    tin = min(max(float(item.get("trim_in") or 0), 0.0), max(whole - MIN_PIECE_SECONDS, 0.0))
    tout = item.get("trim_out")
    tout = whole if tout is None else min(max(float(tout), tin + MIN_PIECE_SECONDS), whole)
    return round(tin, 3), round(tout, 3)


def item_seconds(item, clip_seconds=None):
    """How long a main-track entry lasts on the timeline: an image its own seconds, a video its trimmed span divided by speed."""
    if item.get("kind") == "image":
        return float(item.get("seconds") or IMAGE_SECONDS)
    tin, tout = item_span(item, clip_seconds)
    speed = dp.normalize_clip_fx(item)["speed"]
    return round((tout - tin) / speed, 3)


def _unique(directory, name):
    stem, ext = os.path.splitext(name)
    candidate, n = name, 2
    while os.path.exists(os.path.join(directory, candidate)):
        candidate, n = f"{stem}_{n}{ext}", n + 1
    return os.path.join(directory, candidate)


def import_media(paths, directory=None):
    """Copy video / image / audio files into the desk's import folder (so the GUI can show them). A folder imports the
    supported files directly inside it. Returns {"imported": [...], "skipped": [...]}."""
    directory = directory or od.imports_dir()
    files = []
    for p in paths or []:
        p = str(p).strip().strip('"')
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if os.path.isfile(os.path.join(p, f)))
        elif p:
            files.append(p)
    os.makedirs(directory, exist_ok=True)
    imported, skipped = [], []
    for f in files:
        if not os.path.isfile(f) or not media_kind(f):
            skipped.append(os.path.basename(f))
            continue
        dest = _unique(directory, os.path.basename(f))
        shutil.copy2(f, dest)
        imported.append(dest)
    if not imported:
        raise gc.UsageError("沒有可以匯入的檔案（支援影片 " + " ".join(VIDEO_EXT) + "、圖片 " + " ".join(IMAGE_EXT)
                            + "、音訊 " + " ".join(AUDIO_EXT) + "）")  # fmt: skip
    return {"imported": imported, "skipped": skipped}


_LENGTHS = {}  # (path, mtime) -> seconds; one ffmpeg call per file, not one per screen refresh


def video_seconds(path, ffmpeg=None, run=subprocess.run):
    """A video's length from ffprobe JSON (or ffmpeg's stderr fallback), cached by (path, mtime)."""
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        return None
    if key not in _LENGTHS:
        ffmpeg = ffmpeg or dc.find_ffmpeg()
        ffp = False if ffmpeg == "ffmpeg" else dc.find_ffprobe(ffmpeg=ffmpeg)
        info = dc.probe_media(path, ffprobe=ffp, ffmpeg=ffmpeg, run=run) if ffmpeg else {}
        _LENGTHS[key] = info.get("duration")
    return _LENGTHS[key]


def fill_seconds(rows, ffmpeg=None, run=subprocess.run):
    """Measure the length of the videos in `rows` that have none yet (cached per file, see video_seconds)."""
    for r in rows:
        if r["kind"] == "video" and not r["seconds"]:
            r["seconds"] = video_seconds(r["path"], ffmpeg, run)
    return rows


def list_media(clips_dir=None, imports_dir=None, ffmpeg=None, run=subprocess.run, measure=True):
    """Pictures for the main track: the generated H3 clips plus imported videos and images, newest first. With
    measure=False the lengths of imported videos are not read (one ffmpeg call each the first time): a caller that only
    shows one page measures that page with fill_seconds."""
    imports_dir = imports_dir or od.imports_dir()
    rows = [dict(r, kind="video", source="生成") for r in list_clips(clips_dir)]
    if os.path.isdir(imports_dir):
        for f in os.listdir(imports_dir):
            path = os.path.join(imports_dir, f)
            kind = media_kind(path)
            if kind in ("video", "image"):
                rows.append({"path": path, "name": f, "seconds": None, "line": "", "kind": kind, "source": "匯入",
                             "mtime": os.path.getmtime(path)})  # fmt: skip
    if measure:
        fill_seconds(rows, ffmpeg, run)
    return sorted(rows, key=lambda r: r["mtime"], reverse=True)


def list_audio(imports_dir=None):
    imports_dir = imports_dir or od.imports_dir()
    if not os.path.isdir(imports_dir):
        return []
    return sorted((os.path.join(imports_dir, f) for f in os.listdir(imports_dir) if media_kind(f) == "audio"),
                  key=os.path.getmtime, reverse=True)  # fmt: skip


# ---------------------------------------------------------------- the extra tracks: text, picture overlays, sound effects

TEXT_POSITIONS = {"上方": 230, "中間": 860, "下方": 1300}  # top of the block; kept above y=1440 (feed UI)
TEXT_SIZES = {"小": (48, 18), "中": (64, 14), "大": (88, 10)}  # font size, CJK characters per line
OVERLAY_POSITIONS = {
    "左上": ("40", "200"),
    "右上": ("W-w-40", "200"),
    "中間": ("(W-w)/2", "(H-h)/2"),
    "左下": ("40", "H-h-520"),
    "右下": ("W-w-40", "H-h-520"),
}


def _span(entry, what):
    try:
        start, end = float(entry.get("start", 0)), float(entry.get("end", 0))
    except (TypeError, ValueError):
        raise gc.UsageError(f"{what}的開始／結束秒數要是數字") from None
    if start < 0 or end <= start:
        raise gc.UsageError(f"{what}的結束秒數要大於開始秒數（{start:g}～{end:g}）")
    return start, end


def check_tracks(texts=(), overlays=(), sfx=()):
    """Validate and normalise the three extra tracks; raises gc.UsageError naming the bad entry."""
    out_t, out_o, out_s = [], [], []
    for n, t in enumerate(texts or [], 1):
        text = str(t.get("text", "")).strip()
        if not text:
            raise gc.UsageError(f"文字軌第 {n} 段是空的")
        start, end = _span(t, f"文字軌第 {n} 段")
        position, size = t.get("position", "上方"), t.get("size", "中")
        if position not in TEXT_POSITIONS or size not in TEXT_SIZES:
            raise gc.UsageError(f"文字軌第 {n} 段的位置或大小不對")
        entry = {"text": text, "start": start, "end": end, "position": position, "size": size}
        if t.get("anim") and t["anim"] != "無":
            if t["anim"] not in ae.TEXT_ANIMATIONS:
                raise gc.UsageError(f"文字軌第 {n} 段的動畫不對：{t['anim']}")
            entry["anim"] = t["anim"]
        if t.get("style") and t["style"] != ae.DEFAULT_TEXT_STYLE:
            if t["style"] not in ae.TEXT_STYLE_PRESETS:
                raise gc.UsageError(f"文字軌第 {n} 段的文字樣式不對：{t['style']}")
            entry["style"] = t["style"]
        out_t.append(entry)
    for n, o in enumerate(overlays or [], 1):
        path = str(o.get("path", ""))
        if media_kind(path) != "image" or not os.path.isfile(path):
            raise gc.UsageError(f"疊圖軌第 {n} 張要是存在的圖片檔：{os.path.basename(path)}")
        start, end = _span(o, f"疊圖軌第 {n} 張")
        position = o.get("position", "右上")
        scale = float(o.get("scale", 25))
        if position not in OVERLAY_POSITIONS or not 5 <= scale <= 100:
            raise gc.UsageError(f"疊圖軌第 {n} 張的位置或大小（5～100%）不對")
        entry = {"path": path, "start": start, "end": end, "position": position, "scale": scale}
        if o.get("anim") and o["anim"] != "無":
            if o["anim"] not in ae.OVERLAY_ANIMATIONS:
                raise gc.UsageError(f"疊圖軌第 {n} 張的動畫不對：{o['anim']}")
            entry["anim"] = o["anim"]
        out_o.append(entry)
    for n, a in enumerate(sfx or [], 1):
        path = str(a.get("path", ""))
        if media_kind(path) != "audio" or not os.path.isfile(path):
            raise gc.UsageError(f"音效軌第 {n} 段要是存在的音訊檔：{os.path.basename(path)}")
        start = float(a.get("start", 0))
        volume = float(a.get("volume_db", 0))
        if start < 0 or not -40 <= volume <= 12:
            raise gc.UsageError(f"音效軌第 {n} 段的開始秒數不能是負的、音量要在 -40～+12 dB")
        out_s.append({"path": path, "start": start, "volume_db": volume})
    return out_t, out_o, out_s


def layers_command(ffmpeg, body, out, texts, overlays, work, font, *, width=dc.OUT_W, height=dc.OUT_H, fps=dc.FPS,
                   codec_args=None):
    """The joined cut with the picture overlays and the text track drawn on top, each only between its start and end;
    the sound is copied. Scales positions cleanly to 9:16, 16:9, or 1:1 canvases."""
    codec = list(codec_args or dc.VIDEO_CODEC)
    scale_y = height / dc.OUT_H
    scale_font = min(width / dc.OUT_W, height / dc.OUT_H)
    if height <= width:  # landscape / square: keep safe margins inside shorter canvas
        pos_y = {"上方": int(height * 0.08), "中間": int(height * 0.44), "下方": int(height * 0.78)}
        ov_pos = {
            "左上": ("40", "40"),
            "右上": ("W-w-40", "40"),
            "中間": ("(W-w)/2", "(H-h)/2"),
            "左下": ("40", "H-h-60"),
            "右下": ("W-w-40", "H-h-60"),
        }
    else:
        pos_y = {k: int(round(v * scale_y)) for k, v in TEXT_POSITIONS.items()}
        ov_pos = OVERLAY_POSITIONS

    inputs, graph, cur = ["-i", body], [], "0:v"
    for i, o in enumerate(overlays):
        inputs += ["-loop", "1", "-i", o["path"]]
        x, y = ov_pos[o["position"]]
        ov_w = int(width * o["scale"] / 100) // 2 * 2
        anim = o.get("anim", "無")
        if anim and anim != "無":
            graph.append(ae.overlay_filter_fragment(
                cur, i + 1, f"v{i}", f"ov{i}", x, y, o["start"], o["end"], ov_w,
                anim=anim, canvas_w=width, canvas_h=height,
            ))
        else:
            graph.append(f"[{i + 1}:v]scale={ov_w}:-2,format=rgba[ov{i}]")
            graph.append(
                f"[{cur}][ov{i}]overlay=x={x}:y={y}:shortest=1:enable='between(t,{o['start']:.3f},{o['end']:.3f})'[v{i}]"
            )
        cur = f"v{i}"
    drawn = []
    for i, t in enumerate(texts):
        size, per_line = TEXT_SIZES[t["size"]]
        scaled_size = max(24, int(round(size * scale_font)))
        scaled_per_line = max(per_line, int(round(per_line * (width / dc.OUT_W))))
        raw_lines = dc.wrap_lines(t["text"], scaled_per_line, scaled_per_line * 2)
        lines = ap._lines(work, f"text_{i}", t["text"], scaled_per_line, scaled_per_line * 2)
        anim = t.get("anim", "無")
        style = t.get("style", ae.DEFAULT_TEXT_STYLE)
        if (anim and anim != "無") or (style and style != ae.DEFAULT_TEXT_STYLE):
            def _write_slice(li, si, txt, _i=i):
                path = os.path.join(work, f"text_{_i}_l{li}_s{si}.txt")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(txt)
                return path

            drawn += ae.text_drawtext_filters(
                lines, font, scaled_size, pos_y[t["position"]], t["start"], t["end"],
                anim=anim, style=style, line_gap=int(round(dc.LINE_GAP * scale_font)),
                font_scale=scale_font, write_text_file=_write_slice, raw_lines=raw_lines,
            )
        else:
            block = dc._block(lines, font, scaled_size, "white", pos_y[t["position"]])
            drawn += ap._when(block, f"between(t,{t['start']:.3f},{t['end']:.3f})")
    chain = ",".join([*drawn, "format=yuv420p"])
    graph.append(f"[{cur}]{chain}[v]")
    return [ffmpeg, *dc.QUIET, *inputs, "-filter_complex", ";".join(graph), "-map", "[v]", "-map", "0:a",
            "-r", str(fps), *codec, "-c:a", "copy", out]  # fmt: skip


def sfx_command(ffmpeg, body, out, sfx, seconds):
    """The cut's sound with each sound effect delayed to its start and set to its volume; the picture is copied.
    amix scales every input by 1/n and this ffmpeg has no `normalize`, so volume=n restores the cut's own sound."""
    inputs, graph, labels = ["-i", body], [], ["[0:a]"]
    for i, a in enumerate(sfx):
        inputs += ["-i", a["path"]]
        ms = int(round(a["start"] * 1000))
        graph.append(f"[{i + 1}:a]aresample=48000,aformat=channel_layouts=stereo,volume={a['volume_db']:.2f}dB,"
                     f"adelay={ms}|{ms}[s{i}]")  # fmt: skip
        labels.append(f"[s{i}]")
    n = len(labels)
    graph.append(f"{''.join(labels)}amix=inputs={n}:duration=first,volume={n},aresample=48000[a]")
    return [ffmpeg, *dc.QUIET, *inputs, "-filter_complex", ";".join(graph), "-map", "0:v", "-map", "[a]",
            "-c:v", "copy", *dc.SEGMENT_AUDIO_CODEC, "-t", f"{seconds:.3f}", out]  # fmt: skip


def _probe(ffmpeg, path, run=subprocess.run):
    """ffmpeg's own description of the file (there is no ffprobe next to the bundled ffmpeg)."""
    done = run([ffmpeg, "-hide_banner", "-i", path], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return done.stderr or ""


def _seek(cmd, path, start, length):
    """`cmd` reading only start..start+length seconds of `path` (input options go right before its -i)."""
    i = next(n for n in range(len(cmd) - 1) if cmd[n] == "-i" and cmd[n + 1] == path)
    return [*cmd[:i], "-ss", f"{start:.3f}", "-t", f"{length:.3f}", *cmd[i:]]


def _tagged(cmd, tag):
    if not tag:
        return cmd
    i = cmd.index("-filter_complex") + 1
    cmd[i] = cmd[i].replace(",format=yuv420p[v]", f",{tag},format=yuv420p[v]", 1)
    return cmd


# ---------------------------------------------------------------- templates

TEMPLATES = {
    "社群短影音（快節奏、硬切）": {
        "description": "15～25 秒，全部硬切，開頭 2 秒大字標題，結尾導流字卡",
        "transition": "硬切", "title": ("", ""), "title_seconds": 0, "ending": ("追蹤看更多", "每天一個約會情境"),
        "ending_seconds": 2, "music_below_db": 14, "bed": False, "ai_label": False,
        "texts": [{"text": "今天跟她去哪？", "start": 0, "end": 2, "position": "上方", "size": "大"}],
    },
    "約會合輯（溫柔、疊化）": {
        "description": "片頭片尾字卡、0.5 秒疊化、配樂壓低、加環境底噪",
        "transition": "疊化 0.5 秒", "title": ("一起去約會", "三個地方，三種心情"), "title_seconds": 2,
        "ending": ("下載 App", "跟她一起出門"), "ending_seconds": 2.5, "music_below_db": 18, "bed": True,
        "ai_label": False, "texts": [],
    },
    "App 宣傳（片頭片尾＋AI 標示）": {
        "description": "短片頭、較長的下載字卡、下方標語、每格 AI 標示",
        "transition": "疊化 0.25 秒", "title": ("你的 AI 約會對象", "16 種約會情境"), "title_seconds": 1.5,
        "ending": ("立即下載", "限時免費體驗"), "ending_seconds": 3, "music_below_db": 16, "bed": True,
        "ai_label": True, "texts": [{"text": "AI 陪你約會", "start": 1.5, "end": 4.5, "position": "下方", "size": "中"}],
    },
    "Vlog 日常（底噪、日期字條）": {
        "description": "沒有片頭、短疊化、左上日期字條、配樂很小聲",
        "transition": "疊化 0.25 秒", "title": ("", ""), "title_seconds": 0, "ending": ("下次見", ""),
        "ending_seconds": 2, "music_below_db": 22, "bed": True, "ai_label": False,
        "texts": [{"text": "Day 1", "start": 0, "end": 2.5, "position": "上方", "size": "中"}],
    },
    "電影感展示（暖陽＋平滑轉場）": {
        "description": "平滑左滑轉場、電影暖陽調色建議、片頭片尾與環境底噪",
        "transition": "平滑左滑 0.5 秒", "title": ("精選片段", "CINEMATIC CUT"), "title_seconds": 2,
        "ending": ("感謝觀看", "訂閱看更多"), "ending_seconds": 2.5, "music_below_db": 16, "bed": True,
        "ai_label": False, "texts": [],
    },
    "冷調科技（閃白＋快節奏）": {
        "description": "白場閃白轉場、俐落片頭、高對比視覺節奏",
        "transition": "白場閃白 0.4 秒", "title": ("HIGHLIGHT", ""), "title_seconds": 1.5,
        "ending": ("TO BE CONTINUED", ""), "ending_seconds": 2, "music_below_db": 14, "bed": False,
        "ai_label": False, "texts": [],
    },
}  # fmt: skip


# ---------------------------------------------------------------- multi-track view (HTML for the GUI)

TRACK_COLORS = {"V2": "#3b82f6", "V1": "#e0663b", "T": "#eab308", "A1": "#22c55e", "A2": "#f97316", "A3": "#a855f7",
                "card": "#6366f1"}  # fmt: skip


def layout(timeline, clip_seconds, title_seconds=0.0, ending_seconds=0.0, has_title=False, has_ending=False,
           fps=dc.FPS):
    """Where each main-track segment starts and ends in the finished cut, as render() places them."""
    segs = []
    if has_title and title_seconds > 0:
        segs.append({"kind": "card", "label": "片頭", "seconds": dc.frame_exact(title_seconds, fps), "into": 0.0})
    for n, item in enumerate(timeline or [], 1):
        secs = item_seconds(item, clip_seconds)
        segs.append({"kind": item.get("kind", "video"), "label": f"{n}", "name": item.get("name"), "item": item,
                     "index": n - 1, "seconds": dc.frame_exact(secs, fps),
                     "into": transition_seconds(item["transition"])})  # fmt: skip
    if has_ending and ending_seconds > 0 and segs:
        segs.append(
            {"kind": "card", "label": "片尾", "seconds": dc.frame_exact(ending_seconds, fps), "into": END_TRANSITION}
        )
    overlaps = [s["into"] for s in segs[1:]]
    hard = bool(overlaps) and all(t == ap.CUT_SECONDS for t in overlaps)
    t = 0.0
    for i, seg in enumerate(segs):
        start = 0.0 if i == 0 else t - (0.0 if hard else seg["into"])
        seg["start"], seg["end"] = round(start, 3), round(start + seg["seconds"], 3)
        t = seg["end"]
    return segs, round(t, 2)


def _esc(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


SFX_VIEW_SECONDS = 2.0  # how long a sound effect is drawn (its file is not measured)
TOOLBAR = (  # (data-dk action, label, tooltip) - the buttons above the tracks; the page's script acts on data-dk
    ("tool-select", "▶ 選取", "選取／拖曳工具（V）：拖片段換順序、拖邊緣改長度"),
    ("tool-razor", "✂ 分割", "分割工具（C）：在主影片軌點一下，從那裡切成兩段"),
    ("split-ph", "✂ 在播放頭分割", "把播放頭所在的片段從播放頭切成兩段（S）"),
    ("undo", "↶ 復原", "復原（Ctrl+Z）"),
    ("redo", "↷ 重做", "重做（Ctrl+Shift+Z／Ctrl+Y）"),
    ("dup", "⧉ 複製", "複製選中的片段（Ctrl+D）"),
    ("del", "🗑 刪除", "刪除選中的片段或區塊（Delete）"),
    ("zoom-out", "－", "縮小時間軸（-）"),
    ("zoom-in", "＋", "放大時間軸（+）"),
    ("zoom-fit", "符合寬度", "整條時間軸放進畫面"),
)


def timeline_html(segs, total, tracks=None, music_name=None, selected=None, file_url=None, waveforms=None):
    """A dark editor-style multi-track view: toolbar, time ruler, V2 overlays, V1 main pictures (thumbnails), T text,
    A1 clip sound (with optional waveforms), A2 sound effects, A3 music. Pure: file_url(path) turns a thumbnail path
    into a URL the page can load.

    Every block that can be edited carries data-track / data-index / data-start / data-end, its two edges are trim
    handles (.dk-h) and it has a ✕ (.dk-x); the GUI's script turns drags and clicks on them into desk commands.
    Positions are seconds times the CSS variable --pps, so zooming is done in the page without a round trip."""
    tracks = tracks or {}
    waveforms = waveforms or {}
    total = max(total, 1.0)
    pps = max(18.0, min(60.0, 1100.0 / total))  # the zoom that fits the whole cut; the page may change it

    def block(start, end, color, label, extra="", track=None, index=None, classes="", handles=True, data="", bg_svg=""):
        attrs = data
        if track is not None:
            attrs += f' data-track="{track}" data-index="{index}" data-start="{start:.3f}" data-end="{end:.3f}"'
        inner = f'{bg_svg}<span class="dk-lbl">{_esc(label)}</span>'
        if track is not None:
            inner = (('<div class="dk-h dk-in"></div>' if handles else "") + inner + '<span class="dk-x" title="刪除">✕</span>'
                     + ('<div class="dk-h dk-out"></div>' if handles else ""))  # fmt: skip
        return (f'<div class="dk-b {classes}"{attrs} title="{_esc(label)}" style="left:calc(var(--pps) * {start:.3f}px);'
                f'width:max(6px, calc(var(--pps) * {end - start:.3f}px - 2px));background-color:{color};{extra}">'
                f"{inner}</div>")  # fmt: skip

    def row(name, label, content, height=34, lane=""):
        return (f'<div class="dk-row"><div class="dk-head"><b>{name}</b><br>{label}</div>'
                f'<div class="dk-lane {lane}" style="height:{height}px">{content}</div></div>')  # fmt: skip

    ticks = []
    step = 1 if total <= 30 else 2 if total <= 60 else 5
    s = 0
    while s <= total + 0.001:
        major = s % (5 if step < 5 else 10) == 0
        ticks.append(f'<div class="dk-tick{" dk-major" if major else ""}" style="left:calc(var(--pps) * {s}px)">'
                     + (f"<span>{int(s // 60)}:{int(s % 60):02d}</span>" if major else "") + "</div>")  # fmt: skip
        s += step
    v1, a1 = [], []
    for seg in segs:
        if seg["kind"] == "card":
            v1.append(block(seg["start"], seg["end"], TRACK_COLORS["card"], seg["label"], classes="dk-card"))
            continue
        item = seg.get("item") or {}
        fx = dp.normalize_clip_fx(item)
        index = seg.get("index", int(seg["label"]) - 1)
        thumb = item.get("thumb")
        bg = (f"background-image:linear-gradient(rgba(0,0,0,.25),rgba(0,0,0,.55)),url('{file_url(thumb)}');"
              f"background-size:auto 100%;background-repeat:repeat-x;") if thumb and file_url else ""  # fmt: skip
        sel = " dk-sel" if selected is not None and index == selected else ""
        badges = []
        if item.get("kind", "video") == "video" and (item.get("trim_in") or item.get("trim_out") is not None):
            badges.append("✂")
        if abs(fx["speed"] - 1.0) >= 1e-3:
            badges.append(f"{fx['speed']:g}×")
        if fx["reverse"]:
            badges.append("⇄")
        if dp.has_custom_color(fx):
            badges.append("🎨")
        if fx["motion"] != ae.DEFAULT_CAMERA_KEYFRAME:
            badges.append("✨")
        if fx["mute"]:
            badges.append("🔇")
        badge_str = (" " + " ".join(badges)) if badges else ""
        label = f"{seg['label']}  {item.get('name', '')}  {seg['seconds']:.1f}s{badge_str}"
        trim_in = float(item.get("trim_in") or 0) if item.get("kind", "video") == "video" else 0.0
        source_span = seg["seconds"] * fx["speed"]
        css_filter = dp.css_filter_for_fx(item)
        info = (f' data-kind="{item.get("kind", "video")}" data-name="{_esc(item.get("name", ""))}"'
                f' data-secs="{seg["seconds"]:.3f}" data-trans="{_esc(item.get("transition", ""))}"'
                f' data-trim-in="{trim_in:.3f}" data-trim-out="{trim_in + source_span:.3f}"'
                f' data-speed="{fx["speed"]:.2f}" data-reverse="{1 if fx["reverse"] else 0}"'
                f' data-hflip="{1 if fx["hflip"] else 0}" data-mute="{1 if fx["mute"] else 0}"'
                f' data-color="{_esc(fx["color_preset"])}" data-fit="{_esc(fx["fit"])}"'
                f' data-css-filter="{_esc(css_filter)}"'
                f' data-thumb="{_esc(file_url(thumb)) if thumb and file_url else ""}"')  # fmt: skip
        v1.append(block(seg["start"], seg["end"], TRACK_COLORS["V1"], label, bg, "V1", index, "dk-v1" + sel, data=info))
        if seg["into"] > ap.CUT_SECONDS and seg is not segs[0]:
            v1.append(f'<div class="dk-tr" style="left:calc(var(--pps) * {seg["start"] + seg["into"] / 2:.3f}px)" '
                      f'title="{_esc(item.get("transition", ""))}">◆</div>')  # fmt: skip
        if seg["kind"] == "video":
            wf_svg = dp.waveform_svg(waveforms.get(item.get("path")))
            a_lbl = "🔇 靜音" if fx["mute"] else (f"原聲 {fx['volume_db']:+.0f}dB" if abs(fx["volume_db"]) >= 0.5 else "原聲")
            a_col = "#475569" if fx["mute"] else TRACK_COLORS["A1"]
            a1.append(block(seg["start"], seg["end"], a_col, a_lbl, bg_svg=wf_svg))
    if not any(seg["kind"] != "card" for seg in segs):
        v1.append('<div class="dk-empty">把左邊素材庫的縮圖拖到這裡（或點一下縮圖）加入片段</div>')
    v1.append('<div class="dk-slot"></div>')
    v2 = [block(o["start"], o["end"], TRACK_COLORS["V2"],
                os.path.basename(o["path"]) + (f" ✨{o['anim']}" if o.get("anim") and o["anim"] != "無" else ""),
                "", "V2", i)
          for i, o in enumerate(tracks.get("overlays", []))]  # fmt: skip
    tt = [block(t["start"], t["end"], TRACK_COLORS["T"],
                t["text"] + (f" ✨{t['anim']}" if t.get("anim") and t["anim"] != "無" else ""),
                "", "T", i) for i, t in enumerate(tracks.get("texts", []))]
    a2 = [block(a["start"], min(total, a["start"] + float(a.get("seconds") or SFX_VIEW_SECONDS)), TRACK_COLORS["A2"],
                os.path.basename(a["path"]), "", "A2", i, handles=False,
                bg_svg=dp.waveform_svg(waveforms.get(a["path"]))) for i, a in enumerate(tracks.get("sfx", []))]  # fmt: skip
    a3 = [block(0, total, TRACK_COLORS["A3"], f"♪ {music_name}",
                bg_svg=dp.waveform_svg(waveforms.get(music_name)))] if music_name else []
    tools = "".join(f'<button type="button" data-dk="{a}" title="{_esc(tip)}">{_esc(label)}</button>' for a, label, tip in TOOLBAR)
    body = "".join([
        row("", "", "".join(ticks), 20, "dk-ruler"),
        row("V2", "疊圖", "".join(v2)),
        row("V1", "主影片", "".join(v1), 56, "dk-main"),
        row("T", "文字", "".join(tt)),
        row("A1", "原聲", "".join(a1)),
        row("A2", "音效", "".join(a2)),
        row("A3", "配樂", "".join(a3)),
    ])  # fmt: skip
    return (f'<div class="dk-tl" data-auto-pps="{pps:.2f}" data-total="{total:.3f}" style="--pps:{pps:.2f};--total:{total:.3f}">'
            f'<div class="dk-tools"><span class="dk-tc" title="播放頭的時間">00:00:00:00</span>{tools}<span class="dk-zoom"></span>'
            f'<span class="dk-hint">拖片段＝換順序｜拖邊緣＝改長度（自動磁吸）｜✕／Delete＝刪除｜Ctrl+滾輪＝縮放</span></div>'
            f'<div class="dk-scroll"><div class="dk-inner">{body}<div class="dk-snap"></div><div class="dk-playhead"><i></i></div></div></div>'
            f'<div class="dk-foot">總長 {total:.1f} 秒</div></div>')  # fmt: skip


# ---------------------------------------------------------------- render


def render(
    clips,
    out=None,
    *,
    transitions=None,
    title=("", ""),
    title_seconds=0.0,
    ending=("", ""),
    ending_seconds=0.0,
    music=None,
    music_below_db=MUSIC_BELOW_DB,
    music_fade=MUSIC_FADE_SECONDS,
    bed=False,
    ai_label=False,
    texts=(),
    overlays=(),
    sfx=(),
    export_preset=dp.DEFAULT_EXPORT_PRESET,
    quality=dp.DEFAULT_QUALITY,
    encoder=dp.DEFAULT_ENCODER,
    loudness_target=None,
    music_duck=False,
    use_xfade=None,
    ffmpeg=None,
    font=None,
    run=subprocess.run,
    log=print,
):
    """Join `clips` (paths or dicts, in order) into one mp4. Supports PR / AE / DaVinci features (xfade transitions,
    speed/reverse, fit modes, color presets & grading, vignette/sharpen/denoise, per-clip audio gain/mute/fade,
    export presets, NVENC encoding, music auto-ducking, configurable loudness target) while keeping full backward
    compatibility with FFmpeg 4.2 and legacy unit tests."""
    if not clips:
        raise gc.UsageError("時間軸是空的：至少勾一支片段")
    items = [as_item(c) for c in clips]
    clips = [it["path"] for it in items]
    for p in clips:
        if not os.path.isfile(p):
            raise gc.UsageError(f"找不到片段 {p}")
    texts, overlays, sfx = check_tracks(texts, overlays, sfx)
    labels = list(transitions or [DEFAULT_TRANSITION] * len(clips))
    if len(labels) != len(clips):
        raise gc.UsageError("每支片段要有一個轉場")
    into = [transition_seconds(t) for t in labels]
    if music and not os.path.isfile(music):
        raise gc.UsageError(f"找不到配樂檔 {music}")
    ffmpeg = ffmpeg or dc.find_ffmpeg()
    if not ffmpeg:
        raise gc.UsageError("找不到 ffmpeg（設定 DRAMA_FFMPEG 或裝進 PATH）")
    want_cards = (title_seconds > 0 and any((t or "").strip() for t in title)) or (
        ending_seconds > 0 and any((t or "").strip() for t in ending)
    )
    font = font or dc.find_font()
    if (want_cards or ai_label or texts) and not font:
        raise gc.UsageError("找不到中文字型（設定 DRAMA_FONT）")

    out_w, out_h, fps = dp.export_spec(export_preset)
    custom_output = (out_w, out_h, fps) != (dc.OUT_W, dc.OUT_H, dc.FPS)
    target_lufs = dc.LOUDNESS_TARGET if loudness_target is None else float(loudness_target)
    caps = dc.ffmpeg_capabilities(ffmpeg, run) if ffmpeg != "ffmpeg" else {"xfade": False, "nvenc": False, "sidechain": False}
    codec_args = dp.video_codec_args(quality, encoder, ffmpeg=ffmpeg, run=run)
    custom_codec = codec_args != dc.VIDEO_CODEC
    want_xfade_label = any(dp.XFADE_MAP.get(lb) and dp.XFADE_MAP[lb][0] != "fade" for lb in labels)
    xfade_active = bool(use_xfade) if use_xfade is not None else (caps.get("xfade", False) and (want_xfade_label or custom_output or "full_build" in caps.get("version", "")))

    def do(cmd, what):
        log(f"▶ {what}")
        done = run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode != 0:
            log(f"✖ {what} 失敗：{(done.stderr or '').strip()[-400:]}")
            raise gc.UsageError(f"ffmpeg 在「{what}」失敗：{(done.stderr or '').strip()[-300:]}")
        return done.stderr or ""

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.abspath(out or os.path.join(od.cuts_dir(), f"cut_{stamp}.mp4"))
    work = os.path.splitext(out)[0] + "_work"
    os.makedirs(work, exist_ok=True)
    tag = ap.tag_filter(ap._lines(work, "ai_tag", ap.AI_TAG, 30, 60)[0], font) if ai_label else None
    enc_label = "h264_nvenc" if "h264_nvenc" in codec_args else "libx264"
    log(f"開始剪接：{len(clips)} 支片段｜{out_w}×{out_h}@{fps}fps｜{enc_label} → {out}")

    segments, seconds, overlaps, overlap_labels, measured = [], [], [], [], []
    spans = [None] * len(items)  # [in, out] of each trimmed video
    title_blocks = _card_blocks(work, "title", title) if title_seconds > 0 else []
    if title_blocks:
        frame = os.path.join(work, "first_frame.png")
        start = ["-ss", f"{float(items[0].get('trim_in') or 0):.3f}"] if items[0].get("trim_in") else []
        do([ffmpeg, *dc.QUIET, *start, "-i", clips[0], "-frames:v", "1", frame], "取第一支片段的首幀當片頭背景")
        frame = frame if items[0]["kind"] == "video" else clips[0]
        card = os.path.join(work, "title_card.mkv")
        length = dc.frame_exact(title_seconds, fps)
        if custom_output or custom_codec:
            cmd = dp.sized_card_command(ffmpeg, card, length, title_blocks, font, frame,
                                        width=out_w, height=out_h, fps=fps, tag=tag, codec_args=codec_args)
        else:
            cmd = card_command(ffmpeg, card, length, title_blocks, font, frame, tag)
        do(cmd, f"片頭字卡（{length:.2f} 秒）")
        segments.append(card)
        seconds.append(length)

    for i, (item, clip) in enumerate(zip(items, clips)):
        segment = os.path.join(work, f"clip_{i + 1:02d}.mkv")
        use_pro = dp.has_custom_fx(item) or custom_output or custom_codec
        fx = dp.normalize_clip_fx(item)
        if item["kind"] == "image":
            duration = dc.frame_exact(item["seconds"], fps)
            loudness = None
            log(f"  圖片 {os.path.basename(clip)}：{duration:.2f} 秒，慢慢推近")
            if use_pro:
                cmd = dp.pro_still_segment_command(ffmpeg, clip, segment, duration, item,
                                                   width=out_w, height=out_h, fps=fps, tag=tag, codec_args=codec_args)
            else:
                cmd = _tagged(dc.segment_command(ffmpeg, out=segment, duration=duration, still=clip, camera="push_in"), tag)
            do(cmd, f"片段 {i + 1}（圖片）做成 {duration:.2f} 秒的畫面")
        else:
            probe = _probe(ffmpeg, clip, run)
            length = cc.duration_seconds(probe)
            if length is None:
                raise gc.UsageError(f"讀不到片段長度：{clip}（ffmpeg：{probe.strip()[-200:]}）")
            tin, tout = item_span(dict(item, source_seconds=length))
            trimmed = tin > 0.001 or tout < length - 0.001
            spans[i] = [tin, tout] if trimmed else None
            raw_dur = tout - tin
            duration = dc.frame_exact(raw_dur / fx["speed"], fps)

            def part(cmd, clip=clip, tin=tin, raw_dur=raw_dur, trimmed=trimmed):
                return _seek(cmd, clip, tin, raw_dur) if trimmed else cmd

            if trimmed:
                log(f"  只用 {tin:.2f}～{tout:.2f} 秒（原片 {length:.2f} 秒）")
            has_audio = "Audio:" in probe
            if has_audio and not fx["mute"]:
                info = do(part(dc.loudness_command(ffmpeg, clip)), f"量測片段 {i + 1}：{os.path.basename(clip)}")
                loudness = dc.integrated_loudness(info)
                gain = cc.clip_gain_db(loudness)
                log(
                    f"  長度 {duration:.2f} 秒（{fx['speed']:g}×）、響度 {loudness} LUFS → 增益 {gain:+.1f} dB"
                    f"（對齊 {cc.CLIP_REFERENCE} LUFS）"
                )
                if use_pro:
                    do(dp.pro_video_segment_command(
                        ffmpeg, clip, segment, duration, item, width=out_w, height=out_h, fps=fps,
                        gain_db=gain, has_audio=True, tag=tag, codec_args=codec_args,
                        trim_in=tin if trimmed else None, trim_span=raw_dur if trimmed else None,
                    ), f"片段 {i + 1} 轉碼到 {out_w}×{out_h}（含調色／特效）")
                else:
                    do(part(ap.shot_command(ffmpeg, clip, segment, duration, [tag] if tag else [], gain)),
                       f"片段 {i + 1} 放大到 {out_w}×{out_h}")  # fmt: skip
            else:
                loudness = None
                why = "已靜音" if (has_audio and fx["mute"]) else "沒有聲音軌"
                log(f"  長度 {duration:.2f} 秒（{fx['speed']:g}×）、{why}（補上靜音）")
                if use_pro:
                    cmd = dp.pro_video_segment_command(
                        ffmpeg, clip, segment, duration, item, width=out_w, height=out_h, fps=fps,
                        gain_db=0.0, has_audio=False, tag=tag, codec_args=codec_args,
                        trim_in=tin if trimmed else None, trim_span=raw_dur if trimmed else None,
                    )
                else:
                    cmd = _tagged(part(dc.segment_command(ffmpeg, out=segment, duration=duration, video=clip)), tag)
                do(cmd, f"片段 {i + 1} 放大到 {out_w}×{out_h}（無聲）")
        if segments:
            overlaps.append(into[i])
            overlap_labels.append(labels[i])
        segments.append(segment)
        seconds.append(duration)
        measured.append(loudness)

    ending_blocks = _card_blocks(work, "ending", ending) if ending_seconds > 0 else []
    if ending_blocks:
        frame = os.path.join(work, "last_frame.png")
        do(
            [
                ffmpeg,
                *dc.QUIET,
                *((["-ss", f"{max(spans[-1][1] - 0.2, 0):.3f}"] if spans[-1] else ["-sseof", "-0.2"])
                  if items[-1]["kind"] == "video" else []),  # fmt: skip
                "-i",
                clips[-1],
                "-frames:v",
                "1",
                frame,
            ],
            "取最後一支片段的末幀當片尾背景",
        )
        card = os.path.join(work, "end_card.mkv")
        length = dc.frame_exact(ending_seconds, fps)
        if custom_output or custom_codec:
            cmd = dp.sized_card_command(ffmpeg, card, length, ending_blocks, font, frame,
                                        width=out_w, height=out_h, fps=fps, tag=tag, codec_args=codec_args)
        else:
            cmd = card_command(ffmpeg, card, length, ending_blocks, font, frame, tag)
        do(cmd, f"片尾字卡（{length:.2f} 秒）")
        overlaps.append(END_TRANSITION)
        overlap_labels.append("疊化 0.25 秒")
        segments.append(card)
        seconds.append(length)

    body = os.path.join(work, "body.mkv")
    if len(segments) == 1:
        body = segments[0]
    elif all(t == ap.CUT_SECONDS for t in overlaps):
        with open(os.path.join(work, "concat.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write(dc.concat_list(segments, base_dir=work))
        log("▶ 全部硬切：直接接起來")
        done = run(dc.concat_command(ffmpeg, "concat.txt", body, final=False), capture_output=True, text=True,
                   encoding="utf-8", errors="replace", cwd=work)  # fmt: skip
        if done.returncode != 0:
            raise gc.UsageError(f"ffmpeg 接片失敗：{(done.stderr or '').strip()[-300:]}")
        overlaps = [0.0] * len(overlaps)
    elif xfade_active:
        try:
            cmd = dp.xfade_commands(ffmpeg, segments, seconds, body, overlap_labels, overlaps,
                                    fps=fps, codec_args=codec_args)
        except ValueError as exc:
            raise gc.UsageError(f"轉場設定不行：{exc}（片段長度要大於轉場秒數）") from None
        do(cmd, f"FFmpeg xfade 接片（{'、'.join(overlap_labels)}）")
    else:
        try:
            commands = ap.dissolve_commands(ffmpeg, segments, seconds, body, overlaps)
        except ValueError as exc:
            raise gc.UsageError(f"轉場設定不行：{exc}（疊化最長 0.5 秒，片段至少要是轉場的兩倍長）") from None
        for n, cmd in enumerate(commands, 1):
            do(cmd, ("接畫面（含疊化）", "接聲音（含交叉淡化）", "合併畫面與聲音")[n - 1])
    total = round(sum(seconds) - sum(overlaps), 3)
    log(f"  接好：約 {total:.2f} 秒")

    if texts or overlays:
        layered = os.path.join(work, "body_layers.mkv")
        do(layers_command(ffmpeg, body, layered, texts, overlays, work, font,
                          width=out_w, height=out_h, fps=fps, codec_args=codec_args),
           f"疊上文字軌 {len(texts)} 段、疊圖軌 {len(overlays)} 張")  # fmt: skip
        body = layered
    if sfx:
        mixed = os.path.join(work, "body_sfx.mkv")
        do(sfx_command(ffmpeg, body, mixed, sfx, total), f"混入音效軌 {len(sfx)} 段")
        body = mixed

    if bed:
        under = os.path.join(work, "body_bed.mkv")
        do(ap.bed_command(ffmpeg, body, under, total), f"加環境底噪（{ap.BED_LUFS} LUFS）")
        body = under

    music_info = None
    if music:
        music_loudness = dc.integrated_loudness(do(dc.loudness_command(ffmpeg, music), "量測配樂響度"))
        gain = music_gain_db(music_loudness, music_below_db)
        mixed = os.path.join(work, "body_music.mkv")
        if music_duck and caps.get("sidechain"):
            do(dp.music_duck_command(ffmpeg, body, music, mixed, total, gain, music_fade),
               f"配樂（自動閃避）：比人聲低 {music_below_db:.0f} dB（增益 {gain:+.1f} dB），結尾淡出 {music_fade:.1f} 秒")
        else:
            do(music_command(ffmpeg, body, music, mixed, total, gain, music_fade),
               f"配樂：比人聲低 {music_below_db:.0f} dB（增益 {gain:+.1f} dB），結尾淡出 {music_fade:.1f} 秒")
        body = mixed
        music_info = {"file": os.path.abspath(music), "measured_lufs": music_loudness, "gain_db": round(gain, 2),
                      "below_voice_db": music_below_db, "fade_seconds": music_fade, "ducking": bool(music_duck)}  # fmt: skip

    mix = dc.integrated_loudness(do(dc.loudness_command(ffmpeg, body), "量測混音響度"))
    do(dc.finish_command(ffmpeg, body, out, dc.loudness_filter_target(mix, target_lufs)),
       f"輸出成片（整支調到 {target_lufs:.0f} LUFS）")
    final = dc.integrated_loudness(do(dc.loudness_command(ffmpeg, out), "量測成片響度"))
    report = {
        "output": out,
        "clips": [os.path.abspath(c) for c in clips],
        "transitions": labels,
        "trims": spans,
        "overlaps_seconds": [round(t, 3) for t in overlaps],
        "title": list(title) if title_blocks else None,
        "ending": list(ending) if ending_blocks else None,
        "seconds": total,
        "size": f"{out_w}x{out_h}",
        "fps": fps,
        "encoder": enc_label,
        "export_preset": export_preset,
        "quality": quality,
        "loudness_target_lufs": target_lufs,
        "clip_loudness_lufs": measured,
        "mix_loudness_lufs": mix,
        "final_loudness_lufs": final,
        "music": music_info,
        "ambience_bed_lufs": ap.BED_LUFS if bed else None,
        "ai_tag": ap.AI_TAG if tag else None,
        "tracks": {"texts": list(texts), "overlays": list(overlays), "sfx": list(sfx)},
        "xfade": bool(xfade_active),
        "created_at": stamp,
    }
    with open(os.path.splitext(out)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log(f"✔ 完成：{out}（{total:.2f} 秒，{out_w}×{out_h}@{fps}fps，成片響度 {final} LUFS）")
    return report


# ---------------------------------------------------------------- the desk's timeline (pure, for the GUI)
#
# The timeline is a list of {"name": clip file name, "transition": label of TRANSITIONS} in play order. Every edit
# returns a new list and the index to select afterwards; nothing here touches disk.


def _valid(items, index):
    return index is not None and 0 <= index < len(items)


def timeline_add(timeline, name, transition=DEFAULT_TRANSITION, at=None, **extra):
    """extra: path, kind ("video" / "image"), seconds (images), source_seconds (videos), thumb - whatever the desk
    wants to carry along. at: the position to insert at (default: the end)."""
    items = [dict(t) for t in timeline or []]
    at = len(items) if at is None else max(0, min(int(at), len(items)))
    items.insert(at, {"name": name, "transition": transition, **extra})
    return items, at


def timeline_move_to(timeline, index, to):
    """Drag and drop on the main track: the clip at `index` ends up at position `to`."""
    items = [dict(t) for t in timeline or []]
    if not _valid(items, index):
        return items, index
    to = max(0, min(int(to), len(items) - 1))
    items.insert(to, items.pop(index))
    return items, to


def _snap(seconds):
    return round(float(seconds) * 10) / 10  # dragging snaps to tenths of a second


def timeline_trim(timeline, index, edge, delta, clip_seconds=None):
    """Drag a clip's edge by `delta` seconds. A video moves its in point (edge "in") or out point ("out") inside its own
    length; an image has no in point, so either edge changes its length. At least MIN_PIECE_SECONDS stays."""
    items = [dict(t) for t in timeline or []]
    if not _valid(items, index) or edge not in ("in", "out"):
        return items
    item, delta = items[index], float(delta)
    if item.get("kind") == "image":
        seconds = float(item.get("seconds") or IMAGE_SECONDS) + (delta if edge == "out" else -delta)
        item["seconds"] = min(max(_snap(seconds), MIN_PIECE_SECONDS), 30.0)
        return items
    whole = source_seconds(item, clip_seconds)
    tin, tout = item_span(item, clip_seconds)
    if edge == "in":
        tin = min(max(_snap(tin + delta), 0.0), tout - MIN_PIECE_SECONDS)
    else:
        tout = max(min(_snap(tout + delta), whole), tin + MIN_PIECE_SECONDS)
    return _with_span(items, index, tin, tout, whole)


def _with_span(items, index, tin, tout, whole):
    item = items[index]
    item["trim_in"] = round(tin, 3) if tin > 0.001 else 0.0
    item["trim_out"] = None if tout >= whole - 0.001 else round(tout, 3)
    item["source_seconds"] = whole
    return items


def timeline_set_trim(timeline, index, tin, tout, clip_seconds=None):
    """Type a video's in and out points (seconds into the clip); they are kept inside the clip's own length."""
    items = [dict(t) for t in timeline or []]
    if not _valid(items, index) or items[index].get("kind") == "image":
        return items
    try:
        tin, tout = float(tin or 0), float(tout)
    except (TypeError, ValueError):
        raise gc.UsageError("入點和出點要是數字（秒）") from None
    whole = source_seconds(items[index], clip_seconds)
    if tin < 0 or tout > whole + 0.05 or tout - tin < MIN_PIECE_SECONDS:
        raise gc.UsageError(f"入點要 ≥ 0、出點要 ≤ {whole:.2f}，而且至少留 {MIN_PIECE_SECONDS} 秒（{tin:g}～{tout:g}）")
    return _with_span(items, index, tin, min(tout, whole), whole)


def timeline_split(timeline, index, at, clip_seconds=None):
    """The razor: cut the clip at `index` into two, `at` seconds after its start on the timeline. The right piece is
    joined with a hard cut and is selected. Returns the timeline unchanged when either piece would be too short."""
    items = [dict(t) for t in timeline or []]
    if not _valid(items, index):
        return items, index
    item = items[index]
    length = item_seconds(item, clip_seconds)
    at = _snap(at)
    if not MIN_PIECE_SECONDS <= at <= length - MIN_PIECE_SECONDS:
        raise gc.UsageError(f"切點離片段頭尾要至少 {MIN_PIECE_SECONDS} 秒（這段長 {length:.1f} 秒，點在 {at:.1f} 秒）")
    left, right = dict(item), dict(item, transition=CUT)
    if item.get("kind") == "image":
        left["seconds"], right["seconds"] = at, round(length - at, 3)
        items[index : index + 1] = [left, right]
    else:
        whole = source_seconds(item, clip_seconds)
        tin, tout = item_span(item, clip_seconds)
        items[index : index + 1] = [left, right]
        _with_span(items, index, tin, tin + at, whole)
        _with_span(items, index + 1, tin + at, tout, whole)
    return items, index + 1


def timeline_duplicate(timeline, index):
    """A copy of the clip right after it (same trim, a hard cut into it), selected."""
    items = [dict(t) for t in timeline or []]
    if not _valid(items, index):
        return items, index
    items.insert(index + 1, dict(items[index], transition=CUT))
    return items, index + 1


TRACK_KEYS = {"T": "texts", "V2": "overlays", "A2": "sfx"}  # the timeline's lane names -> the tracks dict


def track_set_span(tracks, key, index, start, end=None):
    """Move or resize a block of an extra track (texts / overlays: start and end; sfx: start only), snapped to tenths
    of a second and kept at 0 or later with at least 0.2 s of length."""
    new = {k: [dict(e) for e in v] for k, v in (tracks or {}).items()}
    entries = new.get(key, [])
    if not _valid(entries, index):
        return new
    entry = entries[index]
    start = max(_snap(start), 0.0)
    if key == "sfx":
        entry["start"] = start
        return new
    end = start + 0.2 if end is None else _snap(end)
    entry["start"], entry["end"] = start, round(max(end, start + 0.2), 3)
    return new


def track_remove(tracks, key, index):
    """One block of an extra track removed (any block, not only the last one)."""
    new = {k: [dict(e) for e in v] for k, v in (tracks or {}).items()}
    if _valid(new.get(key, []), index):
        new[key].pop(index)
    return new


def timeline_set_seconds(timeline, index, seconds):
    """An image clip's length on the main track (videos keep their own length)."""
    items = [dict(t) for t in timeline or []]
    if index is not None and 0 <= index < len(items) and items[index].get("kind") == "image":
        seconds = float(seconds)
        if not 0.5 <= seconds <= 30:
            raise gc.UsageError("圖片片段的秒數要在 0.5～30 秒")
        items[index]["seconds"] = seconds
    return items


def timeline_move(timeline, index, step):
    items = [dict(t) for t in timeline or []]
    if index is None or not 0 <= index < len(items):
        return items, index
    target = max(0, min(len(items) - 1, index + step))
    items.insert(target, items.pop(index))
    return items, target


def timeline_remove(timeline, index):
    items = [dict(t) for t in timeline or []]
    if index is None or not 0 <= index < len(items):
        return items, None
    items.pop(index)
    return items, (min(index, len(items) - 1) if items else None)


def timeline_set_transition(timeline, index, label):
    transition_seconds(label)  # refuses an unknown label
    items = [dict(t) for t in timeline or []]
    if index is not None and 0 <= index < len(items):
        items[index]["transition"] = label
    return items


def timeline_set_fx(timeline, index, **updates):
    """Update per-clip transform/speed/color/audio FX fields on one timeline clip."""
    items = [dict(t) for t in timeline or []]
    if index is not None and 0 <= index < len(items):
        merged = {**items[index], **updates}
        fx = dp.normalize_clip_fx(merged)
        items[index].update(fx)
    return items


def timeline_apply_color_all(timeline, **color_updates):
    """Copy color grading settings to every clip on the main track (DaVinci 'Apply Grade')."""
    items = [dict(t) for t in timeline or []]
    color_keys = ("color_preset", "brightness", "contrast", "saturation", "sharpen", "vignette", "denoise")
    for item in items:
        fx = dp.normalize_clip_fx({**item, **{k: v for k, v in color_updates.items() if k in color_keys}})
        for k in color_keys:
            item[k] = fx[k]
    return items


def timeline_seconds(timeline, clip_seconds, title_seconds=0.0, ending_seconds=0.0, has_title=False, has_ending=False):
    """The cut's length as render() will make it: segments minus the overlap at every boundary. clip_seconds maps a
    clip name to its length (None/missing counts as CLIP_SECONDS, a 5 s H3 clip); trims and image lengths count."""
    parts, overlaps = [], []
    if has_title and title_seconds > 0:
        parts.append(dc.frame_exact(title_seconds))
    for item in timeline or []:
        if parts:
            overlaps.append(transition_seconds(item["transition"]))
        parts.append(dc.frame_exact(item_seconds(item, clip_seconds)))
    if has_ending and ending_seconds > 0 and parts:
        overlaps.append(END_TRANSITION)
        parts.append(dc.frame_exact(ending_seconds))
    if overlaps and all(t == ap.CUT_SECONDS for t in overlaps):
        overlaps = []  # all hard cuts are joined end to end
    return round(sum(parts) - sum(overlaps), 2)



def thumbnail(path, directory=None, ffmpeg=None, run=subprocess.run):
    """A small jpg of the clip at 1 s (or its first frame), cached by file name and modification time."""
    directory = directory or od.thumbs_dir()
    os.makedirs(directory, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(directory, f"{stem}_{int(os.path.getmtime(path))}.jpg")
    if os.path.isfile(out):
        return out
    ffmpeg = ffmpeg or dc.find_ffmpeg()
    if not ffmpeg:
        return None
    for seek in ("1", "0"):
        done = run([ffmpeg, *dc.QUIET, "-ss", seek, "-i", path, "-frames:v", "1", "-vf", "scale=270:-2", "-q:v", "4", out],
                   capture_output=True, text=True)  # fmt: skip
        if done.returncode == 0 and os.path.isfile(out):
            return out
    return None
