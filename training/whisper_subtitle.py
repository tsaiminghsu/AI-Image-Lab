"""Whisper auto-subtitle generation for Director's Desk.

Supports three local backends (zero mandatory downloads behind the user's back):
1. `ffmpeg_whisper`: FFmpeg 9 native `whisper` filter + local `ggml-*.bin` model
   (searched in `WHISPER_GGML_MODEL` and `models/whisper/*.bin`).
2. `faster_whisper`: Python `faster_whisper` if installed in `WHISPER_PYTHON` or current env
   (auto-reuses HuggingFace cached `models--Systran--faster-whisper-*`).
3. `openai_whisper`: Isolated `CosyVoice/.venv` subprocess (already installed in this repo).
   Uses locally cached `~/.cache/whisper/*.pt` unless `allow_download=True` is explicitly passed.

All outputs are normalized through `director_pro.parse_srt` so they drop directly into track T.
"""

import glob
import json
import os
import subprocess
import tempfile

import ae_motion as ae
import director_pro as dp
import drama_compose as dc
import generate_character as gc

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(REPO_ROOT, "models", "whisper")
COSYVOICE_PYTHON = os.path.join(REPO_ROOT, "CosyVoice", ".venv", "Scripts", "python.exe")

LANGUAGES = {
    "自動偵測": "auto",
    "中文（繁／簡）": "zh",
    "英文": "en",
    "日文": "ja",
    "韓文": "ko",
}
DEFAULT_LANGUAGE_LABEL = "中文（繁／簡）"

MODEL_SIZES = ("tiny", "base", "small", "medium")
DEFAULT_MODEL_SIZE = "small"

BACKENDS = ("自動選擇", "FFmpeg 9 whisper（ggml）", "CosyVoice openai-whisper", "faster-whisper")
DEFAULT_BACKEND = BACKENDS[0]


# ---------------------------------------------------------------- local discovery


def find_ggml_models(env=None):
    """Return existing local whisper.cpp `ggml-*.bin` model paths."""
    env = os.environ if env is None else env
    found = []
    explicit = env.get("WHISPER_GGML_MODEL")
    if explicit and os.path.isfile(explicit):
        found.append(explicit)
    if os.path.isdir(MODELS_DIR):
        found += sorted(glob.glob(os.path.join(MODELS_DIR, "*.bin")))
    return found


def find_cached_faster_whisper():
    """Return list of locally cached HuggingFace `Systran/faster-whisper-*` snapshot dirs."""
    hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    out = []
    for folder in sorted(glob.glob(os.path.join(hub, "models--Systran--faster-whisper-*"))):
        snaps = sorted(glob.glob(os.path.join(folder, "snapshots", "*")))
        for snap in snaps:
            if os.path.isfile(os.path.join(snap, "model.bin")):
                out.append((os.path.basename(folder).replace("models--Systran--faster-whisper-", ""), snap))
    return out


def find_cached_pt_models():
    """Return dict `{size: path}` for already-downloaded openai-whisper `.pt` files."""
    out = {}
    for folder in (os.path.join(os.path.expanduser("~"), ".cache", "whisper"), MODELS_DIR):
        if os.path.isdir(folder):
            for p in sorted(glob.glob(os.path.join(folder, "*.pt"))):
                out[os.path.splitext(os.path.basename(p))[0]] = p
    return out


def find_whisper_python(env=None):
    """Return a Python executable likely to have `openai-whisper` (isolated venv, never ComfyUI)."""
    env = os.environ if env is None else env
    explicit = env.get("WHISPER_PYTHON")
    if explicit and os.path.isfile(explicit):
        return explicit
    if os.path.isfile(COSYVOICE_PYTHON):
        return COSYVOICE_PYTHON
    return None


def status_summary(ffmpeg=None, run=subprocess.run):
    """One-line human-readable status of all locally available Whisper backends."""
    parts = []
    ff = ffmpeg or dc.find_ffmpeg()
    ggml = find_ggml_models()
    if ff and _has_ffmpeg_whisper(ff, run):
        if ggml:
            parts.append(f"FFmpeg 9 whisper（`{os.path.basename(ggml[0])}`）")
        else:
            parts.append("FFmpeg 9 whisper（待放 ggml .bin 到 `models/whisper/`）")
    fw = find_cached_faster_whisper()
    if fw:
        parts.append(f"faster-whisper 快取（{', '.join(n for n, _ in fw)}）")
    py = find_whisper_python()
    pts = find_cached_pt_models()
    if py:
        if pts:
            parts.append(f"CosyVoice whisper（快取：{', '.join(pts)}）")
        else:
            parts.append("CosyVoice whisper（需勾選允許下載 .pt 模型）")
    if not parts:
        return "⚠️ 找不到可用的 Whisper 後端（請放 ggml 模型到 `models/whisper/` 或安裝 whisper）"
    return " · ".join(parts)


_FFMPEG_WHISPER_CACHE = {}


def _has_ffmpeg_whisper(ffmpeg, run=subprocess.run):
    if not ffmpeg or ffmpeg == "ffmpeg":
        return False
    if ffmpeg not in _FFMPEG_WHISPER_CACHE:
        try:
            done = run([ffmpeg, "-hide_banner", "-filters"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
            _FFMPEG_WHISPER_CACHE[ffmpeg] = " whisper " in (done.stdout or "")
        except Exception:
            _FFMPEG_WHISPER_CACHE[ffmpeg] = False
    return _FFMPEG_WHISPER_CACHE[ffmpeg]


# ---------------------------------------------------------------- SRT formatting


def _fmt_srt_time(seconds):
    s = max(0.0, float(seconds))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    ms = int(round((s - int(s)) * 1000))
    if ms >= 1000:
        ms -= 1000
        sec += 1
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def format_srt(entries):
    """Serialize Director Desk text-track entries into standard SRT format."""
    blocks = []
    for idx, e in enumerate(entries or [], 1):
        text = str(e.get("text", "")).strip()
        if not text:
            continue
        start, end = float(e.get("start", 0)), float(e.get("end", 0))
        if end <= start:
            continue
        blocks.append(f"{idx}\n{_fmt_srt_time(start)} --> {_fmt_srt_time(end)}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


# ---------------------------------------------------------------- command builders


def ffmpeg_whisper_command(ffmpeg, media_path, model_path, srt_out, *, language="zh", max_len=16, use_gpu=True):
    """Build an FFmpeg 9 native `whisper` filter command exporting SRT directly."""
    opts = [
        f"model='{dc.filter_path(model_path)}'",
        f"language={language or 'auto'}",
        f"destination='{dc.filter_path(srt_out)}'",
        "format=srt",
        f"use_gpu={'true' if use_gpu else 'false'}",
    ]
    if max_len and int(max_len) > 0:
        opts.append(f"max_len={int(max_len)}")
    af = f"whisper={':'.join(opts)}"
    return [ffmpeg, *dc.QUIET, "-i", media_path, "-vn", "-ar", "16000", "-ac", "1", "-af", af, "-f", "null", "-"]


def _extract_wav16k(ffmpeg, media_path, wav_path, *, trim_in=None, trim_span=None, run=subprocess.run):
    in_opts = []
    if trim_in is not None and trim_span is not None:
        in_opts = ["-ss", f"{float(trim_in):.3f}", "-t", f"{float(trim_span):.3f}"]
    cmd = [ffmpeg, *dc.QUIET, *in_opts, "-i", media_path, "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
           wav_path]
    done = run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode != 0 or not os.path.isfile(wav_path):
        raise gc.UsageError(f"擷取 16kHz 音軌失敗：{(done.stderr or '').strip()[-240:]}")
    return wav_path


def _openai_whisper_script(wav_path, out_json, model_ref, language):
    lang_code = "None" if (not language or language == "auto") else repr(language)
    return (
        "import json, whisper\n"
        f"m = whisper.load_model({model_ref!r})\n"
        f"res = m.transcribe({wav_path!r}, language={lang_code}, fp16=False, verbose=False)\n"
        "segs = [{'start': float(s['start']), 'end': float(s['end']), 'text': s['text'].strip()} "
        "for s in res.get('segments', []) if s.get('text', '').strip()]\n"
        f"open({out_json!r}, 'w', encoding='utf-8').write(json.dumps({{'language': res.get('language'), 'segments': segs}}, ensure_ascii=False))\n"
    )


def _faster_whisper_script(wav_path, out_json, model_ref, language):
    lang_code = "None" if (not language or language == "auto") else repr(language)
    return (
        "import json\n"
        "from faster_whisper import WhisperModel\n"
        f"m = WhisperModel({model_ref!r}, device='auto', compute_type='int8')\n"
        f"segs_iter, info = m.transcribe({wav_path!r}, language={lang_code}, vad_filter=True)\n"
        "segs = [{'start': float(s.start), 'end': float(s.end), 'text': s.text.strip()} "
        "for s in segs_iter if s.text.strip()]\n"
        f"open({out_json!r}, 'w', encoding='utf-8').write(json.dumps({{'language': info.language, 'segments': segs}}, ensure_ascii=False))\n"
    )


# ---------------------------------------------------------------- transcribe


def _resolve_backend(backend, model_path, ffmpeg, run):
    if backend == "FFmpeg 9 whisper（ggml）":
        return "ffmpeg_whisper"
    if backend == "CosyVoice openai-whisper":
        return "openai_whisper"
    if backend == "faster-whisper":
        return "faster_whisper"
    # auto: prefer ggml with FFmpeg 9 native filter -> faster-whisper cache -> openai-whisper
    ggml = [model_path] if (model_path and str(model_path).endswith(".bin") and os.path.isfile(model_path)) else find_ggml_models()
    if ggml and _has_ffmpeg_whisper(ffmpeg, run):
        return "ffmpeg_whisper"
    if find_cached_faster_whisper():
        # Only pick faster_whisper automatically if importable in current env
        try:
            import faster_whisper  # noqa: F401

            return "faster_whisper"
        except ImportError:
            pass
    if find_whisper_python():
        return "openai_whisper"
    if _has_ffmpeg_whisper(ffmpeg, run):
        return "ffmpeg_whisper"
    raise gc.UsageError("找不到可用的 Whisper 後端（請放 ggml 模型到 models/whisper/ 或設定 WHISPER_PYTHON）")


def transcribe_media(
    media_path,
    *,
    language="zh",
    model_size=DEFAULT_MODEL_SIZE,
    model_path=None,
    backend=DEFAULT_BACKEND,
    allow_download=False,
    max_len=16,
    position="下方",
    size="中",
    anim=ae.DEFAULT_TEXT_ANIM,
    style="半透黑底條",
    trim_in=None,
    trim_span=None,
    time_offset=0.0,
    speed=1.0,
    ffmpeg=None,
    run=subprocess.run,
    log=None,
):
    """Transcribe a video or audio file into SRT text and Director Desk text-track entries."""
    if not media_path or not os.path.isfile(media_path):
        raise gc.UsageError(f"找不到要辨識的媒體檔：{media_path}")
    ff = ffmpeg or dc.find_ffmpeg()
    if not ff:
        raise gc.UsageError("找不到 ffmpeg（設定 DRAMA_FFMPEG 或裝進 PATH）")
    info = dc.probe_media(media_path, ffprobe=dc.find_ffprobe(ffmpeg=ff) if ff != "ffmpeg" else False,
                          ffmpeg=ff, run=run)
    if not info.get("has_audio"):
        raise gc.UsageError(f"「{os.path.basename(media_path)}」沒有聲音軌，無法自動上字幕")

    lang = LANGUAGES.get(language, language) or "auto"
    used = _resolve_backend(backend, model_path, ff, run)
    if log:
        log(f"▶ Whisper 辨識：{os.path.basename(media_path)}（後端：{used}，語言：{lang}）")

    with tempfile.TemporaryDirectory(prefix="whisper_desk_") as tmp:
        wav = os.path.join(tmp, "audio16k.wav")
        _extract_wav16k(ff, media_path, wav, trim_in=trim_in, trim_span=trim_span, run=run)

        if used == "ffmpeg_whisper":
            ggml_list = (
                [model_path] if (model_path and os.path.isfile(model_path)) else find_ggml_models()
            )
            if not ggml_list:
                raise gc.UsageError(
                    f"FFmpeg 9 已支援原生 whisper 濾鏡，但找不到 ggml 模型檔。\n"
                    f"請將 ggml-{model_size}.bin 放入 {MODELS_DIR}，或改選「CosyVoice openai-whisper」。"
                )
            srt_out = os.path.join(tmp, "out.srt")
            cmd = ffmpeg_whisper_command(ff, wav, ggml_list[0], srt_out, language=lang, max_len=max_len)
            done = run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if done.returncode != 0 or not os.path.isfile(srt_out):
                raise gc.UsageError(f"FFmpeg whisper 失敗：{(done.stderr or '').strip()[-300:]}")
            with open(srt_out, encoding="utf-8-sig", errors="replace") as f:
                raw_srt = f.read()
            entries = dp.parse_srt(raw_srt, position=position, size=size)
            detected_lang = lang
        elif used == "faster_whisper":
            cached = dict(find_cached_faster_whisper())
            model_ref = model_path if (model_path and os.path.isdir(model_path)) else cached.get(model_size)
            if not model_ref and cached:
                model_ref = next(iter(cached.values()))
            if not model_ref:
                if not allow_download:
                    raise gc.UsageError("本機沒有 faster-whisper 快取模型，請勾選「允許下載模型」或指定本機模型路徑")
                model_ref = model_size
            out_json = os.path.join(tmp, "out.json")
            py = os.environ.get("WHISPER_PYTHON") or os.sys.executable
            script = _faster_whisper_script(wav, out_json, model_ref, lang)
            done = run([py, "-c", script], capture_output=True, text=True, encoding="utf-8", errors="replace")
            if done.returncode != 0 or not os.path.isfile(out_json):
                raise gc.UsageError(f"faster-whisper 失敗：{(done.stderr or '').strip()[-300:]}")
            with open(out_json, encoding="utf-8") as f:
                data = json.load(f)
            entries = [
                {"text": s["text"], "start": float(s["start"]), "end": float(s["end"]), "position": position, "size": size}
                for s in data.get("segments", [])
                if s.get("text") and float(s["end"]) > float(s["start"])
            ]
            detected_lang = data.get("language") or lang
        else:
            py = find_whisper_python()
            if not py:
                raise gc.UsageError("找不到安裝了 openai-whisper 的 Python 環境（例如 CosyVoice/.venv）")
            cached_pt = find_cached_pt_models()
            if model_path and os.path.isfile(model_path):
                model_ref = model_path
            elif model_size in cached_pt:
                model_ref = cached_pt[model_size]
            elif cached_pt:
                model_ref = next(iter(cached_pt.values()))
            elif allow_download:
                model_ref = model_size
            else:
                raise gc.UsageError(
                    f"CosyVoice/.venv 已安裝 openai-whisper，但尚未下載 `.pt` 模型。\n"
                    f"請勾選「允許下載 Whisper 模型（首次下載到快取）」，或把 ggml-{model_size}.bin 放到 {MODELS_DIR}。"
                )
            out_json = os.path.join(tmp, "out.json")
            script = _openai_whisper_script(wav, out_json, model_ref, lang)
            done = run([py, "-c", script], capture_output=True, text=True, encoding="utf-8", errors="replace")
            if done.returncode != 0 or not os.path.isfile(out_json):
                raise gc.UsageError(f"openai-whisper 失敗：{(done.stderr or '').strip()[-300:]}")
            with open(out_json, encoding="utf-8") as f:
                data = json.load(f)
            entries = [
                {"text": s["text"], "start": float(s["start"]), "end": float(s["end"]), "position": position, "size": size}
                for s in data.get("segments", [])
                if s.get("text") and float(s["end"]) > float(s["start"])
            ]
            detected_lang = data.get("language") or lang

    if not entries:
        raise gc.UsageError("Whisper 沒有辨識出任何語音內容")

    spd = max(0.25, float(speed or 1.0))
    shifted = []
    for e in entries:
        st = round(time_offset + e["start"] / spd, 3)
        en = round(time_offset + e["end"] / spd, 3)
        if en - st < 0.2:
            en = round(st + 0.2, 3)
        shifted.append({
            "text": e["text"],
            "start": st,
            "end": en,
            "position": position,
            "size": size,
            "anim": anim,
            "style": style,
        })
    return {
        "entries": shifted,
        "srt": format_srt(shifted),
        "backend": used,
        "language": detected_lang,
    }


def transcribe_timeline(timeline, clip_seconds=None, *, title_seconds=0.0, has_title=False, **kwargs):
    """Transcribe every audio-bearing clip on the main track, offsetting cues to exact timeline positions."""
    import director

    segs, _ = director.layout(timeline, clip_seconds or {}, title_seconds, 0.0, has_title, False)
    all_entries = []
    skipped = 0
    for seg in segs:
        if seg.get("kind") != "video":
            continue
        item = seg["item"]
        fx = dp.normalize_clip_fx(item)
        if fx["mute"]:
            skipped += 1
            continue
        tin, tout = director.item_span(item, clip_seconds)
        try:
            res = transcribe_media(
                item["path"],
                trim_in=tin,
                trim_span=tout - tin,
                time_offset=seg["start"],
                speed=fx["speed"],
                **kwargs,
            )
            all_entries.extend(res["entries"])
        except gc.UsageError as exc:
            if "沒有聲音軌" in str(exc) or "沒有辨識出任何語音" in str(exc):
                skipped += 1
                continue
            raise
    if not all_entries:
        raise gc.UsageError(f"時間軸上沒有辨識出任何語音字幕（略過 {skipped} 支無聲或靜音片段）")
    return {
        "entries": all_entries,
        "srt": format_srt(all_entries),
        "skipped": skipped,
    }
