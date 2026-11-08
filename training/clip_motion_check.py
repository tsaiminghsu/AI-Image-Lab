"""Help a human (or Claude) check that a clip's motion matches the prompt.

Two outputs, ffmpeg only (no torch, no GPU):
  * a contact sheet of evenly spaced frames, to read against the motion description
  * a per-second motion curve (ffmpeg's scene score = mean difference to the previous frame),
    which only says "is it moving, and when", never "is it the right motion"

    python training/clip_motion_check.py output/clip.mp4 --out outputs/motion_check
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drama_compose import find_ffmpeg  # noqa: E402

# Mean per-second scene score below this reads as "barely moves" (H3's usual failure).
STILL_THRESHOLD = 0.004


def sheet_command(ffmpeg, src, dst, per_second=2, cols=5, width=320):
    vf = f"fps={per_second},scale={width}:-1,tile={cols}x{{rows}}"
    return [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-vf", vf,
            "-frames:v", "1", str(dst)]


def motion_command(ffmpeg, src):
    # select computes scene_score for every frame; metadata=print writes it to stdout
    vf = "scale=160:-1,select='gte(scene,0)',metadata=print:file=-"
    return [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(src), "-vf", vf, "-an", "-f", "null", "-"]


def parse_scores(text):
    """[(pts_time, score)] from ffmpeg metadata=print output."""
    out, t = [], None
    for line in text.splitlines():
        m = re.search(r"pts_time:([\d.]+)", line)
        if m:
            t = float(m.group(1))
        m = re.search(r"lavfi\.scene_score=([\d.]+)", line)
        if m and t is not None:
            out.append((t, float(m.group(1))))
    return out


def per_second(scores):
    buckets = {}
    for t, s in scores:
        buckets.setdefault(int(t), []).append(s)
    return {sec: sum(v) / len(v) for sec, v in sorted(buckets.items())}


def duration(ffmpeg, src):
    r = subprocess.run([ffmpeg, "-hide_banner", "-i", str(src)], capture_output=True, text=True)
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("--out", default="outputs/motion_check")
    ap.add_argument("--fps", type=float, default=2, help="frames per second in the sheet")
    args = ap.parse_args(argv)

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise SystemExit("找不到 ffmpeg（可用 DRAMA_FFMPEG 指定）")
    src = Path(args.video)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    frames = max(1, int(duration(ffmpeg, src) * args.fps))
    cols = 5
    cmd = sheet_command(ffmpeg, src, out / f"{src.stem}_sheet.png", args.fps, cols)
    cmd[cmd.index("-vf") + 1] = cmd[cmd.index("-vf") + 1].format(rows=-(-frames // cols))
    subprocess.run(cmd, check=True)

    r = subprocess.run(motion_command(ffmpeg, src), capture_output=True, text=True, check=True)
    curve = per_second(parse_scores(r.stdout + r.stderr))
    print(f"拼圖：{out / (src.stem + '_sheet.png')}（每 {1 / args.fps:g} 秒一格，由左到右、由上到下）")
    print("每秒動作量（scene score，越大動越多）：")
    for sec, v in curve.items():
        print(f"  {sec:>3}s  {v:.4f}  {'#' * min(40, int(v * 2000))}")
    avg = sum(curve.values()) / len(curve) if curve else 0.0
    verdict = "幾乎沒動，動作描述大概沒被執行" if avg < STILL_THRESHOLD else "有明顯動作，仍要看拼圖確認方向對不對"
    print(f"平均 {avg:.4f} → {verdict}")


if __name__ == "__main__":
    main()
