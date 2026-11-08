"""Pre-flight check for pictures that are about to become video frames (H3 first/last frame, multi-angle sets).

A video clip costs minutes of Colab compute; a bad first frame (blurry, too dark, a different person than the last
frame, a tiny face that will drift) wastes all of it. This looks at the pictures first, on the CPU, in seconds:

- per picture: resolution, sharpness (variance of the Laplacian), exposure, faces (count, size, how frontal)
- per set (a multi-angle sheet, or a clip's first + last frame): identity agreement. The picture that agrees most
  with the others is the set's "essence" (medoid) and the best anchor; pictures that disagree are flagged.

The judging and ranking are plain Python on a metrics dict, so they are testable without images. Only `measure_images`
needs cv2 / numpy / insightface, which only ComfyUI's venv has, so other callers use `run_measure_subprocess`:

    ComfyUI\\.venv\\Scripts\\python.exe training\\frame_check.py --images a.png b.png c.png [--anchor a.png] [--json]

The thresholds are first guesses, not calibrated on this project's pictures yet: they are constants at the top so
a calibration run only changes numbers. A "fail" blocks spending compute; a "warn" is shown but lets it through.
"""

import argparse
import json
import math
import os
import subprocess
import sys

COMFYUI_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ComfyUI"))
COMFYUI_PYTHON = os.path.join(COMFYUI_DIR, ".venv", "Scripts", "python.exe")

MIN_SHORT_SIDE = 512            # H3 resamples anyway, but below this the first frame is mostly guesswork
SHARPNESS_FAIL = 8.0            # Laplacian variance at <= 1024 px: a flat / blank / heavily blurred picture
SHARPNESS_WARN = 30.0
LUMA_FAIL = (25.0, 235.0)       # mean brightness (0-255) outside this: nearly black or blown out
CLIPPED_WARN = 0.35             # fraction of pixels crushed to black or burnt to white
FACE_MIN_DET_SCORE = 0.5
FACE_MIN_HEIGHT_FRAC = 0.06     # a face smaller than this share of the frame drifts in motion
MAX_YAW = 0.45                  # |nose offset| / eye distance; ~0 frontal, >0.45 about three-quarter and beyond
IDENTITY_FAIL = 0.30            # cosine of InsightFace embeddings: face_similarity.py calls 0.3-0.4 borderline
IDENTITY_WARN = 0.40


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _name(path):
    """parent/file: wall pictures and scene masters often share a file name."""
    return "/".join(path.replace("\\", "/").split("/")[-2:])


def _issue(level, code, text):
    return {"level": level, "code": code, "text": text}


def judge_picture(m):
    """Issues for one picture from its metrics dict (see measure_images). Does not look at other pictures."""
    if m.get("error"):
        return [_issue("fail", "unreadable", f"讀不到這張圖：{m['error']}")]
    issues = []
    short = min(m["width"], m["height"])
    if short < MIN_SHORT_SIDE:
        issues.append(_issue("fail", "too_small", f"解析度太低（短邊 {short}px，至少 {MIN_SHORT_SIDE}px）"))
    if m["sharpness"] <= SHARPNESS_FAIL:
        issues.append(_issue("fail", "blurry", f"幾乎沒有細節或嚴重模糊（銳利度 {m['sharpness']:.1f}）"))
    elif m["sharpness"] < SHARPNESS_WARN:
        issues.append(_issue("warn", "soft", f"偏糊（銳利度 {m['sharpness']:.1f}），動起來容易更糊"))
    if m["luma"] < LUMA_FAIL[0] or m["luma"] > LUMA_FAIL[1]:
        issues.append(_issue("fail", "exposure", f"曝光極端（平均亮度 {m['luma']:.0f}/255）"))
    elif m["clipped"] > CLIPPED_WARN:
        issues.append(_issue("warn", "clipped", f"{m['clipped']:.0%} 的畫面死黑或過曝"))
    faces = m.get("faces", 0)
    if faces > 1:
        issues.append(_issue("warn", "multi_face", f"畫面有 {faces} 張臉，影片可能把身分混在一起"))
    if faces:
        if m["det_score"] < FACE_MIN_DET_SCORE:
            issues.append(_issue("warn", "weak_face", f"臉的偵測信心偏低（{m['det_score']:.2f}），可能變形或被遮"))
        if m["face_height_frac"] < FACE_MIN_HEIGHT_FRAC:
            issues.append(_issue("warn", "tiny_face", f"臉只佔畫面高度 {m['face_height_frac']:.0%}，動起來臉容易飄"))
        if abs(m["yaw"]) > MAX_YAW:
            issues.append(_issue("warn", "profile", f"臉轉很側（偏轉 {m['yaw']:+.2f}），身分最容易在這種角度跑掉"))
    return issues


def pick_anchor(embeddings, anchor=None):
    """Index of the picture that best represents the set: `anchor` if given, otherwise the one with the highest mean
    cosine to the others (the medoid). None when fewer than two pictures have a face to compare."""
    have = [i for i, e in enumerate(embeddings) if e is not None]
    if anchor is not None:
        return anchor if embeddings[anchor] is not None else None
    if len(have) < 2:
        return None

    def mean_to_others(i):
        return sum(cosine(embeddings[i], embeddings[j]) for j in have if j != i) / (len(have) - 1)
    return max(have, key=mean_to_others)


def quality_score(m, identity):
    """0-100 ranking number for choosing among pictures that already passed; only meaningful relative to each other."""
    if m.get("error"):
        return 0.0
    sharp = min(m["sharpness"] / 150.0, 1.0)
    exposure = 1.0 - min(abs(m["luma"] - 128.0) / 128.0, 1.0)
    score = 45 * sharp + 20 * exposure
    if m.get("faces"):
        frontal = 1.0 - min(abs(m["yaw"]) / 1.0, 1.0)
        size = min(m["face_height_frac"] / 0.25, 1.0)
        score += 15 * frontal + 10 * size
        if identity is not None:
            score += 10 * max(identity, 0.0)
        else:
            score += 5
    else:
        score += 15
    return round(score, 1)


def check_set(paths, anchor=None, measure=None, identity_fail=True):
    """Check pictures as one set. `anchor` is a path in `paths` that the rest are compared with (a clip's first frame,
    the approved face); without it the medoid is used. `measure` maps paths -> metrics dicts (default: the
    ComfyUI-venv subprocess). With identity_fail=False a picture that looks like another person is only a warning
    (scenes of one story may show other people or nobody). Returns {"ok", "anchor", "images": [{path, metrics, issues, verdict, identity, score}]}
    in input order; "ok" is False when any picture has a fail."""
    measure = measure or run_measure_subprocess
    metrics = measure(list(paths))
    embeddings = [m.get("embedding") for m in metrics]
    anchor_index = None
    if anchor is not None:
        anchor_index = list(paths).index(anchor)
    anchor_index = pick_anchor(embeddings, anchor_index)

    images = []
    for i, (path, m) in enumerate(zip(paths, metrics, strict=True)):
        issues = judge_picture(m)
        identity = None
        if anchor_index is not None and embeddings[i] is not None and i != anchor_index:
            identity = round(cosine(embeddings[anchor_index], embeddings[i]), 3)
            who = _name(paths[anchor_index])
            if identity < IDENTITY_FAIL:
                issues.append(_issue("fail" if identity_fail else "warn", "other_person",
                                     f"跟 {who} 不像同一個人（相似度 {identity:.2f}），首尾幀會變形"))
            elif identity < IDENTITY_WARN:
                issues.append(_issue("warn", "identity_drift", f"跟 {who} 的相似度偏低（{identity:.2f}）"))
        verdict = "fail" if any(x["level"] == "fail" for x in issues) else "warn" if issues else "pass"
        slim = {k: v for k, v in m.items() if k != "embedding"}
        images.append({"path": path, "metrics": slim, "issues": issues, "verdict": verdict, "identity": identity,
                       "score": quality_score(m, identity) if verdict != "fail" else 0.0})
    return {"ok": all(i["verdict"] != "fail" for i in images),
            "anchor": paths[anchor_index] if anchor_index is not None else None, "images": images}


def failures_text(report):
    """One line per failed picture, for an error message."""
    lines = []
    for image in report["images"]:
        bad = [x["text"] for x in image["issues"] if x["level"] == "fail"]
        if bad:
            lines.append(f"{_name(image['path'])}：" + "；".join(bad))
    return "\n".join(lines)


def format_report(report):
    lines = []
    if report["anchor"]:
        lines.append(f"代表圖（跟其他張最一致）：{_name(report['anchor'])}")
    for image in sorted(report["images"], key=lambda i: -i["score"]):
        mark = {"pass": "OK  ", "warn": "WARN", "fail": "FAIL"}[image["verdict"]]
        ident = f" 相似度 {image['identity']:.2f}" if image["identity"] is not None else ""
        lines.append(f"[{mark}] {_name(image['path'])}  分數 {image['score']:.0f}{ident}")
        lines.extend(f"        - {x['text']}" for x in image["issues"])
    lines.append("結論：" + ("可以送去生影片" if report["ok"] else "有圖沒過，先換圖再花算力"))
    return "\n".join(lines)


# ---------------------------------------------------------------- measuring (ComfyUI venv only)

def measure_images(paths):
    """Metrics dict per path: width, height, sharpness, luma, clipped, faces, det_score, face_height_frac, yaw,
    embedding (None without a face). A picture that can't be read gets {"error": ...}."""
    import cv2
    import face_similarity as fs
    import numpy as np

    out = []
    for path in paths:
        try:
            img = fs._read_image_bgr(path)
        except FileNotFoundError as exc:
            out.append({"error": str(exc)})
            continue
        height, width = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        scale = 1024.0 / max(width, height)
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
        faces = fs._get_app().get(img)
        m = {"width": width, "height": height,
             "sharpness": float(cv2.Laplacian(small, cv2.CV_64F).var()),
             "luma": float(gray.mean()),
             "clipped": float(((gray < 8) | (gray > 247)).mean()),
             "faces": len(faces), "det_score": 0.0, "face_height_frac": 0.0, "yaw": 0.0, "embedding": None}
        if faces:
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            left_eye, right_eye, nose = face.kps[0], face.kps[1], face.kps[2]
            eye_distance = float(np.linalg.norm(right_eye - left_eye)) or 1.0
            m.update(det_score=float(face.det_score),
                     face_height_frac=float((face.bbox[3] - face.bbox[1]) / height),
                     yaw=float((nose[0] - (left_eye[0] + right_eye[0]) / 2.0) / eye_distance),
                     embedding=[float(v) for v in face.normed_embedding])
        out.append(m)
    return out


def run_measure_subprocess(paths):
    """measure_images in ComfyUI's interpreter, for callers whose own Python has no cv2 / insightface."""
    proc = subprocess.run(
        [COMFYUI_PYTHON, os.path.abspath(__file__), "--measure-json", *[os.path.abspath(p) for p in paths]],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-15:])
        raise RuntimeError(f"frame check failed (exit {proc.returncode}):\n{tail}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--images", nargs="+", help="pictures to check as one set")
    parser.add_argument("--anchor", default=None, help="one of --images to compare the others with "
                                                       "(default: the picture most consistent with the rest)")
    parser.add_argument("--json", action="store_true", help="print the report as one JSON line")
    parser.add_argument("--measure-json", nargs="+", metavar="IMAGE", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure_json:
        print(json.dumps(measure_images(args.measure_json)))
        return 0
    if not args.images:
        parser.error("--images is required")
    if args.anchor and args.anchor not in args.images:
        parser.error("--anchor must be one of --images")
    report = check_set(args.images, anchor=args.anchor, measure=measure_images)
    print(json.dumps(report) if args.json else format_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
