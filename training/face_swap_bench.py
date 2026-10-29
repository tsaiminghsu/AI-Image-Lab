"""Face-swap accuracy check on the project's own pictures: different source faces, different head angles, blurred targets.

CPU only (insightface + onnxruntime), no ComfyUI and no GPU. Three questions, one table each:

1. Angle: the same source faces on targets binned by head turn (yaw). Result = similarity to the source (same person is
   usually >= 0.5, see face_similarity.py) and similarity to the original target (the identity must have changed).
2. Source: every source face on the same targets, so one lucky face cannot stand for all of them.
3. Blur: the sharp targets blurred (gaussian / down-up scale), swapped with no repair, GFPGAN and CodeFormer. Result =
   similarity plus the sharpness of the face (variance of the Laplacian on the aligned face crop).

`python training/face_swap_bench.py --help` for the knobs. Everything is written to outputs/face_swap/bench/<stamp>/ with a
results.json and a contact sheet. The pure helpers (binning, picking, sharpness) are unit tested; the model runs are not.
"""

import argparse
import json
import os
import time

import face_restore
import face_swap as fs
import face_swap_fix
import generate_character as gc

YAW_BINS = ((0, 15), (15, 30), (30, 45), (45, 60), (60, 91))
SAME_PERSON = 0.45  # a source and a target this alike are one person: swapping them proves nothing
DISTINCT = 0.35  # sources must be this unlike each other to count as different faces
BLURS = {"blur_s": ("gauss", 2.5), "blur_m": ("gauss", 5.0), "lowres": ("scale", 0.25)}
RESTORES = (None, "gfpgan", "codeformer")


def yaw_bin(yaw):
    """Index into YAW_BINS for a head turn in degrees (sign does not matter)."""
    a = abs(yaw)
    for i, (low, high) in enumerate(YAW_BINS):
        if low <= a < high:
            return i
    return len(YAW_BINS) - 1


def pick_targets(rows, per_bin=3, min_size=150):
    """rows = [(path, describe-dict)]; the best (smallest head angle error within the bin, then biggest face) `per_bin`
    pictures of every yaw bin, plus the two most pitched pictures so up/down angles are covered too."""
    chosen, bins = [], {}
    for path, m in rows:
        if m["size"] >= min_size:
            bins.setdefault(yaw_bin(m["yaw"]), []).append((path, m))
    for index in sorted(bins):
        group = sorted(bins[index], key=lambda r: (-r[1]["size"], r[0]))
        chosen += group[:per_bin]
    taken = {p for p, _ in chosen}
    pitched = sorted((r for r in rows if r[0] not in taken and r[1]["size"] >= min_size), key=lambda r: -abs(r[1]["pitch"]))
    chosen += [r for r in pitched[:2] if abs(r[1]["pitch"]) >= fs.PITCH_CAUTION]
    return chosen


def pick_sources(rows, embeddings, count=4):
    """Frontal, closed-mouth, big faces that look unlike each other. embeddings = {path: normed embedding}."""
    ok = [r for r in rows if abs(r[1]["yaw"]) <= 12 and r[1]["size"] >= 180 and r[1]["mouth_open"] <= 0.05 and r[0] in embeddings]
    ok.sort(key=lambda r: (-r[1]["size"], r[0]))
    picked = []
    for path, m in ok:
        if all(fs._similarity(embeddings[path], embeddings[p]) < DISTINCT for p, _ in picked):
            picked.append((path, m))
        if len(picked) == count:
            break
    return picked


def sharpness(gray):
    """Variance of the Laplacian: higher is sharper. Only comparable between crops of the same size."""
    import cv2

    return round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)


def face_sharpness(img, face):
    """Sharpness of the face of `img` (aligned to the 512 px FFHQ crop, so faces of any size compare)."""
    import cv2

    crop = cv2.warpAffine(img, face_restore.align_matrix(face.kps), (face_restore.SIZE,) * 2, flags=cv2.INTER_AREA)
    return sharpness(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))


def degrade(img, kind, amount):
    import cv2

    if kind == "gauss":
        return cv2.GaussianBlur(img, (0, 0), amount)
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(int(w * amount), 8), max(int(h * amount), 8)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def summarise(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0}
    values.sort()
    return {"n": len(values), "mean": round(sum(values) / len(values), 3), "min": values[0], "median": values[len(values) // 2]}


def _embedding(analyser, path):
    faces = fs._faces(analyser, fs._read_bgr(path))
    return max(faces, key=fs._area).normed_embedding if faces else None


def _scan(root, skip_swaps=True):
    for folder, _, names in os.walk(root):
        if skip_swaps and os.path.join("outputs", "face_swap") in folder:  # earlier swap results are not new faces
            continue
        for name in names:
            path = os.path.join(folder, name)
            if name.lower().endswith(".png") and os.path.getsize(path) > 80_000:
                yield path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pool", default=os.path.join(fs.REPO_ROOT, "training", "reference_candidates"))
    ap.add_argument("--target-pool", default=None, help="take the targets from this folder instead of --pool")
    ap.add_argument("--sources", type=int, default=4)
    ap.add_argument("--per-bin", type=int, default=3)
    ap.add_argument("--blur-sources", type=int, default=2, help="how many of the sources are used for the blur test")
    ap.add_argument("--blur-targets", type=int, default=6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = args.out or os.path.join(fs.OUT_DIR, "bench", stamp)
    os.makedirs(out, exist_ok=True)
    paths = sorted(_scan(args.pool))
    print(f"pool: {len(paths)} pictures", flush=True)
    rows = [(p, m) for p, m, _, _ in fs.suitability(paths, progress=lambda d, t: d % 100 == 0 and print(f"  measured {d}/{t}", flush=True))]
    analyser = fs._default_analyser()
    candidates = [r for r in rows if abs(r[1]["yaw"]) <= 12 and r[1]["size"] >= 180 and r[1]["mouth_open"] <= 0.05][:120]
    embeddings = {p: e for p, _ in candidates if (e := _embedding(analyser, p)) is not None}
    sources = pick_sources(rows, embeddings, args.sources)
    if args.target_pool:
        pool = sorted(_scan(args.target_pool, skip_swaps=False))
        rows = [(p, m) for p, m, _, _ in fs.suitability(pool)]
    targets = pick_targets(rows, args.per_bin, min_size=100)
    print(f"sources: {len(sources)}  targets: {len(targets)}", flush=True)
    if not sources or not targets:
        raise gc.UsageError("圖庫裡找不到夠多可用的來源臉或目標圖")

    results = {"sources": [p for p, _ in sources], "angle": [], "blur": []}

    def run(target, source, name, restore=None):
        path = os.path.join(out, name + ".png")
        r = fs.swap(target, source, path, fix=face_swap_fix.DEFAULT_OPTIONS, analyser=analyser, restore=restore)
        return r, path

    # 1 + 2: angle and source
    for tpath, tm in targets:
        t_emb = _embedding(analyser, tpath)
        for si, (spath, _) in enumerate(sources):
            s_emb = embeddings[spath]
            if t_emb is not None and fs._similarity(t_emb, s_emb) >= SAME_PERSON:
                continue
            name = f"angle_{os.path.basename(os.path.dirname(tpath))}_{os.path.splitext(os.path.basename(tpath))[0]}_s{si}"
            r, path = run(tpath, spath, name)
            res = fs._faces(analyser, fs._read_bgr(path))
            results["angle"].append({
                "target": tpath, "source": spath, "yaw": tm["yaw"], "pitch": tm["pitch"], "bin": yaw_bin(tm["yaw"]),
                "size": tm["size"], "similarity_to_source": r["similarity"],
                "similarity_to_target": fs.similarity_between(path, tpath, analyser=analyser),
                "sharpness": face_sharpness(fs._read_bgr(path), max(res, key=fs._area)) if res else None, "output": path,
            })  # fmt: skip
            print(f"angle yaw {tm['yaw']:>4} pitch {tm['pitch']:>4} src{si}: {r['similarity']}", flush=True)

    # 3: blur
    inputs = os.path.join(out, "inputs")
    blur_targets = [t for t in targets if t[1]["size"] >= 200][: args.blur_targets]
    for tpath, tm in blur_targets:
        sharp = fs._read_bgr(tpath)
        for label, (kind, amount) in BLURS.items():
            blurred = os.path.join(inputs, f"{label}_{os.path.splitext(os.path.basename(tpath))[0]}.png")
            fs._write_png(blurred, degrade(sharp, kind, amount))
            found = fs._faces(analyser, fs._read_bgr(blurred))
            for si, (spath, _) in enumerate(sources[: args.blur_sources]):
                for mode in RESTORES:
                    restore = {"model": mode, "strength": 0.7} if mode else None
                    name = f"blur_{label}_{os.path.splitext(os.path.basename(tpath))[0]}_s{si}_{mode or 'none'}"
                    entry = {"target": tpath, "source": spath, "blur": label, "restore": mode, "yaw": tm["yaw"], "detected": bool(found)}
                    if not found:  # a blur so heavy that the detector gives up is a result too
                        results["blur"].append(entry)
                        break
                    try:
                        r, path = run(blurred, spath, name, restore)
                    except gc.UsageError as e:
                        entry["error"] = str(e)
                        results["blur"].append(entry)
                        continue
                    res = fs._faces(analyser, fs._read_bgr(path))
                    entry.update(similarity_to_source=r["similarity"], output=path,
                                 sharpness=face_sharpness(fs._read_bgr(path), max(res, key=fs._area)) if res else None)  # fmt: skip
                    results["blur"].append(entry)
                    print(f"blur {label} {mode or 'none':>10} src{si}: sim {r['similarity']} sharp {entry['sharpness']}", flush=True)

    results["summary"] = {
        "angle_by_bin": {
            f"{YAW_BINS[i][0]}-{YAW_BINS[i][1]}deg": summarise([e["similarity_to_source"] for e in results["angle"] if e["bin"] == i])
            for i in range(len(YAW_BINS))
        },
        "angle_target_identity_kept": summarise([e["similarity_to_target"] for e in results["angle"]]),
        "blur": {
            f"{b}/{m or 'none'}": {
                "similarity": summarise([e.get("similarity_to_source") for e in results["blur"] if e["blur"] == b and e["restore"] == m]),
                "sharpness": summarise([e.get("sharpness") for e in results["blur"] if e["blur"] == b and e["restore"] == m]),
            }
            for b in BLURS
            for m in RESTORES
        },
    }  # fmt: skip
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(json.dumps(results["summary"], ensure_ascii=False, indent=1))
    print("results:", os.path.join(out, "results.json"))


if __name__ == "__main__":
    try:
        main()
    except gc.UsageError as e:
        raise SystemExit(str(e)) from None
