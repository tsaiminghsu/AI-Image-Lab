"""Run the face realism pass (face_realism) over the pictures of the project's fictional characters: every current
anchor and every dataset picture, never touching the originals. Results go to a new folder
outputs/face_realism/<run>/<character>/..., with a manifest.json written after every picture so a stopped run can be
resumed (`--resume <run folder>` skips what is already done) and a before/after sheet per character for picking.

A face that came out worse is handled by face_realism.run: not the same person any more (InsightFace similarity), or
the face detector is less sure of it, or it got blurrier than the original -> the pass is repeated with a lower
denoise, and a face that never gets better is left as it was (recorded as such).

The pictures are only measured and pasted here, never opened for viewing: some dataset folders hold the project's
suggestive tier. The GPU rules are the batch's (gpu_guard): one before_batch, and before every picture an unload of
the chat model and a wait for the card to cool.

    ComfyUI\\.venv\\Scripts\\python.exe training\\face_realism_batch.py --strength medium [--limit 10] [--resume DIR]
"""

import argparse
import glob
import json
import os
import shutil
import time

import face_realism as fr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ANCHOR_ROOT = os.path.join(HERE, "reference_candidates")
DATASET_ROOT = os.path.join(REPO, "datasets")
OUT_ROOT = os.path.join(REPO, "outputs", "face_realism")
EXTS = (".png", ".jpg", ".jpeg")
DET_DROP = 0.1  # the detector's confidence may fall this much before the face counts as worse
# and the face may keep this share of its structural sharpness: Laplacian variance of the face crop after a Gaussian
# blur, so film grain and noise (which the pass rightly removes) do not count as sharpness. Measured 2026-11-01 on a
# male anchor: raw 406 -> 281 (looked like a loss), blurred 8.9 -> 7.2 (0.81), and the face looked clearly more real.
# Lowered from 0.7 on 2026-11-01: six fresh Pony portraits scored 0.64-0.73 at denoise 0.35 and were pushed down to 0.15.
SHARP_KEEP = 0.6
SHARP_BLUR = 1.5
SHEET_CELL = 200


def _is_picture(path):
    return path.lower().endswith(EXTS)


def collect(anchor_root=ANCHOR_ROOT, dataset_root=DATASET_ROOT, characters=None, anchor_characters=None):
    """[{"character", "kind", "path", "key"}] for the current anchors (reference_candidates/<character>/*.png, not the
    candidates_ / retired_ sub folders; only the folders named in anchor_characters when given, because
    reference_candidates also holds batch and test output folders) and the dataset pictures (datasets/<character>/, not the *_old* folders).
    key is unique and stable (kind/character/file name), used by the manifest."""
    items = []
    if os.path.isdir(anchor_root):
        for folder in sorted(os.listdir(anchor_root)):
            full = os.path.join(anchor_root, folder)
            if (
                os.path.isdir(full)
                and (characters is None or folder in characters)
                and (anchor_characters is None or folder in anchor_characters)
            ):
                for path in sorted(glob.glob(os.path.join(full, "*"))):
                    if _is_picture(path) and os.path.isfile(path):
                        items.append(
                            {
                                "character": folder,
                                "kind": "anchor",
                                "path": path,
                                "key": f"anchor/{folder}/{os.path.basename(path)}",
                            }
                        )
    if os.path.isdir(dataset_root):
        for folder in sorted(os.listdir(dataset_root)):
            full = os.path.join(dataset_root, folder)
            if "_old" in folder or not os.path.isdir(full) or (characters is not None and folder not in characters):
                continue
            for path in sorted(glob.glob(os.path.join(full, "*"))):
                if _is_picture(path) and os.path.isfile(path):
                    items.append(
                        {
                            "character": folder,
                            "kind": "dataset",
                            "path": path,
                            "key": f"dataset/{folder}/{os.path.basename(path)}",
                        }
                    )
    return items


def worse_reason(before, after):
    """None when `after` (face metrics {"det", "sharp"}) is as good as `before`, else why not. A picture where either
    side has no face counts as worse: nothing can be compared."""
    if before is None or after is None:
        return "偵測不到臉，無法比較"
    if after["det"] < before["det"] - DET_DROP:
        return f"偵測信心從 {before['det']:.2f} 掉到 {after['det']:.2f}"
    if after["sharp"] < before["sharp"] * SHARP_KEEP:
        return f"臉變模糊（銳利度 {before['sharp']:.0f} → {after['sharp']:.0f}）"
    return None


def _read_manifest(run_dir):
    path = os.path.join(run_dir, "manifest.json")
    if not os.path.isfile(path):
        return {"items": {}}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_manifest(run_dir, manifest):
    tmp = os.path.join(run_dir, "manifest.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(run_dir, "manifest.json"))


def new_run_dir(root=OUT_ROOT, now=None):
    path = os.path.join(root, time.strftime("%Y%m%d_%H%M%S", time.localtime(now)))
    os.makedirs(path, exist_ok=True)
    return path


def run(
    items,
    run_dir,
    strength,
    *,
    detect,
    refine_for,
    similarity,
    quality,
    guard,
    start_temp_c,
    should_stop=lambda: False,
    log=print,
):
    """Process every item; yields (item, record) as each finishes. refine_for(work_dir) -> the `refine` callable of
    face_realism.run for that picture's work folder. Items already `done` in run_dir/manifest.json are skipped, so
    the same call resumes a stopped run. A picture that fails is recorded and the batch goes on."""
    manifest = _read_manifest(run_dir)
    manifest.update({"strength": strength, "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
    todo = [i for i in items if manifest["items"].get(i["key"], {}).get("status") not in ("done", "no_face")]
    log(f"共 {len(items)} 張，已完成 {len(items) - len(todo)}，這次處理 {len(todo)}")
    if not todo:
        return
    guard.before_batch(max_start_temp_c=start_temp_c)
    for n, item in enumerate(todo, 1):
        if should_stop():
            log("已停止")
            return
        out_dir = os.path.join(run_dir, item["character"])
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(item["path"]))[0]
        out_path = os.path.join(out_dir, f"{item['kind']}_{stem}.png")
        work_dir = os.path.join(run_dir, "work", item["character"], f"{item['kind']}_{stem}")
        record = {
            "character": item["character"],
            "kind": item["kind"],
            "source": item["path"],
            "out": out_path,
            "status": "error",
            "faces": [],
            "error": None,
            "seconds": None,
        }
        started = time.time()
        try:
            guard.before_image()
            guard.wait_until_cool()
            started = time.time()
            log(f"[{n}/{len(todo)}] {item['key']}")
            result = fr.run(
                item["path"],
                out_path,
                work_dir,
                strength,
                detect=detect,
                refine=refine_for(work_dir),
                similarity=similarity,
                quality=quality,
                log=log,
                should_stop=should_stop,
            )
            record["faces"] = [
                {k: v for k, v in f.items() if k != "box"} | {"box": list(f["box"])} for f in result["faces"]
            ]
            record["status"] = "done"
        except fr.FaceRealismError as exc:
            record["status"] = "no_face" if "沒有偵測到" in str(exc) else "error"
            record["error"] = str(exc)
            log(f"  {record['error']}")
        except Exception as exc:  # noqa: BLE001 - one failed picture is recorded, the batch goes on
            record["error"] = str(exc) or type(exc).__name__
            log(f"  失敗：{record['error']}")
        record["seconds"] = round(time.time() - started)
        manifest["items"][item["key"]] = record
        _write_manifest(run_dir, manifest)
        if os.path.isdir(work_dir) and record["status"] == "done" and not os.environ.get("KEEP_FACE_WORK"):
            shutil.rmtree(work_dir, ignore_errors=True)  # the per-denoise candidates are only needed while it runs
        yield item, record


def summarize(manifest):
    """{"done", "applied", "kept_original", "no_face", "error"} counts over faces / pictures in a manifest."""
    out = {"done": 0, "applied": 0, "kept_original": 0, "no_face": 0, "error": 0}
    for rec in manifest["items"].values():
        if rec["status"] == "done":
            out["done"] += 1
            for face in rec["faces"]:
                out["applied" if face["applied"] else "kept_original"] += 1
        elif rec["status"] in out:
            out[rec["status"]] += 1
    return out


def write_sheets(run_dir, crop=None):
    """One before/after sheet per character in run_dir/sheets: each picture's largest face, original on the left and
    the result on the right, as small cells; pictures that kept the original have a red frame. Written for the person
    to look at; nothing here looks at them. `crop(path) -> PIL image or None` cuts the face (face_realism-style box)."""
    from PIL import Image, ImageDraw

    manifest = _read_manifest(run_dir)
    by_char = {}
    for key, rec in manifest["items"].items():
        if rec["status"] == "done" and rec["faces"]:
            by_char.setdefault(rec["character"], []).append((key, rec))
    sheets = []
    os.makedirs(os.path.join(run_dir, "sheets"), exist_ok=True)
    for character, rows in sorted(by_char.items()):
        cols = 4  # two pairs per row
        height = (len(rows) + 1) // 2 * (SHEET_CELL + 14)
        sheet = Image.new("RGB", (cols * SHEET_CELL, max(height, SHEET_CELL)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (key, rec) in enumerate(rows):
            x, y = (i % 2) * 2 * SHEET_CELL, (i // 2) * (SHEET_CELL + 14)
            for j, path in enumerate((rec["source"], rec["out"])):
                img = crop(path) if crop else None
                if img is None:
                    continue
                sheet.paste(img.resize((SHEET_CELL, SHEET_CELL)), (x + j * SHEET_CELL, y + 14))
            applied = all(f["applied"] for f in rec["faces"])
            draw.text(
                (x + 2, y + 1),
                os.path.basename(key) + ("" if applied else "  (維持原樣)"),
                fill="black" if applied else "red",
            )
        path = os.path.join(run_dir, "sheets", f"{character}.png")
        sheet.save(path)
        sheets.append(path)
    return sheets


def _main(argv=None):  # pragma: no cover - needs ComfyUI, InsightFace and a GPU
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--strength", choices=list(fr.STRENGTHS), default="medium")
    parser.add_argument("--seed", type=int, default=9300)
    parser.add_argument("--limit", type=int, default=None, help="only the first N pictures (a trial run)")
    parser.add_argument("--characters", nargs="+", default=None)
    parser.add_argument("--images", default=None, help="run on the pictures in this folder instead of the library")
    parser.add_argument(
        "--redo-lowered", default=None, help="a finished run folder: redo only its pictures that needed a lower denoise"
    )
    parser.add_argument("--resume", default=None, help="a run folder to continue")
    parser.add_argument("--tier", choices=["safe", "suggestive"], default="safe")
    args = parser.parse_args(argv)

    import comfyui_client as client
    import face_similarity as fs
    import gpu_guard
    import resource_policy as rp

    def detect(path):
        return [{"bbox": tuple(f.bbox)} for f in fs._get_app().get(fs._read_image_bgr(path)) if f.det_score >= 0.5]

    def metrics(path):
        import cv2

        img = fs._read_image_bgr(path)
        face = fs._best_face(img)
        if face is None:
            return None
        x1, y1, x2, y2 = (max(0, int(v)) for v in face.bbox)
        gray = cv2.GaussianBlur(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (0, 0), SHARP_BLUR)
        return {"det": float(face.det_score), "sharp": float(cv2.Laplacian(gray, cv2.CV_64F).var())}

    def similarity(a, b):
        x, y = fs._best_face(fs._read_image_bgr(a)), fs._best_face(fs._read_image_bgr(b))
        return None if x is None or y is None else float((x.normed_embedding * y.normed_embedding).sum())

    def quality(before, after):
        return worse_reason(metrics(before), metrics(after))

    def face_crop(path):
        from PIL import Image

        faces = fr.pick_faces(detect(path), Image.open(path).size)
        if not faces:
            return None
        with Image.open(path) as im:
            return im.convert("RGB").crop(fr.crop_box(faces[0], im.size))

    if not client.is_server_running():
        client.wait_until_up(client.launch_server(), 300)
    missing = client.zimage_missing_files("z_image_turbo")
    if missing:
        raise SystemExit(f"找不到 Z-Image 模型檔：{', '.join(missing)}")
    positive, negative = fr.prompts(args.tier)
    run_dir = args.resume or new_run_dir()

    def refine_for(work_dir):
        def refine(crop_path, stem, denoise):
            raw = client.submit_img2img_refine_zimage(crop_path, positive, negative, args.seed, stem, denoise=denoise)
            target = os.path.join(work_dir, f"{stem}.png")
            shutil.move(raw, target)
            return target

        return refine

    import generate_character as gc

    if args.redo_lowered:
        old = _read_manifest(args.redo_lowered)["items"]
        old = dict(old) if not isinstance(old, dict) else old
        start = fr.STRENGTHS[args.strength]
        items = [
            {"character": v["character"], "kind": v["kind"], "path": v["source"], "key": k}
            for k, v in old.items()
            if any(
                f.get("applied") and f.get("denoise") is not None and f["denoise"] < start - 1e-9 for f in v["faces"]
            )
        ]
    elif args.images:
        folder = os.path.abspath(args.images)
        name = os.path.basename(folder)
        items = [
            {"character": name, "kind": "new", "path": p, "key": f"new/{name}/{os.path.basename(p)}"}
            for p in sorted(glob.glob(os.path.join(folder, "*")))
            if _is_picture(p)
        ]
    else:
        items = collect(characters=args.characters, anchor_characters=set(gc.CHARACTERS))
    if args.limit:
        items = items[: args.limit]
    print(f"輸出資料夾：{run_dir}", flush=True)
    for _ in run(
        items,
        run_dir,
        args.strength,
        detect=detect,
        refine_for=refine_for,
        similarity=similarity,
        quality=quality,
        guard=gpu_guard,
        start_temp_c=rp.start_temp_c(rp.load_settings()),
        log=lambda m: print(m, flush=True),
    ):
        pass
    manifest = _read_manifest(run_dir)
    print("結果：", summarize(manifest), flush=True)
    print("對照圖：", write_sheets(run_dir, crop=face_crop), flush=True)


if __name__ == "__main__":  # pragma: no cover
    _main()
