"""Blur-and-restore benchmark for opencv_enhance: degrade sharp pictures in known ways, restore them, score against the original.

CPU only, no model, no network. The test pictures are the scene thumbnails (training/scenes/thumbs, no people). Scores are
PSNR (dB) and SSIM against the untouched original, so a method only counts as better if it moves toward the original, not
if it merely looks crisper. "oracle" rows use the true blur kernel: an upper bound no real picture gives you.

    ComfyUI\.venv\Scripts\python.exe training\restore_bench.py [--limit 12] [--out outputs/reports/restore_bench.json]

--mosaic pixelates a square in the middle of each test picture itself (the bench always starts from the clean picture;
it is not a tool for pictures that arrive censored) and scores how close each method gets to what was there. Use it on
pictures without people: --images <folder> (searched recursively), default the scene thumbnails.

    ComfyUI\.venv\Scripts\python.exe training\restore_bench.py --mosaic --images projects\asset_library\images\place

--old is for old / poor quality pictures with people: each picture is shrunk 4x (and, for "old_photo", blurred, given
noise, JPEG damage and a faded colour cast), brought back with upscalers and the face restorers, and scored on the
whole picture, on the faces, and on whether the faces are still the same people (InsightFace similarity).
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import opencv_enhance as cv  # noqa: E402

THUMBS = os.path.join(cv.REPO_ROOT, "training", "scenes", "thumbs")


def motion_psf(length, angle):
    cv2, np = cv._libs()
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1)
    k = cv2.warpAffine(k, rot, (length, length))
    return k / k.sum()


def degradations():
    """name -> (function image->image, the true PSF or None when it is not a convolution)."""
    cv2, np = cv._libs()
    g2, m15 = cv.gaussian_psf(2.0), motion_psf(15, 20)

    def conv(psf):
        return lambda im: cv2.filter2D(im, -1, psf, borderType=cv2.BORDER_REFLECT)

    def small(im):
        h, w = im.shape[:2]
        return cv2.resize(cv2.resize(im, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)

    def jpeg(im):
        return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 12])[1], cv2.IMREAD_COLOR)

    return {
        "gaussian_s2": (conv(g2), g2),
        "motion_15px": (conv(m15), m15),
        "down4_up": (small, None),
        "jpeg_q12": (jpeg, None),
    }


def methods(psf):
    """name -> restore function. 'blind' ones know nothing about the degradation."""
    cv2, np = cv._libs()
    out = {
        "none": lambda im: im,
        "sharpen_0.5": lambda im: cv._sharpen(im, 0.5),
        "sharpen_1.0": lambda im: cv._sharpen(im, 1.0),
        "deblur_0.4 (blind RL)": lambda im: cv._deblur(im, 0.4),
        "deblur_0.7 (blind RL)": lambda im: cv._deblur(im, 0.7),
        "denoise+sharpen": lambda im: cv._sharpen(cv._denoise(im, 0.3), 0.6),
        "denoise+deblur": lambda im: cv._deblur(cv._denoise(im, 0.3), 0.4),
    }
    if psf is not None:
        out["RL oracle"] = lambda im: cv.deconvolve_lightness(im, lambda y: cv.richardson_lucy(y, psf, 30))
        out["Wiener oracle k=.01"] = lambda im: cv.deconvolve_lightness(im, lambda y: cv.wiener(y, psf, 0.01))
        out["Wiener oracle k=.001"] = lambda im: cv.deconvolve_lightness(im, lambda y: cv.wiener(y, psf, 0.001))
    return out


def score(a, b):
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim

    return psnr(a, b, data_range=255), ssim(a, b, channel_axis=2, data_range=255)


def run(limit):
    _, np = cv._libs()
    paths = sorted(glob.glob(os.path.join(THUMBS, "*.jpg")))[:limit]
    if not paths:
        raise SystemExit(f"no pictures in {THUMBS}")
    table = {}
    for path in paths:
        original = cv.read(path)
        for dname, (degrade, psf) in degradations().items():
            blurred = degrade(original)
            for mname, fn in methods(psf).items():
                p, s = score(original, fn(blurred))
                table.setdefault(dname, {}).setdefault(mname, []).append((p, s))
    return len(paths), {d: {m: (round(float(np.mean([x[0] for x in v])), 2), round(float(np.mean([x[1] for x in v])), 4)) for m, v in ms.items()} for d, ms in table.items()}


SR_DIR = os.path.join(cv.REPO_ROOT, "models", "superres")
SR_MODELS = (("espcn", "ESPCN_x4.pb"), ("fsrcnn", "FSRCNN_x4.pb"), ("lapsrn", "LapSRN_x4.pb"), ("edsr", "EDSR_x4.pb"))


def run_superres(limit):
    """Area-downscale each picture 4x, bring it back 4x with bicubic / Lanczos / each dnn_superres model, score vs the original."""
    import time

    cv2, np = cv._libs()
    nets = {}
    for name, file in SR_MODELS:
        path = os.path.join(SR_DIR, file)
        if os.path.isfile(path):
            net = cv2.dnn_superres.DnnSuperResImpl_create()
            net.readModel(path)
            net.setModel(name, 4)
            nets[name] = net
    paths = sorted(glob.glob(os.path.join(THUMBS, "*.jpg")))[:limit]
    rows = {}
    for path in paths:
        original = cv.read(path)
        h, w = original.shape[:2]
        small = cv2.resize(original, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        tries = {
            "bicubic": lambda im: cv2.resize(im, (w, h), interpolation=cv2.INTER_CUBIC),
            "lanczos": lambda im: cv2.resize(im, (w, h), interpolation=cv2.INTER_LANCZOS4),
            "bicubic+sharpen": lambda im: cv._sharpen(cv2.resize(im, (w, h), interpolation=cv2.INTER_CUBIC), 0.5),
        }
        tries.update({name: (lambda im, n=net: n.upsample(im)) for name, net in nets.items()})
        for name, fn in tries.items():
            start = time.perf_counter()
            result = fn(small)
            rows.setdefault(name, []).append((*score(original, result), time.perf_counter() - start))
    return len(paths), {k: tuple(round(float(np.mean([x[i] for x in v])), d) for i, d in ((0, 2), (1, 4), (2, 3))) for k, v in rows.items()}


MOSAIC_BLOCKS = (4, 8, 16)
MOSAIC_SIDE = 256  # the pixelated square, in pixels (smaller for a smaller picture), a multiple of every block size
ULTRASHARP = os.path.join(cv.REPO_ROOT, "ComfyUI", "models", "upscale_models", "4x-UltraSharp.pth")


def mosaic_box(width, height):
    """(left, top, side) of the square in the middle that gets pixelated."""
    step = max(MOSAIC_BLOCKS)
    side = min(MOSAIC_SIDE, width, height) // step * step
    return (width - side) // 2, (height - side) // 2, side


def _ultrasharp():
    """4x-UltraSharp on the CPU as image -> image, or None when torch / spandrel / the weights are not there."""
    try:
        import numpy as np
        import torch
        from spandrel import ModelLoader
    except ImportError:
        return None
    if not os.path.isfile(ULTRASHARP):
        return None
    model = ModelLoader(device="cpu").load_from_file(ULTRASHARP).eval()

    def up(im):
        x = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1])).permute(2, 0, 1).float()[None] / 255
        with torch.no_grad():
            y = model(x).clamp(0, 1)[0].permute(1, 2, 0).numpy()
        return (y[:, :, ::-1] * 255).round().astype(np.uint8)

    return up


def run_mosaic(limit, folder):
    """{block: {method: (PSNR, SSIM)}} over the pixelated square only. 'mosaic' is leaving it as it is."""
    cv2, np = cv._libs()
    pattern = os.path.join(folder, "**", "*")
    paths = sorted(p for p in glob.glob(pattern, recursive=True) if p.lower().endswith((".jpg", ".jpeg", ".png")))[:limit]
    if not paths:
        raise SystemExit(f"no pictures in {folder}")
    upscalers = {}
    for name, file in SR_MODELS:
        path = os.path.join(SR_DIR, file)
        if os.path.isfile(path):
            net = cv2.dnn_superres.DnnSuperResImpl_create()
            net.readModel(path)
            net.setModel(name, 4)
            upscalers[name] = net.upsample
    sharp = _ultrasharp()
    if sharp is not None:
        upscalers["ultrasharp"] = sharp
    table = {}
    for path in paths:
        picture = cv.read(path)
        left, top, side = mosaic_box(picture.shape[1], picture.shape[0])
        original = picture[top : top + side, left : left + side]
        hole = np.zeros(picture.shape[:2], np.uint8)
        hole[top : top + side, left : left + side] = 255
        for block in MOSAIC_BLOCKS:
            cells = cv2.resize(original, (side // block, side // block), interpolation=cv2.INTER_AREA)

            def back(im, size=side):
                return cv2.resize(im, (size, size), interpolation=cv2.INTER_CUBIC)

            tries = {
                "mosaic": lambda: cv2.resize(cells, (side, side), interpolation=cv2.INTER_NEAREST),
                "bicubic": lambda: back(cells),
                "lanczos": lambda: cv2.resize(cells, (side, side), interpolation=cv2.INTER_LANCZOS4),
                # fills from the surroundings and ignores what the blocks say
                "inpaint (surroundings)": lambda: cv2.inpaint(picture, hole, 5, cv2.INPAINT_TELEA)[
                    top : top + side, left : left + side
                ],
            }
            tries.update({name: (lambda f=fn: back(f(cells))) for name, fn in upscalers.items()})
            for name, fn in tries.items():
                table.setdefault(block, {}).setdefault(name, []).append((*score(original, fn()), path))
    return paths, table


def mosaic_report(limit, folder, out):
    import numpy as np

    cv2, _ = cv._libs()
    paths, table = run_mosaic(limit, folder)
    result = {}
    print(f"mosaic restoration, scored inside the pixelated square ({len(paths)} pictures from {folder}, CPU)")
    for block, methods_ in table.items():
        result[block] = {
            m: (round(float(np.mean([x[0] for x in v])), 2), round(float(np.mean([x[1] for x in v])), 4))
            for m, v in methods_.items()
        }
        print(f"\nblock {block} px")
        for m, (p, s) in sorted(result[block].items(), key=lambda kv: -kv[1][0]):
            print(f"  {m:24s} PSNR {p:6.2f} dB  SSIM {s:.4f}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump({"pictures": len(paths), "folder": folder, "psnr_ssim": result}, open(out, "w", encoding="utf-8"), indent=1)


def small_degradations():
    """name -> function(picture) returning the picture a restorer gets: a quarter of the size, damaged."""
    cv2, np = cv._libs()

    def low(im):
        h, w = im.shape[:2]
        return cv2.resize(im, (w // 4, h // 4), interpolation=cv2.INTER_AREA)

    def old_photo(im):
        small = low(cv2.GaussianBlur(im, (0, 0), 1.5)).astype(np.float32)
        small += np.random.default_rng(7).normal(0, 6, small.shape[:2])[..., None]  # grain
        small = (small - 128) * 0.8 + 128 + np.array([-12, 0, 8], np.float32)  # faded, yellowed (BGR)
        small = np.clip(small, 0, 255).astype(np.uint8)
        return cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 35])[1], cv2.IMREAD_COLOR)

    return {"low_resolution": low, "old_photo": old_photo}


def old_methods(upscalers, restore):
    """name -> function(small picture, full size (w, h)) returning a full size picture. upscalers: name -> x4 function;
    restore: function(picture, model key) -> picture with its faces restored, or None."""
    cv2, _ = cv._libs()

    def fit(im, size):
        return cv2.resize(im, size, interpolation=cv2.INTER_CUBIC)

    out = {"bicubic": fit}
    out["denoise + bicubic"] = lambda im, size: fit(cv._denoise(im, 0.5), size)
    for name, up in upscalers.items():
        out[name] = lambda im, size, up=up: fit(up(im), size)
    if restore is not None:
        for base in ("bicubic", *upscalers):
            for key in ("gfpgan", "codeformer"):
                out[f"{base} + {key}"] = lambda im, size, f=out[base], key=key: restore(f(im, size), key)
    return out


def _dnn(name, file):
    cv2, _ = cv._libs()
    path = os.path.join(SR_DIR, file)
    if not os.path.isfile(path):
        return None
    net = cv2.dnn_superres.DnnSuperResImpl_create()
    net.readModel(path)
    net.setModel(name, 4)
    return net.upsample


def _remember_last(up):
    """The same small picture goes through an upscaler once, however many methods start from its result."""
    last = []

    def cached(im):
        if not last or last[0] is not im:
            last[:] = [im, up(im)]
        return last[1]

    return cached


def run_old(limit, folder, keep=None):
    """Prints and returns {degradation: {method: {psnr, ssim, face_psnr, identity, faces}}}. keep = a folder to save
    every restored picture in."""
    import face_restore as fr
    import face_similarity as fs

    cv2, np = cv._libs()
    pattern = os.path.join(folder, "**", "*")
    paths = sorted(p for p in glob.glob(pattern, recursive=True) if p.lower().endswith((".jpg", ".jpeg", ".png")))[:limit]
    if not paths:
        raise SystemExit(f"no pictures in {folder}")
    nets = (("edsr", _dnn("edsr", "EDSR_x4.pb")), ("ultrasharp", _ultrasharp()))
    upscalers = {name: _remember_last(up) for name, up in nets if up}
    restorers = [k for k in ("gfpgan", "codeformer") if fr.status(k)[0]]

    def restore(picture, key):
        return fr.restore_faces(picture, fs._get_app().get(picture), key) if key in restorers else picture

    table = {}
    for index, path in enumerate(paths):
        original = cv.read(path)
        original = original[: original.shape[0] // 4 * 4, : original.shape[1] // 4 * 4]
        size = (original.shape[1], original.shape[0])
        people = [f for f in fs._get_app().get(original) if f.det_score >= 0.5]
        for dname, degrade in small_degradations().items():
            small = degrade(original)
            for mname, fn in old_methods(upscalers, restore if restorers else None).items():
                result = fn(small, size)
                row = table.setdefault(dname, {}).setdefault(mname, {"psnr": [], "ssim": [], "face_psnr": [], "identity": []})
                p, q = score(original, result)
                row["psnr"].append(p)
                row["ssim"].append(q)
                found = fs._get_app().get(result)
                for face in people:
                    x1, y1, x2, y2 = (max(0, int(v)) for v in face.bbox)
                    mse = np.mean((original[y1:y2, x1:x2].astype(float) - result[y1:y2, x1:x2]) ** 2)
                    row["face_psnr"].append(10 * np.log10(255**2 / max(mse, 1e-6)))
                    # the same face in the result: the nearest centre; none found there counts as similarity 0
                    centre = (face.bbox[:2] + face.bbox[2:]) / 2
                    near = [f for f in found if np.linalg.norm((f.bbox[:2] + f.bbox[2:]) / 2 - centre) < (x2 - x1) / 2]
                    row["identity"].append(float(face.normed_embedding @ near[0].normed_embedding) if near else 0.0)
                if keep:
                    os.makedirs(keep, exist_ok=True)
                    cv.write(os.path.join(keep, f"{index:02d}_{dname}_{mname.replace(' ', '')}.png"), result)
        print(f"  {index + 1}/{len(paths)} {os.path.basename(path)}: {len(people)} face(s)", flush=True)
    result = {
        d: {m: {k: round(float(np.mean(v)), 4) if v else None for k, v in row.items()} for m, row in ms.items()}
        for d, ms in table.items()
    }
    for d, ms in result.items():
        print(f"\n{d}  ({len(paths)} pictures)   whole PSNR / SSIM | face PSNR | same person")
        for m, r in sorted(ms.items(), key=lambda kv: -(kv[1]["identity"] or 0)):
            print(f"  {m:24s} {r['psnr']:6.2f} / {r['ssim']:.4f} | {r['face_psnr'] or 0:6.2f} | {r['identity'] or 0:.3f}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--superres", action="store_true", help="score the dnn_superres models in models/superres instead")
    ap.add_argument("--mosaic", action="store_true", help="pixelate a square in each picture and score ways to restore it")
    ap.add_argument("--images", default=THUMBS, help="test pictures for --mosaic (no people), searched recursively")
    ap.add_argument("--old", action="store_true", help="old / poor quality pictures with people (needs --images)")
    ap.add_argument("--keep", default=None, help="with --old: save every restored picture in this folder")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(cv.REPO_ROOT, "outputs", "reports", "restore_bench.json"))
    args = ap.parse_args()
    if args.old:
        out = args.out
        if out == ap.get_default("out"):
            out = os.path.join(os.path.dirname(out), "old_quality_bench.json")
        result = run_old(args.limit, args.images, args.keep)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        json.dump({"folder": args.images, "results": result}, open(out, "w", encoding="utf-8"), indent=1)
        return
    if args.mosaic:
        out = args.out
        if out == ap.get_default("out"):
            out = os.path.join(os.path.dirname(out), "mosaic_bench.json")
        mosaic_report(args.limit, args.images, out)
        return
    if args.superres:
        n, result = run_superres(args.limit)
        print(f"4x super-resolution from a 4x area-downscaled picture ({n} pictures, CPU)")
        for m, (p, s, t) in sorted(result.items(), key=lambda kv: -kv[1][0]):
            print(f"  {m:16s} PSNR {p:6.2f} dB  SSIM {s:.4f}  {t * 1000:7.1f} ms/picture")
        return
    n, result = run(args.limit)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"pictures": n, "psnr_ssim": result}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for d, ms in result.items():
        print(f"\n{d}  ({n} pictures)")
        for m, (p, s) in sorted(ms.items(), key=lambda kv: -kv[1][0]):
            print(f"  {m:28s} PSNR {p:6.2f} dB  SSIM {s:.4f}")


if __name__ == "__main__":
    main()
