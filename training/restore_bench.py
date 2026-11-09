"""Blur-and-restore benchmark for opencv_enhance: degrade sharp pictures in known ways, restore them, score against the original.

CPU only, no model, no network. The test pictures are the scene thumbnails (training/scenes/thumbs, no people). Scores are
PSNR (dB) and SSIM against the untouched original, so a method only counts as better if it moves toward the original, not
if it merely looks crisper. "oracle" rows use the true blur kernel: an upper bound no real picture gives you.

    ComfyUI\.venv\Scripts\python.exe training\restore_bench.py [--limit 12] [--out outputs/reports/restore_bench.json]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--superres", action="store_true", help="score the dnn_superres models in models/superres instead")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(cv.REPO_ROOT, "outputs", "reports", "restore_bench.json"))
    args = ap.parse_args()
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
