"""OpenCV finishing touches for the Qwen agent: measure a picture, then sharpen / denoise / grade / upscale it on the CPU.

Nothing here touches the graphics card, the network or a model, and nothing changes a picture's content: every operation is a
pixel filter, so a picture that passed the content check stays what it was. The original is never overwritten; each result is
a new file under outputs/opencv/. numpy and cv2 are imported on first use so this module (and the offline test environment,
which has neither) can import it; they live in ComfyUI\\.venv.
"""

import os
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "outputs", "opencv")
MAX_OPS = 4
MAX_SIDE = 4096  # upscale stops here; a bigger file is slow to look at and to review
MIN_STRENGTH, MAX_STRENGTH, DEFAULT_STRENGTH = 0.1, 1.0, 0.5

OPS = {
    "sharpen": "unsharp mask: crisper edges and texture",
    "deblur": "Richardson-Lucy deconvolution on lightness, assumes a Gaussian blur: recovers a soft or out-of-focus picture",
    "denoise": "remove colour noise and grain, keeps edges",
    "contrast": "local contrast (CLAHE on lightness): more depth in flat or hazy pictures",
    "auto_levels": "stretch the tonal range: fixes a dull, washed-out picture",
    "warm": "shift the white balance warmer (golden light)",
    "cool": "shift the white balance cooler (blue hour)",
    "vibrance": "raise the saturation, muted colours more than strong ones",
    "vignette": "darken the corners softly to pull the eye to the centre",
    "grain": "add fine film grain: a less plastic, more photographic look",
    "upscale": "double the size with Lanczos resampling (up to 4096 px on the long side)",
}  # fmt: skip


def _libs():
    import cv2
    import numpy as np

    return cv2, np


def read(path):
    """BGR uint8 array. np.fromfile because cv2.imread cannot open a path with Chinese characters on Windows."""
    cv2, np = _libs()
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read the picture: {os.path.basename(path)}")
    return image


def write(path, image):
    cv2, _ = _libs()
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("cannot encode the picture")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    buffer.tofile(path)


def measure(path):
    """Numbers an agent can reason about: brightness / contrast 0-255, sharpness (Laplacian variance), saturation 0-255,
    warmth (red minus blue mean, negative is cool), and the size."""
    cv2, np = _libs()
    image = read(path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # sharpness depends on size; measure on a fixed 512 px width so two pictures compare
    small = cv2.resize(gray, (512, max(1, round(gray.shape[0] * 512 / gray.shape[1]))), interpolation=cv2.INTER_AREA)
    return {
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "brightness": round(float(gray.mean()), 1),
        "contrast": round(float(gray.std()), 1),
        "sharpness": round(float(cv2.Laplacian(small, cv2.CV_64F).var()), 1),
        "saturation": round(float(hsv[..., 1].mean()), 1),
        "warmth": round(float(image[..., 2].mean() - image[..., 0].mean()), 1),
    }


def advice(m):
    """Which operations the numbers suggest, in the order they should run. An empty list means leave it alone."""
    ops = []
    if m["sharpness"] < 25:
        ops.append("deblur")  # very soft: deconvolution, then the unsharp mask is rarely needed
    elif m["sharpness"] < 60:
        ops.append("sharpen")
    if m["contrast"] < 45 or m["brightness"] < 70 or m["brightness"] > 185:
        ops.append("auto_levels")
    if m["saturation"] < 70:
        ops.append("vibrance")
    return ops


def _clamp(strength):
    return min(max(float(strength), MIN_STRENGTH), MAX_STRENGTH)


def _sharpen(image, s):
    cv2, _ = _libs()
    blur = cv2.GaussianBlur(image, (0, 0), 1.6)
    return cv2.addWeighted(image, 1 + 1.5 * s, blur, -1.5 * s, 0)


def gaussian_psf(sigma):
    cv2, _ = _libs()
    size = int(2 * round(3 * sigma) + 1)
    k = cv2.getGaussianKernel(size, sigma)
    return k @ k.T


def richardson_lucy(channel, psf, iterations=20):
    """RL deconvolution of one float32 channel in 0..1. Edge pixels are reflected so the border does not ring."""
    cv2, np = _libs()
    flipped = psf[::-1, ::-1]
    estimate = np.full_like(channel, 0.5)
    for _ in range(iterations):
        blurred = cv2.filter2D(estimate, -1, psf, borderType=cv2.BORDER_REFLECT)
        ratio = channel / np.maximum(blurred, 1e-4)
        estimate = estimate * cv2.filter2D(ratio, -1, flipped, borderType=cv2.BORDER_REFLECT)
    return np.clip(estimate, 0, 1)


def wiener(channel, psf, k=0.01):
    """Frequency-domain Wiener deconvolution of one float32 channel in 0..1; k is the noise-to-signal ratio."""
    cv2, np = _libs()
    pad = 16  # reflect-pad so the circular convolution does not wrap the picture's opposite edges
    padded = cv2.copyMakeBorder(channel, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    ph, pw = padded.shape
    kernel_p = np.zeros((ph, pw), np.float32)
    kernel_p[: psf.shape[0], : psf.shape[1]] = psf
    kernel_p = np.roll(kernel_p, (-(psf.shape[0] // 2), -(psf.shape[1] // 2)), axis=(0, 1))
    transfer = np.fft.fft2(kernel_p)
    restored = np.fft.ifft2(np.fft.fft2(padded) * np.conj(transfer) / (np.abs(transfer) ** 2 + k)).real
    return np.clip(restored[pad:-pad, pad:-pad], 0, 1).astype(np.float32)


def deconvolve_lightness(image, restore):
    """Run restore(channel 0..1) on the lightness only and keep the colour: three channels would triple the cost and shift hues."""
    cv2, np = _libs()
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y = restore(ycc[..., 0].astype(np.float32) / 255.0)
    ycc[..., 0] = np.clip(y * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def _deblur(image, s):
    psf = gaussian_psf(0.8 + 2.2 * s)
    return deconvolve_lightness(image, lambda y: richardson_lucy(y, psf, 20))


def _denoise(image, s):
    cv2, _ = _libs()
    h = 3 + 7 * s
    return cv2.fastNlMeansDenoisingColored(image, None, h, h, 7, 21)


def _contrast(image, s):
    cv2, _ = _libs()
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=1.0 + 2.5 * s, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)


def _auto_levels(image, s):
    cv2, np = _libs()
    out = image.astype(np.float32)
    clip = 0.5 + 1.5 * s  # percent of pixels allowed to clip at each end
    for c in range(3):
        low, high = np.percentile(image[..., c], (clip, 100 - clip))
        if high - low > 8:
            out[..., c] = (out[..., c] - low) * 255.0 / (high - low)
    mixed = out * s + image.astype(np.float32) * (1 - s) if s < 1 else out
    return np.clip(mixed, 0, 255).astype(np.uint8)


def _gain(image, blue, green, red):
    _, np = _libs()
    return np.clip(image.astype(np.float32) * np.array([blue, green, red], dtype=np.float32), 0, 255).astype(np.uint8)


def _warm(image, s):
    return _gain(image, 1 - 0.12 * s, 1 + 0.01 * s, 1 + 0.10 * s)


def _cool(image, s):
    return _gain(image, 1 + 0.12 * s, 1, 1 - 0.10 * s)


def _vibrance(image, s):
    cv2, np = _libs()
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0
    hsv[..., 1] = np.clip(255.0 * (sat + s * 0.5 * (1.0 - sat)), 0, 255)  # the less saturated a pixel, the more it gains
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _vignette(image, s):
    cv2, np = _libs()
    h, w = image.shape[:2]
    kernel = cv2.getGaussianKernel(w, w * 0.55) @ cv2.getGaussianKernel(h, h * 0.55).T
    mask = (kernel / kernel.max()).T.astype(np.float32)
    mask = 1 - s * 0.55 * (1 - mask)
    return np.clip(image.astype(np.float32) * mask[..., None], 0, 255).astype(np.uint8)


def _grain(image, s):
    _, np = _libs()
    noise = np.random.default_rng(0).normal(0, 12 * s, image.shape[:2]).astype(np.float32)  # fixed seed: same input, same output
    return np.clip(image.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)


def _upscale(image, s):
    cv2, _ = _libs()
    h, w = image.shape[:2]
    factor = min(2.0, MAX_SIDE / max(h, w))
    if factor <= 1.0:
        raise ValueError(f"the picture is already {max(h, w)} px on its long side (limit {MAX_SIDE})")
    return cv2.resize(image, (round(w * factor), round(h * factor)), interpolation=cv2.INTER_LANCZOS4)


FUNCS = {
    "sharpen": _sharpen, "deblur": _deblur, "denoise": _denoise, "contrast": _contrast, "auto_levels": _auto_levels, "warm": _warm,
    "cool": _cool, "vibrance": _vibrance, "vignette": _vignette, "grain": _grain, "upscale": _upscale,
}  # fmt: skip


def parse_ops(text):
    """'denoise, sharpen' -> ['denoise', 'sharpen']. Raises ValueError for an unknown name, too many, or a warm+cool pair."""
    names = [n.strip().lower() for n in str(text).replace("+", ",").replace(" ", ",").split(",") if n.strip()]
    if not names:
        raise ValueError(f"no operation given. Choose from: {', '.join(OPS)}.")
    bad = [n for n in names if n not in OPS]
    if bad:
        raise ValueError(f"unknown operation {bad[0]!r}. Choose from: {', '.join(OPS)}.")
    if len(names) > MAX_OPS:
        raise ValueError(f"at most {MAX_OPS} operations at once.")
    if "warm" in names and "cool" in names:
        raise ValueError("warm and cool cancel each other out: choose one.")
    return list(dict.fromkeys(names))


def apply(path, ops, strength=DEFAULT_STRENGTH, out_dir=None):
    """Run the operations in order on a copy of the picture and return the new file's path."""
    names = parse_ops(ops) if isinstance(ops, str) else list(ops)
    s = _clamp(strength)
    image = read(path)
    for name in names:
        image = FUNCS[name](image, s)
    out_dir = out_dir or OUT_DIR
    stem = os.path.splitext(os.path.basename(path))[0][:40]
    out = os.path.join(out_dir, f"{stem}_cv_{'-'.join(names)}_{int(time.time() * 1000) % 10**9}.png")
    write(out, image)
    return out
