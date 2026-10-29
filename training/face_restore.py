"""Face restoration for the face-swap tab: GFPGAN 1.4 or CodeFormer (ONNX, through onnxruntime on the CPU).

inswapper_128 works at 128 pixels, so a swapped face comes out soft. These two models take a 512-pixel aligned crop of a face
and give back a sharper one; the crop is pasted back with a feathered mask and blended with the unrestored face by `strength`
(1.0 = all restored). A restorer invents detail, so it can pull the face a little away from the source: the swap measures the
similarity again afterwards and the page shows it.

The files are not downloaded by the program (like the swap model): the ONNX conversions come from the facefusion-assets
release (see MODELS) and are put in ComfyUI/models/facerestore_models. Licences: GFPGAN is Apache-2.0; CodeFormer is S-Lab
non-commercial (research only), like the swap model, so output made with it cannot be used commercially.

numpy / cv2 are imported inside the functions that need them, so the pure parts can be tested without them. No gradio.
"""

import os

import generate_character as gc

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(REPO_ROOT, "ComfyUI", "models", "facerestore_models")
ASSETS = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/"
MODELS = {
    "gfpgan": {"file": "gfpgan_1.4.onnx", "bytes": 340_299_087, "label": "GFPGAN 1.4（Apache-2.0）"},
    "codeformer": {"file": "codeformer.onnx", "bytes": 376_951_650, "label": "CodeFormer（S-Lab 非商用）"},
}
CHOICES = [(m["label"], key) for key, m in MODELS.items()]
SIZE = 512
# where the five face landmarks (eyes, nose tip, mouth corners) sit in a 512 x 512 FFHQ-aligned crop, as fractions
FFHQ_TEMPLATE = (
    (0.37691676, 0.46864664), (0.62285697, 0.46912813), (0.50123859, 0.61331904),
    (0.39308822, 0.72541100), (0.61150205, 0.72490465),
)  # fmt: skip
CODEFORMER_FIDELITY = 0.7  # 0 = most restored, 1 = closest to the input; 0.7 keeps the swapped identity
_sessions = {}


def model_path(key, directory=None):
    directory = directory or MODEL_DIR  # looked up at call time
    return os.path.join(directory, MODELS[key]["file"])


def status(key, directory=None):
    """(ok, message): whether the model file is there and complete; the message says how to get it when it is not."""
    if key not in MODELS:
        raise gc.UsageError(f"沒有這個臉部修復模型：{key}")
    path = model_path(key, directory)
    meta = MODELS[key]
    if not os.path.isfile(path):
        return False, f"還沒有臉部修復模型 {meta['label']}：請自己下載 {ASSETS}{meta['file']} 到 {path}"
    if os.path.getsize(path) < meta["bytes"] * 0.98:
        return (
            False,
            f"{meta['file']} 只有 {os.path.getsize(path):,} bytes，應該約 {meta['bytes']:,}：下載沒完成，請重新下載。",
        )
    return True, f"{meta['label']} 就緒"


def feather_mask(size=SIZE, margin=0.12, blur=0.25):
    """A float mask the size of the crop: 1 inside, falling to 0 over the outer `blur` fraction, nothing within `margin`."""
    import cv2
    import numpy as np

    mask = np.zeros((size, size), np.float32)
    m = int(size * margin)
    mask[m : size - m, m : size - m] = 1.0
    k = int(size * blur) // 2 * 2 + 1
    return cv2.GaussianBlur(mask, (k, k), 0)


def align_matrix(kps, size=SIZE):
    """2x3 matrix that maps the picture onto a size x size aligned crop (similarity transform from the five landmarks)."""
    import cv2
    import numpy as np

    template = np.array(FFHQ_TEMPLATE, np.float32) * size
    matrix, _ = cv2.estimateAffinePartial2D(np.asarray(kps, np.float32), template, method=cv2.LMEDS)
    if matrix is None:
        raise gc.UsageError("臉部修復：算不出臉的對齊（關鍵點不夠清楚）")
    return matrix


def _session(key, directory):
    directory = directory or MODEL_DIR
    if (key, directory) not in _sessions:
        import onnxruntime as ort

        _sessions[(key, directory)] = ort.InferenceSession(
            model_path(key, directory), providers=["CPUExecutionProvider"]
        )
    return _sessions[(key, directory)]


def restore_crop(session, crop_bgr, key):
    """Run the model on one 512 x 512 BGR crop (uint8) and return the restored crop (uint8, BGR)."""
    import numpy as np

    x = crop_bgr[:, :, ::-1].astype(np.float32) / 255.0
    x = ((x - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32)
    feed = {"input": x}
    if key == "codeformer":
        feed["weight"] = np.array(CODEFORMER_FIDELITY, np.float64)
    y = session.run(["output"], feed)[0][0]
    y = (np.clip(y, -1, 1) + 1) / 2 * 255.0
    return np.ascontiguousarray(y.transpose(1, 2, 0)[:, :, ::-1]).round().astype(np.uint8)


def paste_back(frame, restored, matrix, strength, mask=None):
    """Put the restored crop back into `frame` through the inverse of `matrix`, feathered, blended by `strength` (0..1)."""
    import cv2
    import numpy as np

    h, w = frame.shape[:2]
    inverse = cv2.invertAffineTransform(matrix)
    back = cv2.warpAffine(restored, inverse, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    weight = cv2.warpAffine(feather_mask() if mask is None else mask, inverse, (w, h), borderValue=0)
    weight = (np.clip(weight, 0, 1) * float(strength))[:, :, None]
    return (back.astype(np.float32) * weight + frame.astype(np.float32) * (1 - weight)).round().astype(np.uint8)


def restore_faces(frame, faces, key="gfpgan", strength=0.7, *, directory=None, session=None):
    """`frame` (BGR uint8) with each of `faces` (insightface faces with .kps) restored by model `key`; returns the new frame."""
    if not 0 < float(strength) <= 1:
        raise gc.UsageError("臉部修復的強度要在 0 到 1 之間（不含 0）")
    import cv2

    ok, message = (True, "") if session is not None else status(key, directory)
    if not ok:
        raise gc.UsageError(message)
    session = session or _session(key, directory)
    out = frame
    for face in faces:
        matrix = align_matrix(face.kps)
        crop = cv2.warpAffine(out, matrix, (SIZE, SIZE), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        out = paste_back(out, restore_crop(session, crop, key), matrix, strength)
    return out
