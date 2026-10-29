"""Face enactment (head angle + expression control) for the face-swap tab, through LivePortrait.

Why this exists. inswapper_128 only takes an identity vector from the source face (measured, see face_swap.py), so what goes
wrong on a side-on or open-mouthed target is the TARGET: the swap model bends the face. The fix is to change the target for
the swap and change it back afterwards: re-enact the target so it has the head angle and expression of a frontal, closed-mouth
face (`reenact(target, frontal_face)`), swap, then re-enact the swapped picture with the original target as the driver so the
original angle and expression come back (`reenact(swapped, target)`).

LivePortrait (https://github.com/KwaiVGI/LivePortrait, MIT code; its face detector is InsightFace buffalo_l, whose licence is
research / non-commercial, like everything else on this tab) lives in its own folder with its own venv, like SadTalker and
MuseTalk, and is run as a subprocess: its pinned requirements do not belong in ComfyUI\\.venv. It is image-driven here: one
source picture, one driving picture, absolute motion (the source takes the driving picture's angle and expression).

No gradio and no torch here: this module only builds command lines, so it runs under any interpreter.
"""

import glob
import os
import shutil
import subprocess
import tempfile

import generate_character as gc

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LP_DIR = os.path.join(REPO_ROOT, "LivePortrait")
LP_PYTHON = os.path.join(LP_DIR, ".venv", "Scripts", "python.exe")
LP_SCRIPT = os.path.join(LP_DIR, "inference.py")
LP_WEIGHTS = os.path.join(LP_DIR, "pretrained_weights")
LP_REPO_URL = "https://github.com/KwaiVGI/LivePortrait"
LP_WEIGHTS_REPO = "KlingTeam/LivePortrait"
# files whose absence means the weights were not downloaded (paths inside LP_WEIGHTS)
LP_REQUIRED_WEIGHTS = (
    os.path.join("liveportrait", "base_models", "appearance_feature_extractor.pth"),
    os.path.join("liveportrait", "base_models", "motion_extractor.pth"),
    os.path.join("liveportrait", "base_models", "spade_generator.pth"),
    os.path.join("liveportrait", "base_models", "warping_module.pth"),
    os.path.join("liveportrait", "retargeting_models", "stitching_retargeting_module.pth"),
    os.path.join("liveportrait", "landmark.onnx"),
    os.path.join("insightface", "models", "buffalo_l", "det_10g.onnx"),
    os.path.join("insightface", "models", "buffalo_l", "2d106det.onnx"),
)
TIMEOUT_SECONDS = 600
REGION = "pose"  # "all" also copies the driving expression: measured much worse (similarity 0.23 vs 0.73), see CHANGELOG


def status(root=LP_DIR):
    """(ok, message): whether LivePortrait is installed with its weights; the message says what is missing."""
    python = os.path.join(root, ".venv", "Scripts", "python.exe")
    weights = os.path.join(root, "pretrained_weights")
    if not os.path.isfile(os.path.join(root, "inference.py")):
        return False, f"還沒有 LivePortrait：請 git clone {LP_REPO_URL} 到 {root}"
    if not os.path.isfile(python):
        return False, f"LivePortrait 還沒有自己的 Python 環境（{python}）"
    missing = [p for p in LP_REQUIRED_WEIGHTS if not os.path.isfile(os.path.join(weights, p))]
    if missing:
        return False, f"LivePortrait 缺權重檔：{', '.join(missing)}（{LP_WEIGHTS_REPO} 下載到 {weights}）"
    return True, "LivePortrait 就緒"


def command(source, driving, out_dir, *, python=LP_PYTHON, script=LP_SCRIPT, stitching=True, region=REGION):
    """The command line that makes `source` take the head angle (region "pose") or angle and expression ("all") of `driving`
    (absolute motion), pasted back onto the full source picture. fp16 stays off: on a Turing / Blackwell card half precision
    has produced black boxes."""
    return [
        python, script,
        "-s", os.path.abspath(source), "-d", os.path.abspath(driving), "-o", os.path.abspath(out_dir),
        "--no_flag_relative_motion", "--animation_region", region,
        "--flag_pasteback", "--flag_do_crop",
        "--flag_stitching" if stitching else "--no_flag_stitching",
        "--no_flag_use_half_precision",
    ]  # fmt: skip


def _produced(out_dir):
    """The picture LivePortrait wrote: <source>--<driving>.jpg (the *_concat one is a side-by-side for humans)."""
    pictures = [p for p in glob.glob(os.path.join(out_dir, "*")) if p.lower().endswith((".jpg", ".png"))
                and "_concat" not in os.path.basename(p)]  # fmt: skip
    return pictures[0] if len(pictures) == 1 else None


def reenact(source, driving, out_path, *, stitching=True, run=subprocess.run, ready=None):
    """Write `source` re-enacted to the head angle / expression of `driving` to `out_path` (a PNG or JPG) and return it.
    Raises gc.UsageError (Chinese) when LivePortrait is not installed or finds no face; `run` and `ready` are for tests."""
    ok, message = status() if ready is None else ready
    if not ok:
        raise gc.UsageError(message)
    work = tempfile.mkdtemp(prefix="liveportrait_")
    try:
        done = run(command(source, driving, work, stitching=stitching), cwd=LP_DIR, capture_output=True, text=True,
                   timeout=TIMEOUT_SECONDS, encoding="utf-8", errors="replace")  # fmt: skip
        made = _produced(work)
        if done.returncode != 0 or made is None:
            tail = " ".join((done.stdout + done.stderr).strip().splitlines()[-3:])
            if "No face detected" in done.stdout + done.stderr:
                raise gc.UsageError("角度／表情校正：LivePortrait 在圖裡找不到臉")
            raise gc.UsageError(f"角度／表情校正失敗（LivePortrait 結束代碼 {done.returncode}）：{tail[-300:]}")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        shutil.move(made, out_path)
        return out_path
    finally:
        shutil.rmtree(work, ignore_errors=True)
