"""OpenPose skeletons with a chosen head turn, to put a face at a known angle for the face-swap checks.

The head is a circle seen from above: nose straight ahead, eyes 25 degrees to each side of it, ears 90 degrees to each side.
Turning the head by `yaw` moves all five points round that circle; a point behind the circle's middle is hidden (the far ear
once the head is turned past about 20 degrees). `pitch` shifts the face points up or down against the ears. The body is a
fixed, frontal upper body (arms down, hips and legs hidden), so the ControlNet gets one clear thing to follow: the head.

Keypoint order is the OpenPose 18-point body layout of pose_skeletons.py. Plain Python here; render() in pose_skeletons.py
draws the PNG (it needs torch through controlnet_aux).
"""

import json
import math
import os

import pose_skeletons

HEAD_CENTER = (0.5, 0.28)
HEAD_RADIUS = 0.12  # of the canvas width: ears about 200 px apart on the 832 px canvas, a head that fills the frame like a portrait
EYE_ANGLE, EYE_RADIUS = 25, 0.9
HIDDEN_BELOW = -0.2  # cos of the angle round the circle under which a point is behind the head
PITCH_SHIFT = 0.045  # canvas height moved by 30 degrees of pitch


def head_keypoints(yaw=0, pitch=0):
    """{index: (x, y, visible)} for nose 0, eyes 14/15 and ears 16/17. yaw > 0 turns the face toward the right of the picture;
    pitch > 0 looks up, < 0 looks down (degrees)."""
    cx, cy = HEAD_CENTER
    shift = -pitch / 30 * PITCH_SHIFT
    points = {}
    for index, (angle, radius, dy) in {
        0: (yaw, 1.0, 0.012 + shift),
        14: (yaw - EYE_ANGLE, EYE_RADIUS, -0.012 + shift * 0.5),
        15: (yaw + EYE_ANGLE, EYE_RADIUS, -0.012 + shift * 0.5),
        16: (yaw - 90, 1.0, 0.0),
        17: (yaw + 90, 1.0, 0.0),
    }.items():
        a = math.radians(angle)
        points[index] = (cx + HEAD_RADIUS * radius * math.sin(a), cy + dy, math.cos(a) >= HIDDEN_BELOW)
    return points


def body_keypoints(yaw=0, pitch=0):
    """The 18 keypoints as the flat [x, y, c] list OpenPose JSON uses."""
    fixed = {
        1: (0.5, 0.46), 2: (0.28, 0.52), 3: (0.22, 0.70), 4: (0.23, 0.88),
        5: (0.72, 0.52), 6: (0.78, 0.70), 7: (0.77, 0.88),
    }  # fmt: skip
    points = {i: (x, y, True) for i, (x, y) in fixed.items()}
    points.update(head_keypoints(yaw, pitch))
    flat = []
    for i in range(18):
        x, y, visible = points.get(i, (0.0, 0.0, False))
        flat += [round(x, 4), round(y, 4), 1.0 if visible else 0.0]
    return flat


def write(out_dir, name, yaw, pitch=0, render=False):
    """Write <name>.json (and <name>.png with render=True) in `out_dir`; returns the JSON path."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name + ".json")
    data = {
        "tag": name, "camera": f"head turned {yaw} deg, pitch {pitch} deg", "source": "head_skeletons.py",
        "canvas": "portrait", "canvas_width": pose_skeletons.CANVAS_W, "canvas_height": pose_skeletons.CANVAS_H,
        "people": [{"pose_keypoints_2d": body_keypoints(yaw, pitch)}],
    }  # fmt: skip
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    if render:
        pose_skeletons.render(path, os.path.join(out_dir, name + ".png"))
    return path
