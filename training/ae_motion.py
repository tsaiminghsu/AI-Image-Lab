"""After Effects-style keyframe animation expressions and presets for Director's Desk.

Pure FFmpeg filter/expression builders (zero external dependencies, tested offline):
- Text animations: fade, slide up/down (ease-out cubic), elastic pop-in (back-out), float, line cascade, typewriter
- Text style presets: classic outline, Netflix/Reels translucent pill box, yellow variety, warm gold, neon cyan
- Overlay animations: fade (RGBA alpha), slide left/right/bottom, gentle floating
- Camera / clip keyframe motion: smooth zoom in/out, pan left/right, handheld float, rhythmic pulse
- Generic piecewise keyframe expression compiler supporting linear / ease_in / ease_out / ease_in_out / back_out
"""

import drama_compose as dc

# ---------------------------------------------------------------- easing math (FFmpeg expression strings)

EASINGS = ("linear", "ease_in", "ease_out", "ease_in_out", "back_out")


def _ease_expr(u, easing="ease_out"):
    """Map normalized progress expression `u` in [0, 1] to an eased FFmpeg expression."""
    if easing == "linear":
        return u
    if easing == "ease_in":
        return f"({u})*({u})"
    if easing == "ease_in_out":
        return f"if(lt({u},0.5),2*({u})*({u}),1-pow(-2*({u})+2,2)/2)"
    if easing == "back_out":
        # Classic AE overshoot curve (s = 1.70158)
        return f"(1+2.70158*pow(({u})-1,3)+1.70158*pow(({u})-1,2))"
    # Default: ease_out cubic
    return f"(1-pow(1-({u}),3))"


def build_keyframe_expr(keyframes, prop, default_val=0.0, easing="ease_in_out", time_var="t"):
    """Compile sorted `[{"t": sec, prop: val}, ...]` into a piecewise FFmpeg expression."""
    pts = []
    for kf in keyframes or []:
        if prop in kf:
            pts.append((float(kf["t"]), float(kf[prop])))
    pts.sort(key=lambda item: item[0])
    if not pts:
        return f"{float(default_val):.4f}"
    if len(pts) == 1:
        return f"{pts[0][1]:.4f}"

    expr = f"{pts[-1][1]:.4f}"
    for i in range(len(pts) - 2, -1, -1):
        t0, v0 = pts[i]
        t1, v1 = pts[i + 1]
        span = max(t1 - t0, 1e-4)
        u = f"clip(({time_var}-{t0:.4f})/{span:.4f},0,1)"
        e = _ease_expr(u, easing)
        seg = f"({v0:.4f}+({v1 - v0:.4f})*{e})"
        expr = f"if(lte({time_var},{t1:.4f}),{seg},{expr})"
    t_first, v_first = pts[0]
    return f"if(lte({time_var},{t_first:.4f}),{v_first:.4f},{expr})"


# ---------------------------------------------------------------- presets

TEXT_ANIMATIONS = (
    "無",
    "淡入淡出",
    "上滑淡入",
    "下滑淡入",
    "彈性放大",
    "呼吸微動",
    "逐行浮現",
    "打字機",
)
DEFAULT_TEXT_ANIM = "淡入淡出"

TEXT_STYLE_PRESETS = {
    "經典白字黑邊": {"color": "white", "borderw": 5, "bordercolor": "black@0.88", "box": False},
    "半透黑底條": {"color": "white", "borderw": 0, "bordercolor": "black@0", "box": True,
                  "boxcolor": "black@0.62", "boxborderw": 16},
    "黃字綜藝": {"color": "0xFFE94E", "borderw": 6, "bordercolor": "black@0.95", "box": False},
    "暖金電影": {"color": "0xFFD166", "borderw": 3, "bordercolor": "0x1a1206@0.90", "box": False},
    "霓虹青": {"color": "0x5EF2FF", "borderw": 5, "bordercolor": "0x062038@0.95", "box": False},
}
DEFAULT_TEXT_STYLE = "經典白字黑邊"

OVERLAY_ANIMATIONS = (
    "無",
    "淡入淡出",
    "從左滑入",
    "從右滑入",
    "從下滑入",
    "懸浮呼吸",
)
DEFAULT_OVERLAY_ANIM = "無"

CAMERA_KEYFRAMES = (
    "無",
    "慢速推近（Zoom In）",
    "慢速拉遠（Zoom Out）",
    "左搖鏡（Pan Left）",
    "右搖鏡（Pan Right）",
    "手持微晃（Float）",
    "節奏彈跳（Pulse）",
)
DEFAULT_CAMERA_KEYFRAME = "無"

DEFAULT_ANIM_SECONDS = 0.35


# ---------------------------------------------------------------- text animation builders


def _fade_alpha_expr(start, end, dur):
    d = max(0.05, min(float(dur), max((end - start) / 2.2, 0.05)))
    return (
        f"if(lt(t,{start:.3f}),0,"
        f"if(lt(t,{start + d:.3f}),(t-{start:.3f})/{d:.3f},"
        f"if(gt(t,{end - d:.3f}),max(0,({end:.3f}-t)/{d:.3f}),1)))"
    )


def _style_args(style_name, font_scale=1.0):
    st = TEXT_STYLE_PRESETS.get(style_name) or TEXT_STYLE_PRESETS[DEFAULT_TEXT_STYLE]
    bw = max(0, int(round(st["borderw"] * font_scale)))
    parts = [f"fontcolor={st['color']}", f"borderw={bw}", f"bordercolor={st['bordercolor']}"]
    if st.get("box"):
        pad = max(6, int(round(st.get("boxborderw", 14) * font_scale)))
        parts += ["box=1", f"boxcolor={st['boxcolor']}", f"boxborderw={pad}"]
    return ":".join(parts)


def text_drawtext_filters(
    line_files,
    font,
    size,
    top_y,
    start,
    end,
    *,
    anim=DEFAULT_TEXT_ANIM,
    style=DEFAULT_TEXT_STYLE,
    anim_dur=DEFAULT_ANIM_SECONDS,
    line_gap=dc.LINE_GAP,
    font_scale=1.0,
    write_text_file=None,
    raw_lines=None,
):
    """Build FFmpeg `drawtext` filter strings implementing AE-style text animations and style presets.

    For `打字機`, if `raw_lines` and `write_text_file(idx, sub_idx, text) -> path` are supplied,
    emits clean progressive reveal slices; otherwise falls back smoothly to `逐行浮現`.
    """
    if anim not in TEXT_ANIMATIONS:
        anim = DEFAULT_TEXT_ANIM
    style_str = _style_args(style, font_scale=font_scale)
    font_arg = dc.filter_path(font)
    span = max(end - start, 0.2)
    d = max(0.05, min(float(anim_dur), span / 2.2))
    out = []

    if anim == "打字機" and raw_lines and write_text_file:
        total_chars = sum(len(ln) for ln in raw_lines) or 1
        reveal_total = min(span * 0.65, max(0.4, total_chars * 0.085))
        step_t = reveal_total / total_chars
        cur_char = 0
        fade_out = max(0.05, min(0.25, span * 0.2))
        for i, (line_file, txt) in enumerate(zip(line_files, raw_lines)):
            base_y = int(top_y + i * (size + line_gap))
            n = len(txt)
            # Emit at most 24 slices per line so filtergraphs stay fast even for long captions
            stride = max(1, (n + 23) // 24)
            cut_points = list(range(stride, n, stride)) + [n]
            for j, cidx in enumerate(cut_points):
                t_on = start + (cur_char + cidx - stride) * step_t
                t_off = start + (cur_char + cut_points[j + 1] - stride) * step_t if j + 1 < len(cut_points) else end
                sub_file = write_text_file(i, j, txt[:cidx])
                alpha_expr = (
                    f"if(gt(t,{end - fade_out:.3f}),max(0,({end:.3f}-t)/{fade_out:.3f}),1)"
                    if j + 1 == len(cut_points)
                    else "1"
                )
                out.append(
                    f"drawtext=fontfile='{font_arg}':textfile='{dc.filter_path(sub_file)}'"
                    f":fontsize={size}:{style_str}:x=(w-text_w)/2:y={base_y}"
                    f":alpha='{alpha_expr}':enable='between(t,{t_on:.3f},{t_off:.3f})'"
                )
            cur_char += n
        return out

    if anim == "打字機":
        anim = "逐行浮現"

    for i, line_file in enumerate(line_files):
        base_y = int(top_y + i * (size + line_gap))
        line_start = start + (i * min(0.22, span * 0.18) if anim == "逐行浮現" else 0.0)
        line_start = min(line_start, end - 0.1)
        alpha_part = ""
        y_expr = str(base_y)
        size_expr = str(size)

        if anim == "淡入淡出" or anim == "逐行浮現":
            alpha_part = f":alpha='{_fade_alpha_expr(line_start, end, d)}'"
        elif anim == "上滑淡入":
            u = f"clip((t-{line_start:.3f})/{d:.3f},0,1)"
            offset = int(round(64 * font_scale))
            y_expr = f"{base_y}+{offset}*(1-{_ease_expr(u, 'ease_out')})"
            alpha_part = f":alpha='{_fade_alpha_expr(line_start, end, d)}'"
        elif anim == "下滑淡入":
            u = f"clip((t-{line_start:.3f})/{d:.3f},0,1)"
            offset = int(round(64 * font_scale))
            y_expr = f"{base_y}-{offset}*(1-{_ease_expr(u, 'ease_out')})"
            alpha_part = f":alpha='{_fade_alpha_expr(line_start, end, d)}'"
        elif anim == "彈性放大":
            # Build keyframe scale expression for pop-in: 0.55 -> 1.0 (back_out overshoot)
            u = f"clip((t-{line_start:.3f})/{d:.3f},0,1)"
            scale = f"clip(0.55+0.45*{_ease_expr(u, 'back_out')},0.3,1.35)"
            size_expr = f"max(12,{size}*({scale}))"
            alpha_part = f":alpha='{_fade_alpha_expr(line_start, end, min(d, 0.25))}'"
        elif anim == "呼吸微動":
            amp = max(4, int(round(10 * font_scale)))
            y_expr = f"{base_y}+{amp}*sin((t-{start:.3f})*3.2)"
            alpha_part = f":alpha='{_fade_alpha_expr(line_start, end, d)}'"

        out.append(
            f"drawtext=fontfile='{font_arg}':textfile='{dc.filter_path(line_file)}'"
            f":fontsize='{size_expr}':{style_str}:x=(w-text_w)/2:y='{y_expr}'"
            f"{alpha_part}:enable='between(t,{line_start:.3f},{end:.3f})'"
        )
    return out


# ---------------------------------------------------------------- overlay animation builders


def overlay_filter_fragment(
    in_label,
    ov_input_idx,
    out_label,
    ov_tag,
    x_expr,
    y_expr,
    start,
    end,
    width_px,
    *,
    anim=DEFAULT_OVERLAY_ANIM,
    anim_dur=DEFAULT_ANIM_SECONDS,
    canvas_w=dc.OUT_W,
    canvas_h=dc.OUT_H,
):
    """Build filtergraph fragment scaling and animating an image overlay on track V2."""
    if anim not in OVERLAY_ANIMATIONS:
        anim = DEFAULT_OVERLAY_ANIM
    span = max(end - start, 0.2)
    d = max(0.05, min(float(anim_dur), span / 2.2))

    prep = [f"scale={width_px}:-2", "format=rgba"]
    if anim == "淡入淡出":
        prep.append(f"fade=t=in:st={start:.3f}:d={d:.3f}:alpha=1")
        prep.append(f"fade=t=out:st={max(start, end - d):.3f}:d={d:.3f}:alpha=1")

    u = f"clip((t-{start:.3f})/{d:.3f},0,1)"
    ease = _ease_expr(u, "ease_out")
    x_final, y_final = str(x_expr), str(y_expr)
    if anim == "從左滑入":
        x_final = f"({x_expr})-({canvas_w}*0.35)*(1-{ease})"
    elif anim == "從右滑入":
        x_final = f"({x_expr})+({canvas_w}*0.35)*(1-{ease})"
    elif anim == "從下滑入":
        y_final = f"({y_expr})+({canvas_h}*0.18)*(1-{ease})"
    elif anim == "懸浮呼吸":
        y_final = f"({y_expr})+10*sin((t-{start:.3f})*2.8)"

    return (
        f"[{ov_input_idx}:v]{','.join(prep)}[{ov_tag}];"
        f"[{in_label}][{ov_tag}]overlay=x='{x_final}':y='{y_final}'"
        f":shortest=1:enable='between(t,{start:.3f},{end:.3f})'[{out_label}]"
    )


# ---------------------------------------------------------------- V1 clip camera keyframes


def video_motion_filter(motion, duration, width, height, fps):
    """Return an FFmpeg video filter applying smooth AE-style camera motion to a normalized (width x height) clip."""
    if not motion or motion == "無" or motion not in CAMERA_KEYFRAMES:
        return ""
    total_f = max(int(round(duration * fps)), 1)
    last = max(total_f - 1, 1)
    p = f"(on/{last})"
    ease = f"(1-pow(1-{p},2))"
    if motion == "慢速推近（Zoom In）":
        z = f"1+0.12*{ease}"
        x, y = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    elif motion == "慢速拉遠（Zoom Out）":
        z = f"1.12-0.12*{ease}"
        x, y = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    elif motion == "左搖鏡（Pan Left）":
        z = "1.12"
        x, y = f"(iw-iw/zoom)*(1-{ease})", "ih/2-(ih/zoom/2)"
    elif motion == "右搖鏡（Pan Right）":
        z = "1.12"
        x, y = f"(iw-iw/zoom)*{ease}", "ih/2-(ih/zoom/2)"
    elif motion == "手持微晃（Float）":
        z = "1.06"
        x = f"iw/2-(iw/zoom/2)+sin(on/{fps}*1.7)*14"
        y = f"ih/2-(ih/zoom/2)+cos(on/{fps}*1.3)*10"
    elif motion == "節奏彈跳（Pulse）":
        z = f"1.04+0.035*sin(on/{fps}*6.283*0.75)"
        x, y = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    else:
        return ""
    # Upscale slightly before zoompan so sub-pixel rounding never jitters
    work_w = int(round(width * 1.5)) // 2 * 2
    work_h = int(round(height * 1.5)) // 2 * 2
    return (
        f"scale={work_w}:{work_h}:flags=lanczos,"
        f"zoompan=z='{z}':x='{x}':y='{y}':d=1:s={width}x{height}:fps={fps}"
    )
