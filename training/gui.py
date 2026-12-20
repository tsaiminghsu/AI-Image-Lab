"""Local Gradio GUI for generate_character.py's custom-prompt mode.

Runs entirely on localhost (server_name="127.0.0.1", share=False) - this
handles suggestive-tier content and must never be exposed to the public
internet via Gradio's share tunnel.

ComfyUI no longer needs to be pre-started separately: _ensure_comfyui()
launches it on the first actual generate click if it isn't already up, and
_shutdown_comfyui() stops it again on exit (only if this GUI started it) -
so leaving the GUI open unused doesn't leave the ~2GB ComfyUI process
running for no reason.
"""

import atexit
import contextlib
import datetime
import functools
import glob
import html
import inspect
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import gradio as gr
import requests

import agent_code
import agent_tools
import capability_catalog as catalog
import browser_guard
import caption_image
import chat_images
import chat_settings
import chat_store
import chat_target
import chat_tune
import desk_chat
import error_log
import face_enact
import face_restore
import face_swap
import gradio_upload_fix
import auto_inpaint
import image_batch
import model_picker
import model_ranking
import cloud_video
import face_realism
import restore_photo
import colab_panel
import comfyui_client as client
import gallery_log
import generate_character as gc
import gpu_guard
import gpu_topology
import job_scheduler
import job_service
import job_store
import persona_rewrite
import persona_roll
import persona_templates
import pony_tags
import pony_zimage_batch
import prompt_chat
import pose_skeletons
import qwen4_bridge
import resource_policy as rp
import scene_library
import studio_api
import talking_head
import prompt_rewrite
import prompt_tune
import qwen_agent as qa
import translate_prompt

_comfyui_process = None  # only set when this GUI auto-started ComfyUI itself
_comfyui_start_lock = threading.Lock()  # see _ensure_comfyui
COMFYUI_START_TIMEOUT = 300  # a cold start (torch, CUDA, custom nodes) took longer than the old 120 s


def _show_usage_errors(fn):
    """Turn generate_character's caller-error signal into a Gradio toast.

    generate_character raises gc.UsageError for invalid arguments (get_character on an unknown
    trigger, gen_custom's flag-combination checks, ...). The handlers below also pre-check most
    of those cases in Traditional Chinese, but nothing enforces that the pre-checks stay
    exhaustive and gen_custom keeps growing flags, so this catches whatever slips through and
    shows the message instead of failing the queue task.

    client.ComfyUIUnavailable is caught for the same reason: "ComfyUI stopped answering" is
    one readable line, not a requests/urllib3 traceback in the terminal.

    SystemExit is still caught alongside them: the CLI-only scripts this GUI reaches (SadTalker
    via talking_head, pose_skeletons) may still use it, and it derives from BaseException, so
    Gradio's Exception-only handling would let it escape and kill the worker task silently.

    cloud_video.CloudJobFailed covers a remote job that failed, timed out or was cancelled.
    """

    errors = (gc.UsageError, client.ComfyUIUnavailable, cloud_video.CloudJobFailed, SystemExit)

    if inspect.isgeneratorfunction(fn):
        # A streaming handler (the batch button) has to stay a generator, or Gradio receives the generator object
        # itself as the output value and fails with "didn't return enough output values".
        @functools.wraps(fn)
        def stream_wrapper(*args, **kwargs):
            try:
                yield from fn(*args, **kwargs)
            except errors as exc:
                error_log.record(fn.__name__, exc, usage=True)
                raise gr.Error(str(exc)) from exc
            except Exception as exc:
                error_log.record(fn.__name__, exc, usage=isinstance(exc, gr.Error))  # the Qwen agent reads these
                raise

        return stream_wrapper

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except errors as exc:
            error_log.record(fn.__name__, exc, usage=True)
            raise gr.Error(str(exc)) from exc
        except Exception as exc:
            error_log.record(fn.__name__, exc, usage=isinstance(exc, gr.Error))
            raise

    return wrapper


def _step_reporter(progress):
    """Feed ComfyUI's real step counter into a Gradio progress tracker.

    Gradio's own bar is an ETA extrapolated from how long previous runs of the SAME event
    took, so it is badly wrong here: one click on this button is a ~30s plain txt2img and the
    next is a ~150s hires + FaceDetailer job, depending only on the toggles. Steps are the
    honest unit, so the description carries ComfyUI's actual counter and the bar is scoped to
    the current stage (whose total ComfyUI does tell us) rather than pretending to know how
    much of the whole job is left - the job's stages have different, unknowable step totals
    (FaceDetailer's depends on how many faces and hands it finds).
    """
    def report(stage, current, total):
        if total is None:
            # A cloud job reports status text (queued, cold start, remote step count) rather than a
            # local step counter, so there is no honest bar to draw - show the text only.
            progress(None, desc=stage)
            return
        progress((current, total), desc=f"{stage} {current}/{total} 步")
    return report


_console_lock = threading.Lock()
_console_bar_open = False


def _console_line(text):
    """Print one line to the terminal the GUI runs in. A progress bar that is still being redrawn is ended first."""
    global _console_bar_open
    with _console_lock:
        if _console_bar_open:
            print(flush=True)
            _console_bar_open = False
        print(text, flush=True)


def _console_bar(stage, current, total):
    """Redraw the terminal progress bar in place; the line is ended when the stage reaches its last step."""
    global _console_bar_open
    with _console_lock:
        print("\r" + pony_zimage_batch.format_bar(stage, current, total), end="", flush=True)
        _console_bar_open = current < total
        if not _console_bar_open:
            print(flush=True)


def _step_logger(progress, log):
    """_step_reporter plus the same steps in the terminal (a redrawn bar) and the stage changes in the page's log."""
    gradio_bar = _step_reporter(progress)
    seen = {"stage": None}

    def report(stage, current, total):
        if stage != seen["stage"]:
            seen["stage"] = stage
            log(f"階段：{stage}" + (f"（共 {total} 步）" if total else ""))
        gradio_bar(stage, current, total)
        if total:
            _console_bar(stage, current, total)

    return report


def _ensure_comfyui(announce=True):
    """Start ComfyUI on first actual generation instead of requiring it
    pre-started just to open the GUI - keeps the ~2GB process off when the
    GUI is only sitting open unused.

    Serialised: the is-it-running check and the spawn are separate steps, and
    different tabs' buttons are different Gradio listeners running on their own
    worker threads (concurrency_limit is per listener). Two first-clicks landing
    together would both see "not running" and spawn a second ComfyUI that then
    fails to bind port 8188 - and whose ~2GB stays around unowned, since
    _shutdown_comfyui only tracks the one process in _comfyui_process. The lock
    is held across client.start_server(), which blocks until the server answers,
    so the second caller re-checks afterwards and finds it up."""
    global _comfyui_process
    with _comfyui_start_lock:
        if client.is_server_running():
            return
        starting = _comfyui_process is not None and _comfyui_process.poll() is None
        if announce:   # False from the scheduler thread: there is no request to show a toast in
            gr.Info("ComfyUI 還在啟動中，等它好再開始..." if starting
                    else f"ComfyUI 尚未啟動，正在自動啟動（冷啟動最久約 {COMFYUI_START_TIMEOUT // 60} 分鐘）...")
        if not starting:
            # Recorded before the wait: a start that outlasts the timeout is still ours (the next click waits for
            # it, atexit stops it) instead of an orphan that a second click would race for the port.
            _comfyui_process = client.launch_server()
        try:
            client.wait_until_up(_comfyui_process, COMFYUI_START_TIMEOUT,
                                 on_wait=lambda s: _console_line(f"ComfyUI 啟動中，已等 {s} 秒…"))
        except TimeoutError as exc:
            raise gc.UsageError(
                f"ComfyUI 等了 {COMFYUI_START_TIMEOUT} 秒還沒回應；它還在背景啟動，等一下再按一次就會接著等") from exc
        except RuntimeError as exc:
            raise gc.UsageError(f"ComfyUI 啟動失敗（{exc}），看終端機的錯誤訊息") from exc


@atexit.register
def _shutdown_comfyui():
    # Only kill the process this GUI started itself - never touch a ComfyUI
    # the user is running separately in its own terminal.
    if _comfyui_process is not None and _comfyui_process.poll() is None:
        _comfyui_process.terminate()


# --- 🖥️ resource routing -------------------------------------------------------------------------
# Every local generation button asks resource_policy first (see that module for the rules). A cloud
# suggestion stops the click with the reasons and how to confirm it; the operator either presses
# the cloud control or ticks FORCE_LOCAL_LABEL and clicks again. Deferred jobs go to the job store
# and job_scheduler (started in __main__) runs them when their window opens.

_JOB_STORE = job_store.FileJobStore(job_scheduler.DEFAULT_STORE_DIR)
_JOB_SERVICE = job_service.JobService(
    _JOB_STORE, artifact_root=os.path.join(os.path.dirname(__file__), "..", "outputs"))
_SCHEDULER = job_scheduler.Scheduler(_JOB_SERVICE, ensure_backend=lambda: _ensure_comfyui(announce=False))
GUI_OWNER = "gui"
FORCE_LOCAL_LABEL = "⚡ 忽略資源建議（雲端建議、時段、RAM 警告），現在就在本地跑；GPU 過熱時仍會先等它降溫"

_CLOUD_HOW = {
    rp.CLOUD_WORKFLOW: "勾選「用 RunPod 雲端 GPU 生成」再按一次",
    rp.CLOUD_ANIMATEDIFF: "按「☁️ 改送雲端（RunPod）」",
    rp.CLOUD_WAN: "到「☁️ 雲端影片」分頁選 Wan 2.2",
}


def _cloud_advice(decision):
    lines = ["建議改送雲端：" + "；".join(decision.reasons)]
    how = _CLOUD_HOW.get(decision.cloud_target)
    if how:
        problems = cloud_video.config_status("runpod")
        lines.append(f"要送雲端：{how}（按 GPU 秒數計費）"
                     + (f"——但雲端還沒設定好：{'；'.join(problems)}" if problems else ""))
    lines.append("要照樣在本地跑：勾選「⚡ 忽略資源建議」再按一次")
    return "\n".join(lines)


def _route(kind, force_local, *, est_seconds=None, can_defer=False, progress=None, interactive=False):
    """Ask resource_policy whether this click may run on the local card now.

    Returns the decision to proceed on: LOCAL, or DEFER when the caller can record the job for
    later (can_defer). A cloud suggestion, or a deferral the caller cannot record, stops the click
    with gr.Error. A hot card is waited out here, with the countdown in the progress bar.
    interactive=True (one clicked image) uses the looser single-image cool-down gate.
    """
    settings = rp.load_settings()
    decision = rp.decide(kind, settings, rp.probe(), est_seconds=est_seconds, force_local=force_local,
                         interactive=interactive)
    if decision.route == rp.WAIT:
        gr.Info("⏳ " + "；".join(decision.reasons))

        def on_status(d, remaining):
            if progress is not None:
                progress(None, desc=f"等待中：{'；'.join(d.reasons)}（最多再等 {remaining} 秒）")

        decision = rp.wait_until_ready(kind, decision, settings=settings, on_status=on_status,
                                       est_seconds=est_seconds, force_local=force_local, interactive=interactive)
    if decision.route == rp.CLOUD:
        raise gr.Error(_cloud_advice(decision))
    if decision.route == rp.DEFER and not can_defer:
        raise gr.Error("；".join(decision.reasons) + "。這個分頁不能排程，要現在跑請勾選「⚡ 忽略資源建議」再按一次")
    for note in decision.reasons if decision.route == rp.LOCAL else ():
        gr.Warning(note)
    return decision


class _Plan:
    """How _run_or_defer should record a job if the decision deferred it."""

    def __init__(self, decision, *, mode, media_kind, catalog_id, params, output_path=None, input_keys=()):
        self.decision = decision
        self.mode = mode
        self.media_kind = media_kind
        self.catalog_id = catalog_id
        self.params = {k: v for k, v in params.items() if v is not None}
        self.output_path = output_path
        self.input_keys = input_keys


def _run_or_defer(fn, plan, /, **kwargs):
    """Run a generator now, or record it for the scheduler when the policy deferred it.

    The generator's keyword arguments are written exactly once, here, so a deferred job replays
    the identical call - and test_gui_arity's keyword contract still checks them against fn's
    signature (it recognises this helper; a bare fn(**kwargs) would be skipped)."""
    decision = plan.decision
    if decision is not None and decision.route == rp.DEFER:
        record = job_scheduler.enqueue(
            _JOB_SERVICE, GUI_OWNER, call=fn.__name__, kwargs=kwargs, mode=plan.mode, media_kind=plan.media_kind,
            catalog_id=plan.catalog_id, params=plan.params, decision=decision, output_path=plan.output_path,
            input_keys=plan.input_keys,
        )
        when = datetime.datetime.fromtimestamp(decision.not_before) if decision.not_before else None
        gr.Info(f"🕒 已排程：{when:%m/%d %H:%M} 開始（工作 {record['job_id'][:8]}）。"
                "結果會存到原本的輸出資料夾；在「🖥️ 資源排程」分頁可以查看、提前執行或取消" if when else
                f"🕒 已排程（工作 {record['job_id'][:8]}）")
        return None
    guard = rp.track(decision.kind, decision.est_seconds) if decision is not None else contextlib.nullcontext()
    with guard:
        return fn(**kwargs)


def _custom_kind(checkpoint_choice, use_hq, pose_reference, pose_library):
    checkpoint = None if checkpoint_choice == CHECKPOINT_DEFAULT else checkpoint_choice
    if checkpoint in client.ZIMAGE_MODELS:
        return rp.image_kind(checkpoint, False)
    uses_pose = bool(pose_reference or (use_hq and pose_library and pose_library != POSE_NONE))
    key = checkpoint or (gc.DEFAULT_CUSTOM_CHECKPOINT if use_hq else "juggernaut")
    return rp.image_kind(key, use_hq, uses_pose=uses_pose)


def _upscale_to(upscale_choice):
    return 0 if upscale_choice == UPSCALE_OFF else int(upscale_choice.split()[1].rstrip("px"))


def _preview(kind, force_local, *, est_seconds=None, interactive=False):
    try:
        return rp.decide(kind, rp.load_settings(), rp.probe(), est_seconds=est_seconds,
                         force_local=force_local, interactive=interactive).summary()
    except Exception as exc:  # noqa: BLE001 - a preview must never break the tab
        return f"⚠️ 無法判斷資源狀態：{exc}"


def custom_route_preview(checkpoint_choice, use_hq, pose_library, pose_reference, use_cloud, force_local):
    if use_cloud:
        return "**☁️ 這次會送 RunPod 雲端**（按 GPU 秒數計費；不佔本機顯卡）"
    return _preview(_custom_kind(checkpoint_choice, use_hq, pose_reference, pose_library), force_local,
                    interactive=True)


def animatediff_route_preview(hires, use_facedetailer, upscale_choice, interp, lcm, force_local):
    kind = rp.animatediff_kind(hires=hires, use_facedetailer=use_facedetailer,
                               upscale_to=_upscale_to(upscale_choice), interp=interp, lcm=lcm)
    return _preview(kind, force_local)


NO_CHARACTER = "(無 - 純文字生圖)"
CHARACTER_CHOICES = [NO_CHARACTER] + sorted(gc.CHARACTERS)
POSE_NONE = "(無 - 不用骨架庫)"


def _pose_preview(pose_library):
    """Show the selected library skeleton so the user sees what pose they picked."""
    if not pose_library or pose_library == POSE_NONE:
        return None
    return pose_skeletons.resolve(pose_library)


def list_anchors(character):
    if not character or character == NO_CHARACTER:
        return []
    pattern = os.path.join(os.path.dirname(__file__), "reference_candidates", character, "*.png")
    return sorted(glob.glob(pattern))


def refresh_anchors(character):
    choices = list_anchors(character)
    value = choices[0] if choices else None
    return gr.update(choices=choices, value=value), value


def caption_uploaded_image(image_path):
    if not image_path:
        raise gr.Error("請先上傳圖片")
    caption = caption_image.caption_image(image_path)
    return caption, caption


def tag_uploaded_image(image_path):
    """Booru tags instead of prose - the format Pony-family checkpoints want.

    Needs ComfyUI running (the tagger is a custom node inside it), unlike the BLIP captioner
    which runs in this process, so start it the same way a generation would.
    """
    if not image_path:
        raise gr.Error("請先上傳圖片")
    _ensure_comfyui()
    tags = client.tag_image(image_path)
    return tags, tags


def translate_prompt_to_english(prompt_text):
    if not prompt_text or not prompt_text.strip():
        raise gr.Error("請先輸入 prompt")
    try:
        return translate_prompt.translate_to_english(prompt_text)
    except RuntimeError as exc:
        raise gr.Error(f"翻譯失敗（{exc}）——可以稍後再試一次，或直接自己改打英文") from exc


def reset_resolution_for_sd15(checkpoint_choice):
    checkpoint = None if checkpoint_choice == CHECKPOINT_DEFAULT else checkpoint_choice
    if checkpoint in client.SD15_CHECKPOINTS:
        return gr.update(value=RESOLUTION_AUTO)
    return gr.update()


def capability_notice(checkpoint_choice):
    """What the selected checkpoint cannot be asked for, and why.

    Shown rather than hidden. The controls above stay visible and usable - blanking them would
    make the tab look broken, and a greyed-out checkbox explains nothing - so this says up front
    which of them this checkpoint will refuse, instead of letting someone find out by spending a
    generation on it. The text comes from capability_catalog, the same source _plan_custom raises
    from, so the warning and the refusal can never describe different things.
    """
    checkpoint = checkpoint_choice if checkpoint_choice != CHECKPOINT_DEFAULT else gc.DEFAULT_CUSTOM_CHECKPOINT
    try:
        disabled = catalog.disabled_rows(checkpoint)
    except KeyError:
        return gr.update(value="", visible=False)
    if not disabled:
        return gr.update(value=f"**{checkpoint}**：這個 checkpoint 支援本頁所有選項。", visible=True)
    # Grouped by reason rather than one bullet per row: Z-Image disables four features for the
    # same cause, and repeating that paragraph four times buries it instead of explaining it.
    grouped = {}
    for row in disabled:
        grouped.setdefault(row.reason, []).append(row.label)
    lines = [f"**{checkpoint}** 不支援以下選項（選了會被拒絕或自動降級）："]
    lines += [f"- **{'、'.join(labels)}**：{reason}" for reason, labels in grouped.items()]
    return gr.update(value="\n".join(lines), visible=True)


RESOLUTION_AUTO = "自動（有姿勢參考圖時用直式，否則正方形）"
RESOLUTION_SQUARE = "正方形 1024×1024"
RESOLUTION_PORTRAIT = "直式 832×1216（全身/背面照建議）"
RESOLUTION_LANDSCAPE = "橫式 1216×832（風景/多人/環境為主的畫面建議）"
RESOLUTION_CHOICES = [RESOLUTION_AUTO, RESOLUTION_SQUARE, RESOLUTION_PORTRAIT, RESOLUTION_LANDSCAPE]


FACEDETAILER_BACKEND_YOLO = "YOLO 矩形框（預設）"
FACEDETAILER_BACKEND_MEDIAPIPE = "MediaPipe 臉部網格（貼合臉型輪廓）"
FACEDETAILER_BACKEND_CHOICES = [FACEDETAILER_BACKEND_YOLO, FACEDETAILER_BACKEND_MEDIAPIPE]


CHECKPOINT_DEFAULT = "cyberrealistic_pony (預設 - Pony 系寫實)"
CHECKPOINT_CHOICES = ([CHECKPOINT_DEFAULT] + sorted(k for k in client.CHECKPOINTS if k != "cyberrealistic_pony")
                      + sorted(client.ZIMAGE_MODELS))

ANIMATEDIFF_CHECKPOINT_DEFAULT = "realistic_vision (預設)"
ANIMATEDIFF_CHECKPOINT_CHOICES = [ANIMATEDIFF_CHECKPOINT_DEFAULT] + sorted(
    k for k in client.ANIMATEDIFF_CHECKPOINTS if k != "realistic_vision"
)
UPSCALE_OFF = "不放大（維持採樣尺寸）"
UPSCALE_CHOICES = [UPSCALE_OFF] + [f"長邊 {n}px" for n in client.ANIMATEDIFF_UPSCALE_CHOICES if n]
TALK_ENHANCER_NONE = "(無)"

MOTION_LORA_NONE = "(無 - 純 prompt 描述動作)"
MOTION_LORA_CHOICES = [MOTION_LORA_NONE] + sorted(client.ANIMATEDIFF_MOTION_LORAS)


def picker_characters():
    """(trigger, anchor_path, caption) for every character that has an identity anchor.

    Characters with no anchor_seed*.png yet are left out of the gallery entirely rather than
    shown as a broken tile: on SDXL they are the one pick that cannot be honoured at all, and a
    tile you can click but that silently does less than the others is worse than no tile.
    """
    rows = []
    for trigger in sorted(gc.CHARACTERS):
        anchor = gc.picker_anchor_path(trigger)
        if not anchor:
            continue
        profile = gc.CHARACTERS[trigger]
        gender = "女性" if profile["gender"] == "woman" else "男性"
        rows.append((trigger, anchor, f"{trigger}｜{profile['age']} 歲{gender}"))
    return rows


def picker_pose_items():
    """(slug, skeleton_png, caption) for the pose gallery. The caption is the library's own tag
    with underscores relaxed - the 12 bootstrapped entries store it as their slug."""
    items = []
    for slug in pose_skeletons.list_names():
        meta = pose_skeletons.load_meta(slug)
        items.append((slug, pose_skeletons.resolve(slug), str(meta.get("tag") or slug).replace("_", " ")))
    return items


def picker_scene_items(tier):
    return [(s["slug"], scene_library.thumb_path(s["slug"]), s["name_zh"]) for s in scene_library.list_scenes(tier)]


def _gallery_value(items):
    return [(path, caption) for _slug, path, caption in items]


def _variant_label(row):
    full = f"完整版 {row['full_gb']} GB" if row["full_present"] else "完整版（找不到檔案）"
    quant = f"量化版 {row['quant_gb']} GB" if row["quant_present"] else "量化版（還沒轉出）"
    extra = f"｜不支援量化：{row['unsupported']}" if row["unsupported"] else ""
    return f"{row['key']}：{full}｜{quant}{extra}"


def _variant_table():
    lines = ["| 模型 | 目前選擇 | 完整版 | 量化版 fp8 |", "|---|---|---|---|"]
    for r in client.variant_status():
        full = f"{r['full_gb']} GB" if r["full_present"] else "找不到"
        quant = f"{r['quant_gb']} GB" if r["quant_present"] else "還沒轉出"
        lines.append(f"| {r['key']} | {'量化版' if r['chosen'] == 'quant' else '完整版'} | {full} | {quant} |")
    return "\n".join(lines)


def save_variant_choices(*choices):
    client.save_variant_settings(models=dict(zip(client.QUANT_MODEL_KEYS, choices)))
    gr.Info("已儲存模型版本設定，下一張開始生效")
    for r in client.variant_status():
        if r["chosen"] == "quant" and not r["quant_present"]:
            gr.Warning(f"{r['key']} 還沒有量化檔，會先用完整版。建立量化檔：{client.convert_command(r['key'])}")
    return _variant_table()


def refresh_variant_status():
    rows = client.variant_status()
    return [gr.update(label=_variant_label(r), value=r["chosen"]) for r in rows] + [_variant_table()]


# --- Pony keyword picker (自訂生圖 tab) -----------------------------------------------------
# One CheckboxGroup per selectable category, built by a comprehension, so their count is not
# statically visible and Gradio binds them positionally - hence the *args handlers below and
# this list, the single place that says which argument is which category. The groups are built
# for ALL categories once: Gradio cannot grow or shrink a component list afterwards, so a tier
# or checkpoint change hides/repopulates them instead (pony_tag_refresh). The widest combination
# (suggestive tier, Pony checkpoint) is what "all" means, and deriving the slug list from the
# same call that builds the components is what keeps the two in the same order.
PONY_TAG_INITIAL = [c for c in pony_tags.categories("suggestive") if c["selectable"]]
PONY_TAG_SLUGS = [c["slug"] for c in PONY_TAG_INITIAL]
PONY_TAG_PREVIEW_HINT = "勾選上面的關鍵字，這裡會顯示實際會被加進去的字（品質分數標籤不在這裡，它一律自動加）。"
# Read out of the library rather than restated here, so the tab can never claim something the
# quality category does not actually do.
PONY_TAG_QUALITY_NOTE = next(c for c in pony_tags.CATEGORIES if c["slug"] == "quality")["note_zh"]


def _pony_tag_checkpoint(checkpoint_choice):
    """The dropdown's display label -> a CHECKPOINTS key (or None for the pipeline default),
    the same conversion reset_resolution_for_sd15 and update_picker_preview do."""
    return None if checkpoint_choice == CHECKPOINT_DEFAULT else checkpoint_choice


def _pony_tag_split(args):
    """Splits a variadic handler's arguments into ({slug: picked}, trailing fields)."""
    n = len(PONY_TAG_SLUGS)
    return dict(zip(PONY_TAG_SLUGS, args[:n])), args[n:]


def _append_terms(existing, addition):
    """Appends comma-separated terms without repeating ones already there - the button is meant
    to survive being pressed twice, and to add to what the user typed rather than replace it."""
    terms = [t.strip() for t in (existing or "").split(",") if t.strip()]
    for term in [t.strip() for t in (addition or "").split(",") if t.strip()]:
        if term not in terms:
            terms.append(term)
    return ", ".join(terms)


def pony_tag_preview(*args):
    selected, (tier, checkpoint_choice) = _pony_tag_split(args)
    body, extra_negative = pony_tags.compose(
        selected, tier=tier, checkpoint=_pony_tag_checkpoint(checkpoint_choice))
    lines = []
    if body:
        lines.append(f"Prompt：{body}")
    if extra_negative:
        lines.append(f"額外負面詞：{extra_negative}")
    return "\n".join(lines) if lines else PONY_TAG_PREVIEW_HINT


def pony_tag_append(*args):
    selected, (tier, checkpoint_choice, prompt_text, negative_text) = _pony_tag_split(args)
    body, extra_negative = pony_tags.compose(
        selected, tier=tier, checkpoint=_pony_tag_checkpoint(checkpoint_choice))
    if not body and not extra_negative:
        gr.Warning("還沒有勾選任何關鍵字")
        return gr.update(), gr.update()
    return _append_terms(prompt_text, body), _append_terms(negative_text, extra_negative)


def pony_tag_refresh(*args):
    """Repopulates the groups after a tier or checkpoint change. Picks that the new combination
    no longer offers are dropped, for the reason refresh_picker_scenes drops its selection: a
    suggestive-only choice that stays ticked while invisible would still reach the generator."""
    selected, (tier, checkpoint_choice) = _pony_tag_split(args)
    available = {c["slug"]: c for c in pony_tags.categories(tier, _pony_tag_checkpoint(checkpoint_choice))}
    updates = []
    for slug in PONY_TAG_SLUGS:
        cat = available.get(slug)
        if cat is None:
            updates.append(gr.update(choices=[], value=[], visible=False))
            continue
        allowed = [t["tag"] for t in cat["tags"]]
        kept = [t for t in (selected.get(slug) or []) if t in allowed]
        updates.append(gr.update(choices=pony_tags.choices(cat), value=kept, visible=True))
    return updates


def pony_tag_clear():
    return [gr.update(value=[]) for _ in PONY_TAG_SLUGS] + [PONY_TAG_PREVIEW_HINT]


@_show_usage_errors
def generate(character, anchor, custom_anchor, prompt, tier, negative_prompt, seed, ip_adapter_weight,
             pose_reference, pose_library, controlnet_strength, resolution, use_hq, hires_denoise,
             character_lora_strength, use_facedetailer, face_denoise, hand_denoise, facedetailer_backend,
             style_positive, style_negative, checkpoint_choice, lora_strength, use_cloud=False,
             force_local=False, ref_image=None, ref_denoise=0.55, progress=gr.Progress()):
    # The scope has to wrap the whole handler, not just gen_custom: upload_reference_image and the
    # has_node / log_gpu_memory calls inside the generation path all consult the backend too.
    with client.backend_scope("runpod" if use_cloud else "local"):
        return _generate(character, anchor, custom_anchor, prompt, tier, negative_prompt, seed, ip_adapter_weight,
                         pose_reference, pose_library, controlnet_strength, resolution, use_hq, hires_denoise,
                         character_lora_strength, use_facedetailer, face_denoise, hand_denoise,
                         facedetailer_backend, style_positive, style_negative, checkpoint_choice, lora_strength,
                         use_cloud, force_local, ref_image, ref_denoise, progress)


def _generate(character, anchor, custom_anchor, prompt, tier, negative_prompt, seed, ip_adapter_weight,
              pose_reference, pose_library, controlnet_strength, resolution, use_hq, hires_denoise,
              character_lora_strength, use_facedetailer, face_denoise, hand_denoise, facedetailer_backend,
              style_positive, style_negative, checkpoint_choice, lora_strength, use_cloud, force_local,
              ref_image=None, ref_denoise=0.55, progress=None):
    if not prompt.strip():
        raise gr.Error("請輸入 prompt")
    decision = None
    if use_cloud:
        problems = cloud_video.config_status("runpod")
        if problems:
            raise gr.Error("雲端生成還沒設定好：" + "；".join(problems) + "（設定方式見「☁️ 雲端影片」分頁）")
        gr.Info("雲端生成：沒有暖機的 worker 時要先冷啟動，第一張可能要等好幾分鐘")
    else:
        # Before _ensure_comfyui: a cloud suggestion or a deferral must not start a ~2 GB process.
        # One click = one image here (the 🎯 picker tab lands here too), so the single-image gate.
        decision = _route(_custom_kind(checkpoint_choice, use_hq, pose_reference, pose_library), force_local,
                          can_defer=True, progress=progress, interactive=True)
        if decision.route != rp.DEFER:
            _ensure_comfyui()
    deferred = decision is not None and decision.route == rp.DEFER
    trigger = None if character == NO_CHARACTER else character
    if ref_image:
        return _generate_from_reference(prompt, tier, negative_prompt, seed, ref_image, ref_denoise, checkpoint_choice,
                                        lora_strength, style_positive, style_negative, trigger, use_cloud, deferred,
                                        decision, progress)
    is_zimage = checkpoint_choice in client.ZIMAGE_MODELS
    if is_zimage:
        # Z-Image is plain txt2img here (no FaceID/ControlNet/FaceDetailer files exist for it): explicit
        # identity/pose inputs are refused, a picked character still works as a text description.
        if custom_anchor or pose_reference or (pose_library and pose_library != POSE_NONE):
            raise gr.Error("Z-Image 目前只支援純文字生圖——自行上傳的 anchor（FaceID 鎖臉）、骨架姿勢參考圖、"
                           "骨架庫都沒有 Z-Image 版的模型檔，請先清掉這些欄位")
        # The check asks the LOCAL server which model files it has; that says nothing about a worker.
        missing = [] if (use_cloud or deferred) else client.zimage_missing_files(checkpoint_choice)
        if missing:
            raise gr.Error(f"找不到 Z-Image 模型檔：{', '.join(missing)}——下載指令見 README「Z-Image Turbo（選用安裝）」")
        if trigger and anchor:
            gr.Info("Z-Image 沒有 FaceID：角色只會用文字描述，不會套用 anchor 圖")
        gr.Info("Z-Image：ComfyUI 啟動後的第一張要先載入約 11 GB 模型，會等比較久；之後每張約 1-3 分鐘")
        anchor, use_hq, use_facedetailer = None, False, False
    text_only_identity = is_zimage
    if checkpoint_choice != CHECKPOINT_DEFAULT and checkpoint_choice in client.SD15_CHECKPOINTS:
        # SD1.5 is plain txt2img too (IP-Adapter/ControlNet files are SDXL-only): refuse explicit
        # uploads, but a picked character falls back to its text description like Z-Image does.
        ignored = [name for name, used in (
            ("anchor 圖（IP-Adapter）", custom_anchor or (trigger and anchor)),
            ("骨架姿勢參考圖", pose_reference),
            ("骨架庫", pose_library and pose_library != POSE_NONE)) if used]
        if ignored:
            gr.Info("SD1.5 只支援純文字生圖，已忽略：" + "、".join(ignored) + "（角色改用文字描述）")
        anchor, custom_anchor, pose_reference, pose_library = None, None, None, POSE_NONE
        use_facedetailer = False
        text_only_identity = True
    anchor_path = custom_anchor or anchor
    if trigger and not anchor_path and not text_only_identity:
        raise gr.Error("選了角色就要選一張 anchor 圖，或自行上傳一張")
    # An uploaded photo (pose_reference) wins over a library pick; a library
    # skeleton goes through pose_name (fed to ControlNet directly, no preprocessor).
    pose_name = None if (pose_reference or pose_library == POSE_NONE) else pose_library
    # In HQ mode FaceDetailer + ControlNet + FaceID all run in one workflow, so
    # the old "can't combine" / "needs anchor" restrictions only apply to the
    # legacy (non-HQ) path.
    if not use_hq:
        if pose_reference and not anchor_path:
            raise gr.Error("非 HQ 模式下骨架姿勢參考圖需要搭配 anchor 圖（選一張角色 anchor 或自行上傳身分參考圖）；或打開 HQ 兩段式")
        if use_facedetailer and not anchor_path:
            raise gr.Error("臉部/手部精修需要 anchor 圖（選一張角色 anchor 或自行上傳身分參考圖）；或打開 HQ 兩段式")
        if use_facedetailer and pose_reference:
            raise gr.Error("非 HQ 模式下臉部/手部精修跟骨架姿勢控制不能同時使用（兩套獨立 workflow）；打開 HQ 兩段式即可合併")
        if pose_name:
            raise gr.Error("骨架庫需要 HQ 兩段式（直接餵 ControlNet）；請打開 HQ 兩段式")

    checkpoint = None if checkpoint_choice == CHECKPOINT_DEFAULT else checkpoint_choice
    is_sd15 = checkpoint in client.SD15_CHECKPOINTS
    variant_key = checkpoint or (gc.DEFAULT_CUSTOM_CHECKPOINT if use_hq else "juggernaut")
    if use_cloud:
        gr.Info("雲端生成用 worker 上的完整版權重，本機的「模型版本」（量化版）設定不影響雲端")
    else:
        for note in client.variant_preflight(variant_key, uses_pose=bool(pose_reference or pose_name)):
            gr.Info(note)
    if is_sd15 and (anchor_path or pose_reference):
        raise gr.Error("這個 checkpoint 是 SD1.5，目前只支援純文字生圖——anchor（IP-Adapter）、"
                        "骨架姿勢控制都還沒接（那些用的是 SDXL 專用的模型檔，跟 SD1.5 對不上）")
    if is_sd15 and resolution != RESOLUTION_AUTO:
        raise gr.Error("這個 checkpoint 是 SD1.5，畫布比例請選「自動」——其他選項的解析度是給 SDXL 用的，"
                        "套在 SD1.5 上解析度太高，容易出現肢體變形/重複身體部位")

    if resolution == RESOLUTION_SQUARE:
        width, height = client.WIDTH, client.HEIGHT
    elif resolution == RESOLUTION_PORTRAIT:
        width, height = gc.FULL_BODY_RESOLUTION
    elif resolution == RESOLUTION_LANDSCAPE:
        height, width = gc.FULL_BODY_RESOLUTION  # same pair, swapped - 1216x832
    else:
        width, height = None, None  # gen_custom's own auto default (SD15_WIDTH/HEIGHT for is_sd15)

    if pose_name and width:
        # ControlNet center-crops the skeleton to the canvas aspect, so a square
        # canvas quietly cuts off its head and feet. Stop rather than produce a
        # broken pose the user has no way to diagnose.
        loss = pose_skeletons.crop_fraction(pose_name, width, height)
        if loss > pose_skeletons.CANVAS_CROP_TOLERANCE:
            sw, sh = pose_skeletons.canvas_for(pose_name)
            raise gr.Error(
                f"骨架庫姿勢「{pose_name}」是 {sw}x{sh} 直式，這個畫布比例會把骨架"
                f"裁掉 {loss * 100:.0f}%（頭跟腳會被切掉），姿勢就散了。"
                "畫布比例請改成「自動」或「直向」。"
            )

    out_dir = os.path.join(os.path.dirname(__file__), "reference_candidates")
    # A deferred run lands hours later; a seed-only name would be overwritten by whatever the
    # operator generates with the same seed in the meantime.
    stem = f"gui_seed{int(seed)}" + (f"_deferred{int(time.time())}" if deferred else "")
    backend = "mediapipe" if facedetailer_backend == FACEDETAILER_BACKEND_MEDIAPIPE else "yolo"
    mode = catalog.MODE_TXT2IMG_HQ if use_hq else catalog.MODE_TXT2IMG
    plan = _Plan(decision, mode=mode, media_kind="image", catalog_id=f"{checkpoint or variant_key}:{mode}",
                 params=dict(prompt=prompt, seed=int(seed), tier=tier, character=trigger,
                             checkpoint=checkpoint or variant_key, width=width, height=height),
                 output_path=os.path.join(out_dir, f"{stem}.png"), input_keys=("anchor_path", "pose_reference_path"))
    def run(anchor_for_run):
        with client.progress_reporter(_step_reporter(progress)):
            _run_or_defer(gc.gen_custom, plan,
                          prompt=prompt, extra_negative=negative_prompt, tier=tier, trigger=trigger,
                          anchor_path=anchor_for_run, out_dir=out_dir, seed=int(seed), filename=stem,
                          ip_adapter_weight=ip_adapter_weight,
                          pose_reference_path=pose_reference, pose_name=pose_name,
                          controlnet_strength=controlnet_strength if (pose_reference or pose_name) else None,
                          width=width, height=height,
                          use_facedetailer=use_facedetailer,
                          facedetailer_backend=backend,
                          style_positive=style_positive, style_negative=style_negative,
                          checkpoint=checkpoint, lora_strength=lora_strength,
                          hq=use_hq, character_lora_strength=character_lora_strength,
                          hires_denoise=hires_denoise if use_hq else None,
                          facedetailer_face_denoise=face_denoise if use_facedetailer else None,
                          facedetailer_hand_denoise=hand_denoise if use_facedetailer else None)

    try:
        run(anchor_path)
    except RuntimeError as exc:
        # FaceID needs a detectable face; a face-less anchor (full body, side view, stylised) must not block
        # the picture, so retry once without the anchor (the character stays as its text description).
        if not (use_hq and anchor_path and "No face detected" in str(exc)):
            raise
        gr.Info(f"anchor 圖「{os.path.basename(anchor_path)}」偵測不到臉，改成不鎖臉（只用文字描述）重新生成")
        run(None)
    if deferred:
        return None
    return os.path.join(out_dir, f"{stem}.png")


def _generate_from_reference(prompt, tier, negative_prompt, seed, ref_image, ref_denoise, checkpoint_choice,
                             lora_strength, style_positive, style_negative, trigger, use_cloud, deferred, decision,
                             progress):
    """Reference-picture img2img: the whole picture guides the result, no FaceID, so no face is needed. It
    replaces the anchor / skeleton / hires chain, which is said out loud rather than silently ignored."""
    if use_cloud:
        raise gr.Error("參考圖重畫還沒有雲端版，請取消勾選雲端生成")
    checkpoint = None if checkpoint_choice == CHECKPOINT_DEFAULT else checkpoint_choice
    if checkpoint in client.ZIMAGE_MODELS or checkpoint in client.SD15_CHECKPOINTS:
        raise gr.Error("參考圖重畫目前只支援 SDXL / Pony 的 checkpoint（Z-Image、SD1.5 請改用其他功能）")
    gr.Info("參考圖重畫：以整張圖的構圖／色彩／服裝為底，不鎖臉；anchor、骨架姿勢、Hires 與臉部精修在這個模式不會套用")
    out_dir = os.path.join(os.path.dirname(__file__), "reference_candidates")
    stem = f"gui_ref_seed{int(seed)}" + (f"_deferred{int(time.time())}" if deferred else "")
    plan = _Plan(decision, mode=catalog.MODE_TXT2IMG, media_kind="image",
                 catalog_id=f"{checkpoint or gc.DEFAULT_CUSTOM_CHECKPOINT}:img2img_reference",
                 params=dict(prompt=prompt, seed=int(seed), tier=tier, character=trigger,
                             checkpoint=checkpoint or gc.DEFAULT_CUSTOM_CHECKPOINT, denoise=float(ref_denoise)),
                 output_path=os.path.join(out_dir, f"{stem}.png"), input_keys=("init_image_path",))
    with client.progress_reporter(_step_reporter(progress)):
        _run_or_defer(gc.gen_reference_img2img, plan,
                      prompt=prompt, extra_negative=negative_prompt, tier=tier, trigger=trigger,
                      init_image_path=ref_image, out_dir=out_dir, seed=int(seed), filename=stem,
                      denoise=float(ref_denoise), checkpoint=checkpoint, style_positive=style_positive,
                      style_negative=style_negative, lora_strength=lora_strength or None)
    return None if deferred else os.path.join(out_dir, f"{stem}.png")


def _editor_to_image_and_mask(editor, out_dir):
    """gr.ImageEditor value -> (image PNG, mask PNG), both under out_dir with unique names. The mask is white
    wherever anything was painted on any layer, black elsewhere."""
    from PIL import Image

    if not editor or not editor.get("background"):
        raise gr.Error("先上傳要修的圖")
    layers = [p for p in (editor.get("layers") or []) if p]
    if not layers:
        raise gr.Error("先用筆刷把要重畫的部位塗起來")
    os.makedirs(out_dir, exist_ok=True)
    base = Image.open(editor["background"]).convert("RGB")
    mask = Image.new("L", base.size, 0)
    for path in layers:
        layer = Image.open(path).convert("RGBA")
        if layer.size != base.size:
            layer = layer.resize(base.size)
        mask.paste(255, mask=layer.getchannel("A").point(lambda a: 255 if a > 8 else 0))
    if not mask.getbbox():
        raise gr.Error("還沒有塗到任何地方：用筆刷把要重畫的部位塗起來")
    stamp = f"{int(time.time() * 1000)}"
    image_path = os.path.join(out_dir, f"inpaint_src_{stamp}.png")
    mask_path = os.path.join(out_dir, f"inpaint_mask_{stamp}.png")
    base.save(image_path)
    mask.convert("RGB").save(mask_path)
    return image_path, mask_path


@_show_usage_errors
def inpaint_region(editor, region_prompt, tier, negative_prompt, seed, denoise, grow, adaptive, reshape, feather, soften,
                   fooocus, mosaic, checkpoint_choice, style_positive, style_negative, lora_strength, force_local,
                   progress=gr.Progress()):
    """Redraw only the painted part of a picture (a hand, an arm, a leg, or a mosaic patch); the rest is kept."""
    if not mosaic and not (region_prompt or "").strip():
        raise gr.Error("請描述塗起來的部位要變成什麼，例如「a hand with five fingers, relaxed pose」（或勾選馬賽克修復模式可留空）")
    checkpoint = None if checkpoint_choice == CHECKPOINT_DEFAULT else checkpoint_choice
    if checkpoint in client.ZIMAGE_MODELS or checkpoint in client.SD15_CHECKPOINTS:
        raise gr.Error("局部重繪目前只支援 SDXL / Pony 的 checkpoint")
    out_dir = os.path.join(os.path.dirname(__file__), "reference_candidates")
    image_path, mask_path = _editor_to_image_and_mask(editor, out_dir)
    _route(rp.image_kind(checkpoint or gc.DEFAULT_CUSTOM_CHECKPOINT, False), force_local,
           progress=progress, interactive=True)
    _ensure_comfyui()
    stem = f"gui_inpaint_seed{int(seed)}_{int(time.time())}"
    with client.progress_reporter(_step_reporter(progress)):
        return gc.gen_inpaint(
            region_prompt, negative_prompt, tier, None, image_path, mask_path, out_dir, int(seed), stem,
            denoise=float(denoise), grow=int(grow), feather=int(feather), soften=int(soften),
            adaptive=bool(adaptive), reshape=bool(reshape), fooocus=bool(fooocus), mosaic=bool(mosaic),
            report=gr.Info, checkpoint=checkpoint, style_positive=style_positive,
            style_negative=style_negative, lora_strength=lora_strength or None)


AUTO_INPAINT_KEPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs",
                                     "auto_inpaint_kept")


@_show_usage_errors
def auto_inpaint_run(image_path, variants, denoise, grow, fooocus, tier, negative_prompt, seed, checkpoint_choice,
                     style_positive, style_negative, lora_strength, force_local, progress=gr.Progress()):
    """Qwen looks at the picture, names the wrongly drawn hands/arms/legs, and each one is repainted in `variants`
    versions (auto_inpaint.run). Streams (gallery items, picture paths, status, log); the person picks from the wall."""
    if not image_path:
        raise gr.Error("先放一張要修的圖")
    variants = auto_inpaint.check_limits(variants)
    checkpoint = None if checkpoint_choice == CHECKPOINT_DEFAULT else checkpoint_choice
    if checkpoint in client.ZIMAGE_MODELS or checkpoint in client.SD15_CHECKPOINTS:
        raise gr.Error("局部重繪目前只支援 SDXL / Pony 的 checkpoint")
    kind = rp.image_kind(checkpoint or gc.DEFAULT_CUSTOM_CHECKPOINT, False)
    est = rp.JOB_COSTS[kind].seconds * min(variants * auto_inpaint.MAX_REGIONS, auto_inpaint.MAX_TOTAL)
    _route(kind, force_local, est_seconds=est, progress=progress)
    _ensure_comfyui()
    _BATCH_STOP.clear()
    run_dir = auto_inpaint.new_run_dir(os.path.join(os.path.dirname(__file__), "reference_candidates"))
    negative = _picker_extra_in_english(negative_prompt)
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "checkpoint": checkpoint or gc.DEFAULT_CUSTOM_CHECKPOINT,
            "denoise": float(denoise), "grow": int(grow), "tier": tier}
    items, paths, records = [], [], []
    log_ref = [print]

    def _propose(path):
        _free_comfyui_models()  # Qwen and a loaded Pony must not share the card
        return auto_inpaint.ask_qwen(path)

    def _repaint(src, mask, fix, part_seed, stem):
        with client.progress_reporter(_step_logger(progress, log_ref[0])), \
                _h3_local_choices._Heartbeat(log_ref[0], f"{stem} 重畫中"):
            return gc.gen_inpaint(
                fix, negative, tier, None, src, mask, run_dir, part_seed, stem, denoise=float(denoise),
                grow=int(grow), adaptive=True, fooocus=bool(fooocus), report=log_ref[0], checkpoint=checkpoint,
                style_positive=style_positive, style_negative=style_negative, lora_strength=lora_strength or None)

    def work(log):
        log_ref[0] = log
        log(f"Qwen 自動局部重繪：{os.path.basename(image_path)}｜{variants} 個版本｜seed {int(seed)}")
        log(f"輸出資料夾：{run_dir}")
        try:
            with rp.track(kind, est):
                for rec in auto_inpaint.run(
                        image_path, variants, int(seed), propose=_propose, repaint=_repaint, guard=gpu_guard,
                        start_temp_c=rp.start_temp_c(rp.load_settings()), should_stop=_BATCH_STOP.is_set,
                        run_dir=run_dir, meta=meta, log=log):
                    records.append(rec)
                    if rec["path"]:
                        items.append((rec["path"], f"版本 {rec['variant']}（seed {rec['seed']}）"))
                        paths.append(rec["path"])
        except gpu_guard.GpuBusy as exc:
            raise gc.UsageError(f"GPU 現在不能開始：{exc}") from exc
        log(f"結束：{len(paths)}／{len(records)} 個版本成功｜清單 {run_dir}")

    def status(note):
        return f"已完成 {len(paths)} 個版本{note}｜點圖片＝留用／取消留用"

    yield items, paths, "準備中…", ""
    for kind_, value in _live(work):
        if kind_ == "log":
            yield list(items), list(paths), status("（進行中…）"), value
        else:
            note = "" if records else "（Qwen 沒有找到需要重畫的部位）"
            yield list(items), list(paths), status("（完成）" + note) + f"\n\n清單與原圖：`{run_dir}`", value[1]


IMAGE_BATCH_HEADERS = ["檔名", "類型", "臉佔畫面高度", "狀態", "情境／原因", "各模型的 prompt"]


def _clean_path(path):
    return (path or "").strip().strip('"')


def _image_batch_preview_dir(folder):
    """Where the picker's thumbnails go: under reference_candidates, one sub-folder per picked folder."""
    import hashlib

    key = hashlib.md5(os.path.abspath(folder).encode("utf-8")).hexdigest()[:10]
    return os.path.join(os.path.dirname(__file__), "reference_candidates", "_ib_preview", key)


def _image_batch_selection_text(selected, max_n):
    n, max_n = len(selected or []), int(max_n or 0)
    if n > max_n:
        return f"已選 **{n}** 張，**超過上限 {max_n} 張**：取消幾張，或把「一次最多分析幾張」調大"
    return f"已選 **{n}** 張（一次最多 {max_n} 張）｜點圖＝選取／取消（名字前有 ✔ 的會分析）"


def _image_batch_wall(folder, files, selected):
    chosen = set(selected or [])
    wall = []
    for name in files:
        thumb = image_batch_thumbnail(os.path.join(folder, name), _image_batch_preview_dir(folder), box=(256, 342))
        if thumb:
            wall.append((thumb, ("✔ " if name in chosen else "") + name))
    return wall


def image_batch_load(path, max_n):
    """The folder was set: list its pictures into the wall (only this one folder, sub-folders are not read) and select the
    first `max_n`. Returns (info, wall, files, selected, selection text)."""
    folder = _clean_path(path)
    if not folder:
        return "", [], [], [], ""
    try:
        files, cut = image_batch.pictures_in(folder)
    except gc.UsageError as exc:
        return f"⚠️ {exc}", [], [], [], ""
    if not files:
        return "這個資料夾直接放的沒有圖（不含子資料夾）：請選直接放圖的那一層", [], [], [], ""
    selected = files[: int(max_n)]
    info = f"✅ 這個資料夾直接放了 **{len(files)}** 張圖" + (f"（只列前 {image_batch.DISPLAY_CAP} 張）" if cut else "")
    return (info, _image_batch_wall(folder, files, selected), files, selected,
            _image_batch_selection_text(selected, max_n))  # fmt: skip


def image_batch_toggle(path, files, selected, max_n, evt: gr.SelectData):
    """A picture of the wall was clicked: select it, or take it back."""
    folder = _clean_path(path)
    selected = list(selected or [])
    if 0 <= evt.index < len(files or []):
        name = files[evt.index]
        selected = [n for n in selected if n != name] if name in selected else selected + [name]
    keep = set(selected)
    selected = [n for n in (files or []) if n in keep]
    return _image_batch_wall(folder, files or [], selected), selected, _image_batch_selection_text(selected, max_n)


def image_batch_select(path, files, max_n, everything):
    """Select the first `max_n` pictures (everything=True) or none."""
    selected = list(files or [])[: int(max_n)] if everything else []
    return _image_batch_wall(_clean_path(path), files or [], selected), selected, _image_batch_selection_text(selected, max_n)


def image_batch_select_all(path, files, max_n):
    return image_batch_select(path, files, max_n, True)


def image_batch_select_none(path, files, max_n):
    return image_batch_select(path, files, max_n, False)


def image_batch_selection_text(selected, max_n):
    return _image_batch_selection_text(selected, max_n)


_PICK_FOLDER_SCRIPT = (
    "import sys, tkinter\n"
    "from tkinter import filedialog\n"
    "r = tkinter.Tk(); r.withdraw(); r.attributes('-topmost', True)\n"
    "p = filedialog.askdirectory(title='Pick the folder with the pictures', initialdir=sys.argv[1] or None, mustexist=True)\n"
    "sys.stdout.write(p)\n"
)


def image_batch_pick(current, max_n):
    """📁 button: the system's own folder dialog (this GUI only listens on 127.0.0.1, so the dialog opens on this PC).
    Cancelling keeps what was there."""
    start = _clean_path(current)
    start = start if os.path.isdir(start) else ""
    try:
        done = subprocess.run([sys.executable, "-c", _PICK_FOLDER_SCRIPT, start], capture_output=True, text=True,
                              encoding="utf-8", timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        raise gr.Error(f"打不開選擇資料夾的視窗：{exc}；請直接把路徑貼到欄位裡") from exc
    picked = os.path.normpath(done.stdout.strip()) if done.stdout.strip() else (current or "")
    return (picked, *image_batch_load(picked, max_n))


def image_batch_thumbnail(path, run_dir, box=(384, 512)):
    """A 3:4-box thumbnail (scaled to fit, never cropped, so a face at the edge stays visible) under the run folder, or None
    when the file cannot be read. The picture itself is only read, never changed or copied whole."""
    try:
        from PIL import Image

        out = os.path.join(run_dir, "thumbs", os.path.basename(path) + ".jpg")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.isfile(out) and os.path.getmtime(out) >= os.path.getmtime(path):
            return out
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail(box)
            im.save(out, quality=85)
        return out
    except (OSError, ValueError):
        return None


@_show_usage_errors
def image_batch_run(folder, selected, max_n, attested, write_prompts, allow_photoreal, progress=gr.Progress()):
    """📂 folder batch: every picture is sorted into a type (faces, no Qwen) and, when the local Qwen can see pictures,
    judged fit or not and described, then a prompt is written for each installed model (image_batch.run). Nothing is
    drawn and the folder is only read; the report goes to a run folder. Streams (table rows, status, log)."""
    folder = _clean_path(folder)
    max_n = int(max_n or image_batch.MAX_IMAGES)
    if not folder:
        raise gr.Error("先選好資料夾：按「📁 選擇資料夾」，或把路徑貼到欄位裡")
    if not attested:
        raise gr.Error("要先勾選聲明：這些圖是你自己生成的虛構成人角色，不是真人照片、截圖或露骨內容")
    # refuses a missing folder / nothing picked / more than the limit before anything starts
    image_batch.list_images(folder, limit=max_n, only=list(selected or []))
    _BATCH_STOP.clear()
    run_dir = image_batch.new_run_dir(os.path.join(os.path.dirname(__file__), "reference_candidates"))
    models = image_batch.available_models()
    rows, records, thumbs = [], [], []

    def work(log):
        describe = None
        if write_prompts:
            _free_comfyui_models()  # Qwen and a loaded model must not share the card
            if image_batch.has_vision_now():
                describe = functools.partial(image_batch.describe_with_qwen, allow_photoreal=bool(allow_photoreal))
            else:
                log("目前的 Qwen 沒有視覺能力：只做類型分類，不寫 prompt（換一個支援圖片的 Ollama 模型才能寫）")
        log(f"資料夾：{folder}｜已安裝的模型：{', '.join(models) or '（沒有）'}｜報告：{run_dir}")
        for rec in image_batch.run(
                folder, attested=True, detect=image_batch.detect_faces, describe=describe, rewrite=prompt_rewrite.rewrite,
                models=models, run_dir=run_dir, should_stop=_BATCH_STOP.is_set, log=log,
                allow_photoreal=bool(allow_photoreal), only=list(selected or []), limit=max_n):
            records.append(rec)
            ratio = "" if rec["face_ratio"] is None else f"{rec['face_ratio']:.0%}"
            prompts = "\n".join(f"{m}: {d['prompt']}" for m, d in rec["prompts"].items())
            rows.append([rec["file"], rec["type_label"], ratio, rec["status"], rec["scene"] or rec["reason"], prompts])
            thumb = image_batch_thumbnail(os.path.join(folder, rec["file"]), run_dir)
            if thumb:
                thumbs.append((thumb, f"{rec['file']}｜{rec['type_label']}｜{rec['status']}"))

    def status(note):
        counts = {s: sum(r["status"] == s for r in records) for s in ("ok", "typed", "skipped", "error")}
        return (f"已處理 {len(records)} 張{note}｜寫好 prompt {counts['ok']}｜只分類 {counts['typed']}｜"
                f"跳過 {counts['skipped']}｜失敗 {counts['error']}")

    yield [], "準備中…", "", []
    for kind_, value in _live(work):
        if kind_ == "log":
            yield [list(r) for r in rows], status("（進行中…）"), value, list(thumbs)
        else:
            yield ([list(r) for r in rows], status("（完成）") + f"\n\n報告：`{os.path.join(run_dir, 'report.json')}`",
                   value[1], list(thumbs))


def auto_inpaint_toggle(paths, kept, evt: gr.SelectData):
    """Click on a wall picture = keep it, click again = take it back. Returns (kept paths, kept gallery, text)."""
    kept = list(kept or [])
    if 0 <= evt.index < len(paths or []):
        path = paths[evt.index]
        kept = [p for p in kept if p != path] if path in kept else kept + [path]
    return kept, [(p, os.path.basename(p)) for p in kept], f"留用 {len(kept)} 張"


@_show_usage_errors
def auto_inpaint_save(kept):
    """Copy the kept pictures into outputs/auto_inpaint_kept (the run folders hold every variant, this one only the picks)."""
    if not kept:
        raise gr.Error("先在上面的結果牆點選要留用的圖")
    os.makedirs(AUTO_INPAINT_KEPT_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for i, path in enumerate(kept, 1):
        shutil.copy2(path, os.path.join(AUTO_INPAINT_KEPT_DIR, f"{stamp}_{i:02d}_{os.path.basename(path)}"))
    return f"已存 {len(kept)} 張到 `{AUTO_INPAINT_KEPT_DIR}`"


def _detect_faces(path):
    import face_similarity as fs

    return [{"bbox": tuple(f.bbox)} for f in fs._get_app().get(fs._read_image_bgr(path)) if f.det_score >= 0.5]


def _face_similarity(path_a, path_b):
    import face_similarity as fs

    a, b = fs._best_face(fs._read_image_bgr(path_a)), fs._best_face(fs._read_image_bgr(path_b))
    if a is None or b is None:
        return None
    return float((a.normed_embedding * b.normed_embedding).sum())


@_show_usage_errors
def face_realism_run(image_path, strength, tier, negative_prompt, seed, style_positive, style_negative, force_local,
                     progress=gr.Progress()):
    """Re-render each face of the picture with Z-Image Turbo at a low denoise so over-smooth skin gets real texture;
    the rest of the picture is untouched (face_realism.run). Returns (picture, summary)."""
    if not image_path:
        raise gr.Error("先放一張臉太光滑的圖")
    missing = client.zimage_missing_files("z_image_turbo")
    if missing:
        raise gr.Error(f"找不到 Z-Image 模型檔：{', '.join(missing)}——下載指令見 README「Z-Image Turbo（選用安裝）」")
    _route(rp.image_kind("z_image_turbo", False), force_local, progress=progress, interactive=True)
    _ensure_comfyui()
    out_dir = os.path.join(os.path.dirname(__file__), "reference_candidates")
    work_dir = os.path.join(out_dir, f"face_realism_{time.strftime('%Y%m%d_%H%M%S')}")
    positive, negative = face_realism.prompts(tier, _picker_extra_in_english(negative_prompt), style_positive,
                                              style_negative)
    seed = int(seed)

    def _refine(crop_path, stem, denoise):
        raw = client.submit_img2img_refine_zimage(crop_path, positive, negative, seed, stem, denoise=denoise)
        target = os.path.join(work_dir, f"{stem}.png")
        shutil.move(raw, target)
        return target

    out_path = os.path.join(out_dir, f"gui_face_realism_seed{seed}_{int(time.time())}.png")
    with client.progress_reporter(_step_reporter(progress)):
        result = face_realism.run(image_path, out_path, work_dir, strength, detect=_detect_faces, refine=_refine,
                                  similarity=_face_similarity, log=gr.Info)
    lines = []
    for i, face in enumerate(result["faces"], 1):
        if face["applied"]:
            lines.append(f"臉 {i}：已修正（denoise {face['denoise']}，像原本的臉 {face['similarity']}）")
        else:
            lines.append(f"臉 {i}：{face['note'] or '沒有處理'}")
    return out_path, "\n\n".join(lines) + f"\n\n每個階段的圖在 `{work_dir}`"


@_show_usage_errors
def restore_photo_run(image_path, color, scale, face, face_strength, brighten, small_faces, scratches, editor,
                      progress=gr.Progress()):
    """Old / poor quality picture -> restored copy (restore_photo.py, all on the CPU, so no GPU routing). A picture
    painted on in `editor` is used instead of image_path, and exactly the painted part is repaired. Returns
    (restored picture, repair mask or None, notes)."""
    mask_path = None
    if editor and any(editor.get("layers") or []):
        painted = _editor_to_image_and_mask(editor, os.path.join(os.path.dirname(__file__), "reference_candidates"))
        image_path, mask_path = painted
    if not image_path:
        raise gr.Error("先放一張要修復的舊照片")
    progress(0.05, desc="修復中（用 CPU，放大要一點時間）…")
    target, notes = restore_photo.restore_file(
        image_path, os.path.join(od.current(), "restored"), scale=int(scale), color=color, face=face,
        face_strength=float(face_strength), exposure="auto" if brighten else "off",
        min_face=0 if small_faces else restore_photo.MIN_FACE_PX, scratches=scratches, scratch_mask_path=mask_path,
        log=lambda text: progress(0.5, desc=text))
    mask_out = restore_photo.mask_path_for(target)
    return (target, mask_out if os.path.isfile(mask_out) else None,
            "\n\n".join(notes) + f"\n\n存在 `{target}`，原圖沒有改動。")


def _free_comfyui_models():
    """Ask a running ComfyUI to drop its cached models, so a ~6 GB Ollama model fits next to nothing. Skipped while
    ComfyUI has queued work (it is not ours to free); the GUI's "gpu" concurrency id means that is rare."""
    if gpu_topology.effective_split():
        return  # Qwen sits on its own card: nothing of ComfyUI has to move
    if not client.is_server_running():
        return
    try:
        running, pending = client._queue_ids()
        if running or pending:
            return
        requests.post(f"{client.COMFYUI_URL}/free", json={"unload_models": True, "free_memory": True}, timeout=30)
    except (requests.RequestException, ValueError):
        pass


PZ_SCENES = scene_library.list_all("suggestive")
PZ_SCENE_CHOICES = [(s["name_zh"] + ("（suggestive）" if s["tier"] == "suggestive" else ""), s["slug"]) for s in PZ_SCENES]


def _apply_scene(prompt, slug, tier):
    """The prompt with a scene from the library (main or extra file) put into it; unchanged when no scene is picked."""
    if not slug:
        return prompt
    try:
        scene = scene_library.get_any(slug)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    if scene["tier"] == "suggestive" and tier == "safe":
        raise gr.Error(f"場景「{scene['name_zh']}」是 suggestive 級，內容分級是 safe 時不能用；換場景或把分級改成 suggestive")
    return scene_library.combine_scene(prompt, slug)


def _pony_zimage_inputs(character, anchor, custom_anchor, pose_library, resolution, use_faceid=True):
    """The checks the single and the batch button share: (trigger, anchor_path, pose_name, width, height).
    With `use_faceid` off the anchor is dropped, so FaceID and the face detailer are left out of the graph (InsightFace
    stops the whole run with "No face detected" when the reference picture has no face)."""
    trigger = None if character == NO_CHARACTER else character
    anchor_path = (custom_anchor or anchor) if use_faceid else None
    if trigger and use_faceid and not anchor_path:
        raise gr.Error("選了角色就要選一張 anchor 圖，或自行上傳一張")
    pose_name = None if (not pose_library or pose_library == POSE_NONE) else pose_library
    if resolution == RESOLUTION_SQUARE:
        width, height = client.WIDTH, client.HEIGHT
    elif resolution == RESOLUTION_PORTRAIT:
        width, height = gc.FULL_BODY_RESOLUTION
    elif resolution == RESOLUTION_LANDSCAPE:
        height, width = gc.FULL_BODY_RESOLUTION
    else:
        width, height = None, None
    if pose_name and width:
        loss = pose_skeletons.crop_fraction(pose_name, width, height)
        if loss > pose_skeletons.CANVAS_CROP_TOLERANCE:
            sw, sh = pose_skeletons.canvas_for(pose_name)
            raise gr.Error(f"骨架庫姿勢「{pose_name}」是 {sw}x{sh} 直式，這個畫布比例會把骨架裁掉 {loss * 100:.0f}%。"
                           "畫布比例請改成「自動」或「直向」。")
    return trigger, anchor_path, pose_name, width, height


@_show_usage_errors
def generate_pony_zimage(character, anchor, custom_anchor, prompt, scene, tier, negative_prompt, seed,
                         ip_adapter_weight, pose_library, controlnet_strength, resolution, pony_checkpoint, denoise,
                         pony_steps, pony_cfg, zimage_steps, zimage_cfg, skip_refine, use_qwen, force_local,
                         use_faceid=True, progress=gr.Progress()):
    """The 🧩 integration tab: Pony decides who and what pose, Z-Image re-renders the material. Streams
    (Pony picture, final picture, English prompts, log): the log box and the terminal show each step, the ComfyUI step
    bar and a GPU/RAM line every 10 s; the two pictures stay visible so they can be compared."""
    if not prompt.strip():
        raise gr.Error("請輸入 prompt")
    prompt = _apply_scene(prompt, scene, tier)
    trigger, anchor_path, pose_name, width, height = _pony_zimage_inputs(
        character, anchor, custom_anchor, pose_library, resolution, use_faceid)
    decision =_route(rp.image_kind(pony_checkpoint, True, uses_pose=bool(pose_name)), force_local,
                      progress=progress, interactive=True)
    _ensure_comfyui()
    if not skip_refine:
        missing = client.zimage_missing_files("z_image_turbo")
        if missing:
            raise gr.Error(f"找不到 Z-Image 模型檔：{', '.join(missing)}——下載指令見 README「Z-Image Turbo（選用安裝）」")
        gr.Info("兩段式：先用 Pony 生底圖，再換 Z-Image 重畫質感；兩個模型要輪流載入，比單段多約 30-60 秒")
    out_dir = os.path.join(os.path.dirname(__file__), "reference_candidates")
    stem = f"gui_ponyz_seed{int(seed)}"
    plan = _Plan(decision, mode=catalog.MODE_TXT2IMG_HQ, media_kind="image",
                 catalog_id=f"{pony_checkpoint}:pony_zimage", params=dict(prompt=prompt, seed=int(seed)),
                 output_path=os.path.join(out_dir, f"{stem}.png"))

    def work(log):
        log(f"開始：{pony_checkpoint} 底圖 → Z-Image 重畫（denoise {float(denoise)}），seed {int(seed)}")
        # CLIP (Pony) largely ignores Chinese, so Chinese input is translated instead of making the user press a
        # button first; already-English text is left untouched.
        refine_prompt = None
        if use_qwen and not prompt.isascii():
            # Qwen writes Pony tags and Z-Image sentences separately. It runs before ComfyUI loads anything and
            # unloads itself (keep_alive 0); a model ComfyUI still holds from the last picture is released first.
            log("Qwen 改寫提示詞：先請 ComfyUI 釋放模型，再載入 qwen3.5:9b（約 10-30 秒）…")
            _free_comfyui_models()
            try:
                english, refine_prompt = prompt_rewrite.rewrite(prompt)
            except (requests.RequestException, KeyError, ValueError) as exc:
                raise gr.Error(f"Qwen 改寫失敗（{exc}）——取消勾選「用 Qwen 改寫」就會改用一般翻譯") from exc
            log(f"Pony 標籤：{english}")
            log(f"Z-Image 句子：{refine_prompt}")
        else:
            english = _picker_extra_in_english(prompt)
            if english != prompt:
                log(f"翻譯成英文：{english}")
        negative = _picker_extra_in_english(negative_prompt)
        log(f"GPU 狀態：{_h3_local_choices.machine_status()}")
        with client.progress_reporter(_step_logger(progress, log)), _h3_local_choices._Heartbeat(log, "生成中"):
            paths = _run_or_defer(gc.gen_pony_zimage, plan,
                                  prompt=english, extra_negative=negative, tier=tier, trigger=trigger,
                                  anchor_path=anchor_path, out_dir=out_dir, seed=int(seed), filename=stem,
                                  ip_adapter_weight=ip_adapter_weight, denoise=float(denoise),
                                  pony_steps=int(pony_steps), pony_cfg=float(pony_cfg),
                                  zimage_steps=int(zimage_steps), zimage_cfg=float(zimage_cfg),
                                  pony_checkpoint=pony_checkpoint, skip_refine=bool(skip_refine),
                                  refine_prompt=refine_prompt, pose_name=pose_name,
                                  controlnet_strength=controlnet_strength if pose_name else None,
                                  width=width, height=height, use_facedetailer=bool(anchor_path), hq=True, log=log)
        _record_picture(log, base=paths[0], final=paths[1], prompt_original=prompt, prompt_pony=english,
                        prompt_zimage=refine_prompt, negative=negative, seed=int(seed), denoise=float(denoise),
                        pony_checkpoint=pony_checkpoint, tier=tier, character=trigger, qwen=bool(refine_prompt))
        log("完成")
        sent = english if not refine_prompt else f"Pony：{english}\nZ-Image：{refine_prompt}"
        return paths, sent

    for kind, value in _live(work):
        if kind == "log":
            yield gr.update(), gr.update(), gr.update(), value
        else:
            (paths, sent), log_text = value
            yield paths[0], paths[1], sent, log_text


def _record_picture(log, **fields):
    """Write the picture and its prompts to the gallery record. A failure here must not lose a finished picture."""
    try:
        gallery_log.record(**fields)
    except (OSError, ValueError) as exc:
        log(f"⚠️ 圖庫紀錄沒寫成功（圖本身已存好）：{exc}")


_BATCH_STOP = threading.Event()
ZIMAGE_REFINE_SECONDS = 40  # measured 2026-10-21: the Z-Image pass on top of the Pony picture


def pz_batch_count_text(prompts_text, scenes, per_prompt):
    return pony_zimage_batch.count_summary(prompts_text, len(scenes or []), per_prompt)


def pony_zimage_batch_stop():
    _BATCH_STOP.set()
    return "⏹ 已要求停止：目前這張跑完就會停下，後面的不會再開始"


def _batch_status(records, total, note=""):
    done = [r for r in records if r["status"] == "ok"]
    bad = [r for r in records if r["status"] == "error"]
    lines = [f"進度 {len(records)}/{total}：成功 {len(done)}、失敗 {len(bad)}" + (f"　{note}" if note else "")]
    lines += [f"- ❌ #{r['index']}（prompt {r['prompt_no']}，seed {r['seed']}）：{r['error']}" for r in bad]
    return "\n".join(lines)


@_show_usage_errors
def generate_pony_zimage_batch(character, anchor, custom_anchor, prompts_text, scenes, tier, negative_prompt,
                               ip_adapter_weight, pose_library, controlnet_strength, resolution, pony_checkpoint,
                               denoise, pony_steps, pony_cfg, zimage_steps, zimage_cfg, skip_refine, use_qwen,
                               per_prompt, force_local, use_faceid=True, progress=gr.Progress(), *, rewriter=None):
    """Batch button of the 🧩 tab: one prompt per line, `per_prompt` pictures each, every picture with its own random seed.
    Streams (gallery items, status, log) while the card works: the log box and the terminal show every step, the ComfyUI
    step bar and a GPU/RAM line every 10 s, and each finished picture is added to the wall."""
    prompts = pony_zimage_batch.parse_prompts(prompts_text)
    if scenes:
        # every prompt line in every picked scene: 2 lines x 5 scenes = 10 prompts, each then made `per_prompt` times
        prompts = [_apply_scene(p, slug, tier) for p in prompts for slug in scenes]
    jobs = pony_zimage_batch.plan_jobs(prompts, per_prompt)
    negative_prompt = _picker_extra_in_english(negative_prompt)
    trigger, anchor_path, pose_name, width, height = _pony_zimage_inputs(
        character, anchor, custom_anchor, pose_library, resolution, use_faceid)
    kind =rp.image_kind(pony_checkpoint, True, uses_pose=bool(pose_name))
    est = (rp.JOB_COSTS[kind].seconds + (0 if skip_refine else ZIMAGE_REFINE_SECONDS)) * len(jobs)
    _route(kind, force_local, est_seconds=est, progress=progress)
    _ensure_comfyui()
    if not skip_refine:
        missing = client.zimage_missing_files("z_image_turbo")
        if missing:
            raise gr.Error(f"找不到 Z-Image 模型檔：{', '.join(missing)}——下載指令見 README「Z-Image Turbo（選用安裝）」")
    gr.Info(f"批次 {len(jobs)} 張（{len(prompts)} 行 prompt），每張各自隨機 seed、依序生成，每張之間會等 GPU 降溫；"
            "「停止批次」會在目前這張跑完後停下")
    _BATCH_STOP.clear()
    out_root = os.path.join(os.path.dirname(__file__), "reference_candidates")
    batch_dir = pony_zimage_batch.new_batch_dir(out_root)
    settings = rp.load_settings()
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "pony_checkpoint": pony_checkpoint,
            "denoise": float(denoise), "pony_steps": int(pony_steps), "pony_cfg": float(pony_cfg),
            "zimage_steps": int(zimage_steps), "zimage_cfg": float(zimage_cfg),
            "skip_refine": bool(skip_refine), "tier": tier, "qwen": bool(use_qwen),
            "per_prompt": int(per_prompt), "prompts": prompts}
    items, records = [], []

    def work(log):
        log(f"批次開始：{len(prompts)} 行 prompt × {int(per_prompt)} 張 = {len(jobs)} 張，每張各自隨機 seed")
        log(f"輸出資料夾：{batch_dir}")

        def _batch_prepare(prompt):
            # Chinese -> English once per distinct line, before any picture: Qwen and ComfyUI must not share the card
            if use_qwen and not prompt.isascii():
                log(f"Qwen 改寫：{prompt[:40]}…")
                _free_comfyui_models()
                try:
                    pony, zimage = (rewriter or prompt_rewrite.rewrite)(prompt)
                except (requests.RequestException, KeyError, ValueError) as exc:
                    raise RuntimeError(f"Qwen 改寫失敗（{exc}）") from exc
                log(f"  Pony 標籤：{pony}")
                log(f"  Z-Image 句子：{zimage}")
                return {"pony": pony, "zimage": zimage}
            english = _picker_extra_in_english(prompt)
            log(f"翻譯：{english}")
            return {"pony": english, "zimage": None}

        def _batch_generate(job, prepared, stem):
            progress(None, desc=f"第 {job.index}/{len(jobs)} 張 · seed {job.seed}")
            log(f"▶ #{job.index}/{len(jobs)}（prompt {job.prompt_no}，seed {job.seed}）開始｜{_h3_local_choices.machine_status()}")
            with client.progress_reporter(_step_logger(progress, log)), \
                    _h3_local_choices._Heartbeat(log, f"#{job.index} 生成中"):
                return gc.gen_pony_zimage(
                    prepared["pony"], negative_prompt, tier, trigger, anchor_path, batch_dir, job.seed, stem,
                    ip_adapter_weight, denoise=float(denoise), pony_checkpoint=pony_checkpoint,
                    pony_steps=int(pony_steps), pony_cfg=float(pony_cfg), zimage_steps=int(zimage_steps),
                    zimage_cfg=float(zimage_cfg),
                    skip_refine=bool(skip_refine), refine_prompt=prepared["zimage"], pose_name=pose_name,
                    controlnet_strength=controlnet_strength if pose_name else None,
                    width=width, height=height, use_facedetailer=bool(anchor_path), hq=True, log=log)

        try:
            with rp.track(kind, est):
                for rec in pony_zimage_batch.run_batch(
                        jobs, prepare=_batch_prepare, generate=_batch_generate, guard=gpu_guard,
                        start_temp_c=rp.start_temp_c(settings), should_stop=_BATCH_STOP.is_set,
                        batch_dir=batch_dir, meta=meta, log=log):
                    records.append(rec)
                    if rec["status"] == "ok":
                        english = rec["english"] or {}
                        _record_picture(log, base=rec["base"], final=rec["final"], prompt_original=rec["prompt"],
                                        prompt_pony=english.get("pony", ""), prompt_zimage=english.get("zimage"),
                                        negative=negative_prompt, seed=rec["seed"], denoise=float(denoise),
                                        pony_checkpoint=pony_checkpoint, tier=tier, character=trigger,
                                        qwen=bool(english.get("zimage")), source="batch", batch_dir=batch_dir)
                    shown = rec["final"] or rec["base"]
                    if shown:
                        items.append((shown, f"#{rec['index']} · prompt {rec['prompt_no']} · seed {rec['seed']}"))
                    mark = {"ok": "✔", "error": "✖", "stopped": "⏹"}[rec["status"]]
                    log(f"{mark} #{rec['index']}（seed {rec['seed']}）{rec['status']}"
                        + (f"：{rec['seconds']} 秒，等降溫 {rec['waited_seconds']} 秒" if rec["status"] == "ok" else "")
                        + (f"：{rec['error']}" if rec["error"] else ""))
        except gpu_guard.GpuBusy as exc:
            raise gc.UsageError(f"GPU 現在不能開始批次：{exc}") from exc
        log(f"批次結束：成功 {sum(r['status'] == 'ok' for r in records)}／{len(jobs)}｜清單 {batch_dir}")

    yield items, f"準備中：{len(prompts)} 行 prompt…", ""
    for kind_, value in _live(work):
        if kind_ == "log":
            yield list(items), _batch_status(records, len(jobs), "（生成中…）"), value
        else:
            stopped = any(r["status"] == "stopped" for r in records)
            yield (list(items),
                   _batch_status(records, len(jobs), "（已停止）" if stopped else "（完成）")
                   + f"\n\n清單與原圖：`{batch_dir}`（manifest.json 有每張的 seed 與英文 prompt）",
                   value[1])


def pz_tune_estimate(rounds, per_round, skip_refine):
    total = int(rounds) * int(per_round)
    each = rp.JOB_COSTS[rp.image_kind(gc.PONY_ZIMAGE_DEFAULT_PONY, True, uses_pose=False)].seconds \
        + (0 if skip_refine else ZIMAGE_REFINE_SECONDS) + 20  # + about 20 s of Qwen per attempt
    return (f"最多 {int(rounds)} 輪 × {int(per_round)} 張 = **{total}** 張，約 {total * each // 60} 分鐘起"
            f"（不含等降溫；分數到 {prompt_tune.GOOD_ENOUGH} 會提早結束，一次上限 {prompt_tune.MAX_TOTAL} 張）")


@_show_usage_errors
def pony_zimage_tune(goal, framing, rounds, per_round, character, anchor, custom_anchor, use_faceid, tier,
                     negative_prompt, seed, ip_adapter_weight, pose_library, controlnet_strength, resolution,
                     pony_checkpoint, denoise, pony_steps, pony_cfg, zimage_steps, zimage_cfg, skip_refine,
                     force_local, progress=gr.Progress()):
    """🔁 auto-tune of the 🧩 tab: the local Qwen writes a prompt, the picture is made with this tab's settings and the
    same seed every time, the framing is scored, and Qwen gets the score back for the next round (prompt_tune.run).
    Streams (gallery items, status, log, best prompts)."""
    rounds, per_round = prompt_tune.check_limits(rounds, per_round)
    trigger, anchor_path, pose_name, width, height = _pony_zimage_inputs(
        character, anchor, custom_anchor, pose_library, resolution, use_faceid)
    kind = rp.image_kind(pony_checkpoint, True, uses_pose=bool(pose_name))
    est = (rp.JOB_COSTS[kind].seconds + (0 if skip_refine else ZIMAGE_REFINE_SECONDS)) * rounds * per_round
    _route(kind, force_local, est_seconds=est, progress=progress)
    _ensure_comfyui()
    if not skip_refine:
        missing = client.zimage_missing_files("z_image_turbo")
        if missing:
            raise gr.Error(f"找不到 Z-Image 模型檔：{', '.join(missing)}——下載指令見 README「Z-Image Turbo（選用安裝）」")
    _BATCH_STOP.clear()
    run_dir = prompt_tune.new_run_dir(os.path.join(os.path.dirname(__file__), "reference_candidates"))
    negative = _picker_extra_in_english(negative_prompt)
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "pony_checkpoint": pony_checkpoint, "seed": int(seed),
            "denoise": float(denoise), "tier": tier, "skip_refine": bool(skip_refine), "anchor": anchor_path}
    items, records = [], []

    def _tune_propose(goal_, framing_, history, attempt):
        _free_comfyui_models()  # Qwen and a loaded Pony/Z-Image must not share the card
        return prompt_tune.ask_qwen(goal_, framing_, history, attempt)

    def _tune_generate(pony, zimage, stem):
        with client.progress_reporter(_step_logger(progress, log_ref[0])), \
                _h3_local_choices._Heartbeat(log_ref[0], f"{stem} 生成中"):
            return gc.gen_pony_zimage(
                pony, negative, tier, trigger, anchor_path, run_dir, int(seed), stem, ip_adapter_weight,
                denoise=float(denoise), pony_checkpoint=pony_checkpoint, pony_steps=int(pony_steps),
                pony_cfg=float(pony_cfg), zimage_steps=int(zimage_steps), zimage_cfg=float(zimage_cfg),
                skip_refine=bool(skip_refine), refine_prompt=zimage, pose_name=pose_name,
                controlnet_strength=controlnet_strength if pose_name else None,
                width=width, height=height, use_facedetailer=bool(anchor_path), hq=True, log=log_ref[0])

    def _tune_score(path):
        face, identity = prompt_tune.measure(path, anchor_path)
        return prompt_tune.judge(face, framing, identity)

    log_ref = [print]

    def work(log):
        log_ref[0] = log
        log(f"自動調 prompt：{goal}｜目標 {prompt_tune.FRAMINGS[framing]['label']}｜最多 {rounds} 輪 × {per_round} 張"
            f"｜seed 固定 {int(seed)}")
        log(f"輸出資料夾：{run_dir}")
        try:
            with rp.track(kind, est):
                for rec in prompt_tune.run(
                        goal, framing, rounds, per_round, propose=_tune_propose, generate=_tune_generate, score=_tune_score,
                        guard=gpu_guard, start_temp_c=rp.start_temp_c(rp.load_settings()),
                        should_stop=_BATCH_STOP.is_set, run_dir=run_dir, meta=meta, log=log):
                    records.append(rec)
                    shown = rec["final"] or rec["base"]
                    if shown:
                        items.append((shown, f"#{rec['attempt']}（第 {rec['round']} 輪）分數 {rec['score']}"))
        except gpu_guard.GpuBusy as exc:
            raise gc.UsageError(f"GPU 現在不能開始：{exc}") from exc
        top = prompt_tune.best(records)
        log(f"結束：{len(records)} 次嘗試｜清單 {run_dir}")
        return "" if top is None else f"最佳 #{top['attempt']}（分數 {top['score']}）\nPony：{top['pony']}\nZ-Image：{top['zimage']}"

    def status(note):
        top = prompt_tune.best(records)
        line = f"已嘗試 {len(records)} 次{note}"
        return line + (f"｜目前最佳 #{top['attempt']} 分數 {top['score']}：{top['feedback']}" if top else "")

    yield items, "準備中…", "", ""
    for kind_, value in _live(work):
        if kind_ == "log":
            yield list(items), status("（進行中…）"), value, gr.update()
        else:
            yield list(items), status("（完成）") + f"\n\n清單與原圖：`{run_dir}`（manifest.json）", value[1], value[0]


# --- 🧬 random fictional adult characters from common traits (training/persona_roll.py) ---------------------------


# --- ☁️ Colab 生成: pictures and clips on Colab, started and followed from the page (training/colab_panel.py) -----------


def _colab_say(text):
    _console_line(f"[{datetime.datetime.now():%H:%M:%S}] [Colab] {text}")


@_show_usage_errors
def colab_images_estimate(prompt, aspect, count):
    """「預估」: nothing is queued and no compute unit is spent."""
    result = colab_panel.request_images(prompt, aspect, count, confirm=False)
    _colab_say(f"預估生圖：{int(count)} 張 {aspect}")
    return colab_panel.estimate_text(result) + colab_panel.queue_warning(colab_panel.pending_zimage_jobs())


@_show_usage_errors
def colab_images_start(prompt, aspect, count, sure):
    if not sure:
        raise gc.UsageError("請先勾選「我了解會花 Colab 運算單位」")
    result = colab_panel.request_images(prompt, aspect, count, confirm=True)
    _colab_say(f"開始生圖：{int(count)} 張 {aspect}，工作 {result['job_id']}")
    gr.Info("已排入佇列，下面會即時顯示狀態；每台新的 Colab VM 要你在瀏覽器按一次 Google Drive 同意")
    return False


def colab_pick_image(evt: gr.SelectData):
    """Click on a picture of the wall -> its id (the only way to choose an H3 first frame)."""
    image_id = colab_panel.id_from_caption(_wall_caption(evt.value))
    return image_id, (f"已選首幀：`{image_id}`" if image_id else "這張圖不是作品牆上的圖，不能當首幀")


@_show_usage_errors
def colab_video_estimate(image_id, description, soundscape, duration, locked, static):
    result = colab_panel.request_video(image_id, description, soundscape, duration, locked, static, confirm=False)
    _colab_say(f"預估影片：首幀 {image_id}，{int(duration)} 秒")
    return colab_panel.estimate_text(result)


@_show_usage_errors
def colab_video_start(image_id, description, soundscape, duration, locked, static, sure):
    if not sure:
        raise gc.UsageError("請先勾選「我了解會花 Colab 運算單位」")
    result = colab_panel.request_video(image_id, description, soundscape, duration, locked, static, confirm=True)
    _colab_say(f"開始影片：首幀 {image_id}，{int(duration)} 秒，工作 {result['job_id']}")
    gr.Info("已排入佇列，下面會即時顯示狀態；每個 session 要在瀏覽器按一次 Google Drive 同意，Docker Desktop 要開著")
    return False


@_show_usage_errors
def colab_consent_done():
    colab_panel.consent_done()
    _colab_say("使用者按了「我按好了」（Google Drive 同意）")
    gr.Info("已通知，會繼續")


@_show_usage_errors
def colab_cancel():
    result = colab_panel.cancel_current()
    _colab_say(f"要求取消：{result['job_id']}")
    gr.Info(result["message"])


def colab_check():
    _colab_say("檢查環境（免費）")
    return (colab_panel.preflight_summary(colab_panel.preflight()) + "\n\n"
            + colab_panel.status_summary(colab_panel.colab_status()))


def colab_stop():
    _colab_say("手動停止 Colab runtime")
    return colab_panel.stop_colab()


def colab_refresh(wall_signature):
    """Timer tick: (job card, consent banner visible, consent button, cancel button, log, job table, image wall,
    clip wall, signature). The two walls are only rebuilt when the set of files changed."""
    job = colab_panel.current_job()
    images, videos = colab_panel.wall("image"), colab_panel.wall("video")
    signature = [c for _, c in images] + [c for _, c in videos]
    changed = signature != wall_signature
    waiting = colab_panel.waiting_for_you(job)
    log = studio_api.read_log(job["job_id"]) if job else ""
    return (colab_panel.describe_job(job), gr.update(visible=waiting), gr.update(visible=colab_panel.is_active(job)),
            log, colab_panel.jobs_table(),
            images if changed else gr.update(), videos if changed else gr.update(), signature)


def _persona_say(text):
    """One timestamped line in the terminal for a step of the 🧬 tab that has no log box of its own."""
    _console_line(f"[{datetime.datetime.now():%H:%M:%S}] [人物產生器] {text}")


@_show_usage_errors
def persona_roll_ui(count, genders, *picked):
    """「產生人物清單」: draw the characters from the picked traits (no GPU) -> (one English prompt per line, summary table)."""
    choices = dict(zip((trait[0] for trait in persona_roll.TRAITS), picked))
    narrowed = [persona_roll.TRAIT_NAMES[key] for key, labels in choices.items() if labels]
    _persona_say(f"產生清單：{int(count)} 位，性別 {'、'.join(genders) or '不限'}，限制的特徵：{'、'.join(narrowed) or '無（全部隨機）'}")
    people = persona_roll.roll(count, choices, genders)
    for number, person in enumerate(people, 1):
        _persona_say(f"  #{number} {person['summary']}")
    _persona_say(f"清單完成：{len(people)} 位（沒用顯卡）")
    return persona_roll.prompt_lines(people), persona_roll.zh_lines(people), persona_roll.summary_table(people)


@_show_usage_errors
def persona_generate(prompts_text, zh_text, use_qwen, tier, resolution, skip_refine, force_local, progress=gr.Progress()):
    """「生成這些人物」: the Pony x Z-Image batch with the standard settings, one picture per line, no character anchor
    (every person is a different face). The prompt box is editable, so the usual prompt assembly still adds the age-safety
    negative and the cfg floor. With Qwen on, the Chinese lines are sent instead: the batch has the local Qwen rewrite each
    one into Pony tags plus a Z-Image sentence (it only rewrites non-ASCII lines)."""
    _persona_say(f"按下生成：{len([x for x in (zh_text if use_qwen else prompts_text).splitlines() if x.strip()])} 行，"
                 f"分級 {tier}，{resolution}，{'只出 Pony 底圖' if skip_refine else 'Pony＋Z-Image 重畫'}，"
                 f"{'用 Qwen 改寫' if use_qwen else '直接用英文 prompt'}，額外負面詞 {persona_roll.PERSONA_NEGATIVE}")
    yield from generate_pony_zimage_batch(
        NO_CHARACTER, None, None, zh_text if use_qwen else prompts_text, [], tier, persona_roll.PERSONA_NEGATIVE,
        client.IP_ADAPTER_WEIGHT, POSE_NONE,
        client.CONTROLNET_STRENGTH, resolution, gc.PONY_ZIMAGE_DEFAULT_PONY, client.ZIMAGE_REFINE_DENOISE,
        client.HQ_BASE_STEPS, client.CFG, client.ZIMAGE_STEPS, client.ZIMAGE_CFG, skip_refine, bool(use_qwen), 1, force_local,
        False, progress, rewriter=persona_rewrite.rewrite)  # fmt: skip


def _wall_caption(value):
    """The caption of the picked wall item, whatever shape this Gradio version gives the select event."""
    if isinstance(value, dict):
        return value.get("caption")
    if isinstance(value, (list, tuple)) and len(value) > 1:
        return value[1]
    return None


def persona_pick(evt: gr.SelectData):
    """Click on a picture of the result wall -> (its seed for the "save as template" button, what was picked)."""
    seed = persona_templates.seed_from_caption(_wall_caption(evt.value))
    job = persona_templates.find_job(seed) if seed is not None else None
    if job is None:
        _persona_say(f"點了結果牆的圖（seed {seed}）：找不到批次紀錄")
        return None, "找不到這張圖的批次紀錄（太舊的批次、或不是批次生成的圖不能做模板）", None, None
    _persona_say(f"選了結果牆的圖：seed {seed}")
    final = job["image"] if job["base"] and job["image"] != job["base"] else None  # a base-only run shows one picture
    return seed, f"已選這張（seed {seed}）：\n\n`{job['prompt']}`", final, job["base"] or job["image"]


@_show_usage_errors
def persona_template_save(name, seed):
    """「存成模板」: the picked picture, its prompt and seed, under a name -> (status, template gallery, name box)."""
    job = persona_templates.find_job(seed) if seed is not None else None
    template = persona_templates.save(name, job)
    _persona_say(f"存成模板「{template['name']}」：seed {template['seed']}，檔案 {template['id']}")
    return f"✅ 已存成模板「{template['name']}」", persona_templates.gallery_items(), ""


def persona_template_pick(evt: gr.SelectData):
    """Click on a template -> (its id, its text)."""
    templates = persona_templates.list_templates()
    if evt.index is None or not 0 <= evt.index < len(templates):
        return None, "找不到這個模板，按「重新整理」"
    return templates[evt.index]["id"], persona_templates.describe(templates[evt.index])


@_show_usage_errors
def persona_template_add(template_id, lines_text):
    """「放進人物清單」: the template's prompt becomes one more line of the list box."""
    template = persona_templates.get(template_id)
    _persona_say(f"模板「{template['name']}」放進人物清單")
    return persona_templates.add_to_lines(lines_text, template["prompt"], persona_roll.MAX_PEOPLE)


@_show_usage_errors
def persona_template_to_main(template_id):
    """「填入 🧩 整合分頁」: the template's prompt and seed for the single-picture button there."""
    template = persona_templates.get(template_id)
    _persona_say(f"模板「{template['name']}」填入 🧩 整合分頁（seed {template['seed']}）")
    gr.Info("已填入「🧩 Pony × Z-Image 整合」的 Prompt 和 Seed，同一個 seed 加同一段 prompt 會得到差不多的圖")
    return template["prompt"], template["seed"]


@_show_usage_errors
def persona_template_delete(template_id):
    persona_templates.delete(template_id)
    _persona_say(f"刪除模板 {template_id}")
    return "🗑 已刪除模板", persona_templates.gallery_items(), None, ""


def persona_template_refresh():
    return persona_templates.gallery_items()


# --- 📚 gallery of the recorded Pony x Z-Image pictures (training/gallery_log.py) ----------------------------------

GALLERY_CAPTION_CHOICES = [("Pony 標籤（訓練 Pony 系 LoRA）", "pony"), ("Z-Image 句子（訓練 Z-Image LoRA）", "zimage"),
                           ("中文原句", "original")]
GALLERY_IMAGE_CHOICES = [("Z-Image 成品", "final"), ("Pony 底圖", "base")]
GALLERY_NO_SELECTION = "點一張圖，這裡會顯示它的 prompt 和設定。"


GALLERY_PAGE_SIZES = [10, 20, 30, 50, 100]


def _gallery_view(text, only_marked, image_kind, size, page):
    """(gallery items, ids in the same order, status line, the page actually shown) for one page of the current filter.
    Only the records of that page are looked at on disk, so a big gallery costs the same as a small one."""
    records = gallery_log.load(only_existing=False)
    marked = sum(1 for r in records if r.get("marked"))
    matches = gallery_log.search(records, text, only_marked)
    shown, total, pages, page = gallery_log.paginate(matches, page, size)
    items, ids, missing = [], [], 0
    for r in shown:
        path = gallery_log.picture(r, image_kind)
        if not path:
            missing += 1
            continue
        mark = "★ " if r.get("marked") else ""
        items.append((path, f"{mark}{r['created'][5:16]} · seed {r['seed']} · denoise {r['denoise']}"))
        ids.append(r["id"])
    size = max(1, min(int(size or gallery_log.DEFAULT_PAGE_SIZE), gallery_log.MAX_PAGE_SIZE))
    note = f"｜本頁有 {missing} 張的圖檔不見了" if missing else ""
    status = (f"共 **{total}** 張符合｜第 **{page} / {pages}** 頁（每頁 {size} 張，本頁 {len(items)} 張）"
              f"｜已標記訓練用 {marked} 張（★）{note}")
    return items, ids, status, page


def gallery_refresh(text, only_marked, image_kind, size, page):
    """Reload the page that is shown (after a mark, or when the tab is opened)."""
    return _gallery_view(text, only_marked, image_kind, size, page)


def gallery_first(text, only_marked, image_kind, size, page):
    """A new search, filter or page size starts again at page 1."""
    return _gallery_view(text, only_marked, image_kind, size, 1)


def gallery_prev(text, only_marked, image_kind, size, page):
    return _gallery_view(text, only_marked, image_kind, size, int(page or 1) - 1)


def gallery_next(text, only_marked, image_kind, size, page):
    return _gallery_view(text, only_marked, image_kind, size, int(page or 1) + 1)


def gallery_last(text, only_marked, image_kind, size, page):
    return _gallery_view(text, only_marked, image_kind, size, 10**9)  # clamped to the last page


def gallery_import_batches(text, only_marked, image_kind, size, page):
    added = gallery_log.import_batches(os.path.join(os.path.dirname(__file__), "reference_candidates"))
    gr.Info(f"從舊的批次清單補進 {added} 張" if added else "沒有可補進的舊批次（單張生成的舊圖當時沒存 prompt，補不進來）")
    return _gallery_view(text, only_marked, image_kind, size, 1)


def gallery_select(ids, evt: gr.SelectData):
    rec = gallery_log.find(ids[evt.index]) if 0 <= evt.index < len(ids) else None
    if rec is None:
        return "", GALLERY_NO_SELECTION, "", "", "", ""
    detail = (f"**{'★ 已標記訓練用' if rec.get('marked') else '未標記'}**｜{rec['created']}｜seed {rec['seed']}｜"
              f"Z-Image denoise {rec['denoise']}｜{rec['pony_checkpoint']}｜分級 {rec['tier']}"
              f"{'｜角色 ' + rec['character'] if rec.get('character') else ''}｜{'Qwen 改寫' if rec.get('qwen') else '一般翻譯'}\n\n"
              f"Pony 底圖：`{rec.get('base')}`\n\nZ-Image 成品：`{rec.get('final')}`")
    return (rec["id"], detail, rec.get("prompt_original") or "", rec.get("prompt_pony") or "",
            rec.get("prompt_zimage") or "", rec.get("negative") or "")


def _open_in_file_manager(path):
    try:
        subprocess.Popen(gallery_log.reveal_command(path))  # Explorer exits non-zero even when it worked: not waited for
    except OSError as exc:
        raise gr.Error(f"沒辦法從網頁開啟檔案總管（{exc}），請自己開啟：{path}") from exc


def gallery_open_folder(rec_id, image_kind):
    """Show the selected picture in the file manager (Explorer selects the file), so the files can be looked at or copied."""
    rec = gallery_log.find(rec_id) if rec_id else None
    if rec is None:
        raise gr.Error("先點一張圖")
    path = gallery_log.picture(rec, image_kind) or rec.get("final") or rec.get("base")
    if not path:
        raise gr.Error("這筆紀錄沒有圖檔路徑")
    _open_in_file_manager(path)
    gr.Info(f"已開啟：{os.path.dirname(path)}" + ("" if os.path.isfile(path) else "（圖檔已經不在，只打開了資料夾）"))


def gallery_open_root():
    """Show the folder the batches and single pictures are written to."""
    folder = os.path.join(os.path.dirname(__file__), "reference_candidates")
    os.makedirs(folder, exist_ok=True)
    _open_in_file_manager(folder)
    gr.Info(f"已開啟：{folder}")


FS_SOURCE_CHOICES = [("專案角色的 Anchor 圖", "anchor"), ("上傳一張圖", "upload")]
FS_WHICH_CHOICES = [("最大的臉", "largest"), ("圖裡全部的臉", "all"), ("第 1 張（由左數）", "1"), ("第 2 張", "2"),
                    ("第 3 張", "3")]  # fmt: skip
FS_REFINE_PROMPT = "a natural, detailed photograph of an adult, sharp face, natural skin texture"


def face_swap_status():
    ok, message = face_swap.model_status()
    return "✅ 換臉模型已就緒" if ok else f"⚠️ {message}"


def face_enact_status():
    ok, message = face_enact.status()
    return "✅ LivePortrait 已就緒" if ok else f"⚠️ {message}"


def gallery_to_swap(rec_id, image_kind):
    """The selected gallery picture becomes the picture to put a face on (it was made by this tool: no declaration).
    Returns it twice: for the image box (which Gradio copies to a cache) and as the remembered original path."""
    rec = gallery_log.find(rec_id) if rec_id else None
    path = gallery_log.picture(rec, image_kind) if rec else None
    if not path:
        raise gr.Error("先點一張圖")
    gr.Info("已帶到「🔄 換臉」分頁當作要換臉的圖")
    return path, path


FS_FIND_COUNTS = [20, 50, 100, 200]
FS_FIND_SHOWN = 24


def face_swap_check(target, which):
    """Under the target picture: is this a good face to swap onto (head angle, open mouth, small face)?"""
    if not target:
        return ""
    try:
        return face_swap.advice_text(face_swap.advice(target, which))
    except gc.UsageError as exc:
        return f"⚠️ {exc}"
    except Exception as exc:  # noqa: BLE001 - the advice is a courtesy: it must never break the tab
        return f"（沒辦法檢查這張臉：{type(exc).__name__}）"


def face_swap_find(count, kind, progress=gr.Progress()):
    """The newest `count` gallery pictures ranked by how good their face is to swap onto; the best ones are shown."""
    records = gallery_log.load()[: int(count)]
    paths = [p for p in (gallery_log.picture(r, kind) for r in records) if p]
    rows = face_swap.suitability(paths, progress=lambda done, total: progress(done / total, desc=f"檢查第 {done}/{total} 張"))
    best = rows[:FS_FIND_SHOWN]
    items = []
    for path, m, level, _ in best:
        mouth = "｜張嘴" if m["mouth_open"] >= face_swap.MOUTH_CAUTION else ""
        items.append((path, f"{face_swap.LEVEL_ICON[level]} 頭轉 {abs(m['yaw'])}° 低頭 {abs(m['pitch'])}°{mouth}｜臉 {m['size']}px"))
    good = sum(1 for row in rows if row[2] == "good")
    status = (f"圖庫最新 {len(paths)} 張裡有 {len(rows)} 張找得到臉，其中 {good} 張適合換；"
              f"下面列出最適合的 {len(best)} 張，點一張就會帶到上面。" if rows else "這些圖裡都找不到清楚的臉。")  # fmt: skip
    return items, [path for path, *_ in best], status


def face_swap_pick(paths, evt: gr.SelectData):
    try:
        path = paths[evt.index]
    except (IndexError, TypeError):
        raise gr.Error("清單已經變了，請重新按「找」") from None
    gr.Info("已帶到上面當作要換臉的圖")
    return path, path


def face_swap_source_check(source_mode, character, anchor, upload):
    """Under the face-source box: is the picture the face will be taken from a good one (face found, one face, not covered,
    not side-on, big enough)? The same choice of source as the swap makes."""
    chosen_anchor = anchor if character and character != NO_CHARACTER else None
    source, kind = face_swap.choose_source(source_mode, chosen_anchor, upload)
    if not source:
        return ""
    label = "角色的 Anchor 圖" if kind == "anchor" else "上傳的圖"
    try:
        return f"臉的來源（{label}）：" + face_swap.source_advice_text(face_swap.source_advice(source))
    except gc.UsageError as exc:
        return f"⚠️ {exc}"
    except Exception as exc:  # noqa: BLE001 - a courtesy: it must never break the tab
        return f"（沒辦法檢查這張來源臉：{type(exc).__name__}）"


FS_MOUTH_CHOICES = [("自動（原圖張嘴時，只把嘴裡面換回原圖）", "auto"), ("整個嘴都換回原圖（嘴型最像原圖，但臉比較不像來源）", "keep"),
                    ("不處理（用換上的嘴）", "swap")]  # fmt: skip
FS_EYES_CHOICES = [("自動（原圖閉眼或瞇眼時，把眼睛換回原圖）", "auto"), ("一律把眼睛換回原圖", "keep"),
                   ("不處理（用換上的眼睛）", "swap")]  # fmt: skip


@_show_usage_errors
def face_swap_run(target, target_origin, source_mode, character, anchor, upload, which, declared, refine, refine_denoise,
                  fix_color, fix_mouth, fix_eyes, enact=False, restore_model="none", restore_strength=0.7, progress=gr.Progress()):
    """The 🔄 tab: put a fictional character's face on a picture. Both pictures must be this tool's own or declared to be
    fictional adults (face_swap.check_sources); the swap runs on the CPU, the optional repaint is a light Z-Image pass.
    Streams (picture, note, log) like the other generating tabs: every step is in the page's log box and in the terminal, with
    the GPU / RAM line every 10 s and the ComfyUI step bar during the repaint."""

    def problem(text):  # shown under the button too: a toast alone disappears before it can be read
        gr.Warning(text)
        return gr.update(), f"⚠️ {text}"

    chosen_anchor = anchor if character and character != NO_CHARACTER else None
    source, source_kind = face_swap.choose_source(source_mode, chosen_anchor, upload)
    if not source:
        yield (*problem("還沒有臉的來源：選一個角色和它的 Anchor 圖，或在右邊上傳一張臉的來源圖"), "")
        return
    if not target:
        yield (*problem("請先放入要換臉的圖"), "")
        return
    target = face_swap.original_if_same(target, target_origin)  # a gallery picture is the tool's own, not an upload
    used = f"角色 {character} 的 Anchor 圖" if source_kind == "anchor" else "你上傳的圖"

    def work(log):
        started = time.time()
        log(f"開始換臉：目標圖 {os.path.basename(target)}｜臉來源：{used}｜換 {which}｜重畫：{'開（強度 ' + format(float(refine_denoise), 'g') + '）' if refine else '關'}")
        log(f"機器狀態：{_h3_local_choices.machine_status()}")
        warnings = []
        with _h3_local_choices._Heartbeat(log, "處理中"):
            for label, check, text_of in (
                ("目標臉", lambda: face_swap.advice(target, which), face_swap.advice_text),
                ("臉的來源", lambda: face_swap.source_advice(source), face_swap.source_advice_text),
            ):
                try:
                    advice = check()
                except Exception as exc:  # noqa: BLE001 - only a courtesy: the swap itself reports a missing face
                    log(f"{label}檢查略過：{type(exc).__name__}")
                    continue
                log(f"{label}檢查：{text_of(advice)}")
                if advice and advice["level"] != "good":
                    warnings.append(f"{label}：{text_of(advice)}")
            try:
                result = face_swap.swap(
                    target, source, which=which, declared=bool(declared), log=log,
                    fix={"color": bool(fix_color), "mouth": fix_mouth, "eyes": fix_eyes}, enact=bool(enact),
                    restore=None if restore_model in (None, "none") else {"model": restore_model, "strength": float(restore_strength)})  # fmt: skip
            except gc.UsageError as exc:
                log(f"✖ {exc}")
                return None, f"⚠️ {exc}"
            final, refined = result["output"], False
            if refine:
                log("準備 Z-Image 重畫（需要 ComfyUI，沒開會先啟動）…")
                _ensure_comfyui()
                missing = client.zimage_missing_files("z_image_turbo")
                if missing:
                    text = f"找不到 Z-Image 模型檔：{', '.join(missing)}；已換臉的圖在 {result['output']}"
                    log(f"✖ {text}")
                    return None, f"⚠️ {text}"
                prompt, negative = gc._build_prompt_and_negative(FS_REFINE_PROMPT, "", "safe", None, None, None, "z_image_turbo")
                repaint = time.time()
                log(f"Z-Image 重畫中（強度 {float(refine_denoise):g}）…")
                with client.progress_reporter(_step_logger(progress, log)):
                    raw = client.submit_img2img_refine_zimage(
                        result["output"], prompt, negative, int(time.time()) % 1_000_000, "faceswap_refine",
                        denoise=float(refine_denoise))  # fmt: skip
                final = os.path.splitext(result["output"])[0] + "_refined.png"
                shutil.move(raw, final)
                refined = True
                log(f"重畫完成，用了 {time.time() - repaint:.0f} 秒 → {final}")
            score = result["similarity"]
            if refined:  # the repaint changes the face a little: say what the shown picture scores
                log("重新量重畫後的相似度…")
                after = face_swap.similarity_between(final, source)
                verdict = "" if after is None else f"｜和來源臉的相似度 換臉後 **{score}** → 重畫後 **{after}**（同一個人通常 ≥ 0.5）"
            else:
                verdict = "" if score is None else f"｜和來源臉的相似度 **{score}**（同一個人通常 ≥ 0.5）"
        log(f"✔ 完成，共 {time.time() - started:.1f} 秒")
        if result["restored_with"]:
            warnings.append(f"已用 {result['restored_with']} 修復臉部（強度 {float(restore_strength):g}）；修復會讓相似度掉一點")
        if result["fixes"]:
            warnings.insert(0, "已修正：" + "、".join(result["fixes"]) + "（換回原圖的部分不會被換臉，所以相似度會低一點）")
        note = (f"✔ 用{used}的臉，換了 {result['faces_swapped']} 張臉（圖裡共 {result['faces_in_target']} 張）{verdict}"
                f"\n\n檔案：`{final}`")  # fmt: skip
        if refined:
            note += f"\n\n已用 Z-Image 以 {float(refine_denoise):g} 的強度重畫過；換臉原圖：`{result['output']}`"
        for line in warnings:
            note += f"\n\n{line}"
        return final, note

    for kind, value in _live(work):
        if kind == "log":
            yield gr.update(), gr.update(), value
        else:
            (final, note), log_text = value
            if final is None:  # a complaint (no face, no declaration, no model): on the page, not only in a toast
                gr.Warning(note.removeprefix("⚠️ "))
                yield gr.update(), note, log_text
            else:
                yield final, note, log_text


def gallery_toggle_mark(rec_id, text, only_marked, image_kind, size, page):
    if not rec_id:
        raise gr.Error("先點一張圖")
    rec = gallery_log.find(rec_id)
    if rec is None:
        raise gr.Error("找不到這張圖的紀錄")
    gallery_log.set_marked(rec_id, not rec.get("marked"))
    items, ids, status, page = _gallery_view(text, only_marked, image_kind, size, page)
    return items, ids, status + ("　（已取消標記）" if rec.get("marked") else "　（已標記為訓練用）"), page


def gallery_use(rec_id):
    """Load a recorded picture's idea back into the generator tab: the original prompt, its seed and denoise."""
    rec = gallery_log.find(rec_id) if rec_id else None
    if rec is None:
        raise gr.Error("先點一張圖")
    gr.Info("已載入到「🧩 Pony × Z-Image 整合」分頁：同樣的 prompt、seed 和重畫強度；切過去按生成就能重現或微調")
    return rec.get("prompt_original") or rec.get("prompt_pony") or "", rec["seed"], rec["denoise"]


def gallery_export(name, repeats, caption_kind, image_kind, trigger):
    ids = [r["id"] for r in gallery_log.load() if r.get("marked")]
    if not ids:
        raise gr.Error("還沒有標記任何圖：點圖後按「⭐ 標記／取消標記」")
    try:
        out = gallery_log.export_dataset(ids, name=name, repeats=int(repeats), caption_kind=caption_kind,
                                         image_kind=image_kind, trigger=trigger or "")
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    skipped = "".join(f"\n- 略過 {x['id']}：{x['why']}" for x in out["skipped"])
    return (f"已匯出 **{out['written']}** 張到 `{out['dataset_dir']}`（資料夾名 `{os.path.basename(out['dataset_dir'])}` "
            f"的數字是重複次數，kohya 格式：每張圖旁邊有同名 .txt 說明文字；`export.json` 記了來源與 seed）{skipped}")


# With a second card for Qwen the chat has its own queue and runs next to a picture or a batch; on one card it waits in the
# shared "gpu" queue as before. Decided when the GUI starts (the card is looked at again for every call, see pz_chat_send).
CHAT_QUEUE = "llm" if gpu_topology.planned_split() else "gpu"


CHAT_RESOLUTIONS = {"auto": RESOLUTION_AUTO, "square": RESOLUTION_SQUARE, "portrait": RESOLUTION_PORTRAIT,
                    "landscape": RESOLUTION_LANDSCAPE}  # chat_settings' keys -> the Radio's labels
_NO_SETTINGS = [gr.update() for _ in chat_settings.ORDER]


def _chat_current(denoise, pony_steps, pony_cfg, zimage_steps, zimage_cfg, resolution, skip_refine, per_prompt,
                  use_qwen):
    """The generator's settings as chat_settings names them (what Qwen is told, and what a change is compared with)."""
    key = next((k for k, label in CHAT_RESOLUTIONS.items() if label == resolution), "auto")
    return {"denoise": float(denoise), "pony_steps": int(pony_steps), "pony_cfg": float(pony_cfg),
            "zimage_steps": int(zimage_steps), "zimage_cfg": float(zimage_cfg), "resolution": key,
            "skip_refine": bool(skip_refine), "per_prompt": int(per_prompt), "use_qwen": bool(use_qwen)}  # fmt: skip


def _chat_setting_updates(values):
    """One gr.update per settings control (in chat_settings.ORDER): the new value for each key in `values`, the rest untouched."""
    out = []
    for key in chat_settings.ORDER:
        if key not in values:
            out.append(gr.update())
        else:
            out.append(gr.update(value=CHAT_RESOLUTIONS[values[key]] if key == "resolution" else values[key]))
    return out


EMPTY_CHAT_BOX = {"text": "", "files": []}  # what the chat box (text + a picture) holds after a send


def _chat_yield(history, message=EMPTY_CHAT_BOX, updates=None, prev=None, prompt=None, wall=None):
    return (history, message, *(updates or _NO_SETTINGS), gr.update() if prev is None else prev,
            gr.update() if prompt is None else prompt, gr.update() if wall is None else wall)


def _chat_card_guard():
    if CHAT_QUEUE == "llm" and not gpu_topology.effective_split() and rp.local_jobs_running():
        # the Qwen card was taken by something else or the build needs the picture card, which a job is using
        raise gr.Error("Qwen 現在要和圖片共用同一張卡：請等生圖結束再聊")


def _chat_frames(shown, ask):
    """Run ask() (a call to Qwen) on a worker thread and yield the chat while it works: a bubble that animates (cycling
    dots and the seconds so far) like the chat apps people know, so a 10-20 s wait (model load + answer) never looks like
    a hang. Returns the reply; None when the content gate stopped it (the reason is then the last frame, inside the chat:
    a toast disappears before it can be read). Any other error drops the bubble and raises."""
    box = {}

    def work():
        try:
            _free_comfyui_models()
            box["reply"] = ask()
        except BaseException as exc:  # noqa: BLE001 - re-raised below, in the handler's own thread
            box["error"] = exc

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    started, tick = time.time(), 0
    while worker.is_alive():
        dots = "." * (tick % 3 + 1) + " " * (2 - tick % 3)
        thinking = f"{prompt_chat.THINKING_MARK} Qwen 思考中{dots}（{int(time.time() - started)} 秒）"
        yield shown + [{"role": "assistant", "content": thinking}]
        tick += 1
        worker.join(timeout=0.45)
    try:
        if "error" in box:
            raise box["error"]
        return box["reply"]
    except prompt_chat.ChatBlocked as exc:
        yield shown + [{"role": "assistant", "content": f"{prompt_chat.BLOCKED_MARK} {exc}"}]
        return None
    except Exception as exc:  # noqa: BLE001 - drop the animated bubble first, or it would stay frozen on screen
        error_log.record("qwen_chat", exc, usage=isinstance(exc, (gc.UsageError, gr.Error)))
        yield shown
        raise gr.Error(str(exc) if isinstance(exc, gc.UsageError) else f"{type(exc).__name__}：{exc}") from exc


def _mapped(frames, wrap):
    """`yield from` for a generator that also returns a value, with every yielded frame passed through wrap()."""
    while True:
        try:
            frame = next(frames)
        except StopIteration as stop:
            return stop.value
        yield wrap(frame)


QWEN_MODE_CHAT = "chat"
QWEN_MODE_AGENT = "agent"
QWEN_MODE_CHOICES = [
    ("🤖 Agent 助手", QWEN_MODE_AGENT),
    ("💬 純問答／寫 Prompt", QWEN_MODE_CHAT),
]
QWEN_MODE_HINTS = {
    QWEN_MODE_AGENT: "🤖 **Agent 模式**：看圖與文字問答直接回覆不生圖；明確說「畫一張／調設定／查狀態／修錯誤」時自動執行。",
    QWEN_MODE_CHAT: "💬 **純問答模式**：可貼圖／附檔問答、自訂回覆語言與目標模型寫 Prompt，絕不會啟動生圖。",
}
QWEN_QUICK_ACTIONS = {
    "analyze": ("🖼️ 看圖分析", "請分析這張圖的構圖、光線與可改善的地方", None),
    "prompt": ("✍️ 寫 Prompt", "幫我寫一段適合生圖的詳細中文提示詞：", None),
    "settings": ("⚙️ 調參數", "把重畫強度調成 0.3，畫布改成直向", None),
    "code": ("💻 檢查程式", "請不要生圖，幫我檢查並審查程式碼（可用 code_search / code_read / code_test）：", QWEN_MODE_AGENT),
    "status": ("📊 查狀態", "現在 ComfyUI 和顯示卡的狀態如何？", QWEN_MODE_AGENT),
    "draw": ("🎨 畫一張", "畫一張", QWEN_MODE_AGENT),
}


def _norm_qwen_mode(mode):
    return QWEN_MODE_CHAT if mode == QWEN_MODE_CHAT else QWEN_MODE_AGENT


def _qwen_hist_mode_label(mode):
    return "💬 純問答" if mode == QWEN_MODE_CHAT else "🤖 Agent"


def _render_hist_row(entry, active_id, show_badge=False):
    cid = html.escape(entry["id"], quote=True)
    title = html.escape(entry["title"])
    full = html.escape(entry.get("full_title") or entry["title"], quote=True)
    meta = html.escape(f"{entry['time_short']} · {entry['count']} 則")
    cls = "qh-item active" if entry["id"] == active_id else "qh-item"
    badge = ""
    if show_badge:
        m = entry.get("mode")
        if m == QWEN_MODE_CHAT:
            badge = '<span class="qh-badge qh-b-chat">問答</span>'
        elif m == QWEN_MODE_AGENT:
            badge = '<span class="qh-badge qh-b-agent">Agent</span>'
        else:
            badge = '<span class="qh-badge qh-b-legacy">舊</span>'
    return (
        f'<div class="{cls}" data-id="{cid}" title="{full}" role="button" tabindex="0">'
        f'<div class="qh-item-body">'
        f'<div class="qh-title">{title}</div>'
        f'<div class="qh-meta">{badge}<span>{meta}</span></div>'
        f'</div>'
        f'<button type="button" class="qh-del" data-del="{cid}" title="刪除此對話" aria-label="刪除此對話">'
        f'<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.5" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'<path d="M2.5 4h11M6 4V2.5h4V4M4.5 4l.6 9h5.8l.6-9"/></svg></button>'
        f'</div>'
    )


def _render_qwen_history(active_id=None, mode=QWEN_MODE_AGENT, hist_filter="mode"):
    """Build ChatGPT/Claude-style grouped history sidebar HTML for the Qwen floating panel."""
    cur_mode = _norm_qwen_mode(mode)
    filt = "all" if hist_filter == "all" else "mode"
    all_entries = chat_store.list_entries()
    if filt == "all":
        shown = all_entries
        mode_count = sum(1 for e in all_entries if e["mode"] == cur_mode or (cur_mode == QWEN_MODE_AGENT and e["mode"] is None))
    elif cur_mode == QWEN_MODE_AGENT:
        shown = [e for e in all_entries if e["mode"] == QWEN_MODE_AGENT]
        legacy = [e for e in all_entries if e["mode"] is None]
        mode_count = len(shown) + len(legacy)
    else:
        shown = [e for e in all_entries if e["mode"] == QWEN_MODE_CHAT]
        legacy = []
        mode_count = len(shown)

    mode_btn_cls = "qh-tab active" if filt == "mode" else "qh-tab"
    all_btn_cls = "qh-tab active" if filt == "all" else "qh-tab"
    mode_lbl = html.escape(f"{_qwen_hist_mode_label(cur_mode)} ({mode_count})")
    all_lbl = html.escape(f"全部 ({len(all_entries)})")

    parts = [
        '<div class="qh-wrap">',
        '<button type="button" class="qh-new" data-op="new">＋ 新對話</button>',
        '<div class="qh-tabs">',
        f'<button type="button" class="{mode_btn_cls}" data-filter="mode">{mode_lbl}</button>',
        f'<button type="button" class="{all_btn_cls}" data-filter="all">{all_lbl}</button>',
        '</div>',
        '<div class="qh-list">',
    ]
    if filt == "all":
        if not shown:
            parts.append('<div class="qh-empty">還沒有對話紀錄<br>開始聊天後會自動儲存在這裡</div>')
        else:
            for grp, items in chat_store.group_entries(shown):
                parts.append(f'<div class="qh-group">{html.escape(grp)}</div>')
                parts.extend(_render_hist_row(e, active_id, show_badge=True) for e in items)
    else:
        has_any = bool(shown or legacy)
        if not has_any:
            empty_msg = "尚無純問答／寫 Prompt 紀錄" if cur_mode == QWEN_MODE_CHAT else "尚無 Agent 對話紀錄"
            parts.append(f'<div class="qh-empty">{empty_msg}<br>送出訊息後會自動存檔</div>')
        else:
            for grp, items in chat_store.group_entries(shown):
                parts.append(f'<div class="qh-group">{html.escape(grp)}</div>')
                parts.extend(_render_hist_row(e, active_id, show_badge=False) for e in items)
            if legacy:
                parts.append('<div class="qh-group qh-group-legacy">舊紀錄（未分類）</div>')
                parts.extend(_render_hist_row(e, active_id, show_badge=False) for e in legacy)
    parts.append('</div>')
    parts.append('<div class="qh-foot">每回合自動存檔 · 與目前模式分開紀錄</div>')
    parts.append('</div>')
    return "".join(parts)


def pz_chat_mode_change(mode):
    """Switch the Qwen panel between Agent mode and pure multimodal Chat mode, hiding controls that do not apply."""
    is_agent = mode != QWEN_MODE_CHAT
    key = QWEN_MODE_AGENT if is_agent else QWEN_MODE_CHAT
    return (
        is_agent,
        QWEN_MODE_HINTS[key],
        gr.update(visible=not is_agent),
        gr.update(visible=is_agent),
        gr.update(visible=is_agent),
    )


def _load_mode_slot(mem, mode):
    """Return (chat_id, history) for `mode` from in-memory cache or disk (chat_store.current)."""
    m = _norm_qwen_mode(mode)
    slot = (mem or {}).get(m)
    if isinstance(slot, dict) and "history" in slot:
        cid = slot.get("id")
        if cid and not chat_store.valid_id(cid):
            cid = None
        return cid, list(slot.get("history") or [])
    cid = chat_store.current(mode=m)
    history = chat_store.load(cid) if cid else []
    return (cid if history else None), history


def _switch_mode_state(target_mode, current_history, current_id, prev_mode, mem, hist_filter):
    """Stash the outgoing mode's conversation and load the target mode's separate conversation."""
    old_m = _norm_qwen_mode(prev_mode)
    new_m = _norm_qwen_mode(target_mode)
    new_mem = dict(mem or {})
    if old_m == new_m:
        new_mem[new_m] = {"id": current_id, "history": list(current_history or [])}
        return (
            current_history,
            current_id,
            new_m,
            new_mem,
            _render_qwen_history(current_id, new_m, hist_filter),
        )
    new_mem[old_m] = {"id": current_id, "history": list(current_history or [])}
    next_id, next_history = _load_mode_slot(new_mem, new_m)
    new_mem[new_m] = {"id": next_id, "history": list(next_history or [])}
    return (
        next_history,
        next_id,
        new_m,
        new_mem,
        _render_qwen_history(next_id, new_m, hist_filter),
    )


def pz_chat_switch_mode(mode, current_history, current_id, prev_mode, mem, hist_filter):
    """Handle switching between Agent mode and pure Chat mode, keeping their conversations separate."""
    new_m = _norm_qwen_mode(mode)
    next_history, next_id, active_m, new_mem, hist_html = _switch_mode_state(
        new_m, current_history, current_id, prev_mode, mem, hist_filter
    )
    return (*pz_chat_mode_change(new_m), next_history, next_id, active_m, new_mem, hist_html)


def pz_chat_quick_fill(action_key, current_mode, current_history, current_id, prev_mode, mem, hist_filter):
    """Fill the chat box with a one-click starter prompt and switch to Agent mode only when that action requires it."""
    _, text, forced = QWEN_QUICK_ACTIONS[action_key]
    mode = _norm_qwen_mode(forced or current_mode)
    next_history, next_id, active_m, new_mem, hist_html = _switch_mode_state(
        mode, current_history, current_id, prev_mode, mem, hist_filter
    )
    return (
        {"text": text, "files": []},
        mode,
        *pz_chat_mode_change(mode),
        next_history,
        next_id,
        active_m,
        new_mem,
        hist_html,
    )


def pz_chat_fix_start(current_history, current_id, prev_mode, mem, hist_filter):
    """Switch cleanly into Agent's own conversation before running the auto-fix task."""
    next_history, next_id, active_m, new_mem, hist_html = _switch_mode_state(
        QWEN_MODE_AGENT, current_history, current_id, prev_mode, mem, hist_filter
    )
    return (
        {"text": AGENT_FIX_TASK, "files": []},
        QWEN_MODE_AGENT,
        *pz_chat_mode_change(QWEN_MODE_AGENT),
        next_history,
        next_id,
        active_m,
        new_mem,
        hist_html,
    )


def pz_chat_send(message, history, auto_apply, denoise, pony_steps, pony_cfg, zimage_steps, zimage_cfg, resolution,
                 skip_refine, per_prompt, use_qwen, photoreal, agent_on, agent_budget, agent_code_on, prompt, scene,
                 character, anchor, custom_anchor, use_faceid, tier, negative_prompt, seed, ip_weight, pose_library,
                 controlnet_strength, pony_checkpoint, force_local, reply_lang=chat_target.AUTO,
                 target_model=chat_target.AUTO, random_scene=False):
    """One turn of the in-page Qwen chat: show the user's message at once, then the reply. A model ComfyUI still holds
    from the last picture is released first so Qwen (about 6.7 GB) fits; it unloads itself after answering. Qwen is told
    the settings it may change and their current values; a ```settings block in its reply is validated
    (chat_settings) and, with `auto_apply`, put straight into the controls (the old values are kept for undo).
    With `agent_on` the message is a task instead: _agent_turn works on it until it is done or a limit is reached."""
    current = _chat_current(denoise, pony_steps, pony_cfg, zimage_steps, zimage_cfg, resolution, skip_refine,
                            per_prompt, use_qwen)
    history = list(history or [])
    typed, files = chat_images.split_message(message)
    try:  # each file is told apart by its content: a picture goes to the vision check, a text file into the message
        picture_paths, documents = chat_images.sort_files(files)
    except prompt_chat.ChatError as exc:
        raise gr.Error(str(exc)) from exc
    if not typed and picture_paths:
        typed = "請看這張圖，說明它的畫面。"
    if not typed and documents:
        typed = "請看這份檔案，說明它的內容。"
    if not typed:
        raise gr.Error("請先輸入要問的內容")
    text = chat_images.with_documents(typed, documents)  # what the model gets; the bubble shows only the file's name
    _chat_card_guard()
    # the picture itself goes into the bubble (a file part before the text), so scrolling back shows what was attached;
    # clean_history keeps only the text parts, so the model never gets it again from history
    bubble_text = chr(10).join(t for t in (typed, chat_images.document_note(documents)) if t)
    user_content = [{"path": p} for p in picture_paths] + [f"{prompt_chat.ATTACH_MARK} {bubble_text}"] if picture_paths else bubble_text
    shown = history + [{"role": "user", "content": user_content}]
    yield _chat_yield(shown)

    prompt_only = (
        bool(agent_on)
        and not agent_tools.wants_drawing(text)
        and not agent_tools.wants_code(text)
        and prompt_chat.wants_prompt_only(text)
    )
    if agent_on and not prompt_only:
        page = dict(prompt=prompt or "", scene=scene, character=character, anchor=anchor, custom_anchor=custom_anchor,
                    use_faceid=use_faceid, tier=tier, negative_prompt=negative_prompt, seed=int(seed),
                    ip_weight=ip_weight, pose_library=pose_library, controlnet_strength=controlnet_strength,
                    pony_checkpoint=pony_checkpoint, force_local=force_local, photoreal=bool(photoreal))
        yield from _agent_turn(history, shown, text, picture_paths, page, current, agent_budget, bool(agent_code_on))
        return

    extra = chat_settings.system_extra(current) if chat_settings.wants_settings(text) else ""
    if chat_tune.wants_tune(text):  # a run is only PROPOSED: the button under the reply is what starts it
        extra = "\n\n".join(p for p in (extra, chat_tune.system_extra()) if p)

    fit = {}
    use_lang = chat_target.AUTO if prompt_only else reply_lang
    use_target = chat_target.AUTO if prompt_only else target_model
    use_random = False if prompt_only else bool(random_scene)

    def ask():
        # the picture is checked by the model first (chat_images) and only then sent, with this turn only
        images = chat_images.prepare(picture_paths, allow_photoreal=bool(photoreal)) if picture_paths else None
        return prompt_chat.chat(history, text, system_extra=extra, images=images, info=fit, lang=use_lang,
                                target=use_target, random_scene=use_random)

    reply = yield from _mapped(_chat_frames(shown, ask), _chat_yield)
    if reply is None:  # the content gate stopped it: the reason is already in the chat
        return
    changes, notes = chat_settings.parse_settings(reply)
    proposal, tune_notes = chat_tune.parse_tune(reply)
    changed = chat_settings.diff(changes, current)
    if not (changes or notes or proposal or tune_notes):
        notes = prompt_chat.recommend_note(fit) + prompt_chat.context_note(fit)
        yield _chat_yield(shown + [{"role": "assistant", "content": reply + notes}])
        return
    apply_now = bool(auto_apply) and bool(changed)
    parts = []
    if changes or notes:
        parts.append(chat_settings.summary(changed, notes, applied=apply_now))
    if proposal or tune_notes:
        parts.append(chat_tune.summary(proposal, tune_notes))
    bubble = {"role": "assistant", "content": f"{reply}\n\n" + "\n\n".join(parts) + prompt_chat.recommend_note(fit)
              + prompt_chat.context_note(fit)}
    if apply_now:
        yield _chat_yield(shown + [bubble], "", _chat_setting_updates({k: new for k, _, new in changed}), current)
    else:
        yield _chat_yield(shown + [bubble])


def pz_chat_save(history, chat_id, mode, mem, hist_filter):
    """After every change to the Qwen chat: write it to disk (chat_store) under its mode so a reload or a restart picks
    it up again without mixing Agent and pure Chat histories. Saving must never break the chat."""
    m = _norm_qwen_mode(mode)
    new_mem = dict(mem or {})
    if not history:
        new_mem[m] = {"id": chat_id, "history": []}
        return chat_id, new_mem, _render_qwen_history(chat_id, m, hist_filter)
    chat_id = chat_id if chat_store.valid_id(chat_id) else chat_store.new_id()
    try:
        chat_store.save(chat_id, history, mode=m)
    except Exception as exc:  # noqa: BLE001 - the chat itself is fine, only the copy on disk is missing
        error_log.record("chat_save", exc)
        gr.Warning(f"對話沒有存檔：{type(exc).__name__}：{exc}")
        new_mem[m] = {"id": chat_id, "history": list(history)}
        return chat_id, new_mem, _render_qwen_history(chat_id, m, hist_filter)
    new_mem[m] = {"id": chat_id, "history": list(history)}
    return chat_id, new_mem, _render_qwen_history(chat_id, m, hist_filter)


def pz_chat_reopen():
    """When the page opens: restore Agent's last chat (and preload pure Chat's last chat separately)."""
    agent_id = chat_store.current(mode=QWEN_MODE_AGENT)
    agent_hist = chat_store.load(agent_id) if agent_id else []
    agent_id = agent_id if agent_hist else None

    chat_id = chat_store.current(mode=QWEN_MODE_CHAT)
    chat_hist = chat_store.load(chat_id) if chat_id else []
    chat_id = chat_id if chat_hist else None

    mem = {
        QWEN_MODE_AGENT: {"id": agent_id, "history": agent_hist},
        QWEN_MODE_CHAT: {"id": chat_id, "history": chat_hist},
    }
    return (
        agent_hist,
        agent_id,
        QWEN_MODE_AGENT,
        mem,
        "mode",
        _render_qwen_history(agent_id, QWEN_MODE_AGENT, "mode"),
    )


def pz_chat_new(mode, mem, hist_filter):
    """「＋ 新對話」: start an empty chat for the current mode only; the other mode and all saved chats stay untouched."""
    m = _norm_qwen_mode(mode)
    chat_store.set_current(None, mode=m)
    new_mem = dict(mem or {})
    new_mem[m] = {"id": None, "history": []}
    return [], EMPTY_CHAT_BOX, None, new_mem, _render_qwen_history(None, m, hist_filter)


def pz_chat_hist_cmd(raw, current_history, current_id, current_mode, mem, hist_filter):
    """Handle clicks from the modern history sidebar HTML (open / new / filter / delete)."""
    cur_m = _norm_qwen_mode(current_mode)
    filt = "all" if hist_filter == "all" else "mode"
    new_mem = dict(mem or {})
    noop = (
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        *([gr.update()] * 5),
        cur_m,
        new_mem,
        filt,
        gr.update(),
    )
    try:
        cmd = json.loads(raw or "")
    except ValueError:
        return noop
    op = cmd.get("op")
    if op == "new":
        chat_store.set_current(None, mode=cur_m)
        new_mem[cur_m] = {"id": None, "history": []}
        return (
            [],
            None,
            EMPTY_CHAT_BOX,
            gr.update(),
            *([gr.update()] * 5),
            cur_m,
            new_mem,
            filt,
            _render_qwen_history(None, cur_m, filt),
        )
    if op == "filter":
        next_filt = "all" if cmd.get("value") == "all" else "mode"
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            *([gr.update()] * 5),
            cur_m,
            new_mem,
            next_filt,
            _render_qwen_history(current_id, cur_m, next_filt),
        )
    if op == "open":
        cid = cmd.get("id")
        if not chat_store.valid_id(cid):
            return noop
        history = chat_store.load(cid)
        if not history:
            gr.Warning("這段對話讀不到了")
            return noop
        saved_mode = chat_store.chat_mode(cid)
        target_m = saved_mode if saved_mode in (QWEN_MODE_AGENT, QWEN_MODE_CHAT) else cur_m
        new_mem[cur_m] = {"id": current_id, "history": list(current_history or [])}
        new_mem[target_m] = {"id": cid, "history": list(history)}
        chat_store.set_current(cid, mode=target_m)
        return (
            history,
            cid,
            EMPTY_CHAT_BOX,
            target_m,
            *pz_chat_mode_change(target_m),
            target_m,
            new_mem,
            filt,
            _render_qwen_history(cid, target_m, filt),
        )
    if op == "delete":
        cid = cmd.get("id")
        if not chat_store.valid_id(cid):
            return noop
        chat_store.delete(cid)
        for m in (QWEN_MODE_AGENT, QWEN_MODE_CHAT):
            slot = new_mem.get(m)
            if isinstance(slot, dict) and slot.get("id") == cid:
                new_mem[m] = {"id": None, "history": []}
        if current_id == cid:
            return (
                [],
                None,
                EMPTY_CHAT_BOX,
                gr.update(),
                *([gr.update()] * 5),
                cur_m,
                new_mem,
                filt,
                _render_qwen_history(None, cur_m, filt),
            )
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            *([gr.update()] * 5),
            cur_m,
            new_mem,
            filt,
            _render_qwen_history(current_id, cur_m, filt),
        )
    return noop


def _last_settings(history):
    for m in reversed(history or []):
        if isinstance(m, dict) and m.get("role") == "assistant":
            changes, notes = chat_settings.parse_settings(prompt_chat._text(m.get("content")))
            if changes or notes:
                return changes, notes
    return None, None


def pz_chat_tune_fill(history):
    """「✅ 確認跑自動調整」, step 1: put the plan of Qwen's LAST reply into the 🔁 controls (the run itself is the next
    step of the click, only when this one succeeds). Only the newest reply counts - an older proposal, one already run or
    one that the conversation moved past is refused - and the block is renamed so a second click cannot start it again."""
    history = list(history or [])
    last = next((m for m in reversed(history) if isinstance(m, dict) and m.get("role") == "assistant"
                 and not prompt_chat._text(m.get("content")).startswith(prompt_chat.THINKING_MARK)), None)
    text = prompt_chat._text(last.get("content")) if last else ""
    proposal, _ = chat_tune.parse_tune(text)
    if proposal is None:
        raise gr.Error("Qwen 的最新回覆裡沒有待確認的自動調整提議（沒有、已經跑過，或對話已經往下走了）：請跟它說「幫我自動調整…」")
    gr.Info("已填入自動調整的欄位，開始跑")
    ran = {**last, "content": text.replace("```tune", chat_tune.RAN_MARK) + "\n\n🔁 已按確認，自動調整開始"}
    history[history.index(last)] = ran
    return (proposal["goal"], proposal["framing"], proposal["rounds"], proposal["per_round"],
            gr.update(open=True), history)


def pz_chat_apply(history, denoise, pony_steps, pony_cfg, zimage_steps, zimage_cfg, resolution, skip_refine,
                  per_prompt, use_qwen):
    """The button: apply the settings block of Qwen's last reply that has one (when auto-apply is off or was undone)."""
    current = _chat_current(denoise, pony_steps, pony_cfg, zimage_steps, zimage_cfg, resolution, skip_refine,
                            per_prompt, use_qwen)
    changes, notes = _last_settings(history)
    if changes is None:
        gr.Warning("聊天裡還沒有 Qwen 的設定建議：請跟它說想怎麼調，例如「臉想要更像底圖」")
        return (*_NO_SETTINGS, gr.update())
    changed = chat_settings.diff(changes, current)
    if not changed:
        gr.Info("Qwen 建議的值跟目前設定一樣，沒有變動")
        return (*_NO_SETTINGS, gr.update())
    gr.Info(chat_settings.summary(changed, notes))
    return (*_chat_setting_updates({k: new for k, _, new in changed}), current)


def pz_chat_restore(prev):
    """Put the settings back to what they were before the last time Qwen's suggestion was applied (and the prompt box,
    when an agent task changed it)."""
    if not prev:
        gr.Warning("沒有可以還原的設定（還沒套用過 Qwen 的建議）")
        return (*_NO_SETTINGS, gr.update(), gr.update())
    gr.Info("已還原到套用 Qwen 建議之前的設定")
    return (*_chat_setting_updates(prev), None, prev["_prompt"] if "_prompt" in prev else gr.update())


def _chat_block(history, kind, where):
    for m in reversed(history or []):
        if isinstance(m, dict) and m.get("role") == "assistant":
            block = prompt_chat.extract_block(prompt_chat._text(m.get("content")), kind)
            if block:
                gr.Info(f"已填入{where}，可以再改再按生成")
                return block
    gr.Warning(f"聊天裡還沒有最終的 ```{kind} 區塊：請跟 Qwen 說「請給我最終的{'prompt' if kind == 'prompt' else '影片動作描述'}」")
    return gr.update()


def pz_chat_use_prompt(history):
    return _chat_block(history, "prompt", "上面的 Prompt 欄")


def persona_chat_add(history, lines_text):
    """「加進人物清單」: the chat's last final prompt block becomes one more line of the 🧬 tab's list."""
    block = _chat_block(history, "prompt", "人物產生器的清單")
    if not isinstance(block, str):
        return gr.update()
    return persona_templates.add_to_lines(lines_text, " ".join(block.split()), persona_roll.MAX_PEOPLE)


def pz_chat_use_motion(history):
    return _chat_block(history, "motion", "影片區的「中文情境」")


def colab_chat_fill(history):
    """「☁️ 填入 Colab」: copy Qwen's last ```prompt and/or ```motion block straight into the ☁️ Colab tab."""
    prompt_val, motion_val = None, None
    for m in reversed(history or []):
        if isinstance(m, dict) and m.get("role") == "assistant":
            text = prompt_chat._text(m.get("content"))
            if prompt_val is None:
                prompt_val = prompt_chat.extract_block(text, "prompt")
            if motion_val is None:
                motion_val = prompt_chat.extract_block(text, "motion")
            if prompt_val and motion_val:
                break
    if not prompt_val and not motion_val:
        gr.Warning("聊天裡還沒有 ```prompt 或 ```motion 區塊：請先請 Qwen 幫你寫提示詞或影片動作")
        return gr.update(), gr.update()
    filled = "與".join(name for name, val in (("Colab 生圖 Prompt", prompt_val), ("Colab 影片描述", motion_val)) if val)
    gr.Info(f"已填入 {filled}，切到「☁️ Colab 生成」即可按預估")
    return prompt_val if prompt_val else gr.update(), motion_val if motion_val else gr.update()


# --- 🤖 the Qwen agent: a task instead of a question (training/qwen_agent.py, agent_tools.py, agent_code.py) ------------


_AGENT_STOP = threading.Event()
_AGENT_PATCH = {"dir": None}  # the patch waiting for the person's「套用修補」
AGENT_PREVIEW_MAX = 8  # pictures shown under an agent's answer (the wall beside the chat holds all of them)
AGENT_ROOT = os.path.join(os.path.dirname(__file__), "..", "outputs", "agent")
AGENT_WAIT_SECONDS = 1200  # how long a task waits for another picture job on the card before it gives up
AGENT_FIX_TASK = "修最近的錯誤：先用 last_error 查原因，能用設定或重啟服務解決就解決，是程式的問題就修，修好之後回報。"
AGENT_DIFF_SHOWN = 1500


QWEN_BUILD_CHOICES = [("Qwen4 35B-A3B（本機 Magnitude，~93 tok/s，多模態最強）", qwen4_bridge.MODEL_NAME),
                      ("Qwen3.5 9B Q4（Ollama，RTX 2070 放得下，可邊生圖邊聊）", "Q4_K_M"),
                      ("Qwen3.5 9B Q6（Ollama，要 16 GB 卡，和圖片輪流用）", "Q6_K"),
                      ("Qwen3.5 9B Q8（Ollama，要 16 GB 卡，修難的程式錯誤較好）", "Q8_0")]  # fmt: skip


def _qwen_title():
    if qwen4_bridge.enabled():
        return "**💬 Qwen 助手**　本機 Qwen4 35B-A3B"
    return f"**💬 Qwen 助手**　本機 qwen3.5:9b（{gpu_topology.llm_build()}）"


def _qwen_where():
    if qwen4_bridge.enabled():
        return qwen4_bridge.status_text()
    return gpu_topology.describe()


def qwen_build_change(build):
    """The model/build every Qwen call uses from now on. Not while a job runs: a bigger build could land on the card it is using."""
    if rp.local_jobs_running():
        gr.Warning("顯示卡上有工作在跑，等它結束再切換")
        return qwen4_bridge.active_choice(), _qwen_where(), _page_header(), _qwen_title()
    if build == qwen4_bridge.MODEL_NAME:
        qwen4_bridge.set_enabled(True)
        try:
            qwen4_bridge.magnitude_model()
            qwen4_bridge.ensure_running()
            gr.Info("已切換為 Qwen4 35B-A3B，可直接在網頁內的 Qwen 助手對話與使用 Agent")
        except Exception as exc:  # noqa: BLE001
            gr.Warning(f"已設為 Qwen4，但目前連不上後端：{exc}")
        return qwen4_bridge.MODEL_NAME, _qwen_where(), _page_header(), _qwen_title()
    gpu_topology.set_build(build)
    return build, _qwen_where(), _page_header(), _qwen_title()


def qwen_dev_only_mode():
    """One-click pure coding/review preset: 0 picture budget, sandbox code tools enabled, never triggers ComfyUI."""
    gr.Info("已切換為純開發／檢查程式模式（生圖額度設為 0、允許程式沙箱審查與測試）")
    return 0, True


def _agent_sleep(seconds):
    """time.sleep for the waits of a task, so the stop button does not have to outlast a cool-down."""
    if _AGENT_STOP.is_set():
        raise qa.ToolStop("已按停止")
    time.sleep(seconds)


class _AgentHost:
    """What agent_tools does its work with: the 🧩 tab's values as they were when the task was sent. The tools run on the
    task's worker thread; what the page should show goes through `emit` to _agent_turn, the only place that yields."""

    def __init__(self, page, current, run_dir, emit, log):
        self.page, self.current, self.run_dir, self.emit, self.log = page, dict(current), run_dir, emit, log
        self.prompt_text = page["prompt"]
        self.uploads, self.guarded, self.made = set(), False, 0

    def settings(self):
        return dict(self.current)

    def prompt(self):
        return self.prompt_text

    def apply_settings(self, values):
        self.current.update(values)
        self.emit({"type": "page", "settings": values})

    def set_prompt(self, text):
        self.prompt_text = text
        self.emit({"type": "page", "prompt": text})

    def status(self):
        snap = rp.probe()
        lines = [f"ComfyUI: {'running' if snap.comfy_running else 'not running'}"
                 + (f", {snap.comfy_queue} queued" if snap.comfy_queue else ""),
                 f"Picture card: {snap.gpu_temp_c} C, VRAM {snap.vram_used_gb}/{snap.vram_total_gb} GB"
                 + (", THROTTLING" if snap.gpu_throttling else ""),
                 f"System RAM free: {snap.ram_available_gb} GB", f"Local jobs running: {rp.local_jobs_running()}",
                 gpu_topology.describe()]  # fmt: skip
        if not self.current["skip_refine"]:
            missing = client.zimage_missing_files("z_image_turbo")
            lines.append(f"Z-Image files missing: {', '.join(missing)}" if missing else "Z-Image files: all there")
        return "\n".join(lines + snap.errors)

    def _inputs(self):
        p = self.page
        try:
            return _pony_zimage_inputs(p["character"], p["anchor"], p["custom_anchor"], p["pose_library"],
                                       CHAT_RESOLUTIONS[self.current["resolution"]], p["use_faceid"])  # fmt: skip
        except gr.Error as exc:
            raise qa.ToolFailed(str(exc)) from exc

    def facts(self):
        """What model_picker.rank has to know about the page and the machine."""
        _, anchor_path, pose_name, _, _ = self._inputs()
        return {"needs_lock": bool(anchor_path or pose_name), "installed": image_batch.available_models()}

    def note(self, text):
        self.log(text)
        self.emit({"type": "note", "text": text})

    def stopped(self):
        return _AGENT_STOP.is_set()

    def qwen(self, fn, *args):
        _free_comfyui_models()  # Qwen and a loaded picture model must not share the card
        return fn(*args)

    def measure(self, path):
        return prompt_tune.measure(path, self._inputs()[1])

    def draw(self, route, pair, brief, stem, draft, shift):
        """One picture of a model_picker route: the page's character, tier, negatives and seed (moved on by `shift` when the
        same seed stopped helping). A draft leaves out the hires pass, the face pass and the Z-Image repaint."""
        p, c = self.page, self.current
        trigger, anchor_path, pose_name, width, height = self._inputs()
        if not width and not pose_name:
            width, height = model_picker.canvas(brief)
        hq = not draft or bool(pose_name)  # a skeleton only works on the HQ path
        refine = route.refine and not draft and not c["skip_refine"]
        kind = rp.image_kind(route.key, hq, uses_pose=bool(pose_name))
        est = rp.JOB_COSTS[kind].seconds + (ZIMAGE_REFINE_SECONDS if refine else 0)
        self._before_pictures(kind, est)
        try:
            gpu_guard.before_image(log=self.log)
            gpu_guard.wait_until_cool(sleep=_agent_sleep, log=self.log)
        except gpu_guard.GpuBusy as exc:
            raise qa.ToolStop(f"GPU 現在不能開始：{exc}") from exc
        tags, sentence = pair
        seed = int(p["seed"]) + shift * model_picker.SEED_STEP
        negative = _picker_extra_in_english(p["negative_prompt"])
        common = dict(pose_name=pose_name, controlnet_strength=p["controlnet_strength"] if pose_name else None, width=width,
                      height=height, use_facedetailer=bool(anchor_path) and hq, hq=hq, **model_picker.style_of(brief))  # fmt: skip
        progress = _step_logger(lambda *a, **k: None, self.log)
        with rp.track(kind, est), client.progress_reporter(progress), _h3_local_choices._Heartbeat(self.log, f"{stem} 生成中"):
            if route.tags:
                base, final = gc.gen_pony_zimage(
                    tags, negative, p["tier"], trigger, anchor_path, self.run_dir, seed, stem, p["ip_weight"],
                    denoise=c["denoise"], pony_checkpoint=route.key, pony_steps=c["pony_steps"], pony_cfg=c["pony_cfg"],
                    zimage_steps=c["zimage_steps"], zimage_cfg=c["zimage_cfg"], skip_refine=not refine, refine_prompt=sentence,
                    log=self.log, **common)  # fmt: skip
                return final or base
            gc.gen_custom(sentence, negative, p["tier"], trigger, anchor_path, self.run_dir, seed, stem, p["ip_weight"],
                          checkpoint=route.key, **common)  # fmt: skip
            return os.path.join(self.run_dir, f"{stem}.png")

    def _before_pictures(self, kind, est):
        """The rules every picture button follows: one job on the card, the routing, a running ComfyUI, the thermal gate."""
        waited = 0
        while rp.local_jobs_running():
            if waited >= AGENT_WAIT_SECONDS:
                raise qa.ToolStop(f"等了 {AGENT_WAIT_SECONDS // 60} 分鐘，顯示卡上還有別的生圖工作，任務先停下來")
            _agent_sleep(5)
            waited += 5
        try:
            _route(kind, self.page["force_local"], est_seconds=est)
        except gr.Error as exc:  # a cloud suggestion or a later time window is the person's decision, never the agent's
            raise qa.ToolStop(f"資源排程沒有讓這個工作在本機跑：{exc}") from exc
        _ensure_comfyui(announce=False)
        if not self.current["skip_refine"]:
            missing = client.zimage_missing_files("z_image_turbo")
            if missing:
                raise qa.ToolStop(f"找不到 Z-Image 模型檔：{', '.join(missing)}（模型不會自己下載）")
        try:
            if not self.guarded:
                gpu_guard.before_batch(max_start_temp_c=rp.start_temp_c(rp.load_settings()), sleep=_agent_sleep, log=self.log)
                self.guarded = True
        except gpu_guard.GpuBusy as exc:
            raise qa.ToolStop(f"GPU 現在不能開始：{exc}") from exc

    def _render(self, pony, zimage, stem, trigger, anchor_path, pose_name, width, height):
        p, c = self.page, self.current
        progress = _step_logger(lambda *a, **k: None, self.log)
        with client.progress_reporter(progress), _h3_local_choices._Heartbeat(self.log, f"{stem} 生成中"):
            return gc.gen_pony_zimage(
                pony, _picker_extra_in_english(p["negative_prompt"]), p["tier"], trigger, anchor_path, self.run_dir, p["seed"],
                stem, p["ip_weight"], denoise=c["denoise"], pony_checkpoint=p["pony_checkpoint"], pony_steps=c["pony_steps"],
                pony_cfg=c["pony_cfg"], zimage_steps=c["zimage_steps"], zimage_cfg=c["zimage_cfg"],
                skip_refine=c["skip_refine"], refine_prompt=zimage, pose_name=pose_name,
                controlnet_strength=p["controlnet_strength"] if pose_name else None, width=width, height=height,
                use_facedetailer=bool(anchor_path), hq=True, log=self.log)  # fmt: skip

    def _est(self, pose_name):
        kind = rp.image_kind(self.page["pony_checkpoint"], True, uses_pose=bool(pose_name))
        return kind, rp.JOB_COSTS[kind].seconds + (0 if self.current["skip_refine"] else ZIMAGE_REFINE_SECONDS)

    def make_picture(self, prompt):
        trigger, anchor_path, pose_name, width, height = self._inputs()
        kind, est = self._est(pose_name)
        self._before_pictures(kind, est)
        text, zimage = _apply_scene(prompt, self.page["scene"], self.page["tier"]), None
        if self.current["use_qwen"] and not text.isascii():
            _free_comfyui_models()
            pony, zimage = prompt_rewrite.rewrite(text)
        else:
            pony = _picker_extra_in_english(text)
        qa.check_text(pony, zimage or "")  # what the rewrite or the translator made of it, under the agent's own list
        self.made += 1
        try:
            gpu_guard.before_image(log=self.log)
            gpu_guard.wait_until_cool(sleep=_agent_sleep, log=self.log)
        except gpu_guard.GpuBusy as exc:
            raise qa.ToolStop(f"GPU 現在不能開始：{exc}") from exc
        with rp.track(kind, est):
            base, final = self._render(pony, zimage, f"a{self.made:02d}", trigger, anchor_path, pose_name, width, height)
        return final or base

    def make_local_first_frame(self, prompt, size, people, model="z_image"):
        import h3_local

        w, h = h3_local.STILL_SIZES[size][1]
        width, height = (None, None) if size == "720x1280" else (w, h)
        self.made += 1
        return h3_local.generate_still(
            prompt,
            model,
            seed=int(self.page["seed"]) + self.made - 1,
            width=width,
            height=height,
            start=lambda: (_ensure_comfyui(announce=False) or None),
            translate=h3_local._translator(),
            people=people,
            log=self.log,
        )

    def make_local_video(self, path, description, soundscape):
        import h3_local

        width, height, megapixels = _h3_video_size_args(path)
        return h3_local.generate(
            path,
            description,
            soundscape=soundscape,
            seconds=h3_local.SAFE_SECONDS,
            seed=int(self.page["seed"]),
            width=width,
            height=height,
            megapixels=megapixels,
            start=lambda: (_ensure_comfyui(announce=False) or None),
            server_up=client.is_server_running,
            translate=h3_local._translator(),
            log=self.log,
        )

    def make_local_wan_video(self, path, description, size="704x1248", seconds=5.0):
        import h3_local
        import wan_local

        w, h = map(int, size.split("x"))
        meta = wan_local.generate(
            path,
            description,
            seconds=float(seconds),
            seed=int(self.page["seed"]),
            width=w,
            height=h,
            start=lambda: (_ensure_comfyui(announce=False) or None),
            server_up=client.is_server_running,
            translate=h3_local._translator(),
            log=self.log,
        )
        client.free_vram()
        self.log("已請 ComfyUI 卸載 Wan 2.2，把顯存還回去")
        return meta

    def auto_tune(self, plan, accept, spend):
        """prompt_tune's rounds, each picture checked like any other. A refused picture stops the rounds."""
        trigger, anchor_path, pose_name, width, height = self._inputs()
        kind, est = self._est(pose_name)
        total = plan["rounds"] * plan["per_round"]
        self._before_pictures(kind, est * total)
        refused, records = [], []

        def propose(goal, framing, history, attempt):
            _free_comfyui_models()
            pony, zimage = prompt_tune.ask_qwen(goal, framing, history, attempt)
            if qa.blocked_terms(f"{pony}\n{zimage}"):
                raise prompt_rewrite.RewriteError("候選被 Agent 的內容規則擋下")
            return pony, zimage

        def draw(pony, zimage, stem):
            if refused:
                raise refused[0]
            base, final = self._render(pony, zimage, f"tune_{stem}", trigger, anchor_path, pose_name, width, height)
            spend(1)
            try:
                accept(final or base, plan["goal"])
            except qa.ToolStop as exc:
                refused.append(exc)
                raise
            return base, final

        def score(path):
            face, identity = prompt_tune.measure(path, anchor_path)
            return prompt_tune.judge(face, plan["framing"], identity)

        try:
            with rp.track(kind, est * total):
                for record in prompt_tune.run(
                        plan["goal"], plan["framing"], plan["rounds"], plan["per_round"], propose=propose, generate=draw,
                        score=score, guard=gpu_guard, start_temp_c=rp.start_temp_c(rp.load_settings()),
                        should_stop=lambda: _AGENT_STOP.is_set() or bool(refused), run_dir=self.run_dir, log=self.log):
                    records.append(record)
        except gpu_guard.GpuBusy as exc:
            raise qa.ToolStop(f"GPU 現在不能開始：{exc}") from exc
        if refused:
            raise refused[0]
        return records

    def review(self, path):
        _free_comfyui_models()
        return image_batch.describe_with_qwen(path, allow_photoreal=path not in self.uploads or self.page["photoreal"])

    def show(self, path):
        self.emit({"type": "page", "picture": path})

    def accept(self, path, prompt, model=None):
        if path in self.uploads:
            return
        _record_picture(self.log, base=path, final=None, prompt_original=prompt, prompt_pony=prompt, prompt_zimage=None,
                        negative=self.page["negative_prompt"], seed=self.page["seed"], denoise=self.current["denoise"],
                        pony_checkpoint=model or self.page["pony_checkpoint"], tier=self.page["tier"], source="agent")  # fmt: skip
        self.show(path)

    def bad_parts(self, path):
        _free_comfyui_models()
        return [{"what": f"{r['part']}: {r['fix']}"} for r in auto_inpaint.ask_qwen(path)]

    def score(self, path, framing):
        anchor_path = self._inputs()[1]
        face, identity = prompt_tune.measure(path, anchor_path)
        return prompt_tune.judge(face, framing, identity)

    def anchor_path(self):
        """The face picture the page has chosen (an uploaded anchor, else the character's), or None."""
        p = self.page
        return p["custom_anchor"] or (p["anchor"] if p["character"] != NO_CHARACTER else None)

    def swap_face(self, target, source):
        """face_swap.swap on the CPU (nothing of the card is used). The declaration face_swap asks for is the person's own
        tick in the chat box, and it covers only pictures they attached: the model can neither tick it nor widen it."""
        declared = agent_tools.swap_declared((target, source), self.uploads, self.page["photoreal"])
        try:
            return face_swap.swap(target, source, declared=declared, log=self.log)
        except gc.UsageError as exc:
            raise qa.ToolFailed(str(exc)) from exc

    def fix_parts(self, path, variants, limit):
        """(repainted pictures, repaints made). Regions are cut to what the budget still allows."""
        p = self.page
        kind = rp.image_kind(p["pony_checkpoint"], False)
        self._before_pictures(kind, rp.JOB_COSTS[kind].seconds * limit)
        negative = _picker_extra_in_english(p["negative_prompt"])
        made = {"repaints": 0}  # the passes that reached the card: a stop or a failure halfway is not charged for the rest

        def propose(image_path):
            _free_comfyui_models()
            return auto_inpaint.ask_qwen(image_path)[: max(1, limit // variants)]

        def repaint(src, mask, fix, seed, stem):
            qa.check_text(fix)
            made["repaints"] += 1
            return gc.gen_inpaint(fix, negative, p["tier"], None, src, mask, self.run_dir, seed, f"fix_{stem}",
                                  grow=12, adaptive=True, report=self.log, checkpoint=p["pony_checkpoint"])  # fmt: skip

        records = []
        try:
            with rp.track(kind, rp.JOB_COSTS[kind].seconds * limit):
                for record in auto_inpaint.run(
                        path, variants, p["seed"], propose=propose, repaint=repaint, guard=gpu_guard,
                        start_temp_c=rp.start_temp_c(rp.load_settings()), should_stop=_AGENT_STOP.is_set,
                        run_dir=self.run_dir, log=self.log):
                    records.append(record)
        except gpu_guard.GpuBusy as exc:
            raise qa.ToolStop(f"GPU 現在不能開始：{exc}") from exc
        bad = [r["error"] for r in records if r["error"]]
        paths = [r["path"] for r in records if r["path"]]
        if bad and not paths:
            raise qa.ToolFailed("; ".join(bad)[:300])
        return paths, made["repaints"]

    def start_comfyui(self):
        if client.is_server_running():
            return "ComfyUI is already running."
        _ensure_comfyui(announce=False)
        return "ComfyUI started."

    def free_memory(self):
        _free_comfyui_models()
        return "Asked ComfyUI to release its models (skipped when it has queued work or Qwen has its own card)."

    def restart_comfyui(self):
        """Only a ComfyUI this GUI started, and only when nothing is running on it: never someone else's job."""
        proc = _comfyui_process
        up = client.is_server_running()
        if up and (proc is None or proc.poll() is not None):
            raise qa.ToolFailed("This ComfyUI was not started by this GUI, so it is not yours to restart. Tell the user.")
        if rp.local_jobs_running():
            raise qa.ToolFailed("A job is running. Wait for it instead of restarting.")
        if up:
            running, pending = client._queue_ids()
            if running or pending:
                raise qa.ToolFailed("ComfyUI has queued work. Wait for it instead of restarting.")
            family = []
            try:
                import psutil

                family = psutil.Process(proc.pid).children(recursive=True)  # the venv's python.exe is only a launcher
            except (ImportError, OSError, ValueError) as exc:
                self.log(f"讀不到 ComfyUI 的子行程：{exc}")
            proc.terminate()
            for child in family:
                try:
                    child.terminate()
                except Exception:  # noqa: BLE001 - it may already be gone
                    pass
            for _ in range(30):
                if not client.is_server_running():
                    break
                _agent_sleep(1)
            else:
                raise qa.ToolStop("ComfyUI 關不掉，任務先停下來")
        _ensure_comfyui(announce=False)
        return "ComfyUI restarted."

    def wait_cool(self):
        try:
            done = gpu_guard.wait_until_cool(sleep=_agent_sleep, log=self.log)
        except gpu_guard.GpuBusy as exc:
            raise qa.ToolStop(f"GPU 降不了溫：{exc}") from exc
        return f"Card at {done['temp_c']} C after waiting {done['waited_seconds']} s."


def _agent_bubble(lines, step, budget, started, made):
    head = (f"{prompt_chat.THINKING_MARK} Qwen 執行中：第 {step}/{qa.MAX_STEPS} 步，{qa.counts(made, budget.used, budget.total)}，"
            f"{int(time.time() - started)} 秒")  # fmt: skip
    return {"role": "assistant", "content": "\n\n".join([head, *lines[-6:]])}


def _agent_turn(history, shown, task, picture_paths, page, current, budget_size, allow_code):
    """Run one task on a worker thread and stream it into the chat: the steps as they happen, the settings, prompt box and
    pictures it changes, and at the end its answer with what it did. The old settings and prompt are kept for undo."""
    import queue

    if len(task) > prompt_chat.MAX_MESSAGE_CHARS:
        raise gr.Error(f"一則訊息最多 {prompt_chat.MAX_MESSAGE_CHARS} 字，現在是 {len(task)} 字")
    if len(picture_paths) > chat_images.MAX_ATTACHMENTS:
        raise gr.Error(f"一則訊息最多附 {chat_images.MAX_ATTACHMENTS} 張圖，現在是 {len(picture_paths)} 張")
    for path in picture_paths:
        try:
            size = os.path.getsize(path)
        except OSError as exc:
            raise gr.Error(f"讀不到附的圖：{os.path.basename(path)}（{exc.strerror or exc}）") from exc
        if size > chat_images.MAX_BYTES:
            raise gr.Error(
                f"圖片 {size / 2**20:.0f} MB，超過 {chat_images.MAX_BYTES // 2**20} MB：{os.path.basename(path)}"
            )
    try:
        qa.check_text(task)
    except gc.UsageError as exc:
        yield _chat_yield(shown + [{"role": "assistant", "content": f"{prompt_chat.BLOCKED_MARK} 你的訊息沒有送出：{exc}"}])
        return
    _AGENT_STOP.clear()
    run_dir = qa.new_run_dir(os.path.join(AGENT_ROOT, "runs"))
    events = queue.Queue()
    budget = qa.Budget(budget_size)
    host = _AgentHost(page, current, run_dir, events.put, lambda text: _console_line(f"[Agent] {text}"))
    sandbox = {}

    def code():
        if "box" not in sandbox:
            sandbox["box"] = agent_code.Sandbox.create()
        return sandbox["box"]

    # Code mode needs the picture card: not while a picture job of this GUI is on it.
    tools = agent_tools.Toolbox(host, budget, code=code if allow_code else None, code_open=agent_tools.wants_code(task), task=task,
                                code_mode=lambda: not rp.local_jobs_running())  # fmt: skip
    shown_mode = {"label": ""}

    def ask(messages, seed):
        context = tools.context()
        if context.label != shown_mode["label"]:
            shown_mode["label"] = context.label
            if context.label:
                events.put({"type": "note", "text": f"🔧 {context.label}"})
        _free_comfyui_models()
        return qa.ask_in(context, messages, seed)

    def broken(name, exc):
        error_log.record(f"agent:{name}", exc)
        tools.code_open = allow_code

    def work():
        try:
            encoded_images = []
            for path in picture_paths:
                host.uploads.add(path)
                tools.add_picture(path)
                encoded_images.append(auto_inpaint._small_jpeg(path))
            for event in qa.run(task, tools, ask=ask, budget=budget, should_stop=_AGENT_STOP.is_set,
                                history=prompt_chat.clean_history(history)[-qa.HISTORY_MESSAGES:], run_dir=run_dir,
                                on_error=broken, images=encoded_images or None):  # fmt: skip
                events.put(event)
        except qa.ToolStop as exc:
            events.put({"type": "done", "stop": qa.STOP_TOOL, "reply": str(exc), "steps": 0, "tools": 0, "failed": 0})
        except Exception as exc:  # noqa: BLE001 - whatever broke, the page must get an answer, not a frozen bubble
            error_log.record("agent", exc, usage=isinstance(exc, gc.UsageError))
            events.put({"type": "done", "stop": qa.STOP_MODEL, "reply": f"{type(exc).__name__}：{exc}", "steps": 0, "tools": 0, "failed": 1})

    lines, wall, step, started, final, action_at = [], [], 0, time.time(), None, 0
    changed, prompt_now = {}, None
    threading.Thread(target=work, daemon=True).start()
    try:
        while final is None:
            updates, event = None, None
            try:
                event = events.get(timeout=0.45)
            except queue.Empty:
                pass
            kind = event["type"] if event else None
            if kind == "done":
                final = event
                break
            if kind == "thinking":
                step = event["step"]
            elif kind == "action":
                lines.append(f"▸ {agent_tools.label(event['tool'])}" + (f"（{event['thought']}）" if event["thought"] else ""))
                action_at = len(lines) - 1
            elif kind == "note":
                lines.append(f"· {event['text']}")
            elif kind == "result":
                mark = "✅" if event["ok"] else "❌"
                lines[action_at] = f"{mark} {lines[action_at][2:]}" + ("" if event["ok"] else f"：{event['text'][:120]}")
            elif kind == "page":
                if event.get("settings"):
                    changed.update(event["settings"])
                    updates = _chat_setting_updates(event["settings"])
                prompt_now = event.get("prompt", prompt_now)
                if event.get("picture"):
                    wall.append(event["picture"])
            yield _chat_yield(shown + [_agent_bubble(lines, step, budget, started, len(set(wall)))], updates=updates, prompt=prompt_now,
                              wall=list(wall) if wall else None)  # fmt: skip
    finally:
        if final is None:  # the page went away: the task stops after the step it is on
            _AGENT_STOP.set()
    reply = final["reply"] or "任務停止了，Qwen 沒有留下最後的回覆。"
    # report is "" when nothing was done. The pictures counted are the ones the page showed (drafts, repaints, swapped faces
    # and OpenCV finishing included); the budget counts card work, so the two differ when a repaint touched several parts.
    notes = [n for n in (qa.report(final, budget.used, budget.total, made=len(set(wall))), *lines) if n]
    if tools.proposal:
        _AGENT_PATCH["dir"] = tools.proposal["dir"]
        notes.append(f"🔧 修補已備好（{'、'.join(tools.proposal['files'])}）：測試沒有新增失敗，但**只通過離線測試、沒有重現原本的錯誤**。"
                     "按「✅ 套用修補」才會寫回，不按就不會動；套用後要重啟 GUI。\n\n"
                     f"```diff\n{tools.proposal['diff'][:AGENT_DIFF_SHOWN]}\n```")  # fmt: skip
    text = reply + "\n\n".join(notes)
    # the pictures the task made go into the bubble as previews under the text (they are in the output folder the page
    # serves); prompt_chat._text keeps only the text parts, so history and the model never see them
    previews = [os.path.abspath(p) for p in dict.fromkeys(wall) if os.path.isfile(p)][-AGENT_PREVIEW_MAX:]
    bubble = {"role": "assistant", "content": [text, *({"path": p} for p in previews)] if previews else text}
    prev = {**current, "_prompt": page["prompt"]} if changed or prompt_now is not None else None
    yield _chat_yield(shown + [bubble], prev=prev, prompt=prompt_now, wall=list(wall) if wall else None)


def agent_stop():
    _AGENT_STOP.set()
    gr.Info("⏹ 已要求停止：目前這一步做完就會停")


@_show_usage_errors
def agent_apply_patch():
    """「✅ 套用修補」: the only way a change of the agent reaches the real files."""
    folder = _AGENT_PATCH["dir"]
    if not folder:
        gr.Warning("沒有等待套用的修補")
        return
    changed = agent_code.apply(folder)
    _AGENT_PATCH["dir"] = None
    gr.Info(f"已寫回 {'、'.join(changed)}，還沒 commit；要重啟 GUI 才會生效。舊檔在 {folder}")


def pz_use_picture(kind, base_path, final_path):
    """Put the Pony or the Z-Image picture of the 🧩 tab into its video section as the first frame. The picture was made
    by this tool (screened prompt, safety negatives, adult characters only), so the owner's declaration the H3 flow asks
    for with an uploaded picture holds - the same rule as the image->video tab's "use this picture as first frame"."""
    path = (final_path if kind == "final" else base_path) or final_path or base_path
    if not path:
        return gr.update(), gr.update()  # nothing made yet (or the generation failed): leave the video section alone
    return path, True


def select_picker_character(evt: gr.SelectData):
    return picker_characters()[evt.index][0]


def select_picker_pose(evt: gr.SelectData):
    return picker_pose_items()[evt.index][0]


def select_picker_scene(tier, evt: gr.SelectData):
    return picker_scene_items(tier)[evt.index][0]


def refresh_picker_scenes(tier):
    """The suggestive-tier scenes only exist at that tier, so switching back to safe has to drop
    both the tiles and any selection made from them - otherwise a beach scene stays selected
    while invisible, and generates."""
    return gr.update(value=_gallery_value(picker_scene_items(tier)), selected_index=None), None


def _picker_extra_in_english(extra_text):
    """CLIP largely ignores Chinese, so a Chinese 補充描述 would quietly do nothing. Translate it
    here rather than making the user press the button first - the point of this tab is that
    typing correct model-facing text is not a prerequisite."""
    if not extra_text or not extra_text.strip() or extra_text.isascii():
        return extra_text
    try:
        return translate_prompt.translate_to_english(extra_text)
    except RuntimeError as exc:
        raise gr.Error(f"補充描述翻譯失敗（{exc}）——可以先自己改成英文，或清空這一欄") from exc


def update_picker_preview(character, pose_slug, scene_slug, checkpoint_choice, tier, extra_text):
    checkpoint = None if checkpoint_choice == CHECKPOINT_DEFAULT else checkpoint_choice
    try:
        plan = gc.plan_picker(character, pose_slug, scene_slug, checkpoint, tier, extra_text)
    except (gc.UsageError, ValueError) as exc:
        return "", f"⚠️ {exc}"
    if not plan.ready:
        return "", "選一個場景或姿勢（或填補充描述）就會在這裡看到實際送出的 prompt。"
    lines = [f"- ⚠️ {n}" for n in plan.notices]
    if plan.mode == "controlnet_faceid":
        locked = []
        if plan.anchor_path:
            locked.append("臉（FaceID anchor）")
        if plan.pose_name:
            locked.append("姿勢（ControlNet 骨架）")
        if locked:
            lines.insert(0, f"- ✅ 這個 checkpoint 會真的鎖住：{'、'.join(locked)}")
    if extra_text and not str(extra_text).isascii():
        lines.append("- ℹ️ 補充描述是中文，送出前會自動翻成英文（預覽顯示的是翻譯前的組合）")
    return plan.preview_prompt, "\n".join(lines)


@_show_usage_errors
def generate_from_picker(character, pose_slug, scene_slug, checkpoint_choice, tier, seed, extra_text,
                         force_local=False, progress=gr.Progress()):
    """Run a generation from three thumbnail picks.

    Delegates to generate() rather than calling gc.gen_custom itself: that handler carries ~90
    lines of gating (Z-Image model-file check, variant preflight, the HQ-only skeleton rule,
    canvas/crop guard, starting ComfyUI, where the output lands) which must not exist twice.
    plan_picker has already nulled the anchor and skeleton for checkpoints that can't take them,
    so none of generate()'s rejections can fire on input that got here.
    """
    checkpoint = None if checkpoint_choice == CHECKPOINT_DEFAULT else checkpoint_choice
    plan = gc.plan_picker(character, pose_slug, scene_slug, checkpoint, tier, _picker_extra_in_english(extra_text))
    if not plan.ready:
        raise gr.Error("至少要選一個場景或姿勢，或在「補充描述」填點東西——只選角色沒有畫面可以生成")
    if plan.trigger and not plan.anchor_path and plan.mode == "controlnet_faceid":
        # Unreachable from the gallery (picker_characters only lists characters that have an
        # anchor), but generate() refuses trigger-without-anchor on SDXL rather than quietly
        # producing a stranger under that name - so say the same thing in this tab's terms
        # instead of letting its less specific message through.
        raise gr.Error(
            f"角色「{plan.trigger}」還沒有 anchor 圖，這個 checkpoint 需要它才能鎖臉。"
            f"先用 `generate_character.py anchors --character {plan.trigger}` 產生一張，"
            "或改用 Z-Image / SD1.5（那些本來就只用文字描述）"
        )
    for notice in plan.notices:
        gr.Info(notice)
    return generate(
        plan.trigger or NO_CHARACTER, plan.anchor_path, None, plan.prompt_body, tier, "", seed,
        client.IP_ADAPTER_WEIGHT, None, plan.pose_name or POSE_NONE, client.CONTROLNET_STRENGTH,
        RESOLUTION_AUTO, True, client.HIRES_DENOISE, client.CHARACTER_LORA_STRENGTH,
        True, client.FACEDETAILER_FACE_DENOISE, client.FACEDETAILER_HAND_DENOISE, FACEDETAILER_BACKEND_YOLO,
        gc.REALISTIC_STYLE, gc.REALISTIC_NEGATIVE, checkpoint_choice, 0.0,
        use_cloud=False, force_local=force_local, progress=progress,
    )


@_show_usage_errors
def generate_video_animatediff(character, face_ref, prompt, tier, negative_prompt, seed, ip_adapter_weight,
                                facedetailer_denoise, frames, fps, width, height, style_positive, style_negative,
                                checkpoint_choice, motion_lora_choice, motion_lora_strength,
                                hires, upscale_choice, interp, use_facedetailer, lcm,
                                faceid_v2_weight, motion_scale, force_local=False, progress=gr.Progress()):
    if not prompt.strip():
        raise gr.Error("請輸入 prompt")
    if not face_ref:
        raise gr.Error("請上傳臉部參考圖（用於 FaceID 鎖定長相）— 僅限虛構/AI生成的臉，禁止上傳真人照片")
    upscale_to = _upscale_to(upscale_choice)
    kind = rp.animatediff_kind(hires=hires, use_facedetailer=use_facedetailer, upscale_to=upscale_to,
                               interp=interp, lcm=lcm)
    decision = _route(kind, force_local, can_defer=True, progress=progress)
    if decision.route != rp.DEFER:
        _ensure_comfyui()
    trigger = None if character == NO_CHARACTER else character
    checkpoint = None if checkpoint_choice == ANIMATEDIFF_CHECKPOINT_DEFAULT else checkpoint_choice
    motion_lora = None if motion_lora_choice == MOTION_LORA_NONE else motion_lora_choice
    out_dir = os.path.join(os.path.dirname(__file__), "reference_candidates", "videos")
    plan = _Plan(decision, mode="video_animatediff", media_kind="video",
                 catalog_id=f"{checkpoint or 'realistic_vision'}:video_animatediff",
                 params=dict(prompt=prompt, seed=int(seed), tier=tier, character=trigger,
                             checkpoint=checkpoint, frames=int(frames), width=int(width), height=int(height)),
                 input_keys=("face_ref_path",))
    return _run_or_defer(gc.gen_video_animatediff, plan,
                                    prompt=prompt, extra_negative=negative_prompt, tier=tier, trigger=trigger,
                                    face_ref_path=face_ref, out_dir=out_dir, seed=int(seed),
                                    ip_adapter_weight=ip_adapter_weight,
                                    facedetailer_denoise=facedetailer_denoise,
                                    frames=int(frames), fps=int(fps) or None,
                                    width=int(width), height=int(height),
                                    style_positive=style_positive, style_negative=style_negative,
                                    checkpoint=checkpoint,
                                    motion_lora=motion_lora, motion_lora_strength=motion_lora_strength,
                                    hires=hires, upscale_to=upscale_to, interp=int(interp),
                                    use_facedetailer=use_facedetailer, lcm=lcm,
                                    faceid_v2_weight=faceid_v2_weight, motion_scale=motion_scale)


def generate_talking_head_ui(image, audio, size, preprocess, still, expression_scale, enhancer, pose_style,
                             force_local=False, progress=gr.Progress()):
    if not image:
        raise gr.Error("請上傳來源人像（僅限虛構/AI生成的臉，禁止上傳真人照片）")
    if not audio:
        raise gr.Error("請上傳語音檔")
    ok, reason = talking_head.is_available()
    if not ok:
        raise gr.Error(f"SadTalker 無法使用：{reason}（安裝見 README「會講話的嘴型影片」章節）")
    decision = _route("sadtalker", force_local, progress=progress)
    # SadTalker is a separate process on the same 8GB card - make a warm ComfyUI drop its models
    # first. Deliberately NOT _ensure_comfyui(): this route doesn't need ComfyUI at all.
    if client.is_server_running():
        client.free_vram()
    out_dir = os.path.join(os.path.dirname(__file__), "reference_candidates", "videos")
    try:
        with rp.track(decision.kind, decision.est_seconds):
            return talking_head.generate_talking_head(
                image, audio, out_dir, size=int(size), preprocess=preprocess, still=still,
                expression_scale=expression_scale,
                enhancer=None if enhancer == TALK_ENHANCER_NONE else enhancer,
                pose_style=int(pose_style))
    except RuntimeError as exc:
        print(exc, flush=True)
        raise gr.Error(f"SadTalker 生成失敗（完整 log 見終端機）：{str(exc)[-800:]}") from exc


@_show_usage_errors
def generate_video_svd(character, init_image, seed, frames, fps, motion_bucket_id, force_local=False,
                       progress=gr.Progress()):
    if not init_image:
        raise gr.Error("請上傳要配上動作的圖片")
    decision = _route("svd", force_local, progress=progress)
    _ensure_comfyui()
    out_dir = os.path.join(os.path.dirname(__file__), "reference_candidates", character, "videos")
    with rp.track(decision.kind, decision.est_seconds):
        gc.gen_video(character, init_image, out_dir, int(seed), int(frames), int(fps), int(motion_bucket_id))
    return os.path.join(out_dir, f"video_seed{int(seed)}.webm")


# --- 🎤 local MiniMax H3 (training/h3_local.py, training/h3_idea.py) ------------------------------
# A separate tab with its own handlers: nothing here changes the other tabs, their saved ComfyUI graphs or
# resource_policy. The H3 graph is built per click by h3_local; the prompt goes through the same screen as the
# Colab skill. Local jobs share Gradio's "gpu" queue, so this never runs alongside another local generation.

import h3_local as _h3_local_choices  # noqa: E402  (module is light: the heavy parts import lazily)

H3_STILL_MODELS = _h3_local_choices.STILL_MODELS
H3_PEOPLE = _h3_local_choices.PEOPLE_CHOICES
H3_STILL_SIZES = _h3_local_choices.STILL_SIZES
import wan_local as _wan_local_choices  # noqa: E402

WAN_SIZE_CHOICES = _wan_local_choices.SIZE_CHOICES
import ae_motion as _ae_motion  # noqa: E402  (light: AE keyframe animation expressions)
import director as _director_names  # noqa: E402  (light: data and pure functions)
import director_pro as _director_pro  # noqa: E402  (light: FFmpeg 9 presets, xfade, FX)
import whisper_subtitle as _whisper_sub  # noqa: E402  (light: Whisper backend discovery + SRT)
H3_DESK_TRANSITIONS = list(_director_names.TRANSITIONS)  # full FFmpeg 9 xfade list, in menu order
import output_dir as od  # noqa: E402  (where this tab writes; a setting, read when needed)

H3_DESK_TEMPLATES = list(_director_names.TEMPLATES)
H3_ATTEST_LABEL = "我確認這張首幀是本專案生成的虛構成人角色（或沒有人物的圖），不是真人照片"


def _live(work, interval=1.0):
    """Run work(log) on a worker thread and stream its log to the page: yields ("log", text) while it runs and
    ("done", (result, text)) at the end. Any exception is written into the log and raised as gr.Error with its message,
    so the page says what went wrong (a bare "Error" with the reason only in the terminal is what this replaces)."""
    import queue

    q, lines, box = queue.Queue(), [], {}

    def log(msg):
        line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
        _console_line(line)
        q.put(line)

    def target():
        try:
            box["result"] = work(log)
        except BaseException as exc:  # noqa: BLE001 - reported below, on the page
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    while True:
        alive = thread.is_alive()
        new = []
        while not q.empty():
            new.append(q.get_nowait())
        if new:
            lines.extend(new)
            yield "log", "\n".join(lines)
        if not alive:
            break
        thread.join(timeout=interval)
    if "error" in box:
        exc = box["error"]
        message = str(exc) or type(exc).__name__
        lines.append(f"[{datetime.datetime.now():%H:%M:%S}] ✖ {message}")
        yield "log", "\n".join(lines)
        if isinstance(exc, gr.Error):
            raise exc
        if isinstance(exc, (gc.UsageError, client.ComfyUIUnavailable, SystemExit)):
            raise gr.Error(message) from exc
        raise gr.Error(f"{type(exc).__name__}：{message}") from exc
    yield "done", (box.get("result"), "\n".join(lines))


def write_h3_description_ui(idea, line, gender, line2, others):
    import h3_idea

    if not (idea or "").strip():
        raise gr.Error("請輸入中文情境（她／他在做什麼）")
    if not (line or "").strip():
        raise gr.Error("請輸入台詞（20 字內，會原樣放進影片）")
    cast = {"女": "woman", "男": "man", "一男一女": "couple"}[gender]

    def work(log):
        log("用本機 Qwen3.5 寫描述：找 Ollama、載入模型（第一次約 1～2 分鐘）…")
        text = h3_idea.write_description(
            idea, line, cast, line2=line2 if cast == "couple" else None, people="multi" if others else "single"
        )
        log("描述寫好了（模型已卸載，不佔顯示卡）")
        return text

    for kind, value in _live(work):
        if kind == "log":
            yield gr.update(), value
        else:
            text, log_text = value
            yield text, log_text


def generate_h3_still_ui(prompt, model_label, seed, people_label, size_label, negative):
    import h3_local

    key = next((k for k, v in h3_local.STILL_MODELS.items() if v["label"] == model_label), None)
    if key is None:
        raise gr.Error("請選一個圖片模型")
    if not (prompt or "").strip():
        raise gr.Error("請輸入圖片描述（中文或英文，人物要是成年人）")
    people = next((k for k, v in h3_local.PEOPLE_CHOICES.items() if v[0] == people_label), 1)
    size_entry = next(((k, v[1]) for k, v in h3_local.STILL_SIZES.items() if v[0] == size_label), None)
    if size_entry is None:
        raise gr.Error("請選一個圖片解析度")
    size_key, (w, h) = size_entry
    width, height = (None, None) if size_key == "720x1280" else (w, h)

    def start():
        _ensure_comfyui(announce=False)
        return None

    def work(log):
        return h3_local.generate_still(
            prompt, key, seed=int(seed), width=width, height=height, start=start, translate=h3_local._translator(),
            people=people, negative=negative or "", log=log,
        )  # fmt: skip

    for kind, value in _live(work):
        if kind == "log":
            yield gr.update(), gr.update(), gr.update(), value
        else:
            meta, log_text = value
            note = "\n\n⚠️ Qwen-Image 的授權是非商用，這張只能做內部測試，不能用在實際廣告。" if meta["license"] else ""
            shown = f"\n\n已自動翻成英文再生成：`{meta['prompt_english']}`" if meta["prompt_original"] else ""
            yield (meta["output"],
                   f"**完成**：seed {meta['seed']}｜{meta['width']}×{meta['height']}\n\n檔案：`{meta['output']}`{shown}{note}",
                   meta["prompt_english"], log_text)  # fmt: skip


H3_VIDEO_SIZE_AUTO = "自動（跟隨首幀比例；≤0.59 MP 原尺寸不放大）"
H3_VIDEO_SIZES = {
    H3_VIDEO_SIZE_AUTO: None,
    "384×672（直式 9:16，預設｜輕量全身推薦）": (384, 672),
    "256×256（H3 最低解析度 1:1）": (256, 256),
    "256×448（H3 最低解析度直式 9:16）": (256, 448),
    "448×256（H3 最低解析度橫式 16:9）": (448, 256),
    "576×1024（直式 9:16，高畫質 0.59 MP）": (576, 1024),
    "768×768（正方形 1:1，高畫質 0.59 MP）": (768, 768),
    "1024×576（橫式 16:9，高畫質 0.59 MP）": (1024, 576),
}


def _h3_size_label(path, video_size=None):
    """Human-readable video resolution preview shown on the ② 生成影片 tab."""
    import h3_local

    chosen = H3_VIDEO_SIZES.get(video_size) if video_size else None
    if chosen:
        w, h = chosen
        mp = round((w * h) / 1_000_000, 2)
        if not path:
            return f"📐 **已指定影片解析度：`{w}×{h}`**（`{mp}` MP）"
        shape = h3_local._image_size(path)
        if shape:
            sw, sh = shape
            warn = ""
            if abs((w / h) / (sw / sh) - 1) > h3_local.MAX_ASPECT_MISMATCH:
                warn = "　⚠️ **與首幀比例差很多，畫面可能會被拉伸**（建議選「自動」或相近比例）"
            return f"📐 **首幀 `{sw}×{sh}` → 影片將調整為 `{w}×{h}`**（`{mp}` MP）{warn}"
        return f"📐 **已指定影片解析度：`{w}×{h}`**（`{mp}` MP）"
    if not path:
        return "📐 **目前預設影片解析度：`384×672`**（輕量全身，約 4.5–5.5 分鐘）"
    shape = h3_local._image_size(path)
    if not shape:
        return "📐 **影片解析度**：讀不到首幀尺寸，將使用預設 **`384×672`**（若無寬高則回退 `576×1024`）"
    sw, sh = shape
    w, h, mp = _h3_video_size_args(path)
    if w and h:
        return f"📐 **首幀 `{sw}×{sh}` → 影片將輸出 `{w}×{h}`**（`{mp}` MP，原尺寸不放大）"
    aw, ah = h3_local.auto_size(sw, sh, h3_local.DEFAULT_MEGAPIXELS)
    return f"📐 **首幀 `{sw}×{sh}` → 影片將輸出 `{aw}×{ah}`**（自動配合比例，≤ {h3_local.DEFAULT_MEGAPIXELS} MP）"


def use_still_as_first_frame(path):
    if not path:
        raise gr.Error("先生成一張圖")
    return path, True, _h3_size_label(path, H3_VIDEO_SIZE_AUTO)  # this picture came out of this tool


def _h3_video_size_args(path, video_size=None):
    """Return (width, height, megapixels) for h3_local.generate: an explicit dropdown choice wins; otherwise keep an
    H3-compatible small first frame (such as 384x672) at its native resolution instead of upscaling it to 0.59 MP."""
    import h3_local

    chosen = H3_VIDEO_SIZES.get(video_size) if video_size else None
    if chosen:
        w, h = chosen
        mp = max(0.06, round((w * h) / 1_000_000, 2))
        return w, h, mp
    shape = h3_local._image_size(path)
    if shape:
        sw, sh = shape
        lo, hi = h3_local.SIZE_RANGE
        if lo <= sw <= hi and lo <= sh <= hi and sw % h3_local.SIZE_STEP == 0 and sh % h3_local.SIZE_STEP == 0:
            mp = round((sw * sh) / 1_000_000, 2)
            if mp <= h3_local.DEFAULT_MEGAPIXELS:
                return sw, sh, max(0.06, mp)
    return None, None, h3_local.DEFAULT_MEGAPIXELS


def generate_h3_local_ui(image, description, soundscape, static, seed, attest, video_size=None):
    import h3_local

    if not image:
        raise gr.Error("請上傳首幀圖片")
    if not attest:
        raise gr.Error("請勾選首幀圖片正下方的確認框（自己上傳的圖也可以用，只要是虛構成人角色或沒有人物的圖、不是真人照片）")
    if not (description or "").strip():
        raise gr.Error("請先寫描述：按「用 Qwen 寫描述」，或自己貼上（中文英文都行）")

    def start():
        _ensure_comfyui(announce=False)  # the GUI owns this ComfyUI and stops it at exit; h3_local must not stop it
        return None

    # Below ~1 GB of free RAM the render closes the other browser windows and keeps this one. Made here, when the button
    # is pressed: the window in front now is the one to protect, whatever page it shows later.
    memory_guard = browser_guard.Guard()

    def work(log):
        memory_guard.log = log
        width, height, megapixels = _h3_video_size_args(image, video_size)
        meta = h3_local.generate(
            image, description, soundscape=soundscape or "", static=bool(static), seed=int(seed),
            width=width, height=height, megapixels=megapixels, start=start,
            translate=h3_local._translator(), log=log, memory_guard=memory_guard,
        )  # fmt: skip
        client.free_vram()  # H3 holds ~13 GB; hand the card back so the next job does not start squeezed
        log("已請 ComfyUI 卸載 H3，把顯存還回去")
        return meta

    for kind, value in _live(work):
        if kind == "log":
            yield gr.update(), gr.update(), gr.update(), value
        else:
            meta, log_text = value
            info = (f"**完成**：{meta['seconds_taken']} 秒，{meta['width']}×{meta['height']}，{meta['frames']} 幀，seed {meta['seed']}\n\n"
                    f"檔案：`{meta['output']}`\n\n（描述與設定存在同名的 .json；已加進下面的導演台）")  # fmt: skip
            if meta["description_original"]:
                info += "\n\n已自動把描述翻成英文再生成（台詞沒有動）。"
            yield meta["output"], info, meta["description_used"], log_text


def generate_wan_local_ui(image, prompt, negative, size_label, seconds, steps, cfg, seed):
    import wan_local

    if not image:
        raise gr.Error("請先上傳首幀圖片")
    if not (prompt or "").strip():
        raise gr.Error("請輸入動作與鏡頭描述（中文或英文皆可）")
    chosen = wan_local.SIZE_CHOICES.get(size_label)
    width, height = chosen if chosen else (None, None)

    def start():
        _ensure_comfyui(announce=False)
        return None

    def work(log):
        meta = wan_local.generate(
            image,
            prompt,
            negative=negative or "",
            seconds=float(seconds),
            seed=int(seed),
            width=width,
            height=height,
            steps=int(steps),
            cfg=float(cfg),
            start=start,
            translate=_h3_local_choices._translator(),
            log=log,
        )
        client.free_vram()
        log("已請 ComfyUI 卸載 Wan 2.2，把顯存還回去")
        return meta

    for kind, value in _live(work):
        if kind == "log":
            yield gr.update(), gr.update(), gr.update(), value
        else:
            meta, log_text = value
            info = (
                f"**完成**：{meta['seconds_taken']} 秒，{meta['width']}×{meta['height']}，{meta['frames']} 幀，seed {meta['seed']}\n\n"
                f"檔案：`{meta['output']}`\n\n（無聲影片；已加進下面的導演台，可在那裡配音或加音樂）"
            )
            if meta["prompt_original"]:
                info += f"\n\n已自動翻成英文再生成：`{meta['prompt_english']}`"
            yield meta["output"], info, meta["prompt_english"], log_text


# --- ③ director's desk (training/director.py) -----------------------------------------------------
# Laid out like the desktop editors people know (CapCut/剪映, Premiere Rush): a toolbar with templates and export, a
# media bin (generated clips + imported files) on the left, a dark monitor in the middle, an inspector with tabs on the
# right, and a multi-track timeline underneath (V2 overlays, V1 main, T text, A1 clip sound, A2 effects, A3 music).
# All state lives in gr.State; every edit goes through director.* (tested), the handlers only wire it to the page.

DIRECTOR_CSS = """
#qwen-float { position: fixed; right: 16px; bottom: 16px; z-index: 1000;
  width: min(860px, calc(100vw - 32px)) !important; min-width: 0 !important;
  background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important;
  flex-direction: column-reverse !important; align-items: flex-end; gap: 8px; pointer-events: none; }
#qwen-float.hist-collapsed { width: min(520px, calc(100vw - 32px)) !important; }
#qwen-float > * { pointer-events: auto; }
#qwen-toggle { width: auto !important; flex: 0 0 auto; border-radius: 999px; font-weight: 600; padding: 8px 16px;
  box-shadow: 0 6px 20px rgba(0, 0, 0, .28); }
#qwen-panel { display: none; width: 100% !important; min-width: 0 !important; height: min(86vh, 780px);
  max-height: 88vh; overflow: hidden !important; box-sizing: border-box !important;
  padding: 0 !important; border-radius: 16px; gap: 0 !important; border: 1px solid var(--border-color-primary);
  background: var(--background-fill-primary); box-shadow: 0 12px 36px rgba(0, 0, 0, .32); }
#qwen-float.open #qwen-panel { display: flex !important; flex-direction: row !important;
  flex-wrap: nowrap !important; align-items: stretch !important; }
#qwen-panel .block { padding: 0 !important; border: none !important; box-shadow: none !important;
  background: transparent; overflow: visible !important; }
#qwen-panel .accordion { overflow: visible !important; }
#qwen-sidebar { flex: 0 0 248px !important; width: 248px !important; max-width: 248px !important;
  min-width: 0 !important; height: 100% !important; min-height: 0 !important;
  display: flex !important; flex-direction: column !important; flex-wrap: nowrap !important;
  box-sizing: border-box !important;
  background: var(--background-fill-secondary) !important;
  border-right: 1px solid var(--border-color-primary) !important; overflow: hidden !important;
  padding: 0 !important; gap: 0 !important; }
#qwen-float.hist-collapsed #qwen-sidebar { display: none !important; }
#qwen-hist-html { height: 100% !important; min-height: 0 !important; width: 100% !important;
  min-width: 0 !important; display: flex !important; flex-direction: column !important;
  overflow: hidden !important; padding: 0 !important; }
#qwen-hist-html > div, #qwen-hist-html .prose { height: 100% !important; min-height: 0 !important;
  width: 100% !important; max-width: none !important; margin: 0 !important; padding: 0 !important; }
.qh-wrap { display: flex; flex-direction: column; height: 100%; padding: 10px 8px 8px; gap: 8px;
  box-sizing: border-box; }
.qh-new { width: 100%; border: 1px solid var(--border-color-primary); border-radius: 10px;
  background: var(--background-fill-primary); color: var(--body-text-color); font-size: 13px; font-weight: 600;
  padding: 8px 10px; cursor: pointer; text-align: left; transition: background .12s, border-color .12s; }
.qh-new:hover { border-color: var(--color-accent); background: var(--neutral-100); }
.qh-tabs { display: flex; gap: 4px; background: var(--background-fill-primary); padding: 3px;
  border-radius: 9px; border: 1px solid var(--border-color-primary); }
.qh-tab { flex: 1 1 0; border: none; background: transparent; color: var(--body-text-color-subdued);
  font-size: 11.5px; font-weight: 600; padding: 5px 4px; border-radius: 7px; cursor: pointer;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; transition: background .12s, color .12s; }
.qh-tab:hover { color: var(--body-text-color); }
.qh-tab.active { background: var(--color-accent); color: #fff; }
.qh-list { flex: 1 1 auto; min-height: 0; overflow-y: auto; display: flex; flex-direction: column;
  gap: 2px; padding-right: 2px; }
.qh-group { font-size: 11px; font-weight: 700; color: var(--body-text-color-subdued);
  padding: 8px 8px 3px; letter-spacing: .02em; opacity: .82; }
.qh-group-legacy { margin-top: 6px; border-top: 1px dashed var(--border-color-primary); padding-top: 10px; }
.qh-item { display: flex; align-items: center; gap: 4px; padding: 7px 8px; border-radius: 9px;
  cursor: pointer; border: 1px solid transparent; transition: background .12s, border-color .12s; }
.qh-item:hover { background: rgba(128, 128, 128, .12); }
.qh-item.active { background: rgba(59, 130, 246, .16); border-color: rgba(59, 130, 246, .45); }
.qh-item-body { flex: 1 1 auto; min-width: 0; display: flex; flex-direction: column; gap: 2px; }
.qh-title { font-size: 12.5px; font-weight: 500; color: var(--body-text-color);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; line-height: 1.3; }
.qh-item.active .qh-title { font-weight: 700; }
.qh-meta { display: flex; align-items: center; gap: 4px; font-size: 10.5px;
  color: var(--body-text-color-subdued); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.qh-badge { font-size: 10px; font-weight: 700; padding: 1px 5px; border-radius: 999px; line-height: 1.2;
  flex: 0 0 auto; }
.qh-b-agent { background: rgba(99, 102, 241, .18); color: #818cf8; }
.qh-b-chat { background: rgba(16, 185, 129, .18); color: #34d399; }
.qh-b-legacy { background: rgba(156, 163, 175, .2); color: #9ca3af; }
.qh-del { flex: 0 0 auto; display: inline-flex; align-items: center; justify-content: center;
  border: none; background: transparent; color: var(--body-text-color-subdued);
  padding: 4px; border-radius: 6px; cursor: pointer; opacity: 0;
  transition: opacity .12s, background .12s, color .12s; }
.qh-item:hover .qh-del, .qh-item:focus-within .qh-del { opacity: .75; }
.qh-del:hover { opacity: 1 !important; background: rgba(239, 68, 68, .18); color: #ef4444; }
.qh-empty { padding: 24px 10px; text-align: center; font-size: 12px; line-height: 1.6;
  color: var(--body-text-color-subdued); opacity: .82; }
.qh-foot { font-size: 10.5px; color: var(--body-text-color-subdued); opacity: .75;
  padding: 6px 6px 2px; border-top: 1px solid var(--border-color-primary); text-align: center; }
#qwen-hist-cmd { display: none !important; }
#qwen-main { flex: 1 1 0% !important; width: 0 !important; min-width: 0 !important; max-width: none !important;
  height: 100% !important; min-height: 0 !important; box-sizing: border-box !important;
  overflow-y: auto !important; overflow-x: hidden !important; padding: 12px 14px 18px !important;
  gap: 8px !important; display: flex !important; flex-direction: column !important; flex-wrap: nowrap !important; }
#qwen-main > * { flex: 0 0 auto !important; min-height: auto !important; min-width: 0 !important;
  max-width: 100% !important; width: 100% !important; box-sizing: border-box !important; }
#qwen-chat { min-width: 0 !important; max-width: 100% !important; width: 100% !important; }
#qwen-head { align-items: center; flex-wrap: nowrap !important; gap: 6px; padding-bottom: 6px;
  border-bottom: 1px solid var(--border-color-primary); }
#qwen-hist-toggle { flex: 0 0 auto !important; min-width: 34px !important; padding: 4px 8px !important; }
#qwen-title { flex: 1 1 auto; min-width: 0; }
#qwen-title p { margin: 0; font-size: 15px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
#qwen-clear { display: none !important; }
#qwen-float.hist-collapsed #qwen-clear { display: inline-flex !important; }
@media (max-width: 720px) {
  #qwen-float, #qwen-float.hist-collapsed { width: calc(100vw - 16px) !important; right: 8px; bottom: 8px; }
  #qwen-float.open #qwen-panel { flex-direction: column !important; flex-wrap: nowrap !important; height: 88vh; }
  #qwen-sidebar { flex: 0 0 210px !important; width: 100% !important; max-width: 100% !important;
    height: 210px !important; border-right: none !important;
    border-bottom: 1px solid var(--border-color-primary) !important; }
  #qwen-main { flex: 1 1 0% !important; width: 100% !important; height: 0 !important; min-height: 0 !important; }
}
#qwen-mode .wrap { gap: 6px !important; flex-wrap: nowrap !important; }
#qwen-mode label { flex: 1 1 0; min-width: 0; justify-content: center; text-align: center; padding: 7px 8px !important;
  border-radius: 10px !important; font-size: 12.5px !important; font-weight: 600; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
#qwen-mode-hint { padding: 7px 10px !important; border-radius: 8px; background: var(--background-fill-secondary) !important;
  border-left: 3px solid var(--color-accent) !important; overflow: visible !important; }
#qwen-mode-hint p { margin: 0; font-size: 12.5px; line-height: 1.45; }
#qwen-chat { border: 1px solid var(--border-color-primary) !important; border-radius: 12px !important;
  overflow: hidden !important; }
#qwen-chat pre, #qwen-chat code { white-space: pre-wrap !important; word-break: break-word !important;
  overflow-x: hidden !important; }
#qwen-quick { flex-wrap: wrap !important; gap: 5px; }
#qwen-quick button { flex: 0 1 auto !important; min-width: 0 !important; border-radius: 999px !important;
  font-size: 12px !important; padding: 4px 10px !important; }
#qwen-input { flex-wrap: nowrap !important; gap: 6px; align-items: center !important; }
#pz-chat-send, #qwen-stop { height: 42px !important; align-self: center !important; }
#qwen-chat-opts { padding: 8px 10px !important; border-radius: 10px; border: 1px solid var(--border-color-primary) !important;
  background: var(--background-fill-secondary) !important; gap: 6px !important; overflow: visible !important; }
#qwen-chat-opts > * { flex: 0 0 auto !important; overflow: visible !important; }
#pz-chat-photoreal label { font-size: 12px !important; line-height: 1.4; opacity: .88; white-space: normal !important; }
#qwen-where p { margin: 0; font-size: 12px; opacity: .75; font-weight: 500; }
#qwen-fill { flex-wrap: wrap !important; gap: 6px; }
#qwen-fill button { flex: 1 1 44% !important; min-width: 0 !important; font-size: 12.5px; }
#qwen-settings { border-radius: 10px; max-width: 100%; }
#qwen-agent-more { border-radius: 10px; max-width: 100%; }
.desk-toolbar { background: linear-gradient(90deg, #111827, #1f2937); border-radius: 14px; padding: 8px 14px;
  align-items: center; }
.desk-toolbar .prose, .desk-toolbar .prose * { color: #f3f4f6 !important; }
.desk-panel { border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 10px;
  background: var(--background-fill-secondary); box-shadow: 0 1px 4px rgba(0, 0, 0, .06); }
.desk-monitor { background: #0d1117; border-radius: 14px; padding: 10px; }
.desk-monitor .block, .desk-monitor .wrap, .desk-monitor video, .desk-monitor .empty { background: #0d1117 !important;
  border-color: #30363d !important; }
.desk-monitor .label-wrap, .desk-monitor label, .desk-monitor span { color: #c9d1d9 !important; }
.desk-timeline { border-top: 4px solid var(--color-accent); }
.desk-timeline .thumbnail-item, .desk-library .thumbnail-item { border-radius: 10px; overflow: hidden; }
.desk-timeline .thumbnail-item.selected, .desk-library .thumbnail-item.selected { outline: 3px solid var(--color-accent); }
.desk-export button.primary, .desk-toolbar button.primary { font-size: 1.05rem; min-height: 46px; border-radius: 12px; }
.desk-hint { opacity: .8; font-size: .92rem; }
#pz-chat-keys, #desk-chat-keys { display: none !important; }
.desk-panel .tab-wrapper button, .desk-panel .tab-container button { padding: 4px 7px !important;
  font-size: 13px !important; }
#desk-cmd { display: none !important; }
.dk-app { --body-background-fill: #0b0f14; --background-fill-primary: #111722; --background-fill-secondary: #151c28;
  --block-background-fill: #151c28; --panel-background-fill: #111722; --border-color-primary: #263040;
  --block-border-color: #263040; --body-text-color: #e6edf3; --body-text-color-subdued: #9aa4b2;
  --block-label-text-color: #9aa4b2; --block-title-text-color: #c9d1d9; --input-background-fill: #0f1520;
  --input-border-color: #2b3647; --button-secondary-background-fill: #1f2733;
  --button-secondary-background-fill-hover: #2b3544; --button-secondary-text-color: #e6edf3;
  --button-secondary-border-color: #30363d; --checkbox-label-background-fill: #1f2733;
  --checkbox-background-color: #0f1520; --table-even-background-fill: #151c28; --table-odd-background-fill: #111722;
  --link-text-color: #8ab4ff; --neutral-100: #1f2733; --neutral-200: #263040; --neutral-300: #30363d;
  background: #0b0f14; border-radius: 14px; padding: 8px; color: #e6edf3; gap: 8px; }
.dk-app .prose, .dk-app .prose * { color: #e6edf3; }
.dk-app .message { background: #1a2332 !important; color: #e6edf3 !important; border-color: #30363d !important; }
.dk-app .message pre, .dk-app .message code { background: #0d1117 !important; color: #e6edf3 !important;
  white-space: pre-wrap !important; word-break: break-word !important; }
.dk-top { gap: 10px; }
.dk-brand { flex: 0 0 auto !important; min-width: 120px !important; }
.dk-brand h3 { margin: 0; white-space: nowrap; }
.dk-chips { flex: 3 1 300px !important; min-width: 300px !important; }
.dk-chips p { color: #9aa4b2 !important; font-size: 13px; margin: 0; white-space: nowrap; }
#dk-shots .dks-head { display: flex; align-items: center; gap: 8px; padding: 2px 2px 8px; color: #9aa4b2;
  font-size: 12px; }
#dk-shots .dks-head button { margin-left: auto; background: #1f2733; color: #e6edf3; border: 1px solid #30363d;
  border-radius: 8px; padding: 3px 10px; cursor: pointer; font-size: 12px; }
#dk-shots .dks-list { display: flex; flex-direction: column; gap: 6px; max-height: 520px; overflow: auto; }
.dks-row { display: flex; gap: 8px; align-items: center; padding: 6px; border: 1px solid #263040; border-radius: 10px;
  background: #151c28; cursor: pointer; }
.dks-row.sel { border-color: #fbbf24; background: #1c2433; }
.dks-row.over { border-color: #60a5fa; }
.dks-row img { width: 44px; height: 62px; object-fit: cover; border-radius: 6px; background: #0d1117; flex: 0 0 auto; }
.dks-meta { display: flex; flex-direction: column; min-width: 0; flex: 1; }
.dks-meta b { font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #e6edf3; }
.dks-meta span { font-size: 11px; color: #9aa4b2; }
.dks-x { background: transparent; border: 0; color: #9aa4b2; cursor: pointer; font-size: 13px; }
.dks-x:hover { color: #f87171; }
.dks-empty { padding: 16px; color: #9aa4b2; font-size: 12px; border: 1px dashed #30363d; border-radius: 10px; }
#dk-transport .dkt { background: #0d1117; border: 1px solid #263040; border-radius: 10px; padding: 6px 10px;
  margin-top: 8px; }
.dkt-title { color: #c9d1d9; font-size: 12px; margin-bottom: 6px; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }
.dkt-bar { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; color: #9aa4b2; font-size: 12px; }
.dkt-bar button { background: #1f2733; border: 1px solid #30363d; color: #e6edf3; border-radius: 8px;
  padding: 3px 10px; cursor: pointer; min-width: 34px; }
.dkt-bar button:hover { background: #2b3544; }
.dkt-bar button.on { background: #e0663b; border-color: #e0663b; }
.dkt-bar .dkt-play { background: #2563eb; border-color: #2563eb; }
.dkt-time { font-variant-numeric: tabular-nums; color: #e6edf3; margin-left: 8px; }
.dkt-spacer { flex: 1; }
.dkt-io b { color: #e6edf3; font-weight: 500; font-variant-numeric: tabular-nums; }
.dk-inner { position: relative; width: max-content; min-width: 100%; }
.dk-playhead { position: absolute; top: 0; bottom: 0; left: calc(74px + var(--pps) * var(--ph, 0) * 1px); width: 0;
  z-index: 6; pointer-events: none; border-left: 2px solid #f43f5e; }
.dk-playhead i { position: absolute; top: 0; left: -7px; border: 6px solid transparent; border-top: 9px solid #f43f5e;
  border-bottom: 0; }
.dk-ruler { cursor: ew-resize; }
.dk-tc { font-variant-numeric: tabular-nums; color: #fff; background: #1f2733; border: 1px solid #30363d;
  border-radius: 6px; padding: 2px 8px; font-size: 12px; }
.dk-tl { background: #0d1117; border: 1px solid #222a35; border-radius: 12px; font-family: system-ui, sans-serif;
  user-select: none; color: #e6edf3; }
.dk-tools { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; padding: 7px 8px;
  border-bottom: 1px solid #222a35; }
.dk-tools button { background: #1f2733; color: #e6edf3; border: 1px solid #30363d; border-radius: 7px;
  padding: 3px 10px; font-size: 12px; cursor: pointer; }
.dk-tools button:hover { background: #2b3544; }
.dk-tools button.on { background: #e0663b; border-color: #e0663b; }
.dk-zoom { color: #9aa4b2; font-size: 11px; min-width: 64px; }
.dk-hint { color: #9aa4b2; font-size: 11px; margin-left: auto; }
.dk-scroll { overflow-x: auto; }
.dk-row { display: flex; align-items: stretch; border-bottom: 1px solid #222a35; }
.dk-head { flex: 0 0 74px; position: sticky; left: 0; z-index: 7; color: #9aa4b2; font-size: 11px; padding: 6px 8px;
  background: #11161d; border-right: 1px solid #222a35; }
.dk-head b { color: #e6edf3; }
.dk-lane { position: relative; flex: 0 0 auto; width: calc(var(--pps) * var(--total) * 1px + 60px); }
.dk-tick { position: absolute; top: 10px; bottom: 0; border-left: 1px solid #2d3642; }
.dk-tick.dk-major { top: 0; border-left-color: #5b6573; }
.dk-tick span { position: absolute; left: 3px; top: 0; font-size: 10px; color: #9aa4b2; }
.dk-b { position: absolute; top: 3px; bottom: 3px; border-radius: 6px; color: #fff; font-size: 11px; overflow: hidden;
  white-space: nowrap; box-shadow: inset 0 0 0 1px rgba(255, 255, 255, .18); background-size: auto 100%;
  background-repeat: repeat-x; }
.dk-b[data-track] { cursor: grab; touch-action: none; }
.dk-lbl { display: block; padding: 2px 8px; overflow: hidden; text-overflow: ellipsis; pointer-events: none; }
.dk-h { position: absolute; top: 0; bottom: 0; width: 8px; cursor: ew-resize; z-index: 2; }
.dk-h:hover, .dk-b.dk-sel .dk-h { background: rgba(255, 255, 255, .45); }
.dk-in { left: 0; } .dk-out { right: 0; }
.dk-x { position: absolute; top: 2px; right: 10px; z-index: 3; display: none; width: 16px; height: 16px;
  line-height: 16px; text-align: center; border-radius: 50%; background: rgba(0, 0, 0, .7); font-size: 10px;
  cursor: pointer; }
.dk-x:hover { background: #dc2626; }
.dk-b[data-track]:hover .dk-x, .dk-b.dk-sel .dk-x { display: block; }
.dk-b.dk-sel { outline: 2px solid #fbbf24; z-index: 4; }
.dk-b.dk-drag { opacity: .8; z-index: 6; cursor: grabbing; box-shadow: 0 6px 16px rgba(0, 0, 0, .5); }
.dk-razor .dk-v1, .dk-razor .dk-v1 .dk-h { cursor: crosshair; }
.dk-slot { position: absolute; top: 0; bottom: 0; width: 3px; margin-left: -1px; background: #fbbf24; display: none;
  z-index: 8; pointer-events: none; }
.dk-snap { position: absolute; top: 0; bottom: 0; width: 1.5px; margin-left: -1px; background: #38bdf8;
  display: none; z-index: 9; pointer-events: none; box-shadow: 0 0 6px #38bdf8; }
.dk-wf { position: absolute; inset: 0; width: 100%; height: 100%; opacity: .38; pointer-events: none; }
.dk-safe-zone { position: absolute; inset: 0; pointer-events: none; z-index: 12; display: none;
  border: 1px dashed rgba(56, 189, 248, .55); }
.dk-safe-zone.on { display: block; }
.dk-safe-zone::after { content: "Reels / TikTok / Shorts 底部安全區（字幕保持在此線上）";
  position: absolute; left: 0; right: 0; bottom: 0; height: 25%;
  background: rgba(244, 63, 94, .18); border-top: 2px dashed rgba(244, 63, 94, .85);
  color: #fecdd3; font-size: 11px; display: flex; align-items: flex-start; justify-content: center;
  padding-top: 6px; text-shadow: 0 1px 2px #000; }
.dk-mon-wrap { position: relative; }
.dk-tr { position: absolute; top: 50%; transform: translate(-50%, -50%); color: #fbbf24; font-size: 12px; z-index: 5;
  pointer-events: none; text-shadow: 0 0 3px #000; }
.dk-empty { position: absolute; inset: 0; display: flex; align-items: center; padding-left: 14px; color: #9aa4b2;
  font-size: 12px; border: 1px dashed #30363d; border-radius: 8px; margin: 4px; }
.dk-drop-on .dk-main { background: rgba(251, 191, 36, .08); }
.dk-foot { color: #9aa4b2; font-size: 12px; padding: 5px 8px; }
.dk-tip { position: fixed; z-index: 1000; pointer-events: none; background: #111827; color: #fff; font-size: 12px;
  padding: 3px 7px; border-radius: 6px; border: 1px solid #374151; display: none; }

/* --- AI Image Lab global UX & visual hierarchy --- */
.gradio-container { max-width: 1520px !important; margin: 0 auto !important; padding-bottom: 76px !important; }
#lab-header { background: linear-gradient(135deg, var(--background-fill-secondary), var(--background-fill-primary));
  border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 14px 20px !important;
  margin-bottom: 10px !important; box-shadow: 0 2px 10px rgba(0, 0, 0, .05); }
#lab-header .prose { max-width: none !important; }
#lab-header .lab-head-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 10px 18px; }
#lab-header .lab-brand { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
#lab-header .lab-brand h1 { margin: 0 !important; font-size: 1.4rem !important; font-weight: 750;
  letter-spacing: -.01em; line-height: 1.2; }
#lab-header .lab-brand-sub { font-size: .88rem; opacity: .72; }
#lab-header .lab-pills { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
#lab-header .lab-pill { display: inline-flex; align-items: center; gap: 6px; font-size: .8rem; line-height: 1.35;
  padding: 4px 10px; border-radius: 999px; background: var(--background-fill-primary);
  border: 1px solid var(--border-color-primary); color: var(--body-text-color); }
#lab-header .lab-pill code { font-size: .78rem; padding: 0 3px; }
#lab-main-tabs > .tab-wrapper, #lab-main-tabs > .tab-wrapper > .tab-container {
  overflow: visible !important; height: auto !important; }
#lab-main-tabs > .tab-nav, #lab-main-tabs > [role="tablist"],
#lab-main-tabs > .tab-wrapper [role="tablist"] {
  gap: 6px !important; padding: 6px 8px !important; border-radius: 12px;
  background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary);
  margin-bottom: 10px !important; flex-wrap: wrap !important; align-items: center; }
#lab-main-tabs > .tab-nav > button, #lab-main-tabs > [role="tablist"] > button,
#lab-main-tabs > .tab-wrapper [role="tablist"] > button {
  font-size: .93rem !important; font-weight: 650 !important; padding: 7px 14px !important;
  margin: 1px 0 !important; line-height: 1.35 !important; border-radius: 9px !important;
  border: 1px solid transparent !important; transition: background .15s, color .15s, border-color .15s; }
#lab-main-tabs > .tab-nav > button.selected, #lab-main-tabs > [role="tablist"] > button[aria-selected="true"],
#lab-main-tabs > .tab-wrapper [role="tablist"] > button[aria-selected="true"] {
  background: var(--background-fill-primary) !important;
  border-color: color-mix(in srgb, var(--color-accent) 55%, var(--border-color-primary)) !important;
  color: var(--color-accent) !important; box-shadow: 0 1px 4px rgba(0, 0, 0, .08); }
.lab-sub-tabs > .tab-nav, .lab-sub-tabs > [role="tablist"],
.lab-sub-tabs > .tab-wrapper [role="tablist"] {
  gap: 4px !important; margin-bottom: 8px !important; flex-wrap: wrap !important; }
.lab-sub-tabs > .tab-nav > button, .lab-sub-tabs > [role="tablist"] > button,
.lab-sub-tabs > .tab-wrapper [role="tablist"] > button {
  font-size: .88rem !important; font-weight: 550 !important; padding: 6px 12px !important;
  border-radius: 8px !important; }
.block.lab-intro, div.lab-intro { padding: 8px 14px !important; border-radius: 10px;
  background: var(--background-fill-secondary) !important;
  border: 1px solid var(--border-color-primary) !important;
  border-left: 4px solid var(--color-accent) !important; margin-bottom: 8px !important; }
.lab-intro .lab-intro, .lab-intro > .prose, .lab-intro .md { padding: 0 !important; margin: 0 !important;
  border: none !important; background: transparent !important; box-shadow: none !important; }
.lab-intro p { margin: 0 !important; font-size: .88rem; line-height: 1.48; }
.lab-warn { padding: 8px 12px !important; border-radius: 9px; background: rgba(245, 158, 11, .09) !important;
  border: 1px solid rgba(245, 158, 11, .32) !important; margin-bottom: 8px !important; }
.lab-warn p { margin: 0 !important; font-size: .84rem; line-height: 1.45; }
.lab-card { border: 1px solid var(--border-color-primary) !important; border-radius: 12px !important;
  padding: 14px !important; background: var(--background-fill-secondary) !important; gap: 10px !important; }
.lab-toolbar { border: 1px solid var(--border-color-primary); border-radius: 11px; padding: 8px 12px;
  background: var(--background-fill-secondary); align-items: center; margin-bottom: 8px; }
.lab-step { margin: 6px 0 2px !important; }
.lab-step h3 { margin: 0 !important; font-size: 1rem !important; font-weight: 700 !important; }
.lab-primary button, button.lab-primary { min-height: 44px; font-weight: 700 !important; font-size: .96rem !important;
  border-radius: 10px !important; }
"""

# The timeline's editing in the page: drags and clicks on the blocks of director.timeline_html become one JSON command
# written into the hidden #desk-cmd textbox, whose change event runs desk_command (all edits stay in director.*).
# Zoom only changes the --pps CSS variable, so it needs no round trip and survives every re-render.
DESK_TIMELINE_JS = r"""
const S = window.__dk = window.__dk || { pps: null, tool: 'select', pick: null, media: null };
window.__dkRoot = element;
const send = (cmd) => {
  const box = document.querySelector('#desk-cmd textarea, #desk-cmd input');
  if (!box) return;
  cmd.n = Date.now() + Math.random();
  const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(box), 'value').set;
  setter.call(box, JSON.stringify(cmd));
  box.dispatchEvent(new Event('input', { bubbles: true }));
};
window.__dkSend = send;
const tl = () => element.querySelector('.dk-tl');
const pps = () => { const t = tl(); return t ? (S.pps || parseFloat(t.dataset.autoPps) || 40) : 40; };
const tip = (() => { let d = document.querySelector('.dk-tip');
  if (!d) { d = document.createElement('div'); d.className = 'dk-tip'; document.body.appendChild(d); } return d; })();
const showTip = (ev, text) => { tip.textContent = text; tip.style.display = 'block';
  tip.style.left = (ev.clientX + 14) + 'px'; tip.style.top = (ev.clientY - 30) + 'px'; };
const hideTip = () => { tip.style.display = 'none'; };
const apply = () => {
  const t = tl(); if (!t) return;
  t.style.setProperty('--pps', pps());
  t.style.setProperty('--ph', S.ph || 0);
  const tcEl = t.querySelector('.dk-tc'); if (tcEl && window.__dkTc) tcEl.textContent = window.__dkTc(S.ph || 0);
  t.classList.toggle('dk-razor', S.tool === 'razor');
  t.querySelectorAll('[data-dk^="tool-"]').forEach(b => b.classList.toggle('on', b.dataset.dk === 'tool-' + S.tool));
  const z = t.querySelector('.dk-zoom'); if (z) z.textContent = Math.round(pps()) + ' px／秒';
  if (S.pick) { const b = t.querySelector(`.dk-b[data-track="${S.pick.track}"][data-index="${S.pick.index}"]`);
    if (b) b.classList.add('dk-sel'); else S.pick = null; }
};
new MutationObserver(() => { if (!element.__dkBusy) { element.__dkBusy = true;
  requestAnimationFrame(() => { element.__dkBusy = false; apply(); }); } }).observe(element, { childList: true, subtree: true });
apply();
window.__dkApply = apply;
const v1Blocks = () => [...element.querySelectorAll('.dk-b.dk-v1')].sort((a, b) => a.dataset.index - b.dataset.index);
const slotAt = (x, skip) => { const list = v1Blocks().filter(b => b !== skip); let k = 0;
  for (const b of list) { const r = b.getBoundingClientRect(); if (x > r.left + r.width / 2) k++; } return [k, list]; };
const showSlot = (x, skip) => { const t = tl(); if (!t) return 0; const slot = t.querySelector('.dk-slot');
  const [k, list] = slotAt(x, skip); const lane = t.querySelector('.dk-main');
  let left = 0; if (list.length) { const ref = k < list.length ? list[k] : list[list.length - 1];
    const r = ref.getBoundingClientRect(); left = (k < list.length ? r.left : r.right) - lane.getBoundingClientRect().left; }
  slot.style.left = left + 'px'; slot.style.display = 'block'; return k; };
const hideSlot = () => { const s = element.querySelector('.dk-slot'); if (s) s.style.display = 'none'; };
const snapTargets = (skip) => {
  const pts = [0, S.ph || 0];
  element.querySelectorAll('.dk-b[data-track]').forEach(x => {
    if (x === skip) return;
    pts.push(+x.dataset.start, +x.dataset.end);
  });
  return pts;
};
const snapTime = (t, skip, p) => {
  const thresh = Math.min(0.25, 10 / Math.max(p, 10));
  let best = t, bestD = thresh, hit = null;
  for (const pt of snapTargets(skip)) {
    const d = Math.abs(t - pt);
    if (d < bestD) { bestD = d; best = pt; hit = pt; }
  }
  const elSnap = element.querySelector('.dk-snap');
  if (elSnap) {
    if (hit !== null) { elSnap.style.left = (74 + hit * p) + 'px'; elSnap.style.display = 'block'; }
    else elSnap.style.display = 'none';
  }
  return best;
};
const hideSnap = () => { const s = element.querySelector('.dk-snap'); if (s) s.style.display = 'none'; };
const selectedV1 = () => { const b = element.querySelector('.dk-b.dk-v1.dk-sel'); return b ? +b.dataset.index : null; };
const removeSelection = () => {
  if (S.pick) { send({ op: 'remove_block', track: S.pick.track, index: S.pick.index }); S.pick = null; return; }
  const i = selectedV1(); if (i !== null) send({ op: 'delete', index: i });
};
const splitAtPlayhead = () => {
  const t = S.ph || 0;
  const b = v1Blocks().find(x => t >= +x.dataset.start && t < +x.dataset.end)
    || element.querySelector('.dk-b.dk-v1.dk-sel');
  if (!b) return;
  send({ op: 'split', index: +b.dataset.index, at: t - +b.dataset.start });
};
const act = (what) => {
  if (what === 'tool-select' || what === 'tool-razor') S.tool = what.slice(5);
  else if (what === 'zoom-in') S.pps = Math.min(400, pps() * 1.5);
  else if (what === 'zoom-out') S.pps = Math.max(6, pps() / 1.5);
  else if (what === 'zoom-fit') S.pps = null;
  else if (what === 'undo' || what === 'redo') send({ op: what });
  else if (what === 'del') removeSelection();
  else if (what === 'dup') { const i = selectedV1(); if (i !== null) send({ op: 'dup', index: i }); }
  else if (what === 'split-ph') splitAtPlayhead();
  else if (window.__dkT && window.__dkT[what]) window.__dkT[what]();
  apply();
};
window.__dkAct = act;
element.addEventListener('click', (e) => {
  const tool = e.target.closest('[data-dk]'); if (tool) { act(tool.dataset.dk); return; }
  const x = e.target.closest('.dk-x'); if (!x) return;
  const b = x.closest('.dk-b'); e.stopPropagation();
  if (b.dataset.track === 'V1') send({ op: 'delete', index: +b.dataset.index });
  else { S.pick = null; send({ op: 'remove_block', track: b.dataset.track, index: +b.dataset.index }); }
});
element.addEventListener('pointerdown', (e) => {
  if (e.button !== 0 || e.target.closest('.dk-x, [data-dk]')) return;
  const ruler = e.target.closest('.dk-ruler');
  if (ruler) {
    e.preventDefault(); ruler.setPointerCapture(e.pointerId);
    const at = (ev) => (ev.clientX - ruler.getBoundingClientRect().left) / pps();
    const mv = (ev) => { if (window.__dkT) window.__dkT.scrub(at(ev)); };
    const done = (ev) => {
      ruler.removeEventListener('pointermove', mv); ruler.removeEventListener('pointerup', done);
      ruler.removeEventListener('pointercancel', done);
      if (window.__dkT) window.__dkT.seekGlobal(at(ev));
    };
    ruler.addEventListener('pointermove', mv); ruler.addEventListener('pointerup', done);
    ruler.addEventListener('pointercancel', done); mv(e); return;
  }
  const b = e.target.closest('.dk-b[data-track]'); if (!b) return;
  e.preventDefault();
  const track = b.dataset.track, index = +b.dataset.index, start = +b.dataset.start, end = +b.dataset.end;
  const p = pps(), h = e.target.closest('.dk-h');
  const mode = h ? (h.classList.contains('dk-in') ? 'in' : 'out') : 'move';
  if (S.tool === 'razor' && track === 'V1') {
    send({ op: 'split', index, at: (e.clientX - b.getBoundingClientRect().left) / p }); return; }
  const x0 = e.clientX, left0 = start * p, w0 = (end - start) * p; let dx = 0, moved = false;
  b.setPointerCapture(e.pointerId);
  const move = (ev) => {
    dx = ev.clientX - x0; if (!moved && Math.abs(dx) < 4) return; moved = true;
    const ds = dx / p;
    if (mode === 'move') { b.style.transform = `translateX(${dx}px)`; b.classList.add('dk-drag');
      if (track === 'V1') { showSlot(ev.clientX, b); showTip(ev, '放開＝移到這裡'); }
      else { const sn = snapTime(Math.max(0, start + ds), b, p); showTip(ev, `開始 ${sn.toFixed(1)} 秒`); } }
    else if (mode === 'out') {
      const sn = track !== 'V1' ? snapTime(end + ds, b, p) : end + ds;
      b.style.width = Math.max(6, (sn - start) * p - 2) + 'px';
      showTip(ev, `長度 ${Math.max(0, sn - start).toFixed(1)} 秒`); }
    else {
      const sn = track !== 'V1' ? snapTime(start + ds, b, p) : start + ds;
      b.style.left = (sn * p) + 'px'; b.style.width = Math.max(6, (end - sn) * p - 2) + 'px';
      showTip(ev, `長度 ${Math.max(0, end - sn).toFixed(1)} 秒`); }
  };
  const up = (ev) => {
    b.removeEventListener('pointermove', move); b.removeEventListener('pointerup', up);
    b.removeEventListener('pointercancel', up); hideTip(); hideSlot(); hideSnap();
    dx = ev.clientX - x0; if (Math.abs(dx) >= 4) moved = true;  // a quick flick may send no pointermove at all
    if (!moved) {
      element.querySelectorAll('.dk-b.dk-sel').forEach(x => { if (x.dataset.track !== 'V1') x.classList.remove('dk-sel'); });
      if (track === 'V1') { S.pick = null;
        const tt = start + (ev.clientX - b.getBoundingClientRect().left) / p;
        if (window.__dkT) window.__dkT.seekGlobal(tt, index); else send({ op: 'select', index }); }
      else { S.pick = { track, index }; b.classList.add('dk-sel'); }
      return;
    }
    const ds = dx / p;
    if (track === 'V1') {
      if (mode === 'move') { const [k] = slotAt(ev.clientX, b); if (k !== index) send({ op: 'move', index, to: k });
        else { b.style.transform = ''; b.classList.remove('dk-drag'); } }
      else send({ op: 'trim', index, edge: mode, delta: ds });
    } else {
      let s = start, en = end;
      if (mode === 'move') {
        const len = end - start;
        s = snapTime(start + ds, b, p);
        en = s + len;
      } else if (mode === 'in') s = snapTime(start + ds, b, p);
      else en = snapTime(end + ds, b, p);
      hideSnap();
      S.pick = { track, index }; send({ op: 'span', track, index, start: s, end: en });
    }
  };
  b.addEventListener('pointermove', move); b.addEventListener('pointerup', up); b.addEventListener('pointercancel', up);
});
element.addEventListener('pointermove', (e) => {
  if (S.tool !== 'razor' || e.buttons) return;
  const b = e.target.closest('.dk-b.dk-v1');
  if (!b) { hideSlot(); hideTip(); return; }
  const t = tl(), slot = t.querySelector('.dk-slot'), lane = t.querySelector('.dk-main');
  slot.style.left = (e.clientX - lane.getBoundingClientRect().left) + 'px'; slot.style.display = 'block';
  showTip(e, `在 ${((e.clientX - b.getBoundingClientRect().left) / pps()).toFixed(1)} 秒處切開`);
});
element.addEventListener('pointerleave', () => { if (S.tool === 'razor') { hideSlot(); hideTip(); } });
element.addEventListener('dragover', (e) => { if (S.media === null) return; e.preventDefault();
  e.dataTransfer.dropEffect = 'copy'; tl()?.classList.add('dk-drop-on'); showSlot(e.clientX, null); });
element.addEventListener('dragleave', (e) => { if (!element.contains(e.relatedTarget)) {
  tl()?.classList.remove('dk-drop-on'); hideSlot(); } });
element.addEventListener('wheel', (e) => {
  if (!e.ctrlKey && !e.metaKey) return;
  if (!e.target.closest('.dk-scroll')) return;
  e.preventDefault();
  S.pps = Math.max(6, Math.min(400, pps() * (e.deltaY < 0 ? 1.18 : 1 / 1.18)));
  apply();
}, { passive: false });
element.addEventListener('drop', (e) => { if (S.media === null) return; e.preventDefault();
  const [k] = slotAt(e.clientX, null); tl()?.classList.remove('dk-drop-on'); hideSlot();
  send({ op: 'add', media: S.media, to: k }); S.media = null; });
if (!window.__dkGlobal) {
  window.__dkGlobal = true;
  document.addEventListener('pointerover', (e) => {  // let the media bin's thumbnails be dragged onto the timeline
    const item = e.target.closest && e.target.closest('.desk-library .thumbnail-item');
    if (item && !item.draggable) { item.draggable = true; item.querySelectorAll('img').forEach(i => i.draggable = false); }
  });
  document.addEventListener('dragstart', (e) => {
    const item = e.target.closest && e.target.closest('.desk-library .thumbnail-item');
    if (!item) return;
    const all = [...item.closest('.desk-library').querySelectorAll('.thumbnail-item')];
    window.__dk.media = all.indexOf(item);
    e.dataTransfer.setData('text/plain', 'desk-media'); e.dataTransfer.effectAllowed = 'copy';
  });
  document.addEventListener('dragend', () => { window.__dk.media = null; });
  document.addEventListener('keydown', (e) => {
    const root = window.__dkRoot; if (!root || !root.offsetParent) return;  // only while the desk is on screen
    if (e.target.closest && e.target.closest('input, textarea, select, [contenteditable="true"]')) return;
    const ctrl = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
    let what = null;
    if (ctrl && k === 'z') what = e.shiftKey ? 'redo' : 'undo';
    else if (ctrl && k === 'y') what = 'redo';
    else if (ctrl && k === 'd') what = 'dup';
    else if (ctrl) return;
    else if (k === 'delete' || k === 'backspace') what = 'del';
    else if (k === 'c') what = 'tool-razor';
    else if (k === ' ' && e.target.tagName !== 'VIDEO') what = 'play';
    else if (k === 'arrowleft') what = 'prev';
    else if (k === 'arrowright') what = 'next';
    else if (k === 'home') what = 'start';
    else if (k === 'end') what = 'end';
    else if (k === 's') what = 'split-ph';
    else if (k === 'v') what = 'tool-select';
    else if (k === '+' || k === '=') what = 'zoom-in';
    else if (k === '-') what = 'zoom-out';
    else if (k === 'escape') { window.__dk.tool = 'select'; window.__dk.pick = null; what = 'tool-select'; }
    if (what) { e.preventDefault(); window.__dkAct(what); }
  });
}
"""

# Enter sends and Ctrl+Enter (or Shift+Enter) inserts a line break in the Qwen chat box, like the chat apps people know
# (Gradio's own multi-line box does the opposite). Pressing Enter to confirm a Chinese input-method candidate must not
# send, so key events of a composition are left alone.
QWEN_FLOAT_JS = r"""
if (!window.__qwenFloat) {
  window.__qwenFloat = true;
  const applySidebar = () => {
    const box = document.querySelector('#qwen-float');
    if (!box) return;
    let collapsed = false;
    try { collapsed = localStorage.getItem('qwenHistCollapsed') === '1'; } catch (_) {}
    box.classList.toggle('hist-collapsed', collapsed);
  };
  applySidebar();
  setTimeout(applySidebar, 150);
  const sendHistCmd = (cmd) => {
    const tb = document.querySelector('#qwen-hist-cmd textarea, #qwen-hist-cmd input');
    if (!tb) return;
    cmd.n = Date.now() + Math.random();
    const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(tb), 'value').set;
    setter.call(tb, JSON.stringify(cmd));
    tb.dispatchEvent(new Event('input', { bubbles: true }));
  };
  document.addEventListener('click', (e) => {
    const toggleHit = e.target.closest && e.target.closest('#qwen-toggle, #qwen-close, #qwen-hist-toggle');
    if (toggleHit) {
      const box = document.querySelector('#qwen-float');
      if (!box) return;
      if (toggleHit.id === 'qwen-close') {
        box.classList.remove('open');
      } else if (toggleHit.id === 'qwen-hist-toggle') {
        const next = !box.classList.contains('hist-collapsed');
        box.classList.toggle('hist-collapsed', next);
        try { localStorage.setItem('qwenHistCollapsed', next ? '1' : '0'); } catch (_) {}
      } else {
        box.classList.toggle('open');
        applySidebar();
      }
      return;
    }
    const delBtn = e.target.closest && e.target.closest('#qwen-hist-html .qh-del');
    if (delBtn) {
      e.preventDefault();
      e.stopPropagation();
      const cid = delBtn.getAttribute('data-del');
      if (cid && window.confirm('確定要刪除這段對話紀錄嗎？（已存的附圖不會刪除）')) {
        sendHistCmd({ op: 'delete', id: cid });
      }
      return;
    }
    const newBtn = e.target.closest && e.target.closest('#qwen-hist-html .qh-new');
    if (newBtn) {
      sendHistCmd({ op: 'new' });
      return;
    }
    const tabBtn = e.target.closest && e.target.closest('#qwen-hist-html .qh-tab');
    if (tabBtn) {
      const filt = tabBtn.getAttribute('data-filter');
      if (filt) sendHistCmd({ op: 'filter', value: filt });
      return;
    }
    const row = e.target.closest && e.target.closest('#qwen-hist-html .qh-item');
    if (row) {
      const cid = row.getAttribute('data-id');
      if (cid) sendHistCmd({ op: 'open', id: cid });
    }
  });
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    const row = e.target.closest && e.target.closest('#qwen-hist-html .qh-item');
    if (!row || (e.target.closest && e.target.closest('.qh-del'))) return;
    e.preventDefault();
    const cid = row.getAttribute('data-id');
    if (cid) sendHistCmd({ op: 'open', id: cid });
  });
}
"""

CHAT_KEYS_JS = r"""
if (!window.__pzChatKeys) {
  window.__pzChatKeys = true;
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' || !e.target.closest) return;
    const pairs = [['#pz-chat-msg', '#pz-chat-send'], ['#desk-chat-msg', '#desk-chat-send']];
    const pair = pairs.find(p => e.target.closest(p[0] + ' textarea, ' + p[0] + ' input'));
    const box = pair ? e.target.closest(pair[0] + ' textarea, ' + pair[0] + ' input') : null;
    if (!box || e.isComposing || e.keyCode === 229) return;
    e.preventDefault(); e.stopImmediatePropagation();
    if (e.ctrlKey || e.shiftKey || e.metaKey || e.altKey) {
      box.setRangeText('\n', box.selectionStart, box.selectionEnd, 'end');
      box.dispatchEvent(new Event('input', { bubbles: true }));
    } else if (box.value.trim()) {
      const btn = document.querySelector(pair[1]);
      if (btn && !btn.disabled) btn.click();
    }
  }, true);
}
"""

# The desk's stage in the page: the shot list (left), the transport bar under the monitor and the playhead of the
# timeline. All of it is derived from the timeline's own markup (director.timeline_html puts data-* on every clip), so no
# server round trip is needed to follow playback; edits go back through the same #desk-cmd command box.
DESK_STAGE_JS = r"""
const S = window.__dk = window.__dk || { pps: null, tool: 'select', pick: null, media: null };
const FPS = 24;
const pad = (n) => String(Math.floor(n)).padStart(2, '0');
const tc = (t) => { t = Math.max(0, t || 0); const f = Math.floor((t % 1) * FPS + 1e-3); const s = Math.floor(t);
  return pad(s / 3600) + ':' + pad((s % 3600) / 60) + ':' + pad(s % 60) + ':' + pad(f); };
window.__dkTc = tc;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const tlRoot = () => (window.__dkRoot ? window.__dkRoot.querySelector('.dk-tl') : null);
const video = () => document.querySelector('#dk-source video');
const blocks = () => { const t = tlRoot();
  return t ? [...t.querySelectorAll('.dk-b.dk-v1')].sort((a, b) => a.dataset.index - b.dataset.index) : []; };
const info = (b) => ({ index: +b.dataset.index, start: +b.dataset.start, end: +b.dataset.end, kind: b.dataset.kind,
  tin: +b.dataset.trimIn, tout: +b.dataset.trimOut, name: b.dataset.name, secs: +b.dataset.secs,
  trans: b.dataset.trans, thumb: b.dataset.thumb, sel: b.classList.contains('dk-sel'),
  speed: parseFloat(b.dataset.speed || '1') || 1, hflip: b.dataset.hflip === '1',
  mute: b.dataset.mute === '1', color: b.dataset.color || '無', cssFilter: b.dataset.cssFilter || '' });
const sel = () => { const b = blocks().find(x => x.classList.contains('dk-sel')); return b ? info(b) : null; };
const send = (cmd) => { if (window.__dkSend) window.__dkSend(cmd); };
const tabButton = (label) => [...document.querySelectorAll('button[role=tab]')].find(x => x.textContent.trim() === label);
const showTab = (label) => { const b = tabButton(label); if (b && b.getAttribute('aria-selected') !== 'true') b.click(); };
const srcMatches = (v, c) => { try { return decodeURIComponent(v.currentSrc || '').indexOf(c.name) >= 0; }
  catch (e) { return false; } };
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text; return n; };
const refresh = () => { if (window.__dkApply) window.__dkApply(); paintTransport(); };

function paintTransport() {
  const box = document.querySelector('#dk-transport .dkt'); if (!box) return;
  const c = sel(), v = video();
  box.querySelector('.dkt-name').textContent = c ? ('來源 · ' + c.name) : '來源 · （點時間軸或鏡頭清單選一個片段）';
  box.querySelector('[data-t="play"]').textContent = v && !v.paused ? '⏸' : '▶';
  box.querySelector('[data-t="loop"]').classList.toggle('on', !!S.loop);
  const sz = box.querySelector('[data-t="safe"]'); if (sz) sz.classList.toggle('on', !!S.safeZone);
  const dur = v && isFinite(v.duration) ? v.duration : 0;
  const spdBadge = (c && Math.abs(c.speed - 1) > 0.01) ? ` · ${c.speed}×` : '';
  box.querySelector('.dkt-time').textContent = tc(v ? v.currentTime : 0) + ' / ' + tc(dur) + spdBadge;
  box.querySelector('.dkt-in').textContent = tc(c && c.kind === 'video' ? c.tin : 0);
  box.querySelector('.dkt-out').textContent = tc(c && c.kind === 'video' ? c.tout : dur);
  if (v) {
    v.style.filter = (c && c.cssFilter) ? c.cssFilter : '';
    v.style.transform = (c && c.hflip) ? 'scaleX(-1)' : '';
    if (c && c.kind === 'video') {
      if (Math.abs(v.playbackRate - c.speed) > 0.01) v.playbackRate = c.speed;
      v.muted = !!c.mute;
    }
  }
  const srcHost = document.querySelector('#dk-source');
  if (srcHost) {
    let ov = srcHost.querySelector('.dk-safe-zone');
    if (!ov) { srcHost.style.position = 'relative'; ov = el('div', 'dk-safe-zone'); srcHost.appendChild(ov); }
    ov.classList.toggle('on', !!S.safeZone);
  }
}
function ensureTransport() {
  const host = document.querySelector('#dk-transport'); if (!host || host.querySelector('.dkt')) return;
  host.innerHTML = '<div class="dkt"><div class="dkt-title"><span class="dkt-name"></span></div><div class="dkt-bar">'
    + '<button data-t="start" title="跳到片段開頭（Home）">⏮</button>'
    + '<button data-t="prev" title="上一格（←）">◀|</button>'
    + '<button data-t="play" class="dkt-play" title="播放／暫停（空白鍵）">▶</button>'
    + '<button data-t="next" title="下一格（→）">|▶</button>'
    + '<button data-t="end" title="跳到片段結尾（End）">⏭</button>'
    + '<span class="dkt-time"></span><span class="dkt-spacer"></span>'
    + '<span class="dkt-io">入 <b class="dkt-in"></b> 出 <b class="dkt-out"></b></span>'
    + '<button data-t="safe" title="顯示／隱藏 9:16 社群平台安全區導引">⊞</button>'
    + '<button data-t="snap" title="擷取目前畫面為 PNG 圖片（Export Frame）">📸</button>'
    + '<button data-t="loop" title="循環播放這個片段">🔁</button></div></div>';
  if (!host.__dkClick) { host.__dkClick = true;
    host.addEventListener('click', (e) => { const b = e.target.closest('[data-t]');
      if (b && T[b.dataset.t]) T[b.dataset.t](); }); }
}
function step(d) { const v = video(), c = sel(); if (!v) return; v.pause();
  const lo = c && c.kind === 'video' ? c.tin : 0, hi = c && c.kind === 'video' ? c.tout : (v.duration || 0);
  v.currentTime = clamp(v.currentTime + d, lo, Math.max(lo, hi - 0.001)); }
const T = {
  play() { const v = video(), c = sel(); if (!v) return; if (!v.paused) { v.pause(); return; }
    if (c && c.kind === 'video' && (v.currentTime < c.tin - 0.05 || v.currentTime >= c.tout - 0.05)) v.currentTime = c.tin;
    v.play(); },
  prev() { step(-1 / FPS); },
  next() { step(1 / FPS); },
  start() { const v = video(), c = sel(); if (v) v.currentTime = c && c.kind === 'video' ? c.tin : 0; },
  end() { const v = video(), c = sel();
    if (v) v.currentTime = Math.max(0, (c && c.kind === 'video' ? c.tout : (v.duration || 0)) - 1 / FPS); },
  loop() { S.loop = !S.loop; paintTransport(); },
  safe() { S.safeZone = !S.safeZone; paintTransport(); },
  snap() {
    const v = video(); if (!v || !v.videoWidth) return;
    const cv = document.createElement('canvas'); cv.width = v.videoWidth; cv.height = v.videoHeight;
    const ctx = cv.getContext('2d'); const c = sel();
    if (c && c.cssFilter) ctx.filter = c.cssFilter;
    if (c && c.hflip) { ctx.translate(cv.width, 0); ctx.scale(-1, 1); }
    ctx.drawImage(v, 0, 0, cv.width, cv.height);
    const a = document.createElement('a'); a.href = cv.toDataURL('image/png');
    a.download = `frame_${(c ? c.name : 'clip').replace(/\.[^.]+$/, '')}_${v.currentTime.toFixed(2)}s.png`;
    a.click();
  },
  scrub(t) { const total = +(tlRoot() ? tlRoot().dataset.total : 0); t = clamp(t, 0, total || t); S.ph = t;
    const c = sel(), v = video();
    if (c && c.kind === 'video' && v && t >= c.start && t < c.end && srcMatches(v, c)) {
      v.currentTime = c.tin + (t - c.start) * c.speed;
    }
    refresh(); },
  seekGlobal(t, forceIndex) { const total = +(tlRoot() ? tlRoot().dataset.total : 0); t = clamp(t, 0, total || t);
    const all = blocks().map(info);
    const hit = (forceIndex !== undefined ? all.find(c => c.index === forceIndex)
      : all.find(c => t >= c.start && t < c.end)) || null;
    if (hit) t = clamp(t, hit.start, Math.max(hit.start, hit.end - 0.001));
    S.ph = t;
    const c = sel(), v = video();
    if (hit && c && hit.index === c.index) {
      if (v && hit.kind === 'video' && srcMatches(v, hit)) v.currentTime = hit.tin + (t - hit.start) * hit.speed;
    } else if (hit) { S.pendingT = t; S.pendingIdx = hit.index; S.pendingAt = Date.now(); showTab('來源');
      send({ op: 'select', index: hit.index }); }
    refresh(); },
};
window.__dkT = T;

function onTime() {
  const v = video(), c = sel();
  if (!v || !c || c.kind !== 'video' || !srcMatches(v, c)) { paintTransport(); return; }
  if (!v.paused && v.currentTime >= c.tout - 0.02) {
    if (S.loop) v.currentTime = c.tin; else { v.pause(); v.currentTime = Math.max(c.tin, c.tout - 1 / FPS); } }
  S.ph = c.start + clamp((v.currentTime - c.tin) / c.speed, 0, c.end - c.start);
  const sc = window.__dkRoot ? window.__dkRoot.querySelector('.dk-scroll') : null, t = tlRoot();
  if (sc && t && !v.paused) { const x = 74 + parseFloat(t.style.getPropertyValue('--pps') || 40) * S.ph;
    if (x < sc.scrollLeft + 80 || x > sc.scrollLeft + sc.clientWidth - 40) sc.scrollLeft = Math.max(0, x - 120); }
  refresh();
}
function playLoop() { const v = video(); if (!v || v.paused) { S.raf = false; return; } onTime(); requestAnimationFrame(playLoop); }
function settle() {
  const c = sel(), v = video();
  const waiting = S.pendingT !== null && S.pendingT !== undefined;
  if (waiting && Date.now() - S.pendingAt > 6000) { S.pendingT = null; }  // the selection never came: forget it
  if (!c) return;
  // a position asked for a clip that is not selected yet must not be applied to the clip that still is
  const mine = waiting && S.pendingT !== null && c.index === S.pendingIdx;
  if (c.kind !== 'video') { if (mine) S.pendingT = null; return; }
  if (!v || v.readyState < 1 || !srcMatches(v, c)) return;
  const key = [c.index, c.tin, c.tout, c.name].join('|');
  if (mine) {
    v.currentTime = c.tin + clamp((S.pendingT - c.start) * c.speed, 0, c.tout - c.tin); S.pendingT = null; S.selKey = key;
  } else if (key !== S.selKey && !(waiting && S.pendingT !== null)) { S.selKey = key; v.currentTime = c.tin; }
}
function bindVideo() {
  const v = video(); if (!v || v.__dkBound) return; v.__dkBound = true;
  ['timeupdate', 'seeked'].forEach(ev => v.addEventListener(ev, onTime));
  v.addEventListener('loadedmetadata', settle);
  v.addEventListener('play', () => { const c = sel();
    if (c && c.kind === 'video' && (v.currentTime < c.tin - 0.05 || v.currentTime >= c.tout - 0.05)) v.currentTime = c.tin;
    if (!S.raf) { S.raf = true; playLoop(); } paintTransport(); });
  v.addEventListener('pause', paintTransport);
}
function ensureShots() {
  const box = document.querySelector('#dk-shots'); if (!box) return;
  const list = blocks().map(info);
  const sig = JSON.stringify(list.map(c => [c.index, c.name, c.secs, c.trans, c.thumb, c.sel, c.tin, c.tout]));
  if (box.__sig === sig && box.firstChild) return; box.__sig = sig;
  box.textContent = '';
  const head = el('div', 'dks-head'); head.appendChild(el('b', '', '鏡頭'));
  head.appendChild(el('span', '', list.length + ' 個'));
  const add = el('button', '', '＋ 新增鏡頭'); add.dataset.s = 'add'; add.title = '到「素材」點縮圖加入'; head.appendChild(add);
  box.appendChild(head);
  if (!list.length) { box.appendChild(el('div', 'dks-empty', '還沒有鏡頭：到「素材」點縮圖，或把縮圖拖進下面的時間軸。')); return; }
  const wrap = el('div', 'dks-list');
  list.forEach((c) => {
    const row = el('div', 'dks-row' + (c.sel ? ' sel' : '')); row.dataset.i = c.index; row.draggable = true;
    const img = el('img'); if (c.thumb) img.src = c.thumb; img.draggable = false; row.appendChild(img);
    const meta = el('div', 'dks-meta');
    meta.appendChild(el('b', '', String(c.index + 1).padStart(2, '0') + '  ' + c.name));
    meta.appendChild(el('span', '', c.secs.toFixed(1) + ' 秒 · ' + (c.kind === 'image' ? '圖片' : '影片') + ' · ' + c.trans));
    row.appendChild(meta);
    const x = el('button', 'dks-x', '✕'); x.dataset.s = 'del'; x.title = '刪除這個鏡頭'; row.appendChild(x);
    wrap.appendChild(row);
  });
  box.appendChild(wrap);
  if (!box.__dkClick) { box.__dkClick = true;
    box.addEventListener('click', (e) => {
      const b = e.target.closest('[data-s]'); const row = e.target.closest('.dks-row');
      if (b && b.dataset.s === 'add') { showTab('素材'); return; }
      if (b && b.dataset.s === 'del' && row) { send({ op: 'delete', index: +row.dataset.i }); return; }
      if (row) { const c = blocks().map(info).find(x => x.index === +row.dataset.i); if (c) T.seekGlobal(c.start, c.index); }
    });
    box.addEventListener('dragstart', (e) => { const row = e.target.closest('.dks-row'); if (!row) return;
      S.shotDrag = +row.dataset.i; e.dataTransfer.setData('text/plain', 'desk-shot'); e.dataTransfer.effectAllowed = 'move'; });
    box.addEventListener('dragover', (e) => { const row = e.target.closest('.dks-row');
      if (S.shotDrag === undefined || S.shotDrag === null || !row) return; e.preventDefault();
      box.querySelectorAll('.dks-row.over').forEach(x => x.classList.remove('over')); row.classList.add('over'); });
    box.addEventListener('drop', (e) => { const row = e.target.closest('.dks-row');
      if (S.shotDrag === undefined || S.shotDrag === null || !row) return; e.preventDefault();
      const from = S.shotDrag, to = +row.dataset.i; S.shotDrag = null;
      if (from !== to) send({ op: 'move', index: from, to }); });
    box.addEventListener('dragend', () => { S.shotDrag = null;
      box.querySelectorAll('.dks-row.over').forEach(x => x.classList.remove('over')); });
  }
}
function tick() { ensureTransport(); bindVideo(); ensureShots(); settle(); paintTransport(); }
if (!S.stageOn) { S.stageOn = true; S.ph = S.ph || 0; S.pendingT = null; S.selKey = null; setInterval(tick, 200); }
"""

_CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
DESK_EMPTY_TRACKS = {"texts": [], "overlays": [], "sfx": []}


def _number(n):
    return _CIRCLED[n - 1] if 1 <= n <= len(_CIRCLED) else f"#{n}"


def _file_url(path):
    return "/gradio_api/file=" + os.path.abspath(path).replace(os.sep, "/")


def _media_index():
    import director

    return {r["path"]: r for r in director.list_media()}


DESK_PAGE_SIZES = [10, 20, 30, 50, 100]
# Which page of the media bin is shown. One GUI, one person: a module-level view is enough, and it keeps the many places
# that refresh the bin (after a clip is made, an import, a changed output folder) working without a new argument.
_DESK_VIEW = {"page": 1, "size": 10, "total": 0, "pages": 1}


def desk_library():
    """One page of the media bin: generated clips and imported videos/images, newest first. Only that page's lengths
    and thumbnails are made, so a bin with hundreds of clips opens as fast as one with ten."""
    import director

    rows = director.list_media(measure=False)
    shown, total, pages, page = gallery_log.paginate(rows, _DESK_VIEW["page"], _DESK_VIEW["size"])
    _DESK_VIEW.update(page=page, total=total, pages=pages)
    director.fill_seconds(shown)
    items, paths = [], []
    for r in shown:
        picture = r["path"] if r["kind"] == "image" else (director.thumbnail(r["path"]) or r["path"])
        seconds = f"{r['seconds']:.1f}s" if r["seconds"] else ("圖片" if r["kind"] == "image" else "影片")
        short = r["name"].removeprefix("h3_local_").rsplit(".", 1)[0]
        items.append((picture, f"{'📥 ' if r['source'] == '匯入' else ''}{seconds}｜{r['line'] or short}"))
        paths.append(r["path"])
    return items, paths


def _overlay_choices():
    import director

    stills = sorted(glob.glob(os.path.join(od.stills_dir(), "*.png")), key=os.path.getmtime, reverse=True)
    imports = [r["path"] for r in director.list_media() if r["kind"] == "image" and r["source"] == "匯入"]
    return [(os.path.basename(p), p) for p in imports + stills]


def _audio_choices():
    import director

    return [(os.path.basename(p), p) for p in director.list_audio()]


def _desk_gallery_update(items):
    size = max(1, min(int(_DESK_VIEW["size"]), gallery_log.MAX_PAGE_SIZE))
    label = f"素材庫｜共 {_DESK_VIEW['total']} 個｜第 {_DESK_VIEW['page']} / {_DESK_VIEW['pages']} 頁（每頁 {size} 個）"
    return gr.update(value=items, selected_index=None, label=label)


def desk_library_refresh():
    items, paths = desk_library()
    return (_desk_gallery_update(items), paths, gr.update(choices=_overlay_choices()),
            gr.update(choices=_audio_choices()))  # fmt: skip


def _desk_page(page=None, size=None):
    """Show another page (or page size) of the media bin; the overlay and sound pickers do not change."""
    if size is not None:
        _DESK_VIEW["size"] = int(size)
    if page is not None:
        _DESK_VIEW["page"] = int(page)
    items, paths = desk_library()
    return _desk_gallery_update(items), paths, gr.update(), gr.update(), _DESK_VIEW["page"]


def desk_page_size(size):
    return _desk_page(page=1, size=size)


def desk_page_first():
    return _desk_page(page=1)


def desk_page_prev():
    return _desk_page(page=_DESK_VIEW["page"] - 1)


def desk_page_next():
    return _desk_page(page=_DESK_VIEW["page"] + 1)


def desk_page_last():
    return _desk_page(page=10**9)  # clamped to the last page


def desk_page_goto(page):
    return _desk_page(page=page or 1)


def _import(paths):
    import director

    report = director.import_media(paths)
    _DESK_VIEW["page"] = 1  # newest first: what was just imported is on the first page
    items, media = desk_library()
    names = "、".join(os.path.basename(p) for p in report["imported"])
    note = f"✔ 匯入 {len(report['imported'])} 個：{names}"
    if report["skipped"]:
        note += f"\n\n略過（格式不支援）：{'、'.join(report['skipped'])}"
    return (_desk_gallery_update(items), media, gr.update(choices=_overlay_choices()),
            gr.update(choices=_audio_choices()), note)  # fmt: skip


@_show_usage_errors
def desk_upload(files):
    if not files:
        return gr.update(), gr.update(), gr.update(), gr.update(), ""
    return _import([f if isinstance(f, str) else getattr(f, "name", str(f)) for f in files])


@_show_usage_errors
def desk_import_path(path):
    if not (path or "").strip():
        raise gr.Error("請貼上檔案或資料夾的路徑")
    return _import([p for p in str(path).replace("\n", ";").split(";") if p.strip()])


def _allow_output_dir(path):
    """Gradio only serves files from allowed folders, and the output folder can change while the GUI runs, so the
    new folder is added to the live list (Blocks.allowed_paths is read on every file request)."""
    full = os.path.abspath(path)
    if full not in demo.allowed_paths:
        demo.allowed_paths.append(full)


def _output_dir_note(prefix=""):
    where = "預設位置" if od.is_default() else f"自訂位置，預設是 `{od.DEFAULT_DIR}`"
    return (f"{prefix}目前：`{od.current()}`（{where}）\n\n圖片在 `stills/`、影片在資料夾本身、匯入在 `imports/`、"
            "縮圖在 `thumbs/`、成片在 `cuts/`。換位置不會搬舊檔案，素材庫只列目前這個資料夾裡的。"
            "**每次重啟 GUI 都會先回到預設位置**（避免一開就去讀休眠的外接硬碟），要用別的資料夾請開啟後再套用。")  # fmt: skip


def _output_dir_view(note):
    _DESK_VIEW["page"] = 1  # another folder: start at its first page
    gallery, media, overlay, sfx = desk_library_refresh()
    return (od.current(), note, gallery, media, overlay, sfx, f"匯入的檔案會複製到 `{od.imports_dir()}`")


def output_dir_show():
    """Page load: only the setting (a small file next to the code). The drive itself is not touched here, so a
    spun-down external disk is not woken by every F5; the desk lists it when its tab is opened."""
    _allow_output_dir(od.current())
    return od.current(), _output_dir_note()


@_show_usage_errors
def output_dir_apply(path):
    _allow_output_dir(od.set_dir(path))
    return _output_dir_view(_output_dir_note("✔ 已套用。"))


@_show_usage_errors
def output_dir_reset():
    _allow_output_dir(od.reset())
    return _output_dir_view(_output_dir_note("✔ 已恢復預設。"))


@_show_usage_errors
def output_dir_open():
    folder = od.current()
    os.makedirs(folder, exist_ok=True)
    if not hasattr(os, "startfile"):
        raise gr.Error(f"這個系統不能從網頁開檔案總管，請自己開啟：{folder}")
    os.startfile(folder)
    return _output_dir_note("📂 已用檔案總管開啟。")


# --- 📈 run metrics: the line chart of a picture / video run (training/run_metrics.py) ------------------


def _metrics_files():
    folders = {od.clips_dir(), od.stills_dir()}
    found = [f for d in folders for f in glob.glob(os.path.join(d, "*.metrics.json"))]
    return sorted(found, key=os.path.getmtime, reverse=True)


def _metrics_choices():
    out = []
    for path in _metrics_files():
        stamp = datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%m-%d %H:%M")
        out.append((f"{stamp}｜{os.path.basename(path).removesuffix('.metrics.json')}", path))
    return out


def _metrics_view(path):
    import run_metrics

    empty = "<div style='padding:14px;opacity:.7'>還沒有紀錄：生一張圖或一支影片，跑完這裡就會出現折線圖</div>"
    if not path or not os.path.isfile(path):
        return empty, "圖片與影片生成時每 5 秒記錄一次 GPU 溫度／使用率／功率、顯存、RAM、分頁檔、ComfyUI 記憶體。"
    label, rows = run_metrics.load(path)
    key, notes = run_metrics.summarize(rows)
    if not key:
        return empty, f"**{label}**：這份紀錄沒有取樣資料"
    head = f"**{label}**｜{key['seconds']:.0f} 秒｜{key['samples']} 筆取樣"
    return run_metrics.chart_svg(rows), head + "\n\n" + "\n".join(f"- {n}" for n in notes)


def metrics_refresh():
    choices = _metrics_choices()
    value = choices[0][1] if choices else None
    chart, notes = _metrics_view(value)
    return gr.update(choices=choices, value=value), chart, notes


def metrics_show(path):
    return _metrics_view(path)


def _has_card(text1, text2, seconds):
    return float(seconds or 0) > 0 and bool((text1 or "").strip() or (text2 or "").strip())


def _desk_waveforms(timeline, tracks, music):
    """Collect cached waveform peaks (fast once computed) for A1/A2/A3 blocks."""
    waveforms = {}
    for item in timeline or []:
        p = item.get("path")
        if p and item.get("kind") == "video" and p not in waveforms:
            waveforms[p] = _director_pro.audio_waveform_peaks(p, bars=48)
    for sfx in (tracks or DESK_EMPTY_TRACKS).get("sfx", []):
        p = sfx.get("path")
        if p and p not in waveforms:
            waveforms[p] = _director_pro.audio_waveform_peaks(p, bars=32)
    if music and os.path.isfile(music):
        waveforms[os.path.basename(music)] = _director_pro.audio_waveform_peaks(music, bars=96)
    return waveforms


def _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, play=None):
    """Everything the desk shows: state, the clip strip, the multi-track view, the summary, the inspector and (when
    the selection changed) what to play."""
    import director

    timeline = timeline or []
    tracks = tracks or DESK_EMPTY_TRACKS
    has_title, has_end = _has_card(t1, t2, ts), _has_card(e1, e2, es)
    seconds = _clip_seconds()
    segs, total = director.layout(timeline, seconds, float(ts or 0), float(es or 0), has_title, has_end)
    wfs = _desk_waveforms(timeline, tracks, music)
    html = director.timeline_html(segs, total, tracks, os.path.basename(music) if music else None, sel, _file_url, wfs)
    counts = f"文字 {len(tracks['texts'])}｜疊圖 {len(tracks['overlays'])}｜音效 {len(tracks['sfx'])}"
    summary = (f"{len(timeline)} 支片段｜{counts}｜預估總長 **{total:.1f} 秒**" if timeline
               else "還沒有片段")  # fmt: skip
    image_secs = gr.update(visible=False)
    trim_in, trim_out = gr.update(visible=False), gr.update(visible=False)
    if sel is not None and 0 <= sel < len(timeline):
        item = timeline[sel]
        fx = _director_pro.normalize_clip_fx(item)
        first = sel == 0 and not has_title
        fx_notes = []
        if abs(fx["speed"] - 1.0) >= 1e-3:
            fx_notes.append(f"{fx['speed']:g}×")
        if fx["reverse"]:
            fx_notes.append("倒放")
        if fx["fit"] != _director_pro.DEFAULT_FIT:
            fx_notes.append(fx["fit"])
        if _director_pro.has_custom_color(fx):
            fx_notes.append(f"調色：{fx['color_preset']}" if fx["color_preset"] != "無" else "自訂調色")
        if fx["mute"]:
            fx_notes.append("靜音")
        extra_note = ("　｜　" + " · ".join(fx_notes)) if fx_notes else ""
        info = f"**選中**：{_number(sel + 1)} `{item['name']}`{extra_note}" + (
            "\n\n第一支前面沒有片頭，進場轉場用不到" if first else ""
        )
        transition = gr.update(value=item["transition"], interactive=not first)
        if item.get("kind") == "image":
            image_secs = gr.update(visible=True, value=item.get("seconds") or 3.0)
        else:
            tin, tout = director.item_span(item, seconds)
            whole = director.source_seconds(item, seconds)
            info += f"\n\n使用 {tin:.1f}～{tout:.1f} 秒（原片 {whole:.1f} 秒）：拖時間軸上片段的左右邊緣，或在下面直接打秒數"
            trim_in = gr.update(visible=True, value=tin)
            trim_out = gr.update(visible=True, value=tout)
        if play is None:
            play = item["path"] if item.get("kind") == "video" else gr.update()
    else:
        sel = None
        info = "點下方時間軸的片段來編輯它"
        transition = gr.update(interactive=False)
    return (timeline, sel, tracks, html, summary, info, transition, image_secs, trim_in, trim_out,
            play if play is not None else gr.update())  # fmt: skip


def _clip_seconds():
    return {r["name"]: r["seconds"] for r in _media_index().values()}


def _media_entry(path):
    """What a main-track entry carries along for one file of the media bin."""
    import director

    kind = director.media_kind(path)
    extra = {"path": path, "kind": kind, "thumb": path if kind == "image" else director.thumbnail(path)}
    if kind == "image":
        extra["seconds"] = director.IMAGE_SECONDS
    else:
        extra["source_seconds"] = director.video_seconds(path)
    return os.path.basename(path), extra


def desk_add(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, media, evt: gr.SelectData):
    import director

    try:
        path = media[evt.index]
    except (IndexError, TypeError):
        raise gr.Error("素材庫已經變了，先按「🔄 重新整理」") from None
    name, extra = _media_entry(path)
    timeline, sel = director.timeline_add(timeline, name, **extra)
    return _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music)


DESK_HISTORY_LIMIT = 50


def _desk_edit(op, cmd, timeline, sel, tracks, media):
    """One edit made on the timeline itself; returns (timeline, sel, tracks)."""
    import director

    index = cmd.get("index")
    index = None if index is None else int(index)
    seconds = _clip_seconds() if op in ("trim", "split") else None
    if op == "move":
        timeline, sel = director.timeline_move_to(timeline, index, cmd.get("to", 0))
    elif op == "trim":
        timeline, sel = director.timeline_trim(timeline, index, cmd.get("edge"), cmd.get("delta", 0), seconds), index
    elif op == "split":
        timeline, sel = director.timeline_split(timeline, index, cmd.get("at", 0), seconds)
    elif op == "delete":
        timeline, sel = director.timeline_remove(timeline, index)
    elif op == "dup":
        timeline, sel = director.timeline_duplicate(timeline, index)
    elif op == "add":
        try:
            path = (media or [])[int(cmd.get("media"))]
        except (IndexError, TypeError, ValueError):
            raise gr.Error("素材庫已經變了，先按「🔄 重新整理」") from None
        name, extra = _media_entry(path)
        timeline, sel = director.timeline_add(timeline, name, at=cmd.get("to"), **extra)
    elif op in ("span", "remove_block"):
        key = director.TRACK_KEYS.get(cmd.get("track"))
        if key is None:
            raise gr.Error("不認得的軌道")
        if op == "span":
            tracks = director.track_set_span(tracks, key, index, cmd.get("start", 0), cmd.get("end"))
        else:
            tracks = director.track_remove(tracks, key, index)
    else:
        raise gr.Error(f"不認得的時間軸動作：{op}")
    return timeline, sel, tracks


@_show_usage_errors
def desk_command(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, media, history, command):
    """A drag, click or key on the timeline (see DESK_TIMELINE_JS). Edits are kept in `history` for undo / redo."""
    try:
        cmd = json.loads(command or "{}")
    except ValueError:
        cmd = {}
    op = cmd.get("op")
    history = history or {"past": [], "future": []}
    timeline, tracks = timeline or [], tracks or DESK_EMPTY_TRACKS
    play = gr.update()
    if op == "select":
        sel, play = int(cmd.get("index", 0)), None
    elif op in ("undo", "redo"):
        source, target = ("past", "future") if op == "undo" else ("future", "past")
        if not history[source]:
            gr.Info("沒有可以" + ("復原" if op == "undo" else "重做") + "的動作")
        else:
            restored = history[source][-1]
            history = {source: history[source][:-1], target: [*history[target], [timeline, tracks]]}
            timeline, tracks = restored
            sel = sel if sel is not None and sel < len(timeline) else None
    elif op:
        before = [timeline, tracks]
        timeline, sel, tracks = _desk_edit(op, cmd, timeline, sel, tracks, media)
        if [timeline, tracks] != before:
            history = {"past": [*history["past"], before][-DESK_HISTORY_LIMIT:], "future": []}
    return (*_desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, play), history)


def desk_set_transition(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, label):
    import director

    timeline = director.timeline_set_transition(timeline, sel, label)
    return _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, gr.update())


@_show_usage_errors
def desk_set_seconds(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, seconds):
    import director

    timeline = director.timeline_set_seconds(timeline, sel, seconds)
    return _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, gr.update())


@_show_usage_errors
def desk_set_trim(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, trim_in, trim_out):
    import director

    timeline = director.timeline_set_trim(timeline, sel, trim_in, trim_out, _clip_seconds())
    return _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, gr.update())


def desk_move_left(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music):
    import director

    timeline, sel = director.timeline_move(timeline, sel, -1)
    return _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, gr.update())


def desk_move_right(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music):
    import director

    timeline, sel = director.timeline_move(timeline, sel, 1)
    return _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, gr.update())


def desk_remove(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music):
    import director

    timeline, sel = director.timeline_remove(timeline, sel)
    return _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music)


def desk_clear(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music):
    return _desk([], None, {"texts": [], "overlays": [], "sfx": []}, t1, t2, ts, e1, e2, es, music, gr.update())


def desk_view(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music):
    return _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, gr.update())


def _with_track(tracks, key, entry):
    import director

    new = {k: list(v) for k, v in (tracks or DESK_EMPTY_TRACKS).items()}
    new[key].append(entry)
    director.check_tracks(new["texts"], new["overlays"], new["sfx"])  # refuses a bad entry with a readable reason
    return new


@_show_usage_errors
def desk_add_text(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, text, start, end, position, size,
                  anim="淡入淡出", style="經典白字黑邊"):
    entry = {"text": text, "start": float(start or 0), "end": float(end or 0), "position": position, "size": size,
             "anim": anim or "無", "style": style or _ae_motion.DEFAULT_TEXT_STYLE}
    return _desk(timeline, sel, _with_track(tracks, "texts", entry), t1, t2, ts, e1, e2, es, music, gr.update())


@_show_usage_errors
def desk_add_overlay(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, path, start, end, position, scale,
                     anim="無"):
    if not path:
        raise gr.Error("先選一張圖（到左邊「匯入」上傳 png／jpg，或用①生成的圖）")
    entry = {"path": path, "start": float(start or 0), "end": float(end or 0), "position": position,
             "scale": float(scale), "anim": anim or "無"}  # fmt: skip
    return _desk(timeline, sel, _with_track(tracks, "overlays", entry), t1, t2, ts, e1, e2, es, music, gr.update())


@_show_usage_errors
def desk_add_sfx(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, path, start, volume):
    if not path:
        raise gr.Error("先選一段音效（到左邊「匯入」上傳 mp3／wav）")
    entry = {"path": path, "start": float(start or 0), "volume_db": float(volume)}
    return _desk(timeline, sel, _with_track(tracks, "sfx", entry), t1, t2, ts, e1, e2, es, music, gr.update())


def _drop_last(tracks, key):
    new = {k: list(v) for k, v in (tracks or DESK_EMPTY_TRACKS).items()}
    if new[key]:
        new[key].pop()
    return new


def desk_text_undo(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music):
    return _desk(timeline, sel, _drop_last(tracks, "texts"), t1, t2, ts, e1, e2, es, music, gr.update())


def desk_overlay_undo(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music):
    return _desk(timeline, sel, _drop_last(tracks, "overlays"), t1, t2, ts, e1, e2, es, music, gr.update())


def desk_sfx_undo(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music):
    return _desk(timeline, sel, _drop_last(tracks, "sfx"), t1, t2, ts, e1, e2, es, music, gr.update())


def desk_apply_template(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, name):
    """Fill the cards, the music level, the bed, the AI tag and the text track from a template, and set every clip's
    transition to the template's. The user's clips and picture/sound tracks stay."""
    import director

    if name not in director.TEMPLATES:
        raise gr.Error("請先從選單選一個範本")
    tpl = director.TEMPLATES[name]
    timeline = [dict(item, transition=tpl["transition"]) for item in timeline or []]
    new_tracks = {k: list(v) for k, v in (tracks or DESK_EMPTY_TRACKS).items()}
    new_tracks["texts"] = [dict(t) for t in tpl["texts"]]
    (n1, n2), (m1, m2) = tpl["title"], tpl["ending"]
    view = _desk(timeline, sel, new_tracks, n1, n2, tpl["title_seconds"], m1, m2, tpl["ending_seconds"], music,
                 gr.update())  # fmt: skip
    return (*view, n1, n2, tpl["title_seconds"], m1, m2, tpl["ending_seconds"], tpl["music_below_db"], tpl["bed"],
            tpl["ai_label"], f"已套用「{name}」：{tpl['description']}")  # fmt: skip


def _desk_chat_context(timeline, tracks, t1, t2, ts, e1, e2, es):
    """What Qwen is told about the cut: the clips, the text track and the two cards."""
    import director

    seconds = _clip_seconds()
    timeline = timeline or []
    clips = [(item.get("name", ""), director.item_seconds(item, seconds), item.get("transition", ""))
             for item in timeline]  # fmt: skip
    has_title, has_end = _has_card(t1, t2, ts), _has_card(e1, e2, es)
    total = director.timeline_seconds(timeline, seconds, float(ts or 0), float(es or 0), has_title, has_end)
    texts = (tracks or DESK_EMPTY_TRACKS)["texts"]
    return desk_chat.context(clips, texts, (t1, t2) if has_title else None, (e1, e2) if has_end else None, total)


def desk_chat_send(message, history, timeline, tracks, t1, t2, ts, e1, e2, es):
    """One turn of the desk's Qwen window: the same animated chat as in the 🧩 tab, but Qwen is told what the cut holds and
    asked for wording blocks (```text, ```title, ```ending) that the fill-in buttons copy into the fields."""
    history = list(history or [])
    text = (message or "").strip()
    if not text:
        raise gr.Error("請先輸入要問的內容")
    _chat_card_guard()
    shown = history + [{"role": "user", "content": text}]
    yield shown, ""
    extra = _desk_chat_context(timeline, tracks, t1, t2, ts, e1, e2, es)

    def ask():
        return prompt_chat.chat(history, text, system_extra=extra, format_text=desk_chat.FORMAT)

    reply = yield from _mapped(_chat_frames(shown, ask), lambda frame: (frame, ""))
    if reply is not None:
        yield shown + [{"role": "assistant", "content": reply}], ""


def _desk_block(history, kind, where):
    for m in reversed(history or []):
        if isinstance(m, dict) and m.get("role") == "assistant":
            lines = desk_chat.extract_lines(prompt_chat._text(m.get("content")), kind)
            if lines:
                gr.Info(f"已填入{where}，可以再改")
                return lines
    gr.Warning(f"聊天裡還沒有 Qwen 的 ```{kind} 區塊：請跟它說「幫我寫{where}」")
    return None


def desk_chat_use_text(history):
    lines = _desk_block(history, "text", "文字軌的文字")
    if not lines:
        return gr.update(), gr.update()
    return " ".join(lines), gr.Tabs(selected="text")


def desk_chat_use_title(history, seconds):
    lines = _desk_block(history, "title", "片頭標題")
    if not lines:
        return gr.update(), gr.update(), gr.update(), gr.update()
    secs = gr.update() if float(seconds or 0) > 0 else 2.0  # a title card with 0 seconds is not drawn
    return lines[0], lines[1] if len(lines) > 1 else "", secs, gr.Tabs(selected="cards")


def desk_chat_use_ending(history, seconds):
    lines = _desk_block(history, "ending", "片尾字卡")
    if not lines:
        return gr.update(), gr.update(), gr.update(), gr.update()
    secs = gr.update() if float(seconds or 0) > 0 else 2.5
    return lines[0], lines[1] if len(lines) > 1 else "", secs, gr.Tabs(selected="cards")


def desk_plan_ask(goal, timeline):
    """Qwen proposes the order, the transitions and the two cards (desk_plan); the page only shows it until ✅ is pressed."""
    import desk_plan

    _chat_card_guard()
    try:
        plan = desk_plan.ask(goal, timeline, _clip_seconds())
    except gc.UsageError as exc:
        raise gr.Error(str(exc)) from None
    except requests.RequestException as exc:
        raise gr.Error(f"連不上 Qwen（{type(exc).__name__}），時間軸沒有改") from None
    return plan, desk_plan.summary(timeline, plan), gr.update(interactive=True)


def desk_plan_apply(plan, timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, history):
    """Put Qwen's plan on the timeline (one undo step) and its card lines into the card fields."""
    import desk_plan

    try:
        new = desk_plan.apply(timeline, plan)
    except gc.UsageError as exc:
        raise gr.Error(str(exc)) from None
    history = history or {"past": [], "future": []}
    history = {"past": [*history["past"], [timeline or [], tracks or DESK_EMPTY_TRACKS]][-DESK_HISTORY_LIMIT:], "future": []}
    if plan["title"]:
        t1, t2 = plan["title"][0], plan["title"][1] if len(plan["title"]) > 1 else ""
        ts = ts if float(ts or 0) > 0 else 2.0  # a title card with 0 seconds is not drawn
    if plan["ending"]:
        e1, e2 = plan["ending"][0], plan["ending"][1] if len(plan["ending"]) > 1 else ""
        es = es if float(es or 0) > 0 else 2.5
    gr.Info("已套用 Qwen 的排片建議，按 Ctrl+Z 可以復原")
    view = _desk(new, None, tracks, t1, t2, ts, e1, e2, es, music, gr.update())
    return (*view, t1, t2, ts, e1, e2, es, history, None, gr.update(interactive=False))


@_show_usage_errors
def desk_apply_clip_fx(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, speed, reverse, fit, hflip, motion="無"):
    import director

    if sel is None or not timeline or not (0 <= sel < len(timeline)):
        raise gr.Error("先在時間軸點選一個片段")
    timeline = director.timeline_set_fx(
        timeline, sel, speed=speed, reverse=bool(reverse), fit=fit, hflip=bool(hflip), motion=motion or "無",
    )
    gr.Info("已套用片段速度／畫面／鏡頭動態設定")
    return _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, gr.update())


@_show_usage_errors
def desk_apply_color(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music,
                     color_preset, brightness, contrast, saturation, sharpen, vignette, denoise):
    import director

    if sel is None or not timeline or not (0 <= sel < len(timeline)):
        raise gr.Error("先在時間軸點選一個片段")
    timeline = director.timeline_set_fx(
        timeline, sel, color_preset=color_preset, brightness=brightness, contrast=contrast,
        saturation=saturation, sharpen=sharpen, vignette=bool(vignette), denoise=bool(denoise),
    )
    gr.Info("已套用調色到這個片段（監看器會即時預覽）")
    return _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, gr.update())


@_show_usage_errors
def desk_apply_color_all(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music,
                         color_preset, brightness, contrast, saturation, sharpen, vignette, denoise):
    import director

    if not timeline:
        raise gr.Error("時間軸是空的")
    timeline = director.timeline_apply_color_all(
        timeline, color_preset=color_preset, brightness=brightness, contrast=contrast,
        saturation=saturation, sharpen=sharpen, vignette=bool(vignette), denoise=bool(denoise),
    )
    gr.Info("已將目前調色套用到所有片段")
    return _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, gr.update())


def desk_reset_color(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music):
    import director

    defaults = _director_pro.DEFAULT_FX
    if sel is not None and timeline and 0 <= sel < len(timeline):
        timeline = director.timeline_set_fx(
            timeline, sel, color_preset=defaults["color_preset"], brightness=defaults["brightness"],
            contrast=defaults["contrast"], saturation=defaults["saturation"], sharpen=defaults["sharpen"],
            vignette=defaults["vignette"], denoise=defaults["denoise"],
        )
    view = _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, gr.update())
    return (*view, "無", 0.0, 1.0, 1.0, 0.0, False, False)


@_show_usage_errors
def desk_apply_audio(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, vol_db, mute, fade_in, fade_out):
    import director

    if sel is None or not timeline or not (0 <= sel < len(timeline)):
        raise gr.Error("先在時間軸點選一個片段")
    timeline = director.timeline_set_fx(
        timeline, sel, volume_db=vol_db, mute=bool(mute), fade_in=fade_in, fade_out=fade_out,
    )
    gr.Info("已套用片段音訊設定")
    return _desk(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, gr.update())


@_show_usage_errors
def desk_import_srt(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music, srt_file, srt_text, position, size,
                    anim="淡入淡出", style="半透黑底條"):
    import director

    raw = (srt_text or "").strip()
    if srt_file:
        path = srt_file if isinstance(srt_file, str) else getattr(srt_file, "name", "")
        if path and os.path.isfile(path):
            with open(path, encoding="utf-8-sig", errors="replace") as f:
                raw = f.read()
    entries = _director_pro.parse_srt(raw, position=position or "下方", size=size or "中")
    for e in entries:
        e["anim"] = anim or "無"
        e["style"] = style or _ae_motion.DEFAULT_TEXT_STYLE
    new = {k: list(v) for k, v in (tracks or DESK_EMPTY_TRACKS).items()}
    new["texts"].extend(entries)
    director.check_tracks(new["texts"], new["overlays"], new["sfx"])
    gr.Info(f"已匯入 {len(entries)} 句字幕到文字軌")
    return _desk(timeline, sel, new, t1, t2, ts, e1, e2, es, music, gr.update())


@_show_usage_errors
def desk_whisper_clip(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music,
                      language, model_size, backend, model_path, allow_download, position, size, anim, style):
    import director

    if sel is None or not timeline or not (0 <= sel < len(timeline)):
        raise gr.Error("先在時間軸點選一個有聲音的片段")
    item = timeline[sel]
    if item.get("kind") != "video":
        raise gr.Error("只有影片片段才能做語音辨識")
    seconds = _clip_seconds()
    has_title = _has_card(t1, t2, ts)
    segs, _ = director.layout(timeline, seconds, float(ts or 0), float(es or 0), has_title, _has_card(e1, e2, es))
    seg = next((s for s in segs if s.get("index") == sel), None)
    offset = seg["start"] if seg else 0.0
    tin, tout = director.item_span(item, seconds)
    fx = _director_pro.normalize_clip_fx(item)
    res = _whisper_sub.transcribe_media(
        item["path"], language=language, model_size=model_size, backend=backend,
        model_path=(model_path or "").strip() or None, allow_download=bool(allow_download),
        position=position or "下方", size=size or "中", anim=anim or "淡入淡出", style=style or "半透黑底條",
        trim_in=tin, trim_span=tout - tin, time_offset=offset, speed=fx["speed"],
    )
    new = {k: list(v) for k, v in (tracks or DESK_EMPTY_TRACKS).items()}
    new["texts"].extend(res["entries"])
    director.check_tracks(new["texts"], new["overlays"], new["sfx"])
    view = _desk(timeline, sel, new, t1, t2, ts, e1, e2, es, music, gr.update())
    info = f"✔ Whisper（{res['backend']}／{res['language']}）產生 **{len(res['entries'])}** 句字幕並加入文字軌"
    return (*view, res["srt"], info)


@_show_usage_errors
def desk_whisper_all(timeline, sel, tracks, t1, t2, ts, e1, e2, es, music,
                     language, model_size, backend, model_path, allow_download, position, size, anim, style):
    import director

    if not timeline:
        raise gr.Error("時間軸是空的")
    res = _whisper_sub.transcribe_timeline(
        timeline, _clip_seconds(), title_seconds=float(ts or 0), has_title=_has_card(t1, t2, ts),
        language=language, model_size=model_size, backend=backend,
        model_path=(model_path or "").strip() or None, allow_download=bool(allow_download),
        position=position or "下方", size=size or "中", anim=anim or "淡入淡出", style=style or "半透黑底條",
    )
    new = {k: list(v) for k, v in (tracks or DESK_EMPTY_TRACKS).items()}
    new["texts"].extend(res["entries"])
    director.check_tracks(new["texts"], new["overlays"], new["sfx"])
    view = _desk(timeline, sel, new, t1, t2, ts, e1, e2, es, music, gr.update())
    info = f"✔ 整條時間軸產生 **{len(res['entries'])}** 句字幕（略過 {res['skipped']} 支無聲／靜音片段）"
    return (*view, res["srt"], info)


@_show_usage_errors
def desk_save_project_ui(timeline, tracks, t1, t2, ts, e1, e2, es, music_db, music_fade, bed, ai_label,
                         export_preset, quality, encoder, loudness_label, music_duck):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = os.path.join(od.cuts_dir(), "projects")
    out = os.path.join(folder, f"desk_{stamp}.desk.json")
    settings = {
        "title": [t1, t2], "title_seconds": float(ts or 0),
        "ending": [e1, e2], "ending_seconds": float(es or 0),
        "music_below_db": float(music_db), "music_fade": float(music_fade),
        "bed": bool(bed), "ai_label": bool(ai_label),
        "export_preset": export_preset, "quality": quality, "encoder": encoder,
        "loudness_label": loudness_label, "music_duck": bool(music_duck),
    }
    _director_pro.save_project(out, timeline, tracks, settings)
    return out, f"✔ 已儲存專案：`{out}`"


@_show_usage_errors
def desk_load_project_ui(proj_file, timeline, sel, tracks, t1, t2, ts, e1, e2, es, music):
    if not proj_file:
        raise gr.Error("先上傳或選擇一個 `.desk.json` 專案檔")
    path = proj_file if isinstance(proj_file, str) else getattr(proj_file, "name", "")
    data = _director_pro.load_project(path)
    st = data["settings"]
    nt1, nt2 = (st.get("title") or ["", ""])[:2]
    ne1, ne2 = (st.get("ending") or ["", ""])[:2]
    nts = float(st.get("title_seconds", ts or 0))
    nes = float(st.get("ending_seconds", es or 0))
    new_tl, new_tr = data["timeline"], data["tracks"]
    new_sel = 0 if new_tl else None
    view = _desk(new_tl, new_sel, new_tr, nt1, nt2, nts, ne1, ne2, nes, music)
    return (
        *view, nt1, nt2, nts, ne1, ne2, nes,
        float(st.get("music_below_db", 18)), float(st.get("music_fade", 1.5)),
        bool(st.get("bed", False)), bool(st.get("ai_label", False)),
        st.get("export_preset", _director_pro.DEFAULT_EXPORT_PRESET),
        st.get("quality", _director_pro.DEFAULT_QUALITY),
        st.get("encoder", _director_pro.DEFAULT_ENCODER),
        st.get("loudness_label", _director_pro.DEFAULT_LOUDNESS_LABEL),
        bool(st.get("music_duck", False)),
        f"✔ 已載入專案：`{os.path.basename(path)}`（{len(new_tl)} 支片段）",
    )


def desk_sync_inspector(timeline, sel):
    """Sync the Speed / Motion / Color / Audio inspector controls to the newly selected clip."""
    fx = _director_pro.normalize_clip_fx(
        timeline[sel] if (sel is not None and timeline and 0 <= sel < len(timeline)) else None
    )
    return (
        fx["speed"], fx["reverse"], fx["fit"], fx["hflip"], fx["motion"],
        fx["color_preset"], fx["brightness"], fx["contrast"], fx["saturation"],
        fx["sharpen"], fx["vignette"], fx["denoise"],
        fx["volume_db"], fx["mute"], fx["fade_in"], fx["fade_out"],
    )


def render_cut_ui(timeline, tracks, t1, t2, ts, e1, e2, es, music, music_db, music_fade, bed, ai_label,
                  export_preset=_director_pro.DEFAULT_EXPORT_PRESET, quality=_director_pro.DEFAULT_QUALITY,
                  encoder=_director_pro.DEFAULT_ENCODER, loudness_label=_director_pro.DEFAULT_LOUDNESS_LABEL,
                  music_duck=False):
    import director

    if not timeline:
        raise gr.Error("時間軸是空的：先點素材庫的縮圖把片段加進來")
    tracks = tracks or DESK_EMPTY_TRACKS
    clips = [dict(item) for item in timeline]
    transitions = [item["transition"] for item in timeline]
    target_lufs = _director_pro.loudness_value(loudness_label)

    def work(log):
        log("時間軸：" + " → ".join(f"{_number(n)} {item['name']}（{item['transition']}）" for n, item in
                                  enumerate(timeline, 1)))  # fmt: skip
        log(f"軌道：文字 {len(tracks['texts'])}、疊圖 {len(tracks['overlays'])}、音效 {len(tracks['sfx'])}、"
            f"配樂 {'有' if music else '無'}{'（自動閃避）' if (music and music_duck) else ''}")  # fmt: skip
        return director.render(
            clips, transitions=transitions, title=(t1, t2), title_seconds=float(ts or 0), ending=(e1, e2),
            ending_seconds=float(es or 0), music=music or None, music_below_db=float(music_db),
            music_fade=float(music_fade), bed=bool(bed), ai_label=bool(ai_label), texts=tracks["texts"],
            overlays=tracks["overlays"], sfx=tracks["sfx"], export_preset=export_preset,
            quality=quality, encoder=encoder, loudness_target=target_lufs, music_duck=bool(music_duck), log=log,
        )  # fmt: skip

    for kind, value in _live(work):
        if kind == "log":
            yield gr.update(), gr.update(), value, gr.update()
        else:
            r, log_text = value
            info = (f"**✔ 成片**　{r['seconds']:.2f} 秒｜{r['size']}@{r['fps']}fps｜{r['encoder']}｜"
                    f"{r['final_loudness_lufs']} LUFS　`{r['output']}`")  # fmt: skip
            yield r["output"], info, log_text, gr.Tabs(selected="program")  # the cut shows in the program monitor


@_show_usage_errors
def generate_gif(character, anchor, prompt, tier, negative_prompt, seed, frame_count, duration_ms, denoise,
                  ip_adapter_weight, style_positive, style_negative, checkpoint_choice, lora_strength,
                  force_local=False, progress=gr.Progress()):
    if not prompt.strip():
        raise gr.Error("請輸入 prompt")
    decision = _route("gif", force_local, est_seconds=rp.JOB_COSTS["gif"].seconds * int(frame_count),
                      progress=progress)
    _ensure_comfyui()
    trigger = None if character == NO_CHARACTER else character
    if trigger and not anchor:
        raise gr.Error("選了角色就要選一張 anchor 圖")
    checkpoint = None if checkpoint_choice == CHECKPOINT_DEFAULT else checkpoint_choice
    if checkpoint in client.SD15_CHECKPOINTS:
        raise gr.Error("這個 checkpoint 是 SD1.5——批次 GIF 的每一張都要靠 IP-Adapter 鎖同一張臉，SD1.5 沒接這個功能，換一個 SDXL 系列的 checkpoint")
    if checkpoint in client.ZIMAGE_MODELS:
        raise gr.Error("Z-Image 只接了單張純文字生圖——批次 GIF 的每一張都要靠 IP-Adapter 鎖同一張臉，Z-Image 沒有這個功能，換一個 SDXL 系列的 checkpoint")
    for note in client.variant_preflight(checkpoint or gc.DEFAULT_CUSTOM_CHECKPOINT):
        gr.Info(note)
    out_dir = os.path.join(os.path.dirname(__file__), "reference_candidates")
    with rp.track(decision.kind, decision.est_seconds):
        return gc.gen_gif(prompt, negative_prompt, tier, trigger, anchor, out_dir, int(seed), int(frame_count),
                          ip_adapter_weight, duration_ms=int(duration_ms), denoise=denoise,
                          style_positive=style_positive, style_negative=style_negative,
                          checkpoint=checkpoint, lora_strength=lora_strength)


# --- ☁️ cloud video ---------------------------------------------------------------------------

CLOUD_PROVIDER_CHOICES = [
    ("RunPod（本專案自己的 worker，兩種工作都能跑）", "runpod"),
    ("Replicate（託管模型，只能跑 Wan 類圖生影片）", "replicate"),
]
CLOUD_JOB_WAN = "Wan 2.2 圖生影片（第一幀 → 最長 5 秒 720p）"
CLOUD_JOB_ANIMATEDIFF = "AnimateDiff 雲端高畫質（FaceID 鎖臉，解除 8GB 上限）"
CLOUD_PRESETS = {
    "直式 704×1280": dict(width=704, height=1280),
    "橫式 1280×704": dict(width=1280, height=704),
    # Cheap drafts: the preset's frames/steps override the length choice (about a tenth of a full render).
    "預覽・直式 480×832（約 2 秒）": dict(cloud_video.WAN_PREVIEW_PORTRAIT),
    "預覽・橫式 832×480（約 2 秒）": dict(cloud_video.WAN_PREVIEW_LANDSCAPE),
}
CLOUD_PRESET_DEFAULT = "直式 704×1280"
CLOUD_LENGTHS = {"短（約 2 秒）": 49, "中（約 3.4 秒）": 81, "長（約 5 秒）": 121}
CLOUD_LENGTH_DEFAULT = "中（約 3.4 秒）"
_CLOUD_CANCEL = {}   # Gradio session hash -> threading.Event for that session's running cloud job
_CLOUD_CANCEL_LOCK = threading.Lock()


def _cloud_reporter(progress):
    """Cloud jobs have no step counter we can see, only elapsed time against a limit - so report that,
    in the same (stage, current, total) shape _step_reporter uses."""
    def report(label, elapsed, limit):
        progress((elapsed, limit), desc=f"{label}（已 {elapsed} 秒／上限 {limit} 秒）")
    return report


def cloud_status_markdown():
    settings = cloud_video.load_cloud_settings()
    lines = [
        "**雲端工作按 GPU 秒數計費，關掉瀏覽器不會自動停止——要中止請按「取消」。**",
        f"- RunPod endpoint：`{settings['runpod']['endpoint_id'] or '未設定'}`",
        f"- Replicate 模型：`{settings['replicate']['model'] or '未設定'}`",
    ]
    problems = cloud_video.config_status()
    if problems:
        lines.append("- 尚未完成的設定：" + "；".join(problems) + "（步驟見 README「雲端影片」）")
    return "\n".join(lines)


def save_cloud_config(endpoint_id, replicate_model):
    cloud_video.save_cloud_settings(
        {"runpod": {"endpoint_id": (endpoint_id or "").strip()},
         "replicate": {"model": (replicate_model or "").strip()}}
    )
    return cloud_status_markdown()


def cloud_anchor_for(character):
    """First anchor of the picked character, as the cloud tab's first frame."""
    if not character or character == NO_CHARACTER:
        raise gr.Error("先選一個角色")
    path = gc.picker_anchor_path(character)
    if not path:
        raise gr.Error(f"角色「{character}」還沒有 anchor 圖")
    return path


@_show_usage_errors
def generate_cloud_video(provider, job_label, character, first_frame, prompt, tier, negative_prompt, seed,
                         preset, length, timeout_s, request: gr.Request, progress=gr.Progress()):
    """Submit one video job to RunPod or Replicate and wait for it.

    Never calls _ensure_comfyui(): nothing here touches the local ComfyUI or GPU, which is also why
    the button has its own concurrency id instead of "gpu" - a cloud job running for ten minutes
    must not block local generations, and vice versa."""
    job_type = "video_wan_i2v" if job_label == CLOUD_JOB_WAN else "video_animatediff"
    trigger = None if character == NO_CHARACTER else character
    if not first_frame and not (provider == "runpod" and trigger):
        raise gr.Error("需要第一幀／臉部參考圖（上傳，或按「用角色的 anchor」「用圖片選擇生圖的結果」）")
    prompt = (prompt or "").strip()
    if job_type == "video_animatediff" and any(ord(c) > 127 for c in prompt):
        # AnimateDiff's SD1.5 CLIP mostly ignores Chinese; Wan's umt5 reads it natively.
        try:
            prompt = translate_prompt.translate_to_english(prompt)
        except RuntimeError as exc:
            raise gr.Error(f"AnimateDiff 需要英文 prompt，自動翻譯失敗（{exc}）——請改打英文") from exc

    if job_type == "video_wan_i2v":
        params = dict(frames=CLOUD_LENGTHS.get(length, 81), fps=client.WAN_FPS, cfg=client.WAN_CFG)
        params.update(CLOUD_PRESETS.get(preset, CLOUD_PRESETS[CLOUD_PRESET_DEFAULT]))
    else:
        params = dict(upscaleTo=1024)

    result = _run_cloud_video_job(
        request, progress, provider, job_type, prompt=prompt, extra_negative=(negative_prompt or "").strip(),
        tier=tier, trigger=trigger, image_path=first_frame, seed=int(seed), params=params,
        max_wait_s=int(timeout_s),
    )
    return result.path, _cloud_result_markdown(result)


def _run_cloud_video_job(request, progress, provider, job_type, **kwargs):
    """run_cloud_video with this session's cancel event registered, so the cloud tab's 取消 button
    reaches a job started from any tab."""
    event = threading.Event()
    key = getattr(request, "session_hash", None) or "default"
    with _CLOUD_CANCEL_LOCK:
        _CLOUD_CANCEL[key] = event
    try:
        return cloud_video.run_cloud_video(
            provider, job_type,
            out_dir=os.path.join(os.path.dirname(__file__), "reference_candidates", "videos", "cloud"),
            on_status=_cloud_reporter(progress), cancel_event=event, **kwargs,
        )
    finally:
        with _CLOUD_CANCEL_LOCK:
            if _CLOUD_CANCEL.get(key) is event:
                del _CLOUD_CANCEL[key]


def _cloud_result_markdown(result):
    return (f"**完成** ｜ {result.provider} 工作 `{result.job_id}` ｜ 總耗時 {result.elapsed_s} 秒"
            + (f" ｜ 排隊 {result.queue_s:.0f} 秒" if result.queue_s is not None else "")
            + (f" ｜ GPU 執行 {result.execution_s:.0f} 秒（計費依據）" if result.execution_s is not None else "")
            + f"\n\n存到 `{result.path}`")


@_show_usage_errors
def send_animatediff_to_cloud(character, face_ref, prompt, tier, negative_prompt, seed, request: gr.Request,
                              progress=gr.Progress()):
    """The AnimateDiff tab's confirmation for a cloud suggestion: the same clip on this repo's
    RunPod worker, where the 768² hires cap does not apply. Its own button with the "cloud"
    concurrency id, so a ten-minute remote run does not hold the local GPU queue."""
    if not face_ref:
        raise gr.Error("請上傳臉部參考圖（僅限虛構/AI生成的臉，禁止上傳真人照片）")
    problems = cloud_video.config_status("runpod")
    if problems:
        raise gr.Error("雲端還沒設定好：" + "；".join(problems) + "（設定方式見「☁️ 雲端影片」分頁）")
    prompt = (prompt or "").strip()
    if any(ord(c) > 127 for c in prompt):
        try:
            prompt = translate_prompt.translate_to_english(prompt)
        except RuntimeError as exc:
            raise gr.Error(f"AnimateDiff 需要英文 prompt，自動翻譯失敗（{exc}）——請改打英文") from exc
    gr.Info("已送 RunPod（按 GPU 秒數計費）；要中止請到「☁️ 雲端影片」分頁按「取消雲端工作」")
    result = _run_cloud_video_job(
        request, progress, "runpod", "video_animatediff", prompt=prompt,
        extra_negative=(negative_prompt or "").strip(), tier=tier,
        trigger=None if character == NO_CHARACTER else character, image_path=face_ref, seed=int(seed),
        params=dict(upscaleTo=1024),
    )
    gr.Info(_cloud_result_markdown(result).replace("**", ""))
    return result.path


# --- 🖥️ 資源排程 tab ------------------------------------------------------------------------------

def _deferred_rows():
    rows = []
    for owner, record in _SCHEDULER.deferred():
        route = record.get("route") or {}
        kind = route.get("kind")
        label = rp.JOB_COSTS[kind].label if kind in rp.JOB_COSTS else record.get("mode")
        start = datetime.datetime.fromtimestamp(record["not_before"])
        due = record["not_before"] <= time.time()
        state = ("等待中：" if due else "") + "；".join(route.get("reasons") or []) if due or route else ""
        rows.append([record["job_id"][:8], owner, label, f"{start:%m/%d %H:%M}", state])
    return rows


def resource_panel():
    return rp.status_markdown(), _deferred_rows()


def save_resource_settings(max_start_temp_c, interactive_start_temp_c, cooldown_timeout_s, ram_margin_gb,
                           max_local_wait_s, video_windows, image_windows):
    try:
        rp.save_settings({
            "max_start_temp_c": int(max_start_temp_c), "interactive_start_temp_c": int(interactive_start_temp_c),
            "cooldown_timeout_s": int(cooldown_timeout_s),
            "ram_margin_gb": float(ram_margin_gb), "max_local_wait_s": int(max_local_wait_s),
            "video_windows": video_windows or "", "image_windows": image_windows or "",
        })
    except ValueError as exc:
        raise gr.Error(f"設定沒有存：{exc}") from exc
    gr.Info("資源排程設定已儲存，下一次生成就會套用")
    return resource_panel()


def _find_deferred(job_prefix):
    prefix = (job_prefix or "").strip()
    if len(prefix) < 4:
        raise gr.Error("請輸入工作編號（表格第一欄，至少 4 個字）")
    matches = [(owner, r) for owner, r in _SCHEDULER.deferred() if r["job_id"].startswith(prefix)]
    if len(matches) != 1:
        raise gr.Error("找不到這個排程工作" if not matches else "編號對到不只一個工作，請多打幾個字")
    return matches[0]


def run_deferred_now(job_prefix):
    owner, record = _find_deferred(job_prefix)
    _SCHEDULER.run_now(owner, record["job_id"])
    gr.Info(f"工作 {record['job_id'][:8]} 會在 {job_scheduler.TICK_SECONDS} 秒內開始（忽略時段與建議）")
    return resource_panel()


def cancel_deferred(job_prefix):
    owner, record = _find_deferred(job_prefix)
    _JOB_SERVICE.request_cancel(owner, record["job_id"])
    gr.Info(f"已取消工作 {record['job_id'][:8]}")
    return resource_panel()


def cancel_cloud_video(request: gr.Request):
    key = getattr(request, "session_hash", None) or "default"
    with _CLOUD_CANCEL_LOCK:
        event = _CLOUD_CANCEL.get(key)
    if event is None:
        gr.Info("目前沒有正在跑的雲端工作")
        return
    event.set()
    gr.Info("已要求取消，下一次查詢狀態時會送出取消")


# Every start of the GUI begins on the default output folder (2026-10-18): the saved choice used to be reused,
# and building the page then read an external disk that may have spun down. Run as a script only: importing
# gui (tests, a scratch launcher) must not touch the saved setting. Pick a folder again on the page if needed.
if __name__ == "__main__":
    try:
        od.reset()
    except gc.UsageError as exc:
        print(f"[gui] 輸出位置沒有重設：{exc}")

def _page_header():
    comfy = client.COMFYUI_URL.removeprefix("http://")
    qwen_info = _qwen_where().replace("\n", " · ")
    return (
        '<div class="lab-head-row">'
        '<div class="lab-brand">'
        "<h1>AI Image Lab</h1>"
        '<span class="lab-brand-sub">圖片生成 · 修圖後製 · 影片剪輯 · 雲端算力</span>'
        "</div>"
        '<div class="lab-pills">'
        f'<span class="lab-pill">🟢 ComfyUI <code>{comfy}</code></span>'
        f'<span class="lab-pill">{qwen_info}</span>'
        "</div>"
        "</div>"
    )


with gr.Blocks(title="AI Image Lab") as demo:
    page_header = gr.Markdown(_page_header(), elem_id="lab-header")

    # The Qwen chat lives outside the tabs, in a floating panel, so it is there on every tab. The button toggles a class
    # (QWEN_FLOAT_JS), the chat components and their events are the same ones the 🧩 tab used to hold.
    with gr.Column(elem_id="qwen-float"):
        gr.Button("💬 Qwen 助手", elem_id="qwen-toggle", variant="primary", size="sm")
        gr.HTML("", js_on_load=QWEN_FLOAT_JS, apply_default_css=False, elem_id="qwen-float-js")
        with gr.Row(elem_id="qwen-panel", equal_height=False):
            with gr.Column(elem_id="qwen-sidebar"):
                pz_hist_html = gr.HTML(
                    _render_qwen_history(None, QWEN_MODE_AGENT, "mode"),
                    elem_id="qwen-hist-html",
                    apply_default_css=False,
                )
            with gr.Column(elem_id="qwen-main"):
                with gr.Row(elem_id="qwen-head", equal_height=True):
                    gr.Button("☰", size="sm", min_width=34, elem_id="qwen-hist-toggle")
                    pz_qwen_title = gr.Markdown(_qwen_title(), elem_id="qwen-title")
                    pz_chat_clear_btn = gr.Button("＋ 新對話", size="sm", min_width=84, elem_id="qwen-clear")
                    gr.Button("✕", size="sm", min_width=36, elem_id="qwen-close")
                pz_chat_mode = gr.Radio(
                    QWEN_MODE_CHOICES,
                    value=QWEN_MODE_AGENT,
                    show_label=False,
                    elem_id="qwen-mode",
                )
                pz_mode_hint = gr.Markdown(QWEN_MODE_HINTS[QWEN_MODE_AGENT], elem_id="qwen-mode-hint")
                pz_agent_on = gr.Checkbox(value=True, visible=False, show_label=False)
                pz_chat = gr.Chatbot(
                    height="42vh",
                    elem_id="qwen-chat",
                    show_label=False,
                    placeholder=(
                        "👋 嗨！我是本機 Qwen 多模態助手，你可以直接點下方快捷指令，或這樣開始：\n"
                        "• 📷 看圖／讀檔問答：貼上或點迴紋針附圖／文字檔，問我畫面、光線或改進建議\n"
                        "• ✍️ 寫 Prompt 與調參數：說「幫我寫提示詞」「重畫強度改 0.3」「畫布改直式」\n"
                        "• 🎨 交辦生圖與查狀態：在 Agent 模式明確說「畫一張…」「現在顯卡狀態如何？」"
                    ),
                )
                with gr.Row(elem_id="qwen-quick"):
                    pz_quick_btns = {
                        key: gr.Button(label, size="sm", min_width=60, elem_id=f"qwen-quick-{key}")
                        for key, (label, _, _) in QWEN_QUICK_ACTIONS.items()
                    }
                with gr.Row(elem_id="qwen-input", equal_height=True):
                    pz_chat_msg = gr.MultimodalTextbox(
                        show_label=False,
                        lines=2,
                        max_lines=5,
                        elem_id="pz-chat-msg",
                        scale=5,
                        file_count="single",
                        sources=["upload"],
                        submit_btn=False,
                        placeholder="提問或附圖／文字檔（Enter 送出，Ctrl+Enter 換行）",
                    )
                    pz_chat_send_btn = gr.Button("送出", variant="primary", elem_id="pz-chat-send", scale=1, min_width=60)
                    pz_agent_stop_btn = gr.Button("⏹ 停止", size="sm", min_width=60, scale=1, visible=True, elem_id="qwen-stop")
                    gr.HTML("", js_on_load=CHAT_KEYS_JS, apply_default_css=False, elem_id="pz-chat-keys")
                pz_chat_photoreal = gr.Checkbox(
                    value=False,
                    elem_id="pz-chat-photoreal",
                    label="附圖是我自己生成的虛構成人角色（寫實風格不因「像真人」被擋；僅本次有效）",
                )
                with gr.Column(visible=False, elem_id="qwen-chat-opts") as pz_chat_opts:
                    with gr.Row(elem_id="qwen-target", equal_height=True):
                        pz_chat_lang = gr.Dropdown(
                            chat_target.LANG_CHOICES, value=chat_target.AUTO, show_label=False, min_width=100
                        )
                        pz_chat_target = gr.Dropdown(
                            chat_target.target_choices(), value=chat_target.AUTO, show_label=False, min_width=140
                        )
                    pz_chat_random = gr.Checkbox(value=False, label="🎲 隨機場景（每則從場景庫抽一個，取代訊息裡的地點）")
                    with gr.Accordion("🏆 模型排名參考（不能商用的排最後）", open=False):
                        gr.Markdown(model_ranking.table())
                gr.Markdown("把定稿帶入頁面：", elem_id="qwen-where")
                with gr.Row(elem_id="qwen-fill", equal_height=True):
                    pz_chat_prompt_btn = gr.Button("📝 填入 Prompt", size="sm", min_width=80, elem_id="qwen-fill-prompt")
                    pz_chat_motion_btn = gr.Button("🎬 填入影片", size="sm", min_width=80, elem_id="qwen-fill-motion")
                    pr_chat_add_btn = gr.Button("🧬 人物清單", size="sm", min_width=80, elem_id="qwen-fill-persona")
                    colab_chat_fill_btn = gr.Button("☁️ 填入 Colab", size="sm", min_width=80, elem_id="qwen-fill-colab")
                with gr.Accordion("⚙️ 參數套用、還原與自動調整", open=False, elem_id="qwen-settings"):
                    pz_chat_auto = gr.Checkbox(value=True, label="自動套用 Qwen 建議的設定（會顯示改了什麼）")
                    with gr.Row():
                        pz_chat_apply_btn = gr.Button("✅ 套用建議", size="sm", elem_id="qwen-apply-settings")
                        pz_chat_undo_btn = gr.Button("↩ 還原上次套用", size="sm", elem_id="qwen-undo-settings")
                    pz_chat_tune_btn = gr.Button(
                        "🔁 確認跑自動調整（Qwen 問過、你同意才按）", size="sm", elem_id="qwen-tune-confirm"
                    )
                    gr.Markdown(
                        "可調項目：重畫強度、Pony／Z-Image 的 Steps 與 CFG、畫布比例、只出 Pony 底圖、批次張數、用 Qwen 改寫。"
                        "內容分級、seed、角色、負面詞與安全設定不可更改。",
                        elem_classes="desk-hint",
                    )
                with gr.Accordion("🧠 Qwen 模型切換（Qwen4 / Qwen3.5）", open=False, elem_id="qwen-model-acc"):
                    pz_qwen_build = gr.Dropdown(
                        QWEN_BUILD_CHOICES,
                        value=qwen4_bridge.active_choice(),
                        label="對話與 Agent 使用的模型（純對話／Agent 模式皆適用）",
                    )
                    pz_qwen_where = gr.Markdown(_qwen_where(), elem_classes="desk-hint")
                with gr.Accordion("🤖 Agent 額度、修補與出圖結果", open=False, visible=True, elem_id="qwen-agent-more") as pz_agent_acc:
                    pz_agent_budget = gr.Slider(
                        0,
                        qa.MAX_PICTURES,
                        value=qa.DEFAULT_PICTURES,
                        step=1,
                        label="這次最多生幾張（0＝不生圖，局部重繪一次算一張）",
                    )
                    pz_agent_code = gr.Checkbox(value=True, label="允許修改程式（只改沙箱複本，按「套用修補」才會寫回）")
                    with gr.Row():
                        pz_agent_dev_btn = gr.Button("💻 純開發（不生圖）", size="sm")
                        pz_agent_fix_btn = gr.Button("🔧 修最近的錯誤", size="sm")
                        pz_agent_apply_btn = gr.Button("✅ 套用修補", size="sm")
                    pz_agent_wall = gr.Gallery(label="Agent 這次生成的圖", columns=3, height=200, object_fit="contain")
                    gr.Markdown(
                        f"只有在你明確要求畫圖／生圖／重繪／自動調整時才使用顯卡生圖；降溫閘門、資源排程與內容過濾照舊。"
                        f"雲端與 Colab 一律不碰。最多 {qa.MAX_STEPS} 步、{qa.MAX_SECONDS // 60} 分鐘。",
                        elem_classes="desk-hint",
                    )
                pz_hist_cmd = gr.Textbox(elem_id="qwen-hist-cmd", show_label=False, container=False)
                pz_chat_prev = gr.State(None)
                pz_chat_id = gr.State(None)  # the saved chat this mode currently writes to (chat_store); None until saved
                pz_chat_mode_state = gr.State(QWEN_MODE_AGENT)  # currently displayed mode (for stashing on switch)
                pz_chat_mem = gr.State({})  # {"agent": {"id", "history"}, "chat": {"id", "history"}}
                pz_hist_filter = gr.State("mode")  # "mode" or "all"


    with gr.Tabs(elem_id="lab-main-tabs") as main_tabs:
        # =====================================================================
        # 1. 🎨 圖片生成（日常生圖：整合生圖 → 人物產生器 → 點圖生圖 → 進階自訂）
        # =====================================================================
        with gr.Tab("🎨 圖片生成", id="cat_image"):
            with gr.Tabs(elem_classes="lab-sub-tabs") as img_gen_tabs:
                with gr.Tab("🧩 Pony × Z-Image 整合", id="tab_pz"):
                    gr.Markdown(
                        "✨ **日常首選**：Pony 定構圖與鎖臉 → Z-Image 精修皮膚與光影質感，兩張同時顯示方便對照。　"
                        "⚠️ Pony 底圖授權不可商用。",
                        elem_classes="lab-intro",
                    )
                    with gr.Accordion("📖 使用說明與參數建議（重畫強度／商用須知）", open=False):
                        gr.Markdown(
                            "- **分工**：Realistic Pony 決定「長什麼樣」（人是誰、姿勢、構圖）；Z-Image Turbo 只重畫「質感」（皮膚紋理、光影、布料）。\n"
                            "- **重畫強度**：預設 `0.2`（人臉特寫最認得出來）；`0.3` 質感更明顯但臉容易顯老；`0.5` 以上臉與姿勢會開始改變。全身或場景可調高；想比較時同 seed 跑 0.2 / 0.3 / 0.4。\n"
                            "- **授權提醒**：底圖來自 Pony 系模型，授權不能商用，所以成品也不能直接商用。"
                        )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="lab-card"):
                            gr.Markdown("### ① 描述畫面並開始生成", elem_classes="lab-step")
                            pz_prompt = gr.Textbox(
                                label="Prompt（中英文皆可，中文自動翻譯；批次模式一行一個）",
                                lines=3,
                                placeholder="例如：坐在溫暖圖書館裡看書的女人，午後的陽光",
                            )
                            pz_scene = gr.Dropdown(
                                PZ_SCENE_CHOICES,
                                value=None,
                                label="套用場景（選填，自動與上方 Prompt 結合）",
                                info=f"內建 {len(PZ_SCENES)} 個場景（training/scenes/）；沒選就只用你寫的 Prompt",
                            )
                            pz_btn = gr.Button(
                                "🎨 開始生成（Pony 底圖 → Z-Image 質感）",
                                variant="primary",
                                elem_classes="lab-primary",
                            )
                            gr.Markdown("### ② 常用調整", elem_classes="lab-step")
                            with gr.Row():
                                pz_denoise = gr.Slider(*chat_settings.limits("denoise"), value=client.ZIMAGE_REFINE_DENOISE, step=0.05,
                                                       label="Z-Image 重畫強度",
                                                       info="0.2 最像底圖；0.3 質感強但較顯老；0.4+ 易換人", scale=3)
                                pz_seed = gr.Number(value=9000, label="Seed", precision=0, scale=1)
                            with gr.Row():
                                pz_resolution = gr.Radio(RESOLUTION_CHOICES, value=RESOLUTION_AUTO, label="畫布比例", scale=3)
                                pz_tier = gr.Radio(["safe", "suggestive"], value="suggestive", label="內容分級", scale=2)
                            with gr.Row():
                                pz_qwen = gr.Checkbox(
                                    value=True,
                                    label="用本機 Qwen 改寫（中文 → Pony 標籤＋Z-Image 句子，約多 10–30 秒）",
                                )
                                pz_skip = gr.Checkbox(
                                    value=False,
                                    label="只出 Pony 底圖（跳過 Z-Image，先確認構圖）",
                                )
                            with gr.Accordion("👤 角色鎖臉與姿勢控制（選填）", open=False):
                                with gr.Row():
                                    pz_character = gr.Dropdown(CHARACTER_CHOICES, label="角色（選填）", value=NO_CHARACTER)
                                    pz_anchor = gr.Dropdown([], label="Anchor 圖（選了角色才需要）")
                                with gr.Row():
                                    pz_anchor_preview = gr.Image(label="Anchor 圖預覽", interactive=False, height=150)
                                    pz_custom_anchor = gr.Image(
                                        label="或自行上傳身分參考圖（僅限虛構/AI 角色，禁止真人照片）",
                                        type="filepath",
                                        height=150,
                                    )
                                with gr.Row():
                                    pz_use_faceid = gr.Checkbox(
                                        value=True,
                                        label="啟用參考臉（FaceID）",
                                        info="不勾＝只照文字生圖；參考圖沒有臉時務必取消勾選",
                                    )
                                    pz_ip_weight = gr.Slider(
                                        0.0, 3.0, value=client.IP_ADAPTER_WEIGHT, step=0.05,
                                        label="IP-Adapter 權重",
                                    )
                                with gr.Row():
                                    pz_pose_library = gr.Dropdown(
                                        [POSE_NONE] + pose_skeletons.list_names(),
                                        value=POSE_NONE,
                                        label="姿勢骨架庫（ControlNet 鎖姿勢）",
                                    )
                                    pz_controlnet_strength = gr.Slider(
                                        0.0, 1.5, value=client.CONTROLNET_STRENGTH, step=0.05,
                                        label="骨架控制強度",
                                    )
                            with gr.Accordion("⚙️ 進階設定（負面詞／模型／Steps・CFG）", open=False):
                                pz_negative = gr.Textbox(label="額外負面詞（選填）", lines=1)
                                pz_pony = gr.Dropdown(
                                    sorted(client.PONY_CHECKPOINTS),
                                    value=gc.PONY_ZIMAGE_DEFAULT_PONY,
                                    label="底圖用的 Pony Checkpoint",
                                )
                                gr.Markdown(
                                    "**Steps** 越多越細緻但越慢；**CFG** 越高越貼 Prompt、太高會過飽和。"
                                    f"CFG 最低 {client.SAFETY_MIN_CFG}（再低 ComfyUI 會跳過安全負面詞）。"
                                    "Z-Image Turbo 預設 8 步，加步數通常沒幫助。",
                                    elem_classes="desk-hint",
                                )
                                with gr.Row():
                                    pz_pony_steps = gr.Slider(*chat_settings.limits("pony_steps"), value=client.HQ_BASE_STEPS, step=1,
                                                              label=f"Pony Steps（預設 {client.HQ_BASE_STEPS}）")
                                    pz_pony_cfg = gr.Slider(*chat_settings.limits("pony_cfg"), value=client.CFG, step=0.5,
                                                            label=f"Pony CFG（預設 {client.CFG}）")
                                with gr.Row():
                                    pz_zimage_steps = gr.Slider(*chat_settings.limits("zimage_steps"), value=client.ZIMAGE_STEPS, step=1,
                                                                label=f"Z-Image Steps（預設 {client.ZIMAGE_STEPS}）")
                                    pz_zimage_cfg = gr.Slider(*chat_settings.limits("zimage_cfg"), value=client.ZIMAGE_CFG, step=0.5,
                                                              label=f"Z-Image CFG（預設 {client.ZIMAGE_CFG}）")
                                pz_force_local = gr.Checkbox(value=True, label=FORCE_LOCAL_LABEL)
                        with gr.Column(scale=7):
                            with gr.Tabs(elem_classes="lab-sub-tabs") as pz_work_tabs:
                                with gr.Tab("🖼️ 單張結果", id="pz_single"):
                                    with gr.Row():
                                        pz_base_out = gr.Image(label="① Pony 底圖（構圖／長相）", type="filepath", height=460)
                                        pz_final_out = gr.Image(label="② Z-Image 重畫（質感成品）", type="filepath", height=460)
                                    pz_sent_prompt = gr.Textbox(
                                        label="實際送出的英文 Prompt（中文翻譯結果）",
                                        interactive=False,
                                        lines=2,
                                    )
                                    with gr.Accordion("📋 執行過程（步數／GPU／RAM）", open=True):
                                        pz_log = gr.Textbox(
                                            show_label=False,
                                            lines=7,
                                            max_lines=14,
                                            interactive=False,
                                            autoscroll=True,
                                        )
                                with gr.Tab("📚 批次比較", id="pz_batch"):
                                    gr.Markdown(
                                        "左側 Prompt 欄**一行一個 Prompt**，每張各自抽隨機 Seed（不使用左側 Seed 欄），依序排隊並在每張之間降溫到 60°C。",
                                        elem_classes="lab-intro",
                                    )
                                    with gr.Row():
                                        pz_batch_scenes = gr.Dropdown(
                                            PZ_SCENE_CHOICES,
                                            value=[],
                                            multiselect=True,
                                            label="搭配場景（可多選：每行 Prompt × 每個場景）",
                                            info="例：2 行 × 5 場景 = 10 組，再乘每組張數（上限 24 張）",
                                            scale=3,
                                        )
                                        pz_per_prompt = gr.Slider(
                                            1,
                                            pony_zimage_batch.MAX_PER_PROMPT,
                                            value=2,
                                            step=1,
                                            label=f"每組生幾張（總上限 {pony_zimage_batch.MAX_TOTAL}）",
                                            scale=2,
                                        )
                                    pz_batch_count = gr.Markdown(pony_zimage_batch.count_summary("", 0, 2))
                                    with gr.Row():
                                        pz_batch_btn = gr.Button("🚀 開始批次生成", variant="primary", elem_classes="lab-primary")
                                        pz_batch_stop_btn = gr.Button("⏹ 停止批次", variant="stop")
                                    pz_batch_status = gr.Markdown()
                                    pz_wall = gr.Gallery(
                                        label="批次結果牆（Z-Image 成品；點圖放大，標題含編號與 Seed）",
                                        columns=3,
                                        height=420,
                                        object_fit="contain",
                                    )
                                    with gr.Accordion("📋 批次執行過程", open=False):
                                        pz_batch_log = gr.Textbox(
                                            show_label=False,
                                            lines=10,
                                            max_lines=16,
                                            interactive=False,
                                            autoscroll=True,
                                        )
                                with gr.Tab("🔁 自動調 Prompt", id="pz_tune"):
                                    with gr.Accordion("🔁 本機 Qwen 多輪試畫與構圖評分", open=True) as pz_tune_acc:
                                        gr.Markdown(
                                            "描述想要的畫面並選目標構圖，Qwen 每輪自動改寫正面 Prompt、用左側設定＋同一個 Seed 生圖、量臉佔比與相似度評分再微調。（不使用左側 Prompt 欄）",
                                            elem_classes="desk-hint",
                                        )
                                        pz_tune_goal = gr.Textbox(
                                            label="想要的畫面（中文）",
                                            lines=2,
                                            placeholder="例如：穿居家服的女人站在客廳窗邊，傍晚暖光",
                                        )
                                        pz_tune_framing = gr.Radio(
                                            [(v["label"], k) for k, v in prompt_tune.FRAMINGS.items()],
                                            value="full",
                                            label="目標構圖",
                                        )
                                        with gr.Row():
                                            pz_tune_rounds = gr.Slider(1, prompt_tune.MAX_ROUNDS, value=3, step=1, label="最多幾輪")
                                            pz_tune_per_round = gr.Slider(1, prompt_tune.MAX_PER_ROUND, value=2, step=1, label="每輪幾張")
                                        pz_tune_eta = gr.Markdown(pz_tune_estimate(3, 2, False))
                                        with gr.Row():
                                            pz_tune_btn = gr.Button("🔁 開始自動調整", variant="primary")
                                            pz_tune_stop_btn = gr.Button("⏹ 停止", variant="stop")
                                        pz_tune_status = gr.Markdown()
                                        pz_tune_best = gr.Textbox(
                                            label="最佳 Prompt（可複製回左側 Prompt 欄）",
                                            lines=3,
                                            interactive=False,
                                        )
                                        pz_tune_wall = gr.Gallery(
                                            label="每次嘗試（標題含分數）",
                                            columns=3,
                                            height=340,
                                            object_fit="contain",
                                        )
                                        with gr.Accordion("📋 自動調整過程", open=False):
                                            pz_tune_log = gr.Textbox(
                                                show_label=False,
                                                lines=10,
                                                max_lines=16,
                                                interactive=False,
                                                autoscroll=True,
                                            )
                                with gr.Tab("🎬 接續生影片（H3）", id="pz_video"):
                                    gr.Markdown(
                                        "剛生成的圖會自動帶入當首幀（也可改選 Pony 底圖）。本機 5 秒含配音約 8–10 分鐘，完成後自動加入「🎬 導演台」素材庫。",
                                        elem_classes="lab-intro",
                                    )
                                    with gr.Row():
                                        with gr.Column(scale=5):
                                            with gr.Row(equal_height=True):
                                                pz_v_pick = gr.Radio(
                                                    [("Z-Image 成品", "final"), ("Pony 底圖", "base")],
                                                    value="final",
                                                    label="選哪張當首幀",
                                                    scale=3,
                                                )
                                                pz_v_load_btn = gr.Button("➡️ 取用上方圖片", size="sm", scale=2)
                                            pz_v_image = gr.Image(label="首幀", type="filepath", height=240)
                                            pz_v_attest = gr.Checkbox(value=False, label=H3_ATTEST_LABEL)
                                            with gr.Row():
                                                pz_v_gender = gr.Radio(["女", "男", "一男一女"], value="女", label="人物", scale=3)
                                                pz_v_seed = gr.Number(value=8201, label="影片 Seed", precision=0, scale=2)
                                            pz_v_idea = gr.Textbox(label="中文情境（做什麼）", lines=2, placeholder="例如：她笑著轉頭看向鏡頭")
                                            pz_v_line = gr.Textbox(label="台詞（原樣放進影片，20 字內）", placeholder="例如：你終於來了")
                                            pz_v_write_btn = gr.Button("✍️ 用 Qwen 寫英文影片描述", size="sm")
                                            pz_v_desc = gr.Textbox(
                                                label="影片描述（英文／中文皆可；台詞放 <d>[Chinese] …</d> 內不翻譯）",
                                                lines=5,
                                            )
                                            with gr.Row():
                                                pz_v_sound = gr.Textbox(label="環境聲（選填）", scale=3)
                                                pz_v_static = gr.Checkbox(value=False, label="人物與背景保持靜止", scale=2)
                                            pz_v_btn = gr.Button("🎬 生成影片（本機 H3）", variant="primary", elem_classes="lab-primary")
                                        with gr.Column(scale=5):
                                            pz_v_output = gr.Video(label="影片結果")
                                            pz_v_info = gr.Markdown()
                                            with gr.Accordion("📋 影片執行過程", open=True):
                                                pz_v_log = gr.Textbox(
                                                    show_label=False,
                                                    lines=9,
                                                    max_lines=16,
                                                    autoscroll=True,
                                                    interactive=False,
                                                )
                    pz_character.change(refresh_anchors, inputs=pz_character, outputs=[pz_anchor, pz_anchor_preview])
                    pz_anchor.change(lambda path: path, inputs=pz_anchor, outputs=pz_anchor_preview)
                    _pz_picture_run = pz_btn.click(
                        generate_pony_zimage,
                        inputs=[pz_character, pz_anchor, pz_custom_anchor, pz_prompt, pz_scene, pz_tier,
                                pz_negative, pz_seed, pz_ip_weight, pz_pose_library, pz_controlnet_strength,
                                pz_resolution, pz_pony, pz_denoise, pz_pony_steps, pz_pony_cfg,
                                pz_zimage_steps, pz_zimage_cfg, pz_skip, pz_qwen, pz_force_local,
                                pz_use_faceid],
                        outputs=[pz_base_out, pz_final_out, pz_sent_prompt, pz_log],
                        concurrency_id="gpu",
                    )
                    pz_batch_btn.click(
                        generate_pony_zimage_batch,
                        inputs=[pz_character, pz_anchor, pz_custom_anchor, pz_prompt, pz_batch_scenes,
                                pz_tier, pz_negative, pz_ip_weight, pz_pose_library, pz_controlnet_strength,
                                pz_resolution, pz_pony, pz_denoise, pz_pony_steps, pz_pony_cfg,
                                pz_zimage_steps, pz_zimage_cfg, pz_skip, pz_qwen, pz_per_prompt,
                                pz_force_local, pz_use_faceid],
                        outputs=[pz_wall, pz_batch_status, pz_batch_log],
                        concurrency_id="gpu",
                    )
                    for _count_input in (pz_prompt, pz_batch_scenes, pz_per_prompt):
                        _count_input.change(
                            pz_batch_count_text,
                            inputs=[pz_prompt, pz_batch_scenes, pz_per_prompt],
                            outputs=pz_batch_count,
                            queue=False,
                            show_progress="hidden",
                            trigger_mode="always_last",
                        )
                    # no concurrency_id: the stop click must run while the batch holds the "gpu" slot
                    pz_batch_stop_btn.click(pony_zimage_batch_stop, inputs=None, outputs=pz_batch_status)
                    pz_tune_btn.click(
                        pony_zimage_tune,
                        inputs=[pz_tune_goal, pz_tune_framing, pz_tune_rounds, pz_tune_per_round,
                                pz_character, pz_anchor, pz_custom_anchor, pz_use_faceid, pz_tier,
                                pz_negative, pz_seed, pz_ip_weight, pz_pose_library, pz_controlnet_strength,
                                pz_resolution, pz_pony, pz_denoise, pz_pony_steps, pz_pony_cfg,
                                pz_zimage_steps, pz_zimage_cfg, pz_skip, pz_force_local],
                        outputs=[pz_tune_wall, pz_tune_status, pz_tune_log, pz_tune_best],
                        concurrency_id="gpu",
                    )
                    # Qwen only proposes (chat_tune); this click is the user's yes. Step 1 fills the 🔁 controls, and only
                    # when it succeeds does step 2 run - the same handler, routing and thermal gate as pz_tune_btn.
                    (_tune_fill := pz_chat_tune_btn.click(
                        pz_chat_tune_fill, inputs=[pz_chat],
                        outputs=[pz_tune_goal, pz_tune_framing, pz_tune_rounds, pz_tune_per_round, pz_tune_acc, pz_chat],
                    )).success(
                        pony_zimage_tune,
                        inputs=[pz_tune_goal, pz_tune_framing, pz_tune_rounds, pz_tune_per_round,
                                pz_character, pz_anchor, pz_custom_anchor, pz_use_faceid, pz_tier,
                                pz_negative, pz_seed, pz_ip_weight, pz_pose_library, pz_controlnet_strength,
                                pz_resolution, pz_pony, pz_denoise, pz_pony_steps, pz_pony_cfg,
                                pz_zimage_steps, pz_zimage_cfg, pz_skip, pz_force_local],
                        outputs=[pz_tune_wall, pz_tune_status, pz_tune_log, pz_tune_best],
                        concurrency_id="gpu",
                    )
                    # the proposal was renamed so it cannot run twice: save that, or a reload would offer it again
                    _tune_fill.success(
                        pz_chat_save,
                        inputs=[pz_chat, pz_chat_id, pz_chat_mode, pz_chat_mem, pz_hist_filter],
                        outputs=[pz_chat_id, pz_chat_mem, pz_hist_html],
                        queue=False,
                    )
                    _tune_fill.success(
                        lambda: (gr.Tabs(selected="cat_image"), gr.Tabs(selected="tab_pz"), gr.Tabs(selected="pz_tune")),
                        inputs=None,
                        outputs=[main_tabs, img_gen_tabs, pz_work_tabs],
                        queue=False,
                    )
                    pz_tune_stop_btn.click(pony_zimage_batch_stop, inputs=None, outputs=pz_tune_status)
                    for _tune_input in (pz_tune_rounds, pz_tune_per_round, pz_skip):
                        _tune_input.change(
                            pz_tune_estimate,
                            inputs=[pz_tune_rounds, pz_tune_per_round, pz_skip],
                            outputs=pz_tune_eta,
                            queue=False,
                            show_progress="hidden",
                        )
                    # a finished single picture goes straight into the video section (.then also runs after a failure,
                    # where pz_use_picture leaves the section alone)
                    _pz_picture_run.then(
                        pz_use_picture, inputs=[pz_v_pick, pz_base_out, pz_final_out], outputs=[pz_v_image, pz_v_attest]
                    )
                    pz_v_load_btn.click(
                        pz_use_picture, inputs=[pz_v_pick, pz_base_out, pz_final_out], outputs=[pz_v_image, pz_v_attest]
                    )
                    pz_v_write_btn.click(
                        write_h3_description_ui,
                        inputs=[pz_v_idea, pz_v_line, pz_v_gender, gr.State(""), gr.State(False)],
                        outputs=[pz_v_desc, pz_v_log],
                        concurrency_id="gpu",  # the local Qwen takes ~6.7 GB of the card while it answers
                    )
                    _pz_video_run = pz_v_btn.click(
                        generate_h3_local_ui,
                        inputs=[pz_v_image, pz_v_desc, pz_v_sound, pz_v_static, pz_v_seed, pz_v_attest,
                                gr.State(H3_VIDEO_SIZE_AUTO)],
                        outputs=[pz_v_output, pz_v_info, pz_v_desc, pz_v_log],
                        concurrency_id="gpu",
                    )  # fmt: skip

                with gr.Tab("🧬 人物產生器", id="tab_persona"):
                    gr.Markdown(
                        "🎲 **免想 Prompt 批量產角**：選特徵抽籤 → 微調清單 → 一次生成多位虛構成人（上限 10 位），滿意的可存成模板重複使用。",
                        elem_classes="lab-intro",
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="lab-card"):
                            gr.Markdown("### ① 抽籤條件", elem_classes="lab-step")
                            with gr.Row():
                                pr_gender = gr.CheckboxGroup(
                                    [g[0] for g in persona_roll.GENDERS],
                                    value=[g[0] for g in persona_roll.GENDERS],
                                    label="性別（都勾＝隨機男女）",
                                )
                                pr_count = gr.Slider(1, persona_roll.MAX_PEOPLE, value=4, step=1, label="一次產生幾位")
                            with gr.Accordion("🎛️ 外觀與場景特徵（沒選＝隨機，可複選）", open=False):
                                pr_trait_boxes = []
                                for _i in range(0, len(persona_roll.TRAITS), 3):
                                    with gr.Row():
                                        for _key, _name, _choices, _only in persona_roll.TRAITS[_i:_i + 3]:
                                            pr_trait_boxes.append(
                                                gr.Dropdown(persona_roll.labels(_key), value=[], multiselect=True, label=_name)
                                            )
                            pr_roll_btn = gr.Button("🎲 產生人物清單（不用顯卡）", variant="secondary")
                            pr_table = gr.Markdown()
                            gr.Markdown("### ② 清單與生成設定", elem_classes="lab-step")
                            pr_prompts = gr.Textbox(label="英文 Prompt 清單（每行一位，可直接編輯或刪行）", lines=6)
                            with gr.Accordion("中文描述與 Qwen 改寫（選用）", open=False):
                                pr_zh = gr.Textbox(label="中文描述（勾選下方 Qwen 改寫時使用）", lines=4)
                                pr_qwen = gr.Checkbox(
                                    value=False,
                                    label="用本機 Qwen 改寫（qwen3.5:9b，每位約多 10–30 秒）",
                                )
                            with gr.Row():
                                pr_tier = gr.Radio(["safe", "suggestive"], value="safe", label="內容分級")
                                pr_resolution = gr.Radio(
                                    [RESOLUTION_PORTRAIT, RESOLUTION_SQUARE],
                                    value=RESOLUTION_PORTRAIT,
                                    label="畫布比例",
                                )
                            with gr.Row():
                                pr_skip = gr.Checkbox(value=False, label="只出 Pony 底圖（較快，先看長相）")
                                pr_force_local = gr.Checkbox(value=True, label=FORCE_LOCAL_LABEL)
                            with gr.Row():
                                pr_btn = gr.Button("🧬 生成這些人物", variant="primary", elem_classes="lab-primary")
                                pr_stop_btn = gr.Button("⏹ 停止", variant="stop")
                        with gr.Column(scale=7):
                            pr_wall = gr.Gallery(
                                label="人物結果牆（點圖在下方看大圖對照，也可存成模板）",
                                columns=3,
                                height=380,
                                object_fit="contain",
                                allow_preview=True,
                            )
                            with gr.Row():
                                pr_prev_base = gr.Image(label="Pony 底圖", type="filepath", interactive=False, height=400)
                                pr_prev_final = gr.Image(label="Z-Image 質感成品", type="filepath", interactive=False, height=400)
                            pr_status = gr.Markdown()
                            with gr.Accordion("📋 執行過程", open=False):
                                pr_log = gr.Textbox(show_label=False, lines=8, max_lines=16, interactive=False, autoscroll=True)
                    with gr.Accordion("📌 我的角色模板（把滿意的結果存起來重複套用）", open=False):
                        gr.Markdown(
                            "**存**：在結果牆點一張圖 → 取名字 → 「存成模板」。**用**：點模板縮圖 → 加入清單或直接填入「🧩 Pony × Z-Image 整合」分頁（Prompt＋Seed）。"
                            "模板存在 `outputs/persona_templates/`。",
                            elem_classes="desk-hint",
                        )
                        pr_pick_seed = gr.State(None)
                        pr_picked = gr.Markdown("還沒選圖：請先在上方結果牆點一張。")
                        with gr.Row(equal_height=True):
                            pr_tpl_name = gr.Textbox(label="模板名字", max_lines=1, scale=3)
                            pr_tpl_save_btn = gr.Button("💾 存成模板", variant="primary", scale=1)
                        pr_tpl_status = gr.Markdown()
                        pr_tpl_gallery = gr.Gallery(
                            value=persona_templates.gallery_items(),
                            label="已儲存模板（點一張操作）",
                            columns=5,
                            height=240,
                            object_fit="contain",
                            allow_preview=True,
                        )
                        pr_tpl_id = gr.State(None)
                        pr_tpl_text = gr.Markdown()
                        with gr.Row():
                            pr_tpl_add_btn = gr.Button("➡️ 放進人物清單")
                            pr_tpl_main_btn = gr.Button("➡️ 填入 🧩 整合分頁（Prompt＋Seed）", variant="primary")
                            pr_tpl_refresh_btn = gr.Button("🔄 重新整理")
                            pr_tpl_delete_btn = gr.Button("🗑 刪除模板", variant="stop")
                    pr_roll_btn.click(persona_roll_ui, inputs=[pr_count, pr_gender] + pr_trait_boxes,
                                      outputs=[pr_prompts, pr_zh, pr_table])  # fmt: skip
                    pr_btn.click(
                        persona_generate,
                        inputs=[pr_prompts, pr_zh, pr_qwen, pr_tier, pr_resolution, pr_skip, pr_force_local],
                        outputs=[pr_wall, pr_status, pr_log],
                        concurrency_id="gpu",
                    )
                    # no concurrency_id: the stop click must run while the batch holds the "gpu" slot
                    pr_stop_btn.click(pony_zimage_batch_stop, inputs=None, outputs=pr_status)
                    pr_wall.select(persona_pick, inputs=None, outputs=[pr_pick_seed, pr_picked, pr_prev_final, pr_prev_base])
                    pr_tpl_save_btn.click(
                        persona_template_save,
                        inputs=[pr_tpl_name, pr_pick_seed],
                        outputs=[pr_tpl_status, pr_tpl_gallery, pr_tpl_name],
                    )
                    pr_tpl_gallery.select(persona_template_pick, inputs=None, outputs=[pr_tpl_id, pr_tpl_text])
                    pr_tpl_add_btn.click(persona_template_add, inputs=[pr_tpl_id, pr_prompts], outputs=pr_prompts)
                    pr_tpl_main_btn.click(
                        persona_template_to_main, inputs=[pr_tpl_id], outputs=[pz_prompt, pz_seed]
                    ).success(
                        lambda: (gr.Tabs(selected="cat_image"), gr.Tabs(selected="tab_pz")),
                        inputs=None,
                        outputs=[main_tabs, img_gen_tabs],
                        queue=False,
                    )
                    pr_tpl_refresh_btn.click(persona_template_refresh, inputs=None, outputs=pr_tpl_gallery)
                    pr_tpl_delete_btn.click(
                        persona_template_delete,
                        inputs=[pr_tpl_id],
                        outputs=[pr_tpl_status, pr_tpl_gallery, pr_tpl_id, pr_tpl_text],
                    )

                with gr.Tab("🎯 圖片選擇生圖", id="tab_picker"):
                    gr.Markdown(
                        "🖱️ **點圖就生圖，不用打 Prompt**：依序點選 1. 人物、2. 姿勢、3. 場景，右側即時預覽組好的 Prompt 與實際使用的引擎（SDXL/Pony 走 FaceID＋ControlNet，Z-Image/SD1.5 自動轉文字描述）。",
                        elem_classes="lab-intro",
                    )
                    pick_char_state = gr.State(None)
                    pick_pose_state = gr.State(None)
                    pick_scene_state = gr.State(None)
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=6):
                            with gr.Row(equal_height=True):
                                gr.Markdown("### 1. 人物", elem_classes="lab-step")
                                pick_char_clear = gr.Button("清除人物", size="sm", scale=0)
                            pick_char_gallery = gr.Gallery(
                                value=_gallery_value(picker_characters()),
                                columns=5,
                                height=230,
                                allow_preview=False,
                                object_fit="cover",
                                show_label=False,
                                buttons=[],
                            )
                            _picker_skipped = [t for t in sorted(gc.CHARACTERS) if not gc.picker_anchor_path(t)]
                            if _picker_skipped:
                                gr.Markdown(
                                    f"（{'、'.join(_picker_skipped)} 還沒有 anchor 圖，用 `generate_character.py anchors` 產生後會自動出現）",
                                    elem_classes="desk-hint",
                                )
                            with gr.Row(equal_height=True):
                                gr.Markdown("### 2. 姿勢", elem_classes="lab-step")
                                pick_pose_clear = gr.Button("清除姿勢", size="sm", scale=0)
                            pick_pose_gallery = gr.Gallery(
                                value=_gallery_value(picker_pose_items()),
                                columns=6,
                                height=270,
                                allow_preview=False,
                                object_fit="contain",
                                show_label=False,
                                buttons=[],
                            )
                            with gr.Row(equal_height=True):
                                gr.Markdown("### 3. 場景", elem_classes="lab-step")
                                pick_scene_clear = gr.Button("清除場景", size="sm", scale=0)
                            pick_scene_gallery = gr.Gallery(
                                value=_gallery_value(picker_scene_items("safe")),
                                columns=5,
                                height=230,
                                allow_preview=False,
                                object_fit="cover",
                                show_label=False,
                                buttons=[],
                            )
                        with gr.Column(scale=4, elem_classes="lab-card"):
                            gr.Markdown("### 生成設定與預覽", elem_classes="lab-step")
                            pick_checkpoint = gr.Dropdown(
                                CHECKPOINT_CHOICES, value=CHECKPOINT_DEFAULT, label="Checkpoint 模型"
                            )
                            with gr.Row():
                                pick_tier = gr.Radio(
                                    ["safe", "suggestive"],
                                    value="safe",
                                    label="內容分級（suggestive 含海灘/泳池場景）",
                                    scale=3,
                                )
                                # Distinct from every other tab's default (9000: 自訂生圖/GIF; 6001: AnimateDiff/SVD)
                                pick_seed = gr.Number(value=4001, label="Seed", precision=0, scale=2)
                            pick_extra = gr.Textbox(
                                label="補充描述（選填，中文會自動翻英文）",
                                lines=2,
                                placeholder="例如：手上拿著紙杯、戴著耳機",
                            )
                            pick_preview = gr.Textbox(
                                label="實際送出的 Prompt（即時預覽）",
                                lines=5,
                                interactive=False,
                            )
                            pick_notice = gr.Markdown("選一個場景或姿勢（或填補充描述）即可看到預覽。")
                            pick_force_local = gr.Checkbox(value=True, label=FORCE_LOCAL_LABEL)
                            pick_btn = gr.Button("🎯 生成圖片", variant="primary", elem_classes="lab-primary")
                            pick_output = gr.Image(label="結果")

                    _preview_inputs = [pick_char_state, pick_pose_state, pick_scene_state,
                                       pick_checkpoint, pick_tier, pick_extra]
                    _preview_outputs = [pick_preview, pick_notice]
                    pick_char_gallery.select(select_picker_character, inputs=None, outputs=pick_char_state).then(
                        update_picker_preview, inputs=_preview_inputs, outputs=_preview_outputs)
                    pick_pose_gallery.select(select_picker_pose, inputs=None, outputs=pick_pose_state).then(
                        update_picker_preview, inputs=_preview_inputs, outputs=_preview_outputs)
                    pick_scene_gallery.select(select_picker_scene, inputs=[pick_tier], outputs=pick_scene_state).then(
                        update_picker_preview, inputs=_preview_inputs, outputs=_preview_outputs)
                    pick_char_clear.click(
                        lambda: (None, gr.update(selected_index=None)), inputs=None,
                        outputs=[pick_char_state, pick_char_gallery]).then(
                        update_picker_preview, inputs=_preview_inputs, outputs=_preview_outputs)
                    pick_pose_clear.click(
                        lambda: (None, gr.update(selected_index=None)), inputs=None,
                        outputs=[pick_pose_state, pick_pose_gallery]).then(
                        update_picker_preview, inputs=_preview_inputs, outputs=_preview_outputs)
                    pick_scene_clear.click(
                        lambda: (None, gr.update(selected_index=None)), inputs=None,
                        outputs=[pick_scene_state, pick_scene_gallery]).then(
                        update_picker_preview, inputs=_preview_inputs, outputs=_preview_outputs)
                    pick_tier.change(
                        refresh_picker_scenes, inputs=pick_tier, outputs=[pick_scene_gallery, pick_scene_state]).then(
                        update_picker_preview, inputs=_preview_inputs, outputs=_preview_outputs)
                    pick_checkpoint.change(update_picker_preview, inputs=_preview_inputs, outputs=_preview_outputs)
                    pick_extra.change(update_picker_preview, inputs=_preview_inputs, outputs=_preview_outputs)
                    pick_btn.click(
                        generate_from_picker,
                        inputs=[pick_char_state, pick_pose_state, pick_scene_state, pick_checkpoint,
                                pick_tier, pick_seed, pick_extra, pick_force_local],
                        outputs=pick_output,
                        concurrency_id="gpu",
                    )

                with gr.Tab("🖼️ 自訂生圖", id="tab_custom"):
                    gr.Markdown(
                        "🛠️ **全參數進階生圖**：自由切換 SDXL／Pony／Z-Image／SD1.5、HQ 兩段式、ADetailer、ControlNet 骨架與 Pony 關鍵字。　"
                        "💡 局部重繪、自動修手腳、真實膚質、舊照修復與資料夾分析已獨立整理到上方「🩹 修圖與後製」分類；全域模型版本已移至「⚙️ 系統與排程」。",
                        elem_classes="lab-intro",
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="lab-card"):
                            gr.Markdown("### ① 核心輸入與模型", elem_classes="lab-step")
                            prompt = gr.Textbox(
                                label="Prompt",
                                lines=3,
                                placeholder="例如: sitting in a cozy library, reading a book, warm afternoon light",
                            )
                            translate_btn = gr.Button(
                                "🌐 翻譯成英文（CLIP 對中文支援不佳；已是英文不會更動）",
                                size="sm",
                            )
                            negative_prompt = gr.Textbox(label="額外負面詞（選填，一次性追加）", lines=1)
                            checkpoint_choice = gr.Dropdown(
                                CHECKPOINT_CHOICES, value=CHECKPOINT_DEFAULT, label="Checkpoint 模型"
                            )
                            capability_box = gr.Markdown(capability_notice(CHECKPOINT_DEFAULT)["value"])
                            resolution = gr.Radio(
                                RESOLUTION_CHOICES,
                                value=RESOLUTION_AUTO,
                                label="畫布比例（HQ：正方 1248²／直式 1056×1536／橫式 1536×1056）",
                            )
                            with gr.Row():
                                tier = gr.Radio(
                                    ["safe", "suggestive"],
                                    value="suggestive",
                                    label="內容分級（露骨內容一律封鎖）",
                                    scale=3,
                                )
                                seed = gr.Number(value=9000, label="Seed", precision=0, scale=2)
                            with gr.Row(equal_height=True):
                                custom_route = gr.Markdown()
                                custom_route_btn = gr.Button("🔄 重新判斷", size="sm", scale=0)
                            btn = gr.Button("🖼️ 開始生成", variant="primary", elem_classes="lab-primary")

                            with gr.Accordion("✨ 畫質與精修（預設已開啟 HQ 兩段式＋臉／手部精修）", open=False):
                                use_hq = gr.Checkbox(
                                    value=True,
                                    label="啟用 HQ 兩段式（低解析度 → ESRGAN 放大 → 細節重畫）",
                                    info="修正失真與 3D 感，並在有角色 LoRA 時自動套用；關閉則走單段式",
                                )
                                with gr.Row():
                                    hires_denoise = gr.Slider(
                                        0.2, 0.6, value=client.HIRES_DENOISE, step=0.05,
                                        label="Hires 重畫強度（建議 0.4）",
                                    )
                                    character_lora_strength = gr.Slider(
                                        0.0, 1.2, value=client.CHARACTER_LORA_STRENGTH, step=0.05,
                                        label="角色 LoRA 強度",
                                    )
                                use_facedetailer = gr.Checkbox(
                                    value=True,
                                    label="啟用臉部／手部精修（ADetailer）",
                                    info="生成後自動偵測臉＋手裁切放大重繪；HQ 模式可與骨架同時使用",
                                )
                                with gr.Row():
                                    face_denoise = gr.Slider(
                                        0.0, 1.0, value=client.FACEDETAILER_FACE_DENOISE, step=0.05,
                                        label="臉部精修強度",
                                    )
                                    hand_denoise = gr.Slider(
                                        0.0, 1.0, value=client.FACEDETAILER_HAND_DENOISE, step=0.05,
                                        label="手部精修強度",
                                    )
                                facedetailer_backend = gr.Radio(
                                    FACEDETAILER_BACKEND_CHOICES,
                                    value=FACEDETAILER_BACKEND_YOLO,
                                    label="臉部偵測方式（HQ 模式固定 YOLO）",
                                )

                            with gr.Accordion("👤 角色鎖臉、骨架姿勢與整圖參考（選填）", open=False):
                                with gr.Row():
                                    character = gr.Dropdown(CHARACTER_CHOICES, label="角色（選填）", value=NO_CHARACTER)
                                    anchor = gr.Dropdown([], label="Anchor 圖（選了角色才需要）")
                                with gr.Row():
                                    anchor_preview = gr.Image(label="Anchor 圖預覽", interactive=False, height=160)
                                    custom_anchor = gr.Image(
                                        label="或自行上傳身分參考圖（僅限虛構/AI 角色，禁止真人照片）",
                                        type="filepath",
                                        height=160,
                                    )
                                ip_weight = gr.Slider(
                                    0.0, 3.0, value=client.IP_ADAPTER_WEIGHT, step=0.05,
                                    label="IP-Adapter 權重（FaceID，有選角色才生效）",
                                )
                                gr.Markdown("#### 骨架姿勢控制（ControlNet）")
                                with gr.Row():
                                    pose_library = gr.Dropdown(
                                        [POSE_NONE] + pose_skeletons.list_names(),
                                        value=POSE_NONE,
                                        label="內建姿勢骨架庫（壓住文字壓不住的姿勢）",
                                    )
                                    controlnet_strength = gr.Slider(
                                        0.0, 1.5, value=client.CONTROLNET_STRENGTH, step=0.05,
                                        label="骨架控制強度",
                                    )
                                with gr.Row():
                                    skeleton_preview = gr.Image(label="骨架預覽", interactive=False, height=160)
                                    pose_reference = gr.Image(
                                        label="或自訂姿勢參考照（僅抽骨架，不保留身分）",
                                        type="filepath",
                                        height=160,
                                    )
                                gr.Markdown("#### 整圖參考重畫（img2img，不鎖臉）")
                                ref_image = gr.Image(
                                    label="整圖參考底圖（放圖會停用 Anchor、骨架、Hires 與精修；僅支援 SDXL / Pony）",
                                    type="filepath",
                                    height=180,
                                )
                                ref_denoise = gr.Slider(
                                    0.2, 0.9, value=0.55, step=0.05,
                                    label="重畫強度（0.4–0.6 最常用）",
                                )
                                pose_library.change(_pose_preview, inputs=pose_library, outputs=skeleton_preview)

                            with gr.Accordion("🏷️ 提示詞輔助（以圖生詞／Pony 關鍵字／風格詞預設）", open=False):
                                with gr.Accordion("📷 依圖片產生 Prompt（BLIP 描述 / WD14 標籤）", open=False):
                                    caption_upload = gr.Image(label="上傳圖片", type="filepath", height=200)
                                    with gr.Row():
                                        caption_btn = gr.Button("產生自然語言描述（BLIP）")
                                        tag_btn = gr.Button("產生 booru 標籤（WD14，Pony 適用）")
                                    caption_output = gr.Textbox(label="結果（已同步帶入 Prompt，可自行編輯）", lines=2, interactive=False)
                                with gr.Accordion("🔖 Pony 關鍵字點選器（必備 4 類 ＋ 其他 9 類）", open=False):
                                    gr.Markdown(
                                        f"{PONY_TAG_QUALITY_NOTE}\n\n"
                                        "非 Pony 系會自動收起 `score_*`、`source_*`、`rating_*`；自然語言也會自動推導 booru 標籤，這裡用於明確指定。",
                                        elem_classes="desk-hint",
                                    )
                                    pony_tag_groups = [
                                        gr.CheckboxGroup(
                                            pony_tags.choices(_cat),
                                            value=[],
                                            label=f"{'必備' if _cat['role'] == 'required' else '其他'}｜{_cat['name_zh']}",
                                            info=_cat["note_zh"],
                                        )
                                        for _cat in PONY_TAG_INITIAL
                                    ]
                                    pony_tag_preview_box = gr.Textbox(
                                        label="會加進去的內容（唯讀預覽）",
                                        value=PONY_TAG_PREVIEW_HINT,
                                        lines=3,
                                        interactive=False,
                                    )
                                    with gr.Row():
                                        pony_tag_append_btn = gr.Button("加入 Prompt", variant="secondary")
                                        pony_tag_clear_btn = gr.Button("清除勾選", size="sm", scale=0)
                                with gr.Accordion("🎨 風格正／負面詞預設（可一鍵切換 18–25 歲清新成年風格）", open=False):
                                    gr.Markdown(
                                        "覺得臉偏成熟或法令紋太重時可切「✨ 清新成年」；年齡與露骨封鎖詞永遠強制套用、無法移除。",
                                        elem_classes="desk-hint",
                                    )
                                    style_preset = gr.Radio(
                                        ["預設寫實（顆粒肌理）", "✨ 清新成年（18–25 歲，不顯老）"],
                                        value="預設寫實（顆粒肌理）",
                                        label="快速風格預設",
                                    )
                                    style_positive = gr.Textbox(label="風格正面詞", value=gc.REALISTIC_STYLE, lines=2)
                                    style_negative = gr.Textbox(label="風格負面詞", value=gc.REALISTIC_NEGATIVE, lines=2)

                                    def _apply_style_preset(choice):
                                        if "18–25" in (choice or ""):
                                            return gc.FRESH_ADULT_STYLE, gc.FRESH_ADULT_NEGATIVE
                                        return gc.REALISTIC_STYLE, gc.REALISTIC_NEGATIVE

                                    style_preset.change(
                                        fn=_apply_style_preset,
                                        inputs=[style_preset],
                                        outputs=[style_positive, style_negative],
                                    )

                            with gr.Accordion("⚙️ 進階選項與模型選用指南（LoRA／RunPod／資源建議）", open=False):
                                lora_strength = gr.Slider(
                                    0.0, 3.0, value=0.0, step=0.1,
                                    label="寫實風格 LoRA 強度（僅 Juggernaut 用，Pony 系建議 0）",
                                )
                                use_cloud = gr.Checkbox(
                                    value=False,
                                    label="用 RunPod 雲端 GPU 生成（需先在「☁️ 雲端算力 → ☁️ 雲端影片」設定 endpoint 與 RUNPOD_API_KEY）",
                                )
                                custom_force_local = gr.Checkbox(value=True, label=FORCE_LOCAL_LABEL)
                                gr.Markdown(
                                    "**模型選用速查**：\n"
                                    "- **SDXL / Pony 系列**：支援 Anchor 鎖臉、骨架控制、臉／手精修；Pony 品質標籤會自動補上。\n"
                                    "- **Z-Image Turbo**：純文字寫實度、手部與中文字最強，可直接打中文，但不支援鎖臉／骨架／精修。\n"
                                    "- **SD1.5 系列**：原生 512×768 純文字生圖，不支援鎖臉／骨架／精修。",
                                    elem_classes="desk-hint",
                                )
                        with gr.Column(scale=7):
                            output = gr.Image(label="生成結果", type="filepath", height=640)

                    character.change(refresh_anchors, inputs=character, outputs=[anchor, anchor_preview])
                    anchor.change(lambda path: path, inputs=anchor, outputs=anchor_preview)
                    _pony_tag_inputs = pony_tag_groups + [tier, checkpoint_choice]
                    checkpoint_choice.change(reset_resolution_for_sd15, inputs=checkpoint_choice, outputs=resolution).then(
                        pony_tag_refresh, inputs=_pony_tag_inputs, outputs=pony_tag_groups).then(
                        pony_tag_preview, inputs=_pony_tag_inputs, outputs=pony_tag_preview_box).then(
                        capability_notice, inputs=checkpoint_choice, outputs=capability_box)
                    tier.change(pony_tag_refresh, inputs=_pony_tag_inputs, outputs=pony_tag_groups).then(
                        pony_tag_preview, inputs=_pony_tag_inputs, outputs=pony_tag_preview_box)
                    for _group in pony_tag_groups:
                        _group.change(pony_tag_preview, inputs=_pony_tag_inputs, outputs=pony_tag_preview_box)
                    pony_tag_append_btn.click(
                        pony_tag_append,
                        inputs=pony_tag_groups + [tier, checkpoint_choice, prompt, negative_prompt],
                        outputs=[prompt, negative_prompt],
                    )
                    pony_tag_clear_btn.click(
                        pony_tag_clear, inputs=None, outputs=pony_tag_groups + [pony_tag_preview_box])
                    caption_btn.click(caption_uploaded_image, inputs=caption_upload, outputs=[caption_output, prompt])
                    tag_btn.click(tag_uploaded_image, inputs=caption_upload, outputs=[caption_output, prompt])
                    translate_btn.click(translate_prompt_to_english, inputs=prompt, outputs=prompt)
                    btn.click(
                        generate,
                        inputs=[character, anchor, custom_anchor, prompt, tier, negative_prompt, seed, ip_weight,
                                pose_reference, pose_library, controlnet_strength, resolution, use_hq, hires_denoise,
                                character_lora_strength, use_facedetailer, face_denoise, hand_denoise,
                                facedetailer_backend, style_positive, style_negative, checkpoint_choice, lora_strength,
                                use_cloud, custom_force_local, ref_image, ref_denoise],
                        outputs=output,
                        concurrency_id="gpu",
                    )
                    _custom_route_inputs = [checkpoint_choice, use_hq, pose_library, pose_reference, use_cloud,
                                            custom_force_local]
                    for _source in (use_hq, pose_library, pose_reference, use_cloud, custom_force_local):
                        _source.change(custom_route_preview, inputs=_custom_route_inputs, outputs=custom_route)
                    checkpoint_choice.change(custom_route_preview, inputs=_custom_route_inputs, outputs=custom_route)
                    custom_route_btn.click(custom_route_preview, inputs=_custom_route_inputs, outputs=custom_route)
                    demo.load(custom_route_preview, inputs=_custom_route_inputs, outputs=custom_route)

        # =====================================================================
        # 2. 🩹 修圖與後製（獨立整理：換臉 → 局部重繪 → 自動修手腳 → 真實膚質 → 舊照修復 → 批次分析）
        # =====================================================================
        with gr.Tab("🩹 修圖與後製", id="cat_edit"):
            with gr.Tabs(elem_classes="lab-sub-tabs") as edit_tabs:
                with gr.Tab("🔄 換臉（虛構角色）") as fs_tab:
                    gr.Markdown(
                        "🔄 **虛構角色換臉**（InsightFace inswapper_128，CPU 約 1–2 秒）：兩張圖均須為虛構／AI 成人角色（禁止真人照片），授權僅限非商用研究。",
                        elem_classes="lab-intro",
                    )
                    fs_status = gr.Markdown(face_swap_status())
                    fs_target_origin = gr.State("")  # where the picture in the box came from, when it was the gallery
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="lab-card"):
                            gr.Markdown("### ① 要換臉的目標圖", elem_classes="lab-step")
                            fs_target = gr.Image(
                                label="目標圖（可從圖庫點「🔄 拿來換臉」，或自行上傳）",
                                type="filepath",
                                height=320,
                            )  # fmt: skip
                            fs_which = gr.Dropdown(FS_WHICH_CHOICES, value="largest", label="換圖裡的哪張臉")
                            fs_check = gr.Markdown()
                            with gr.Accordion("🔎 從圖庫挑適合換臉的圖（正面／嘴閉合／臉夠大優先）", open=False):
                                with gr.Row(equal_height=True):
                                    fs_find_count = gr.Dropdown(FS_FIND_COUNTS, value=50, label="看最新幾張", scale=1)
                                    fs_find_kind = gr.Radio(GALLERY_IMAGE_CHOICES, value="final", label="看哪一張", scale=2)
                                    fs_find_btn = gr.Button("🔎 找", scale=1)
                                fs_find_status = gr.Markdown()
                                fs_cands = gr.Gallery(
                                    columns=4, height=260, allow_preview=False, object_fit="cover", show_label=False
                                )  # fmt: skip
                                fs_cand_paths = gr.State([])
                            gr.Markdown("### ② 來源臉", elem_classes="lab-step")
                            fs_source_mode = gr.Radio(FS_SOURCE_CHOICES, value="anchor", label="臉從哪裡來")
                            with gr.Row():
                                fs_character = gr.Dropdown(CHARACTER_CHOICES, label="角色", value=NO_CHARACTER)
                                fs_anchor = gr.Dropdown([], label="Anchor 圖")
                            with gr.Row():
                                fs_anchor_preview = gr.Image(label="Anchor 預覽", interactive=False, height=150)
                                fs_upload = gr.Image(label="或上傳來源臉（須勾聲明）", type="filepath", height=150)
                            fs_source_check = gr.Markdown()
                            with gr.Accordion("🩹 修正變形（膚色、嘴、眼睛；預設已啟用自動修正）", open=False):
                                gr.Markdown(
                                    "膚色校正不影響相似度；嘴內換回原圖約降 0.02–0.05；眼睛換回原圖約降 0.05–0.07。",
                                    elem_classes="desk-hint",
                                )  # fmt: skip
                                fs_fix_color = gr.Checkbox(value=True, label="膚色校正（貼近原圖膚色）")
                                with gr.Row():
                                    fs_fix_mouth = gr.Dropdown(FS_MOUTH_CHOICES, value="auto", label="嘴部處理")
                                    fs_fix_eyes = gr.Dropdown(FS_EYES_CHOICES, value="auto", label="眼睛處理")
                            with gr.Accordion("✨ 清晰度與角度強化（Z-Image 重畫 / GFPGAN / 角度校正）", open=False):
                                with gr.Row():
                                    fs_refine = gr.Checkbox(value=False, label="換完用 Z-Image 重畫（需 ComfyUI，約 30 秒）")
                                    fs_refine_denoise = gr.Slider(0.1, 0.4, value=0.15, step=0.05, label="重畫強度")
                                with gr.Row():
                                    fs_restore_model = gr.Dropdown([("不修復", "none"), *face_restore.CHOICES], value="none", label="臉部修復模型")
                                    fs_restore_strength = gr.Slider(0.2, 1.0, value=0.7, step=0.1, label="修復強度（折衷 0.7）")
                                fs_enact = gr.Checkbox(value=False, label="用角度／表情校正換臉")
                                fs_enact_status = gr.Markdown(face_enact_status())
                            fs_declared = gr.Checkbox(value=False, label=f"聲明：{face_swap.DECLARATION}（上傳的圖才需要）")
                            fs_btn = gr.Button("🔄 開始換臉", variant="primary", elem_classes="lab-primary")
                        with gr.Column(scale=7):
                            fs_result = gr.Image(label="換臉結果", interactive=False, height=540)
                            fs_info = gr.Markdown()
                            with gr.Accordion("📋 執行過程（即時更新）", open=True):
                                fs_log = gr.Textbox(show_label=False, lines=8, max_lines=16, autoscroll=True, interactive=False)
                    fs_character.change(refresh_anchors, inputs=fs_character, outputs=[fs_anchor, fs_anchor_preview])
                    fs_character.change(lambda c: "anchor" if c and c != NO_CHARACTER else gr.update(),
                                        inputs=fs_character, outputs=fs_source_mode)  # fmt: skip
                    fs_upload.upload(lambda: "upload", inputs=None, outputs=fs_source_mode)
                    fs_anchor.change(lambda path: path, inputs=fs_anchor, outputs=fs_anchor_preview)
                    fs_target.change(face_swap_check, inputs=[fs_target, fs_which], outputs=fs_check, show_progress="hidden")
                    fs_which.change(face_swap_check, inputs=[fs_target, fs_which], outputs=fs_check, show_progress="hidden")
                    fs_find_btn.click(face_swap_find, inputs=[fs_find_count, fs_find_kind],
                                      outputs=[fs_cands, fs_cand_paths, fs_find_status])  # fmt: skip
                    fs_cands.select(face_swap_pick, inputs=fs_cand_paths, outputs=[fs_target, fs_target_origin])
                    fs_target.upload(lambda: "", inputs=None, outputs=fs_target_origin)
                    fs_target.clear(lambda: "", inputs=None, outputs=fs_target_origin)
                    fs_btn.click(
                        face_swap_run,
                        inputs=[fs_target, fs_target_origin, fs_source_mode, fs_character, fs_anchor, fs_upload, fs_which, fs_declared,
                                fs_refine, fs_refine_denoise, fs_fix_color, fs_fix_mouth, fs_fix_eyes, fs_enact, fs_restore_model, fs_restore_strength],
                        outputs=[fs_result, fs_info, fs_log],
                        concurrency_id="gpu",
                        show_progress="minimal",  # the full overlay covers the live log box this tab streams into
                    )  # fmt: skip
                    for _fs_source_event in (fs_upload.upload, fs_upload.clear, fs_anchor.change, fs_source_mode.input):
                        _fs_source_event(face_swap_source_check, inputs=[fs_source_mode, fs_character, fs_anchor, fs_upload],
                                         outputs=fs_source_check, show_progress="hidden")  # fmt: skip
                    fs_tab.select(face_swap_status, inputs=None, outputs=fs_status)
                    fs_tab.select(face_enact_status, inputs=None, outputs=fs_enact_status)

                with gr.Tab("🖌️ 局部重繪（塗遮罩）", id="tab_inpaint"):
                    gr.Markdown(
                        "🖌️ **手動塗遮罩修部位**：用筆刷塗掉壞掉的手／部位再描述要變成什麼，其餘像素維持原樣。沿用「🖼️ 自訂生圖」的模型／Seed／風格設定（僅支援 SDXL / Pony）。",
                        elem_classes="lab-intro",
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=6, elem_classes="lab-card"):
                            inpaint_editor = gr.ImageEditor(
                                type="filepath",
                                label="要修的圖（用白色筆刷塗要重畫的部位）",
                                brush=gr.Brush(colors=["#ffffff"], default_color="#ffffff", color_mode="fixed"),
                                sources=["upload", "clipboard"],
                                layers=True,
                                height=500,
                            )
                            inpaint_prompt = gr.Textbox(
                                label="塗起來的部位要變成什麼（英文，例如 a hand with five fingers, holding a cup）",
                                lines=2,
                            )
                            with gr.Row():
                                inpaint_denoise = gr.Slider(
                                    0.3, 1.0, value=0.5, step=0.05,
                                    label="重畫強度",
                                    info="結構壞掉 0.7–0.9；只修細節 0.4–0.6",
                                )
                                inpaint_grow = gr.Slider(
                                    0, 128, value=12, step=2,
                                    label="遮罩向外擴張（像素）",
                                )
                            with gr.Row():
                                inpaint_reshape = gr.Checkbox(
                                    value=False,
                                    label="改變部位大小／形狀（清空重畫，強度 1.0）",
                                )
                                inpaint_fooocus = gr.Checkbox(
                                    value=False,
                                    label="用 Fooocus 修補模型（接縫與光影更自然）",
                                    info=r"需要 ComfyUI-Inpaint-Nodes 與 models\inpaint 的 Fooocus 檔案",
                                )
                            inpaint_mosaic = gr.Checkbox(
                                value=False,
                                label="馬賽克修復模式（自動對齊邊緣、清除方塊並以周圍像素對色）",
                                info="大略塗過馬賽克即可，Prompt 可留空或補充描述",
                            )
                            with gr.Accordion("⚙️ 進階邊緣柔化設定（預設自動自適應）", open=False):
                                inpaint_adaptive = gr.Checkbox(
                                    value=True,
                                    label="依圖片自適應柔化（取消勾選才套用下方手動滑桿）",
                                )
                                with gr.Row():
                                    inpaint_feather = gr.Slider(0, 31, value=8, step=1, label="接縫柔化（像素）")
                                    inpaint_soften = gr.Slider(0, 6, value=1, step=1, label="重畫部分柔化（0=原樣）")
                            inpaint_btn = gr.Button("🖌️ 重畫塗起來的部分", variant="primary", elem_classes="lab-primary")
                        with gr.Column(scale=6):
                            inpaint_output = gr.Image(label="局部重繪結果", type="filepath", height=620)

                with gr.Tab("🤖 自動修手腳（Qwen）", id="tab_autoinpaint"):
                    gr.Markdown(
                        "🤖 **Qwen 自動偵測並批次修手腳**：本機視覺 Qwen 自動框出畫壞的手臂／手腳（最多 "
                        f"{auto_inpaint.MAX_REGIONS} 處）並產生多個候選版本讓你點選留用，臉部與其他區域不變動。沿用「🖼️ 自訂生圖」的模型／Seed／風格設定。",
                        elem_classes="lab-intro",
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="lab-card"):
                            ai_image = gr.Image(label="要修的圖", type="filepath", height=320)
                            ai_use_btn = gr.Button("➡️ 取用「🖼️ 自訂生圖」的結果", size="sm")
                            with gr.Row():
                                ai_variants = gr.Slider(1, auto_inpaint.MAX_VARIANTS, value=3, step=1, label="候選版本數")
                                ai_denoise = gr.Slider(0.3, 1.0, value=0.5, step=0.05, label="重畫強度")
                            ai_grow = gr.Slider(0, 128, value=12, step=2, label="遮罩向外擴張（像素）")
                            ai_fooocus = gr.Checkbox(
                                value=False,
                                label="用 Fooocus 修補模型（接縫、膚色、光影較自然）",
                                info=r"需要 ComfyUI-Inpaint-Nodes 與 models\inpaint 裡的 Fooocus 檔案",
                            )
                            with gr.Row():
                                ai_btn = gr.Button("🤖 開始自動重繪", variant="primary", elem_classes="lab-primary")
                                ai_stop_btn = gr.Button("⏹ 停止", variant="stop")
                            ai_status = gr.Markdown()
                            with gr.Accordion("📋 執行過程", open=False):
                                ai_log = gr.Textbox(show_label=False, lines=8, max_lines=14, interactive=False, autoscroll=True)
                        with gr.Column(scale=7):
                            ai_wall = gr.Gallery(
                                label="重畫候選結果（點圖＝留用／取消）",
                                columns=3,
                                height=360,
                                object_fit="contain",
                                allow_preview=False,
                            )
                            ai_kept_gallery = gr.Gallery(
                                label="已留用清單",
                                columns=3,
                                height=220,
                                object_fit="contain",
                                allow_preview=False,
                            )
                            ai_kept_text = gr.Markdown()
                            ai_save_btn = gr.Button("💾 存下留用的圖", variant="primary")
                            ai_paths = gr.State([])
                            ai_kept = gr.State([])

                with gr.Tab("✨ 臉部真實膚質", id="tab_realism"):
                    gr.Markdown(
                        "✨ **消除 AI 塑膠臉**：偵測畫面中的臉（最多 4 張）以 Z-Image 低強度補上毛孔與自然膚色細節再貼回，自動比對相似度避免變臉，臉以外像素完全不動。",
                        elem_classes="lab-intro",
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="lab-card"):
                            fr_image = gr.Image(label="要修正膚質的圖", type="filepath", height=420)
                            fr_strength = gr.Radio(
                                [("輕（保守，最像原本）", "light"), ("中（推薦）", "medium"), ("強（質感明顯，較易變臉）", "strong")],
                                value="medium",
                                label="質感強度",
                            )
                            fr_btn = gr.Button("✨ 修正臉的質感", variant="primary", elem_classes="lab-primary")
                        with gr.Column(scale=7):
                            fr_output = gr.Image(label="修正結果", type="filepath", height=520)
                            fr_status = gr.Markdown()

                with gr.Tab("🖼️ 舊照片／低畫質修復", id="tab_restore"):
                    gr.Markdown(
                        "🖼️ **老照片與低畫質修復（純 CPU，不佔顯卡）**：自動提亮 → 色彩修正 → EDSR 放大 → 臉部修復 → 刮痕去除，原圖不會被覆蓋。",
                        elem_classes="lab-intro",
                    )
                    with gr.Accordion("📖 修復建議（解析度低／黑白照／刮痕處理）", open=False):
                        gr.Markdown(
                            "- 單純解析度低的照片，臉部修復建議選「不修」（實測加了較容易不像本人）；黑白照片修完仍維持黑白。\n"
                            "- **刮痕和灰塵**：自動偵測可能誤把髮絲或電線當刮痕，請看右下角「修補範圍」確認；想要最準確請展開「手動塗要修的地方」。"
                        )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="lab-card"):
                            rs_image = gr.Image(label="舊照片／低畫質圖片", type="filepath", height=280)
                            with gr.Row():
                                rs_color = gr.Radio(
                                    [("不改顏色", "off"), ("自動（褪色才改）", "auto"), ("強（一定改）", "strong")],
                                    value="auto",
                                    label="色彩修正",
                                )
                                rs_scale = gr.Radio(
                                    [("不放大", 1), ("2 倍", 2), ("4 倍", 4)],
                                    value=2,
                                    label=f"放大（長邊 >{restore_photo.MAX_UPSCALE_SIDE}px 不放大）",
                                )
                            with gr.Row():
                                rs_face = gr.Radio(
                                    [("不修", "none"), ("GFPGAN（可商用）", "gfpgan"), ("CodeFormer（非商用）", "codeformer")],
                                    value="gfpgan",
                                    label="臉部修復",
                                )
                                rs_strength = gr.Slider(0.1, 1.0, value=0.7, step=0.05, label="臉部修復強度（越低越像原圖）")
                            with gr.Row():
                                rs_brighten = gr.Checkbox(label="曝光不足時自動提亮", value=True)
                                rs_small = gr.Checkbox(
                                    label=f"小臉也照修（<{restore_photo.MIN_FACE_PX}px，易變臉）",
                                    value=False,
                                )
                            rs_scratches = gr.Radio(
                                [("不去除", "off"), ("輕（誤判最少）", "light"), ("一般", "normal"), ("強（誤判較多）", "strong")],
                                value="off",
                                label="刮痕與灰塵（自動偵測）",
                            )
                            with gr.Accordion("🖌️ 或：手動塗要修的刮痕／破損（比自動偵測可靠）", open=False):
                                rs_editor = gr.ImageEditor(
                                    type="filepath",
                                    label="上傳照片後用筆刷塗刮痕；有塗的話會改用這張圖",
                                    brush=gr.Brush(colors=["#ffffff"], default_color="#ffffff", color_mode="fixed"),
                                    sources=["upload", "clipboard"],
                                    layers=True,
                                    height=460,
                                )
                            rs_btn = gr.Button("🖼️ 開始修復照片", variant="primary", elem_classes="lab-primary")
                        with gr.Column(scale=7):
                            rs_output = gr.Image(label="修復結果", type="filepath", height=480)
                            with gr.Accordion("🔍 修補範圍遮罩（白色＝被去除的刮痕／灰塵）", open=False):
                                rs_mask = gr.Image(show_label=False, type="filepath", height=320)
                            rs_status = gr.Markdown()

                with gr.Tab("📂 批次分析資料夾", id="tab_batch_analyze") as ib_acc:
                    gr.Markdown(
                        "📂 **資料夾批次分類＋反推 Prompt（只讀不生圖、不改原檔）**：先選只放自己生成的虛構成人圖資料夾 → 點圖選取 → 依臉偵測分類構圖並用視覺 Qwen 依已裝模型各寫一份 Prompt 存成報告。",
                        elem_classes="lab-intro",
                    )
                    with gr.Row(equal_height=True, elem_classes="lab-toolbar"):
                        ib_cwd = gr.Textbox(
                            label="【必選】資料夾路徑（按右側選擇，或貼路徑按 Enter）",
                            scale=5,
                            placeholder=r"例如 D:\AI-Image-Lab\outputs",
                        )
                        ib_pick_btn = gr.Button("📁 選擇資料夾", scale=1, min_width=130)
                        ib_max = gr.Slider(
                            1, image_batch.HARD_MAX_IMAGES, value=image_batch.MAX_IMAGES, step=1,
                            label="單次上限張數", scale=2,
                        )
                    ib_info = gr.Markdown()
                    with gr.Row(equal_height=True):
                        ib_sel_text = gr.Markdown()
                        ib_all_btn = gr.Button("全選（至上限）", size="sm", scale=0, min_width=130)
                        ib_none_btn = gr.Button("全部取消", size="sm", scale=0, min_width=110)
                    ib_wall = gr.Gallery(
                        label="圖牆：點圖＝選取／取消（名稱前有 ✔ 會分析）",
                        columns=5,
                        height=380,
                        object_fit="contain",
                        allow_preview=False,
                        interactive=False,
                    )
                    ib_files = gr.State([])
                    ib_selected = gr.State([])
                    with gr.Column(elem_classes="lab-card"):
                        gr.Markdown("### ⚠️ 必選聲明與分析選項", elem_classes="lab-step")
                        ib_attest = gr.Checkbox(value=False, label="【必選】" + image_batch.ATTEST_LABEL)
                        with gr.Row():
                            ib_prompts = gr.Checkbox(value=True, label="用 Qwen 看圖寫 Prompt（取消則只做構圖分類）")
                            ib_photoreal = gr.Checkbox(
                                value=False,
                                label="寫實風格不因「像真人照片」跳過（截圖／露骨／疑似未成年仍一律跳過）",
                            )
                        with gr.Row():
                            ib_btn = gr.Button("📂 開始批次分析", variant="primary", elem_classes="lab-primary")
                            ib_stop_btn = gr.Button("⏹ 停止", variant="stop")
                    ib_status = gr.Markdown()
                    ib_gallery = gr.Gallery(
                        label="結果縮圖（對應下表，完整比例不裁切）",
                        columns=4,
                        height=420,
                        object_fit="contain",
                        allow_preview=True,
                        interactive=False,
                    )
                    ib_table = gr.Dataframe(headers=IMAGE_BATCH_HEADERS, interactive=False, wrap=True)
                    with gr.Accordion("📋 執行過程", open=False):
                        ib_log = gr.Textbox(show_label=False, lines=8, max_lines=14, interactive=False, autoscroll=True)

        # =====================================================================
        # 3. 🎬 影片與剪輯（導演台 → 本機 H3 → 對嘴 → AnimateDiff → SVD → GIF）
        # =====================================================================
        with gr.Tab("🎬 影片與剪輯", id="cat_video"):
            with gr.Tabs(elem_classes="lab-sub-tabs") as video_tabs:
                with gr.Tab("🎬 導演台") as desk_tab:
                    _desk_items, _desk_paths = desk_library()
                    with gr.Column(elem_classes="dk-app"):
                        with gr.Row(elem_classes="desk-toolbar dk-top", equal_height=True):
                            gr.Markdown("### 🎬 導演台", elem_classes="dk-brand")
                            desk_summary = gr.Markdown("還沒有片段", elem_classes="dk-chips")
                            desk_template = gr.Dropdown(choices=list(H3_DESK_TEMPLATES), value=None, label="範本",
                                                        scale=3, container=False)  # fmt: skip
                            desk_template_btn = gr.Button("套用範本", size="sm", scale=1)
                            cut_btn = gr.Button("🎬 輸出成片", variant="primary", scale=2)
                        desk_template_info = gr.Markdown(
                            "「鏡頭」是時間軸上的片段：到「素材」點縮圖（或直接拖進時間軸）加入，在時間軸上拖曳換順序、拉邊緣修剪、"
                            "✂ 分割、✕ 刪除；右邊加文字、疊圖、音效、字卡、配樂，或請 Qwen 幫忙寫字句 → 輸出成片"
                            "（ffmpeg，不用 GPU；每支片段自動對齊音量，整支 −14 LUFS，1080×1920）。", elem_classes="desk-hint")
                        with gr.Row(equal_height=False, elem_classes="dk-stage"):
                            with gr.Column(scale=3, min_width=270, elem_classes="desk-panel desk-library"):
                                with gr.Tabs():
                                    with gr.Tab("鏡頭", id="shots"):
                                        gr.HTML("", elem_id="dk-shots", apply_default_css=False)
                                    with gr.Tab("素材", id="media"):
                                        desk_library_gallery = gr.Gallery(
                                            value=_desk_items, columns=3, height=430, allow_preview=False,
                                            object_fit="cover", show_label=True,
                                            label=f"素材庫｜共 {_DESK_VIEW['total']} 個｜第 {_DESK_VIEW['page']} / "
                                                  f"{_DESK_VIEW['pages']} 頁（每頁 {_DESK_VIEW['size']} 個）")  # fmt: skip
                                        with gr.Row():
                                            desk_size = gr.Dropdown(DESK_PAGE_SIZES, value=_DESK_VIEW["size"],
                                                                    label="每頁幾個", scale=2, min_width=90)
                                            desk_page = gr.Number(label="頁碼", value=_DESK_VIEW["page"], precision=0,
                                                                  minimum=1, scale=2, min_width=80)
                                        with gr.Row():
                                            desk_first_btn = gr.Button("⏮", size="sm", min_width=40)
                                            desk_prev_btn = gr.Button("◀ 上一頁", size="sm")
                                            desk_next_btn = gr.Button("下一頁 ▶", size="sm")
                                            desk_last_btn = gr.Button("⏭", size="sm", min_width=40)
                                        desk_refresh_btn = gr.Button("🔄 重新整理", size="sm")
                                    with gr.Tab("匯入", id="import"):
                                        desk_upload_files = gr.File(
                                            label="拖檔案進來或點一下選檔（影片、圖片、音訊，可多選）", file_count="multiple",
                                            file_types=["video", "image", "audio"])  # fmt: skip
                                        desk_import_text = gr.Textbox(
                                            label="或貼上檔案／資料夾路徑（多個用 ; 分開）", placeholder=r"D:\素材\clip.mp4 或 D:\素材")
                                        desk_import_btn = gr.Button("📂 從路徑匯入", size="sm")
                                        desk_import_info = gr.Markdown(f"匯入的檔案會複製到 `{od.imports_dir()}`")
                            with gr.Column(scale=5, min_width=320, elem_classes="desk-monitor"):
                                with gr.Tabs() as desk_monitor_tabs:
                                    with gr.Tab("來源", id="source"):
                                        desk_preview = gr.Video(height=460, elem_id="dk-source", show_label=False)
                                    with gr.Tab("節目", id="program"):
                                        desk_program = gr.Video(height=460, elem_id="dk-program", show_label=False)
                                gr.HTML("", elem_id="dk-transport", js_on_load=DESK_STAGE_JS, apply_default_css=False)
                            with gr.Column(scale=3, min_width=280, elem_classes="desk-panel"):
                                with gr.Tabs() as desk_right_tabs:
                                    with gr.Tab("片段", id="clip"):
                                        desk_sel_info = gr.Markdown("點下方時間軸的片段來編輯它")
                                        desk_transition = gr.Dropdown(
                                            choices=list(H3_DESK_TRANSITIONS), value=H3_DESK_TRANSITIONS[0],
                                            label="進場轉場（FFmpeg 9 xfade）", interactive=False)  # fmt: skip
                                        desk_image_secs = gr.Slider(0.5, 15, value=3, step=0.5, label="圖片秒數",
                                                                    visible=False)
                                        with gr.Row():
                                            desk_trim_in = gr.Number(label="入點（從第幾秒開始用）", precision=2, step=0.1,
                                                                     visible=False, min_width=90)
                                            desk_trim_out = gr.Number(label="出點（用到第幾秒）", precision=2, step=0.1,
                                                                      visible=False, min_width=90)
                                        with gr.Row():
                                            desk_speed = gr.Slider(0.25, 4.0, value=1.0, step=0.05, label="速度（倍速）")
                                            desk_fit = gr.Dropdown(
                                                choices=list(_director_pro.FIT_MODES),
                                                value=_director_pro.DEFAULT_FIT, label="畫面填滿方式",
                                            )
                                        with gr.Row():
                                            desk_reverse = gr.Checkbox(value=False, label="倒放（Reverse）")
                                            desk_hflip = gr.Checkbox(value=False, label="水平翻轉")
                                        desk_motion = gr.Dropdown(
                                            choices=list(_ae_motion.CAMERA_KEYFRAMES),
                                            value=_ae_motion.DEFAULT_CAMERA_KEYFRAME,
                                            label="AE 鏡頭動態關鍵幀",
                                        )
                                        desk_fx_apply_btn = gr.Button("✅ 套用速度／畫面／動態設定", size="sm", variant="primary")
                                        with gr.Row():
                                            desk_left_btn = gr.Button("◀ 前移", size="sm")
                                            desk_right_btn = gr.Button("後移 ▶", size="sm")
                                        with gr.Row():
                                            desk_remove_btn = gr.Button("🗑 移除", size="sm", variant="stop")
                                            desk_clear_btn = gr.Button("清空全部", size="sm")
                                    with gr.Tab("調色", id="color"):
                                        gr.Markdown("參考 DaVinci Color / Lumetri：監看器即時預覽，輸出時由 FFmpeg 燒入。",
                                                    elem_classes="desk-hint")
                                        desk_color_preset = gr.Dropdown(
                                            choices=list(_director_pro.COLOR_PRESETS),
                                            value=_director_pro.DEFAULT_COLOR_PRESET, label="電影調色預設（LUT 風格）",
                                        )
                                        desk_brightness = gr.Slider(-0.5, 0.5, value=0.0, step=0.02, label="亮度")
                                        desk_contrast = gr.Slider(0.5, 2.0, value=1.0, step=0.02, label="對比度")
                                        desk_saturation = gr.Slider(0.0, 2.5, value=1.0, step=0.05, label="飽和度")
                                        desk_sharpen = gr.Slider(0.0, 2.0, value=0.0, step=0.1, label="銳利化（unsharp）")
                                        with gr.Row():
                                            desk_vignette = gr.Checkbox(value=False, label="暗角（Vignette）")
                                            desk_denoise = gr.Checkbox(value=False, label="畫面降噪（hqdn3d）")
                                        with gr.Row():
                                            desk_color_apply_btn = gr.Button("✅ 套用到這段", size="sm", variant="primary")
                                            desk_color_all_btn = gr.Button("套用全部", size="sm")
                                            desk_color_reset_btn = gr.Button("重設", size="sm")
                                    with gr.Tab("文字", id="text"):
                                        desk_text = gr.Textbox(label="文字", placeholder="例如：今天跟她去哪？")
                                        with gr.Row():
                                            desk_text_start = gr.Number(value=0, label="開始秒")
                                            desk_text_end = gr.Number(value=2.5, label="結束秒")
                                        with gr.Row():
                                            desk_text_pos = gr.Radio(["上方", "中間", "下方"], value="上方", label="位置")
                                            desk_text_size = gr.Radio(["小", "中", "大"], value="中", label="大小")
                                        with gr.Row():
                                            desk_text_anim = gr.Dropdown(
                                                choices=list(_ae_motion.TEXT_ANIMATIONS),
                                                value=_ae_motion.DEFAULT_TEXT_ANIM,
                                                label="AE 動畫",
                                            )
                                            desk_text_style = gr.Dropdown(
                                                choices=list(_ae_motion.TEXT_STYLE_PRESETS),
                                                value=_ae_motion.DEFAULT_TEXT_STYLE,
                                                label="文字樣式",
                                            )
                                        with gr.Row():
                                            desk_text_add = gr.Button("＋ 加到文字軌", size="sm", variant="primary")
                                            desk_text_undo_btn = gr.Button("↶ 移除最後一段", size="sm")
                                        with gr.Accordion("🎙️ Whisper 自動上字幕", open=False):
                                            gr.Markdown(f"**偵測狀態**：{_whisper_sub.status_summary()}",
                                                        elem_classes="desk-hint")
                                            with gr.Row():
                                                desk_wh_lang = gr.Dropdown(
                                                    choices=list(_whisper_sub.LANGUAGES),
                                                    value=_whisper_sub.DEFAULT_LANGUAGE_LABEL, label="語言",
                                                )
                                                desk_wh_model = gr.Dropdown(
                                                    choices=list(_whisper_sub.MODEL_SIZES),
                                                    value=_whisper_sub.DEFAULT_MODEL_SIZE, label="模型大小",
                                                )
                                            desk_wh_backend = gr.Dropdown(
                                                choices=list(_whisper_sub.BACKENDS),
                                                value=_whisper_sub.DEFAULT_BACKEND, label="辨識後端",
                                            )
                                            desk_wh_model_path = gr.Textbox(
                                                label="指定模型路徑（選填）",
                                                placeholder=r"例如 D:\AI-Image-Lab\models\whisper\ggml-small.bin",
                                            )
                                            desk_wh_download = gr.Checkbox(
                                                value=False,
                                                label="允許下載 Whisper .pt 模型（首次約 140～460 MB 到快取）",
                                            )
                                            with gr.Row():
                                                desk_wh_clip_btn = gr.Button("🎙️ 辨識選中片段", size="sm", variant="primary")
                                                desk_wh_all_btn = gr.Button("🎬 辨識整條時間軸", size="sm")
                                            desk_wh_info = gr.Markdown()
                                        with gr.Accordion("批次匯入 SRT 字幕", open=False):
                                            desk_srt_file = gr.File(label="上傳 .srt 檔", file_types=[".srt", ".txt"])
                                            desk_srt_text = gr.Textbox(
                                                label="或直接貼上 SRT 內容", lines=4,
                                                placeholder="1\n00:00:00,000 --> 00:00:02,500\n開場字幕",
                                            )
                                            desk_srt_import_btn = gr.Button("📥 匯入 SRT 到文字軌", size="sm")
                                    with gr.Tab("疊圖", id="overlay"):
                                        desk_overlay_pick = gr.Dropdown(choices=_overlay_choices(),
                                                                        label="圖片（匯入的或①生成的）")
                                        with gr.Row():
                                            desk_overlay_start = gr.Number(value=0, label="開始秒")
                                            desk_overlay_end = gr.Number(value=5, label="結束秒")
                                        desk_overlay_pos = gr.Radio(["左上", "右上", "中間", "左下", "右下"], value="右上",
                                                                    label="位置")
                                        desk_overlay_scale = gr.Slider(5, 100, value=25, step=1, label="寬度（畫面的 %）")
                                        desk_overlay_anim = gr.Dropdown(
                                            choices=list(_ae_motion.OVERLAY_ANIMATIONS),
                                            value=_ae_motion.DEFAULT_OVERLAY_ANIM,
                                            label="AE 動畫",
                                        )
                                        with gr.Row():
                                            desk_overlay_add = gr.Button("＋ 加到疊圖軌", size="sm", variant="primary")
                                            desk_overlay_undo_btn = gr.Button("↶ 移除最後一張", size="sm")
                                    with gr.Tab("音效", id="sfx"):
                                        desk_sfx_pick = gr.Dropdown(choices=_audio_choices(), label="音效（到「匯入」上傳）")
                                        with gr.Row():
                                            desk_sfx_start = gr.Number(value=0, label="開始秒")
                                            desk_sfx_volume = gr.Slider(-40, 12, value=-6, step=1, label="音量 dB")
                                        with gr.Row():
                                            desk_sfx_add = gr.Button("＋ 加到音效軌", size="sm", variant="primary")
                                            desk_sfx_undo_btn = gr.Button("↶ 移除最後一段", size="sm")
                                        with gr.Accordion("選中片段原聲設定（Fairlight）", open=False):
                                            desk_clip_vol = gr.Slider(-40, 12, value=0, step=1, label="片段音量調整 dB")
                                            desk_clip_mute = gr.Checkbox(value=False, label="靜音這個片段")
                                            with gr.Row():
                                                desk_clip_fade_in = gr.Slider(0, 3, value=0, step=0.1, label="淡入秒")
                                                desk_clip_fade_out = gr.Slider(0, 3, value=0, step=0.1, label="淡出秒")
                                            desk_audio_apply_btn = gr.Button("✅ 套用片段音量", size="sm")
                                    with gr.Tab("字卡", id="cards"):
                                        cut_title1 = gr.Textbox(label="片頭標題", placeholder="例如：一起去約會")
                                        cut_title2 = gr.Textbox(label="片頭副標（選填）", placeholder="例如：三個地方，三種心情")
                                        cut_title_secs = gr.Slider(0, 5, value=0, step=0.5, label="片頭秒數（0 = 不要）")
                                        cut_end1 = gr.Textbox(label="片尾第一行", placeholder="例如：下載 App")
                                        cut_end2 = gr.Textbox(label="片尾第二行（選填）", placeholder="例如：跟她一起出門")
                                        cut_end_secs = gr.Slider(0, 5, value=2.5, step=0.5, label="片尾秒數（0 = 不要）")
                                    with gr.Tab("音樂", id="music"):
                                        cut_music = gr.Audio(label="配樂（不上傳 = 沒有配樂）", type="filepath")
                                        cut_music_db = gr.Slider(6, 30, value=18, step=1, label="比人聲低幾 dB（越大越小聲）")
                                        cut_music_fade = gr.Slider(0, 5, value=1.5, step=0.5, label="結尾淡出秒數")
                                        cut_music_duck = gr.Checkbox(value=True, label="人聲／音效自動閃避配樂（sidechaincompress）")
                                        cut_bed = gr.Checkbox(value=False, label="加極輕的環境底噪（−48 LUFS）")
                                        cut_ai_label = gr.Checkbox(value=False, label="每一格加「AI 生成影片｜MiniMax H3」標示")
                                    with gr.Tab("匯出", id="export"):
                                        gr.Markdown(f"**引擎狀態**：{_director_pro.engine_summary()}", elem_classes="desk-hint")
                                        cut_export_preset = gr.Dropdown(
                                            choices=list(_director_pro.EXPORT_PRESETS),
                                            value=_director_pro.DEFAULT_EXPORT_PRESET, label="輸出規格（解析度／FPS）",
                                        )
                                        cut_quality = gr.Dropdown(
                                            choices=list(_director_pro.EXPORT_QUALITIES),
                                            value=_director_pro.DEFAULT_QUALITY, label="畫質（CRF）",
                                        )
                                        cut_encoder = gr.Dropdown(
                                            choices=list(_director_pro.ENCODERS),
                                            value=_director_pro.DEFAULT_ENCODER, label="編碼器",
                                        )
                                        cut_loudness = gr.Dropdown(
                                            choices=list(_director_pro.LOUDNESS_TARGETS),
                                            value=_director_pro.DEFAULT_LOUDNESS_LABEL, label="目標響度（LUFS）",
                                        )
                                        with gr.Accordion("專案檔存檔／讀取（.desk.json）", open=False):
                                            desk_proj_save_btn = gr.Button("💾 儲存目前剪輯專案", size="sm")
                                            desk_proj_download = gr.File(label="下載專案檔", interactive=False)
                                            desk_proj_upload = gr.File(label="讀取專案檔（.desk.json）", file_types=[".json"])
                                            desk_proj_load_btn = gr.Button("📂 載入專案檔", size="sm")
                                            desk_proj_info = gr.Markdown()
                                    with gr.Tab("Qwen", id="qwen"):
                                        gr.Markdown(
                                            "請 Qwen 幫忙想字幕、片頭、片尾的字句：它看得到目前的片段和文字軌。它**不會直接改時間軸**，"
                                            "寫好的字句用下面的按鈕搬進欄位，再自己按「加到文字軌」。", elem_classes="desk-hint")
                                        desk_chatbot = gr.Chatbot(label="Qwen 剪輯助手", height=300)
                                        desk_chat_msg = gr.Textbox(
                                            label="想說的話（Enter 送出，Ctrl+Enter 換行）", lines=2, elem_id="desk-chat-msg",
                                            placeholder="例如：這三個鏡頭的開場字幕怎麼寫比較吸引人？")
                                        with gr.Row():
                                            desk_chat_send_btn = gr.Button("送出", variant="primary", elem_id="desk-chat-send")
                                            desk_chat_clear_btn = gr.Button("清除對話")
                                        with gr.Row():
                                            desk_chat_text_btn = gr.Button("➡ 填入文字軌的文字", size="sm")
                                            desk_chat_title_btn = gr.Button("➡ 填入片頭", size="sm")
                                            desk_chat_end_btn = gr.Button("➡ 填入片尾", size="sm")
                                        gr.Markdown(
                                            "**🤖 排片建議**：Qwen 依每個片段的長度、台詞和內容，建議順序、每個接點的轉場和片頭片尾。"
                                            "先看建議，按「✅ 套用」才會改時間軸（可以 Ctrl+Z 復原）。文字軌照秒數放，不會跟著片段移動。",
                                            elem_classes="desk-hint")  # fmt: skip
                                        desk_plan_goal = gr.Textbox(
                                            label="想要的感覺（選填）", lines=1,
                                            placeholder="例如：節奏快一點，結尾溫馨")  # fmt: skip
                                        with gr.Row():
                                            desk_plan_btn = gr.Button("🤖 請 Qwen 排片", size="sm")
                                            desk_plan_apply_btn = gr.Button("✅ 套用", size="sm", variant="primary",
                                                                            interactive=False)
                                        desk_plan_view = gr.Markdown()
                                        # a tab's components are only loaded once it is opened, so this tab brings the
                                        # Enter / Ctrl+Enter script itself (it installs once per page)
                                        gr.HTML("", js_on_load=CHAT_KEYS_JS, apply_default_css=False,
                                                elem_id="desk-chat-keys")
                        with gr.Column(elem_classes="desk-panel desk-timeline"):
                            desk_tracks_html = gr.HTML(
                                _director_names.timeline_html([], 0.0, DESK_EMPTY_TRACKS), js_on_load=DESK_TIMELINE_JS,
                                apply_default_css=False)  # fmt: skip
                            desk_cmd = gr.Textbox(elem_id="desk-cmd", show_label=False, container=False)
                            gr.Markdown(
                                "快捷鍵：**空白鍵** 播放／暫停｜**← →** 逐格｜**Home / End** 片段頭尾｜**S** 在播放頭分割｜"
                                "**V** 選取｜**C** 分割工具｜**Delete** 刪除｜**Ctrl+Z / Ctrl+Shift+Z** 復原／重做｜"
                                "**Ctrl+D** 複製片段｜**+ / -** 縮放。在刻度尺上拖曳移動播放頭；文字／疊圖／音效的區塊也可以拖曳移動、"
                                "拉邊緣改時間，按 ✕ 刪掉任何一段。", elem_classes="desk-hint")  # fmt: skip
                        with gr.Row(elem_classes="desk-export"):
                            cut_info = gr.Markdown()
                        with gr.Accordion("執行過程（即時更新）", open=True):
                            cut_log = gr.Textbox(show_label=False, lines=10, max_lines=18, autoscroll=True,
                                                 interactive=False)
                    desk_state = gr.State([])
                    desk_sel = gr.State(None)
                    desk_tracks = gr.State({"texts": [], "overlays": [], "sfx": []})
                    desk_media = gr.State(_desk_paths)
                    desk_history = gr.State({"past": [], "future": []})
                    desk_plan_state = gr.State(None)

                    desk_out = [desk_state, desk_sel, desk_tracks, desk_tracks_html, desk_summary, desk_sel_info,
                                desk_transition, desk_image_secs, desk_trim_in, desk_trim_out, desk_preview]  # fmt: skip
                    desk_in = [desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1, cut_end2,
                               cut_end_secs, cut_music]  # fmt: skip
                    desk_refresh_btn.click(desk_library_refresh, inputs=None,
                                           outputs=[desk_library_gallery, desk_media, desk_overlay_pick, desk_sfx_pick])  # fmt: skip
                    _desk_page_out = [desk_library_gallery, desk_media, desk_overlay_pick, desk_sfx_pick, desk_page]
                    desk_size.change(desk_page_size, inputs=desk_size, outputs=_desk_page_out)
                    desk_page.submit(desk_page_goto, inputs=desk_page, outputs=_desk_page_out)
                    desk_first_btn.click(desk_page_first, inputs=None, outputs=_desk_page_out)
                    desk_prev_btn.click(desk_page_prev, inputs=None, outputs=_desk_page_out)
                    desk_next_btn.click(desk_page_next, inputs=None, outputs=_desk_page_out)
                    desk_last_btn.click(desk_page_last, inputs=None, outputs=_desk_page_out)
                    desk_upload_files.upload(desk_upload, inputs=desk_upload_files,
                                             outputs=[desk_library_gallery, desk_media, desk_overlay_pick, desk_sfx_pick,
                                                      desk_import_info])  # fmt: skip
                    desk_import_btn.click(desk_import_path, inputs=desk_import_text,
                                          outputs=[desk_library_gallery, desk_media, desk_overlay_pick, desk_sfx_pick,
                                                   desk_import_info])  # fmt: skip
                    desk_library_gallery.select(
                        desk_add,
                        inputs=[desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1, cut_end2,
                                cut_end_secs, cut_music, desk_media],
                        outputs=desk_out,
                    )  # fmt: skip
                    desk_cmd.change(  # .change: a value set by script fires it, .input does not (each command has a nonce)
                        desk_command,
                        inputs=[desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1, cut_end2,
                                cut_end_secs, cut_music, desk_media, desk_history, desk_cmd],
                        outputs=[*desk_out, desk_history],
                        trigger_mode="multiple",  # every drag is its own edit: none may be dropped
                        show_progress="hidden",
                    )  # fmt: skip
                    for _trim_input in (desk_trim_in, desk_trim_out):
                        _trim_input.submit(
                            desk_set_trim,
                            inputs=[desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1,
                                    cut_end2, cut_end_secs, cut_music, desk_trim_in, desk_trim_out],
                            outputs=desk_out,
                        )  # fmt: skip
                    desk_transition.input(
                        desk_set_transition,
                        inputs=[desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1, cut_end2,
                                cut_end_secs, cut_music, desk_transition],
                        outputs=desk_out,
                    )  # fmt: skip
                    desk_image_secs.release(
                        desk_set_seconds,
                        inputs=[desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1, cut_end2,
                                cut_end_secs, cut_music, desk_image_secs],
                        outputs=desk_out,
                    )  # fmt: skip
                    desk_left_btn.click(desk_move_left, inputs=desk_in, outputs=desk_out)
                    desk_right_btn.click(desk_move_right, inputs=desk_in, outputs=desk_out)
                    desk_remove_btn.click(desk_remove, inputs=desk_in, outputs=desk_out)
                    desk_clear_btn.click(desk_clear, inputs=desk_in, outputs=desk_out)
                    desk_text_add.click(
                        desk_add_text,
                        inputs=[desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1, cut_end2,
                                cut_end_secs, cut_music, desk_text, desk_text_start, desk_text_end, desk_text_pos,
                                desk_text_size, desk_text_anim, desk_text_style],
                        outputs=desk_out,
                    )  # fmt: skip
                    desk_overlay_add.click(
                        desk_add_overlay,
                        inputs=[desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1, cut_end2,
                                cut_end_secs, cut_music, desk_overlay_pick, desk_overlay_start, desk_overlay_end,
                                desk_overlay_pos, desk_overlay_scale, desk_overlay_anim],
                        outputs=desk_out,
                    )  # fmt: skip
                    desk_sfx_add.click(
                        desk_add_sfx,
                        inputs=[desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1, cut_end2,
                                cut_end_secs, cut_music, desk_sfx_pick, desk_sfx_start, desk_sfx_volume],
                        outputs=desk_out,
                    )  # fmt: skip
                    desk_text_undo_btn.click(desk_text_undo, inputs=desk_in, outputs=desk_out)
                    desk_overlay_undo_btn.click(desk_overlay_undo, inputs=desk_in, outputs=desk_out)
                    desk_sfx_undo_btn.click(desk_sfx_undo, inputs=desk_in, outputs=desk_out)
                    for _desk_input in (cut_title_secs, cut_end_secs):
                        _desk_input.release(desk_view, inputs=desk_in, outputs=desk_out)
                    for _desk_text_input in (cut_title1, cut_title2, cut_end1, cut_end2):
                        _desk_text_input.blur(desk_view, inputs=desk_in, outputs=desk_out)
                    cut_music.change(desk_view, inputs=desk_in, outputs=desk_out)
                    desk_template_btn.click(
                        desk_apply_template,
                        inputs=[desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1, cut_end2,
                                cut_end_secs, cut_music, desk_template],
                        outputs=[desk_state, desk_sel, desk_tracks, desk_tracks_html, desk_summary, desk_sel_info,
                                 desk_transition, desk_image_secs, desk_trim_in, desk_trim_out, desk_preview, cut_title1, cut_title2,
                                 cut_title_secs, cut_end1, cut_end2, cut_end_secs, cut_music_db, cut_bed, cut_ai_label,
                                 desk_template_info],
                    )  # fmt: skip
                    cut_btn.click(
                        render_cut_ui,
                        inputs=[desk_state, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1, cut_end2,
                                cut_end_secs, cut_music, cut_music_db, cut_music_fade, cut_bed, cut_ai_label,
                                cut_export_preset, cut_quality, cut_encoder, cut_loudness, cut_music_duck],
                        outputs=[desk_program, cut_info, cut_log, desk_monitor_tabs],
                        concurrency_id="ffmpeg",  # CPU only: never queued behind a GPU job, one cut at a time
                        concurrency_limit=1,
                    )  # fmt: skip
                    desk_fx_apply_btn.click(
                        desk_apply_clip_fx,
                        inputs=[desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1,
                                cut_end2, cut_end_secs, cut_music, desk_speed, desk_reverse, desk_fit, desk_hflip,
                                desk_motion],
                        outputs=desk_out,
                    )
                    _color_inputs = [desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs,
                                     cut_end1, cut_end2, cut_end_secs, cut_music, desk_color_preset, desk_brightness,
                                     desk_contrast, desk_saturation, desk_sharpen, desk_vignette, desk_denoise]
                    desk_color_apply_btn.click(desk_apply_color, inputs=_color_inputs, outputs=desk_out)
                    desk_color_all_btn.click(desk_apply_color_all, inputs=_color_inputs, outputs=desk_out)
                    desk_color_reset_btn.click(
                        desk_reset_color, inputs=desk_in,
                        outputs=[*desk_out, desk_color_preset, desk_brightness, desk_contrast, desk_saturation,
                                 desk_sharpen, desk_vignette, desk_denoise],
                    )
                    desk_audio_apply_btn.click(
                        desk_apply_audio,
                        inputs=[desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1,
                                cut_end2, cut_end_secs, cut_music, desk_clip_vol, desk_clip_mute, desk_clip_fade_in,
                                desk_clip_fade_out],
                        outputs=desk_out,
                    )
                    desk_srt_import_btn.click(
                        desk_import_srt,
                        inputs=[desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1,
                                cut_end2, cut_end_secs, cut_music, desk_srt_file, desk_srt_text, desk_text_pos,
                                desk_text_size, desk_text_anim, desk_text_style],
                        outputs=desk_out,
                    )
                    _wh_in = [desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1,
                              cut_end2, cut_end_secs, cut_music, desk_wh_lang, desk_wh_model, desk_wh_backend,
                              desk_wh_model_path, desk_wh_download, desk_text_pos, desk_text_size,
                              desk_text_anim, desk_text_style]
                    desk_wh_clip_btn.click(
                        desk_whisper_clip, inputs=_wh_in, outputs=[*desk_out, desk_srt_text, desk_wh_info],
                        concurrency_id="ffmpeg",
                    )
                    desk_wh_all_btn.click(
                        desk_whisper_all, inputs=_wh_in, outputs=[*desk_out, desk_srt_text, desk_wh_info],
                        concurrency_id="ffmpeg",
                    )
                    desk_proj_save_btn.click(
                        desk_save_project_ui,
                        inputs=[desk_state, desk_tracks, cut_title1, cut_title2, cut_title_secs, cut_end1, cut_end2,
                                cut_end_secs, cut_music_db, cut_music_fade, cut_bed, cut_ai_label,
                                cut_export_preset, cut_quality, cut_encoder, cut_loudness, cut_music_duck],
                        outputs=[desk_proj_download, desk_proj_info],
                    )
                    desk_proj_load_btn.click(
                        desk_load_project_ui,
                        inputs=[desk_proj_upload, desk_state, desk_sel, desk_tracks, cut_title1, cut_title2,
                                cut_title_secs, cut_end1, cut_end2, cut_end_secs, cut_music],
                        outputs=[*desk_out, cut_title1, cut_title2, cut_title_secs, cut_end1, cut_end2, cut_end_secs,
                                 cut_music_db, cut_music_fade, cut_bed, cut_ai_label,
                                 cut_export_preset, cut_quality, cut_encoder, cut_loudness, cut_music_duck,
                                 desk_proj_info],
                    )
                    _desk_chat_in = [desk_chat_msg, desk_chatbot, desk_state, desk_tracks, cut_title1, cut_title2,
                                     cut_title_secs, cut_end1, cut_end2, cut_end_secs]
                    desk_chat_send_btn.click(desk_chat_send, inputs=_desk_chat_in, outputs=[desk_chatbot, desk_chat_msg],
                                             concurrency_id=CHAT_QUEUE)
                    desk_chat_msg.submit(desk_chat_send, inputs=_desk_chat_in, outputs=[desk_chatbot, desk_chat_msg],
                                         concurrency_id=CHAT_QUEUE)
                    desk_chat_clear_btn.click(lambda: ([], ""), inputs=None, outputs=[desk_chatbot, desk_chat_msg])
                    desk_chat_text_btn.click(desk_chat_use_text, inputs=[desk_chatbot], outputs=[desk_text, desk_right_tabs])
                    desk_chat_title_btn.click(
                        desk_chat_use_title, inputs=[desk_chatbot, cut_title_secs],
                        outputs=[cut_title1, cut_title2, cut_title_secs, desk_right_tabs],
                    ).then(desk_view, inputs=desk_in, outputs=desk_out)  # fmt: skip
                    desk_chat_end_btn.click(
                        desk_chat_use_ending, inputs=[desk_chatbot, cut_end_secs],
                        outputs=[cut_end1, cut_end2, cut_end_secs, desk_right_tabs],
                    ).then(desk_view, inputs=desk_in, outputs=desk_out)  # fmt: skip
                    desk_plan_btn.click(desk_plan_ask, inputs=[desk_plan_goal, desk_state],
                                        outputs=[desk_plan_state, desk_plan_view, desk_plan_apply_btn],
                                        concurrency_id=CHAT_QUEUE)  # fmt: skip
                    desk_plan_apply_btn.click(
                        desk_plan_apply,
                        inputs=[desk_plan_state, desk_state, desk_sel, desk_tracks, cut_title1, cut_title2, cut_title_secs,
                                cut_end1, cut_end2, cut_end_secs, cut_music, desk_history],
                        outputs=[*desk_out, cut_title1, cut_title2, cut_title_secs, cut_end1, cut_end2, cut_end_secs,
                                 desk_history, desk_plan_state, desk_plan_apply_btn],
                    )  # fmt: skip
                    desk_sel.change(
                        desk_sync_inspector,
                        inputs=[desk_state, desk_sel],
                        outputs=[desk_speed, desk_reverse, desk_fit, desk_hflip, desk_motion,
                                 desk_color_preset, desk_brightness, desk_contrast, desk_saturation,
                                 desk_sharpen, desk_vignette, desk_denoise,
                                 desk_clip_vol, desk_clip_mute, desk_clip_fade_in, desk_clip_fade_out],
                        show_progress="hidden",
                    )
                    desk_tab.select(desk_library_refresh, inputs=None,  # the drive is read when the tab is opened, not on page load
                                    outputs=[desk_library_gallery, desk_media, desk_overlay_pick, desk_sfx_pick])  # fmt: skip

                with gr.Tab("🎬 圖片→影片（本機）", id="tab_h3_local"):
                    gr.Markdown(
                        "🎥 **本機兩步驟做 5 秒有聲影片**（不花 Colab CU，**預設解析度 `384×672`**）：① 先用 Z-Image／Pony + Z-Image／Qwen-Image 生首幀圖 → ② 送 MiniMax H3 生 5 秒含配音影片（`384×672` 約 4.5–5.5 分鐘，期間會卸載聊天模型）。　"
                        "💡 輸出資料夾與執行指標圖表已移至「⚙️ 系統與排程」。",
                        elem_classes="lab-intro",
                    )
                    with gr.Tabs(elem_classes="lab-sub-tabs"):
                        with gr.Tab("① 生成首幀圖片"):
                            with gr.Row(equal_height=False):
                                with gr.Column(scale=5, elem_classes="lab-card"):
                                    still_prompt = gr.Textbox(
                                        label="圖片描述（中英文皆可，中文自動翻英文；人物須為成年人）",
                                        lines=4,
                                        placeholder="例如：a young adult Taiwanese woman in her mid-twenties wearing a cream apron, laughing in a home kitchen",
                                    )
                                    with gr.Row():
                                        still_model = gr.Radio(
                                            [v["label"] for v in H3_STILL_MODELS.values()],
                                            value=next(iter(H3_STILL_MODELS.values()))["label"],
                                            label="圖片模型",
                                            scale=3,
                                        )
                                        still_seed = gr.Number(value=8201, label="Seed", precision=0, scale=2)
                                    still_people = gr.Radio(
                                        [v[0] for v in H3_PEOPLE.values()],
                                        value=H3_PEOPLE[1][0],
                                        label="畫面人數（皆為成年人）",
                                    )
                                    still_size = gr.Radio(
                                        [v[0] for v in H3_STILL_SIZES.values()],
                                        value=H3_STILL_SIZES["384x672"][0],
                                        label="首幀解析度（預設 384×672；MiniMax H3 最低每邊 256px、32 的倍數）",
                                    )
                                    still_negative = gr.Textbox(
                                        label="額外負面詞（選填，系統固定安全詞不可移除）",
                                        lines=2,
                                        placeholder="例如：模糊, 多餘的手指, 文字, 浮水印",
                                    )
                                    still_btn = gr.Button("🖼️ 生成首幀圖片", variant="primary", elem_classes="lab-primary")
                                with gr.Column(scale=7):
                                    still_output = gr.Image(label="圖片結果", type="filepath", interactive=False, height=460)
                                    still_info = gr.Markdown()
                                    still_use_btn = gr.Button("➡️ 用這張當首幀（帶到「② 生成影片」）", variant="secondary")
                                    with gr.Accordion("📋 執行過程", open=False):
                                        still_log = gr.Textbox(
                                            show_label=False, lines=8, max_lines=16, autoscroll=True, interactive=False
                                        )
                        with gr.Tab("② 生成影片（本機 H3）"):
                            with gr.Row(equal_height=False):
                                with gr.Column(scale=5, elem_classes="lab-card"):
                                    h3_image = gr.Image(label="首幀（由 ① 帶過來，或上傳／拖入）", type="filepath", height=260)
                                    h3_video_size = gr.Dropdown(
                                        list(H3_VIDEO_SIZES),
                                        value=H3_VIDEO_SIZE_AUTO,
                                        label="調整影片輸出解析度（上傳圖片後可手動選擇）",
                                    )
                                    h3_size_display = gr.Markdown(_h3_size_label(None, H3_VIDEO_SIZE_AUTO))
                                    h3_attest = gr.Checkbox(value=False, label=H3_ATTEST_LABEL)
                                    with gr.Row():
                                        h3_gender = gr.Radio(
                                            ["女", "男", "一男一女"], value="女", label="人物（一男一女：女 S1、男 S2）", scale=3
                                        )
                                        h3_seed = gr.Number(value=8201, label="Seed", precision=0, scale=2)
                                    h3_idea_box = gr.Textbox(label="中文情境（做什麼）", lines=2, placeholder="例如：她笑著指向冒煙的鍋子")
                                    h3_line = gr.Textbox(label="台詞（原樣放進影片，20 字內；一男一女時為女生說的）", placeholder="例如：快！關小火！")
                                    with gr.Accordion("多人與第二人台詞（選填）", open=False):
                                        h3_others = gr.Checkbox(value=False, label="畫面裡可以有其他成年人（背景人物較易變形）")
                                        h3_line2 = gr.Textbox(label="男生的回答（僅「一男一女」模式使用）")
                                    h3_write_btn = gr.Button("✍️ 用 Qwen 寫英文影片描述", size="sm")
                                    h3_desc = gr.Textbox(
                                        label="影片描述（中英文皆可；台詞放 <d>[Chinese] …</d> 內不翻譯）",
                                        lines=6,
                                    )
                                    with gr.Row():
                                        h3_sound = gr.Textbox(label="環境聲（選填）", placeholder="例如：Home kitchen: a soft sizzle ...", scale=3)
                                        h3_static = gr.Checkbox(value=False, label="人物與背景保持靜止", scale=2)
                                    h3_btn = gr.Button("🎬 生成影片（本機 H3）", variant="primary", elem_classes="lab-primary")
                                with gr.Column(scale=7):
                                    h3_output = gr.Video(label="影片結果")
                                    h3_info = gr.Markdown()
                                    with gr.Accordion("📋 執行過程（即時更新）", open=True):
                                        h3_log = gr.Textbox(
                                            show_label=False, lines=10, max_lines=18, autoscroll=True, interactive=False
                                        )
                        with gr.Tab("③ Wan 2.2 5B（輕量無聲）"):
                            with gr.Row(equal_height=False):
                                with gr.Column(scale=5, elem_classes="lab-card"):
                                    gr.Markdown(
                                        "⚡ **Wan 2.2 5B**（Apache 2.0，權重約 **16.9 GB**，**預設 `704×1248`**；**無聲音**，要配音可接導演台／Kokoro／SadTalker）。\n\n"
                                        "📊 **`704×1248` 本機實測狀況**（RTX 5060 Ti 16 GB／32 GB RAM，5 秒 121 幀）："
                                        "耗時 **10 分 14 秒（614 秒）**｜RAM 最低剩餘 **9.6 GB（不吃分頁檔）**｜顯存峰值 **15.2 GB**（取樣期 ~10.6 GB）｜GPU 最高 **74°C**｜"
                                        "臉部與服裝細節最清晰、有抬起右手，唯中段右手略帶動態模糊、尾格鞋尖略貼底邊。"
                                    )
                                    wan_image = gr.Image(label="首幀（上傳／拖入）", type="filepath", height=260)
                                    wan_size = gr.Dropdown(
                                        list(WAN_SIZE_CHOICES),
                                        value=next(iter(WAN_SIZE_CHOICES)),
                                        label="影片輸出解析度（32 的倍數）",
                                    )
                                    wan_prompt = gr.Textbox(
                                        label="動作與鏡頭描述（英文最準，中文自動翻譯）",
                                        lines=4,
                                        placeholder="例如：The woman smiles warmly and waves her right hand gently. Steady camera.",
                                    )
                                    wan_negative = gr.Textbox(
                                        label="額外負面詞（選填，系統固定安全詞不可移除）",
                                        lines=1,
                                    )
                                    with gr.Row():
                                        wan_seconds = gr.Slider(2, 8, value=5, step=0.5, label="秒數（24 fps）", scale=2)
                                        wan_seed = gr.Number(value=8201, label="Seed", precision=0, scale=1)
                                    with gr.Row():
                                        wan_steps = gr.Slider(10, 40, value=20, step=1, label="Steps")
                                        wan_cfg = gr.Slider(1.5, 10.0, value=5.0, step=0.5, label="CFG（最低 1.5）")
                                    wan_btn = gr.Button("⚡ 生成 Wan 2.2 影片（無聲）", variant="primary", elem_classes="lab-primary")
                                with gr.Column(scale=7):
                                    wan_output = gr.Video(label="Wan 2.2 影片結果")
                                    wan_info = gr.Markdown()
                                    with gr.Accordion("📋 執行過程（即時更新）", open=True):
                                        wan_log = gr.Textbox(
                                            show_label=False, lines=10, max_lines=18, autoscroll=True, interactive=False
                                        )
                    still_use_btn.click(
                        use_still_as_first_frame, inputs=still_output, outputs=[h3_image, h3_attest, h3_size_display]
                    )
                    h3_image.change(
                        _h3_size_label,
                        inputs=[h3_image, h3_video_size],
                        outputs=h3_size_display,
                        show_progress="hidden",
                    )
                    h3_video_size.change(
                        _h3_size_label,
                        inputs=[h3_image, h3_video_size],
                        outputs=h3_size_display,
                        show_progress="hidden",
                    )
                    h3_write_btn.click(
                        write_h3_description_ui,
                        inputs=[h3_idea_box, h3_line, h3_gender, h3_line2, h3_others],
                        outputs=[h3_desc, h3_log],
                        concurrency_id="gpu",
                    )

                with gr.Tab("🗣️ SadTalker 對嘴影片", id="tab_sadtalker"):
                    gr.Markdown(
                        "🗣️ **人像＋語音 → 說話對嘴影片**（獨立環境，會自動請 ComfyUI 釋放顯存）：來源人像僅限虛構／AI 臉，禁止真人照片。半身／全身圖建議選 `full`＋勾 `still`。",
                        elem_classes="lab-intro",
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="lab-card"):
                            talk_image = gr.Image(label="來源人像（僅限虛構/AI 生成，禁止真人照片）", type="filepath", height=260)
                            talk_audio = gr.Audio(label="語音檔（wav/mp3，自動轉 16kHz wav）", type="filepath")
                            with gr.Row():
                                talk_size = gr.Radio(list(talking_head.SIZES), value=512, label="渲染尺寸（256 較快／512 較清晰）")
                                talk_preprocess = gr.Dropdown(
                                    list(talking_head.PREPROCESS_MODES),
                                    value="crop",
                                    label="範圍（crop 僅臉／full 貼回全圖）",
                                )
                            with gr.Row():
                                talk_still = gr.Checkbox(value=False, label="still（頭部少動，配 full 用）")
                                talk_enhancer = gr.Dropdown(
                                    [TALK_ENHANCER_NONE] + list(talking_head.ENHANCERS),
                                    value=TALK_ENHANCER_NONE,
                                    label="臉部修復（GFPGAN 首次下載 ~348MB）",
                                )
                            with gr.Accordion("⚙️ 進階表情與頭部動作", open=False):
                                with gr.Row():
                                    talk_expression = gr.Slider(0.5, 2.0, value=1.0, step=0.1, label="表情／嘴型幅度")
                                    talk_pose_style = gr.Slider(0, 45, value=0, step=1, label="頭部動作風格")
                                talk_force_local = gr.Checkbox(value=False, label=FORCE_LOCAL_LABEL)
                            talk_btn = gr.Button("🗣️ 生成說話影片", variant="primary", elem_classes="lab-primary")
                        with gr.Column(scale=7):
                            talk_output = gr.Video(label="結果")

                    talk_btn.click(
                        generate_talking_head_ui,
                        inputs=[talk_image, talk_audio, talk_size, talk_preprocess, talk_still, talk_expression,
                                talk_enhancer, talk_pose_style, talk_force_local],
                        outputs=talk_output,
                        concurrency_id="gpu",
                    )

                with gr.Tab("🎬 AnimateDiff 動態影片", id="tab_animatediff"):
                    gr.Markdown(
                        "🎞️ **SD1.5 + AnimateDiff + FaceID 鎖臉短片**：預設（realistic_vision＋高清＋精修＋LCM 關）即為實測最佳組合，直接輸入 Prompt 與參考臉即可生成。",
                        elem_classes="lab-intro",
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="lab-card"):
                            gr.Markdown("### ① 描述動作與角色", elem_classes="lab-step")
                            video_prompt = gr.Textbox(
                                label="Prompt", lines=3,
                                placeholder="例如: sitting by a window, gentle breeze, turning head slightly",
                            )
                            video_translate_btn = gr.Button("🌐 翻譯成英文（已是英文不會更動）", size="sm")
                            video_negative_prompt = gr.Textbox(label="額外負面詞（選填）", lines=1)
                            with gr.Row():
                                video_character = gr.Dropdown(CHARACTER_CHOICES, label="角色（選填）", value=NO_CHARACTER)
                                video_tier = gr.Radio(["safe", "suggestive"], value="safe", label="內容分級")
                            video_face_ref = gr.Image(
                                label="臉部參考圖（FaceID 用，僅限虛構/AI 生成，禁止真人照片）",
                                type="filepath",
                                height=220,
                            )
                            with gr.Row():
                                video_seed = gr.Number(value=6001, label="Seed", precision=0)
                                video_frames = gr.Slider(8, 16, value=client.ANIMATEDIFF_FRAMES, step=1, label="採樣影格數（上限 16）")
                            with gr.Accordion("✨ 畫質、補幀與速度設定（預設已調好）", open=False):
                                with gr.Row():
                                    video_hires = gr.Checkbox(value=True, label="二段式高清（1.5x，上限 768²）")
                                    video_use_facedetailer = gr.Checkbox(value=True, label="臉部精修")
                                with gr.Row():
                                    video_upscale = gr.Dropdown(
                                        UPSCALE_CHOICES,
                                        value=f"長邊 {client.ANIMATEDIFF_UPSCALE_TO}px",
                                        label="最終放大（ESRGAN 逐幀）",
                                    )
                                    video_interp = gr.Radio(
                                        list(client.ANIMATEDIFF_INTERP_CHOICES), value=1, label="RIFE 補幀倍數"
                                    )
                                video_lcm = gr.Checkbox(
                                    value=False,
                                    label="LCM 快速模式（8 步；男性角色易被畫成女性，不建議勾）",
                                )
                                video_fps = gr.Slider(0, 32, value=0, step=1, label="輸出 FPS（0＝自動 8×補幀倍數）")
                                with gr.Row():
                                    video_width = gr.Number(value=client.ANIMATEDIFF_WIDTH, label="寬", precision=0)
                                    video_height = gr.Number(value=client.ANIMATEDIFF_HEIGHT, label="高")
                            with gr.Accordion("⚙️ 進階權重、模型、風格詞與鏡頭 Motion LoRA", open=False):
                                video_checkpoint_choice = gr.Dropdown(
                                    ANIMATEDIFF_CHECKPOINT_CHOICES,
                                    value=ANIMATEDIFF_CHECKPOINT_DEFAULT,
                                    label="SD1.5 Checkpoint 模型",
                                )
                                with gr.Row():
                                    video_ip_weight = gr.Slider(0.0, 3.0, value=client.IP_ADAPTER_WEIGHT, step=0.05, label="IP-Adapter 權重")
                                    video_facedetailer_denoise = gr.Slider(
                                        0.0, 1.0, value=client.ANIMATEDIFF_FACEDETAILER_DENOISE, step=0.05, label="臉部精修強度"
                                    )
                                with gr.Row():
                                    video_faceid_v2_weight = gr.Slider(
                                        0.0, 3.0, value=client.ANIMATEDIFF_FACEID_V2_WEIGHT, step=0.1, label="FaceID 結構權重"
                                    )
                                    video_motion_scale = gr.Slider(
                                        0.5, 1.2, value=client.ANIMATEDIFF_MOTION_SCALE, step=0.05, label="動作幅度（1.0=完整）"
                                    )
                                video_style_positive = gr.Textbox(label="風格正面詞", value=gc.REALISTIC_STYLE, lines=2)
                                video_style_negative = gr.Textbox(
                                    label="風格負面詞（與自訂生圖獨立）",
                                    value=gc.VIDEO_REALISTIC_NEGATIVE,
                                    lines=2,
                                )
                                gr.Markdown(
                                    "Motion LoRA 控制整體鏡頭運鏡（需先將 `.ckpt` 放到 `ComfyUI/models/animatediff_motion_lora/`）。",
                                    elem_classes="desk-hint",
                                )
                                with gr.Row():
                                    video_motion_lora = gr.Dropdown(MOTION_LORA_CHOICES, value=MOTION_LORA_NONE, label="鏡頭運動")
                                    video_motion_lora_strength = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="強度")
                                video_force_local = gr.Checkbox(value=False, label=FORCE_LOCAL_LABEL)
                            with gr.Row(equal_height=True):
                                video_route = gr.Markdown()
                                video_route_btn = gr.Button("🔄 重新判斷", size="sm", scale=0)
                            with gr.Row():
                                video_btn = gr.Button("🎬 生成影片", variant="primary", elem_classes="lab-primary")
                                video_cloud_btn = gr.Button("☁️ 改送雲端（RunPod）", variant="secondary")
                        with gr.Column(scale=7):
                            video_output = gr.Video(label="結果")

                    video_translate_btn.click(translate_prompt_to_english, inputs=video_prompt, outputs=video_prompt)
                    video_btn.click(
                        generate_video_animatediff,
                        inputs=[video_character, video_face_ref, video_prompt, video_tier, video_negative_prompt, video_seed,
                                video_ip_weight, video_facedetailer_denoise, video_frames, video_fps, video_width, video_height,
                                video_style_positive, video_style_negative, video_checkpoint_choice,
                                video_motion_lora, video_motion_lora_strength,
                                video_hires, video_upscale, video_interp, video_use_facedetailer, video_lcm,
                                video_faceid_v2_weight, video_motion_scale, video_force_local],
                        outputs=video_output,
                        concurrency_id="gpu",
                    )
                    video_cloud_btn.click(
                        send_animatediff_to_cloud,
                        inputs=[video_character, video_face_ref, video_prompt, video_tier, video_negative_prompt, video_seed],
                        outputs=video_output,
                        concurrency_id="cloud",
                        concurrency_limit=1,
                    )
                    _video_route_inputs = [video_hires, video_use_facedetailer, video_upscale, video_interp, video_lcm,
                                           video_force_local]
                    for _source in _video_route_inputs:
                        _source.change(animatediff_route_preview, inputs=_video_route_inputs, outputs=video_route)
                    video_route_btn.click(animatediff_route_preview, inputs=_video_route_inputs, outputs=video_route)
                    demo.load(animatediff_route_preview, inputs=_video_route_inputs, outputs=video_route)

                with gr.Tab("📹 SVD 圖生影片", id="tab_svd"):
                    gr.Markdown(
                        "📹 **Stable Video Diffusion 快速動起來測試**：直接讓單張圖片產生微動態（無 FaceID 鎖臉，動作太大臉容易融化；需要穩臉請用 H3 或 AnimateDiff）。",
                        elem_classes="lab-intro",
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="lab-card"):
                            svd_init_image = gr.Image(label="要配上動作的圖片", type="filepath", height=300)
                            with gr.Row():
                                svd_character = gr.Dropdown(sorted(gc.CHARACTERS), label="角色（決定輸出資料夾）")
                                svd_seed = gr.Number(value=6001, label="Seed", precision=0)
                            with gr.Row():
                                svd_frames = gr.Slider(6, 25, value=client.VIDEO_FRAMES, step=1, label="影格數")
                                svd_fps = gr.Slider(2, 12, value=client.VIDEO_FPS, step=1, label="FPS")
                            svd_motion = gr.Slider(
                                1, 255, value=client.MOTION_BUCKET_ID, step=1,
                                label="動態強度（人像建議偏低，過高易變形）",
                            )
                            svd_force_local = gr.Checkbox(value=False, label=FORCE_LOCAL_LABEL)
                            svd_btn = gr.Button("📹 生成影片（SVD）", variant="primary", elem_classes="lab-primary")
                        with gr.Column(scale=7):
                            svd_output = gr.Video(label="結果")

                    svd_btn.click(
                        generate_video_svd,
                        inputs=[svd_character, svd_init_image, svd_seed, svd_frames, svd_fps, svd_motion, svd_force_local],
                        outputs=svd_output,
                        concurrency_id="gpu",
                    )

                with gr.Tab("🎞️ 批次生成 GIF", id="tab_gif"):
                    gr.Markdown(
                        "🎞️ **低幅度微動 GIF**：生第一張後用低 denoise img2img 微調出多張連播，比 AnimateDiff 快（非連續動作；想做流暢動作請用 AnimateDiff 或 H3）。",
                        elem_classes="lab-intro",
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="lab-card"):
                            gif_prompt = gr.Textbox(label="Prompt", lines=3, placeholder="例如: standing in a park, looking at the camera")
                            gif_translate_btn = gr.Button("🌐 翻譯成英文（已是英文不會更動）", size="sm")
                            gif_negative_prompt = gr.Textbox(label="額外負面詞（選填）", lines=1)
                            with gr.Row():
                                gif_frames = gr.Slider(2, 20, value=8, step=1, label="張數")
                                gif_duration = gr.Slider(100, 1000, value=300, step=50, label="每張毫秒")
                            gif_denoise = gr.Slider(
                                0.0, 1.0, value=gc.GIF_WIGGLE_DENOISE, step=0.05,
                                label="動作幅度（建議 0.35–0.55；太高姿勢會跑掉）",
                            )
                            with gr.Row():
                                gif_tier = gr.Radio(["safe", "suggestive"], value="suggestive", label="內容分級")
                                gif_seed = gr.Number(value=9000, label="起始 Seed（依序 +1）", precision=0)
                            with gr.Accordion("👤 角色與進階模型／風格設定", open=False):
                                with gr.Row():
                                    gif_character = gr.Dropdown(CHARACTER_CHOICES, label="角色（選填）", value=NO_CHARACTER)
                                    gif_anchor = gr.Dropdown([], label="Anchor 圖")
                                gif_anchor_preview = gr.Image(label="Anchor 圖預覽", interactive=False, height=160)
                                gif_checkpoint_choice = gr.Dropdown(
                                    CHECKPOINT_CHOICES, value=CHECKPOINT_DEFAULT, label="Checkpoint 模型（鎖臉限 SDXL 系列）"
                                )
                                with gr.Row():
                                    gif_lora_strength = gr.Slider(0.0, 3.0, value=0.0, step=0.1, label="寫實 LoRA 強度（Pony 建議 0）")
                                    gif_ip_weight = gr.Slider(0.0, 3.0, value=client.IP_ADAPTER_WEIGHT, step=0.05, label="IP-Adapter 權重")
                                gif_style_positive = gr.Textbox(label="風格正面詞", value=gc.REALISTIC_STYLE, lines=2)
                                gif_style_negative = gr.Textbox(label="風格負面詞", value=gc.REALISTIC_NEGATIVE, lines=2)
                                gif_force_local = gr.Checkbox(value=False, label=FORCE_LOCAL_LABEL)
                            gif_btn = gr.Button("🎞️ 生成 GIF", variant="primary", elem_classes="lab-primary")
                        with gr.Column(scale=7):
                            gif_output = gr.Image(label="結果（GIF 自動播放）", height=540)

                    gif_character.change(refresh_anchors, inputs=gif_character, outputs=[gif_anchor, gif_anchor_preview])
                    gif_anchor.change(lambda path: path, inputs=gif_anchor, outputs=gif_anchor_preview)
                    gif_translate_btn.click(translate_prompt_to_english, inputs=gif_prompt, outputs=gif_prompt)
                    gif_btn.click(
                        generate_gif,
                        inputs=[gif_character, gif_anchor, gif_prompt, gif_tier, gif_negative_prompt, gif_seed, gif_frames,
                                gif_duration, gif_denoise, gif_ip_weight, gif_style_positive, gif_style_negative,
                                gif_checkpoint_choice, gif_lora_strength, gif_force_local],
                        outputs=gif_output,
                        concurrency_id="gpu",
                    )

        # =====================================================================
        # 4. 📚 圖庫管理（一鍵直達：搜尋、檢視 Prompt、載回生圖、拿去換臉、匯出 LoRA 資料集）
        # =====================================================================
        with gr.Tab("📚 圖庫管理", id="cat_gallery") as gallery_tab:
            gr.Markdown(
                "📚 **作品與 Prompt 圖庫**：瀏覽「🧩 Pony × Z-Image 整合」生成的每張作品與完整 Prompt，一鍵載回微調、拿去換臉，或標記 ★ 匯出 LoRA 訓練集（訓練人物 LoRA 建議匯出 Pony 底圖）。",
                elem_classes="lab-intro",
            )
            with gr.Column(elem_classes="lab-toolbar"):
                with gr.Row(equal_height=True):
                    gal_filter = gr.Textbox(label="搜尋（Prompt、Seed、模型；空白分隔多個詞）", scale=4)
                    gal_kind = gr.Radio(GALLERY_IMAGE_CHOICES, value="final", label="顯示圖種", scale=2)
                    gal_marked_only = gr.Checkbox(label="只看 ★ 訓練標記", value=False, scale=1)
                with gr.Row(equal_height=True):
                    gal_size = gr.Dropdown(GALLERY_PAGE_SIZES, value=gallery_log.DEFAULT_PAGE_SIZE, label="每頁", scale=1, min_width=80)
                    gal_first_btn = gr.Button("⏮", size="sm", scale=0, min_width=44)
                    gal_prev_btn = gr.Button("◀ 上頁", size="sm", scale=0, min_width=76)
                    gal_page = gr.Number(label="頁碼", value=1, precision=0, minimum=1, scale=1, min_width=80)
                    gal_next_btn = gr.Button("下頁 ▶", size="sm", scale=0, min_width=76)
                    gal_last_btn = gr.Button("⏭", size="sm", scale=0, min_width=44)
                    gal_refresh_btn = gr.Button("🔄 重新整理", size="sm", scale=1, min_width=100)
                    gal_import_btn = gr.Button("📥 補進舊批次", size="sm", scale=1, min_width=110)
            gal_status = gr.Markdown()
            gal_ids = gr.State([])
            gal_sel = gr.State("")
            with gr.Row(equal_height=False):
                with gr.Column(scale=7):
                    gal = gr.Gallery(columns=4, height=560, object_fit="contain", allow_preview=True, show_label=False)
                with gr.Column(scale=5, elem_classes="lab-card"):
                    gal_detail = gr.Markdown(GALLERY_NO_SELECTION)
                    with gr.Row():
                        gal_mark_btn = gr.Button("⭐ 標記／取消訓練用")
                        gal_use_btn = gr.Button("📋 載入到生圖", variant="primary")
                        gal_swap_btn = gr.Button("🔄 拿來換臉")
                    gal_orig = gr.Textbox(label="中文原句", lines=2, interactive=False)
                    gal_pony = gr.Textbox(label="Pony 標籤（英文）", lines=3, interactive=False)
                    gal_zimg = gr.Textbox(label="Z-Image 句子（英文）", lines=2, interactive=False)
                    gal_neg = gr.Textbox(label="額外負面詞", lines=1, interactive=False)
                    with gr.Row():
                        gal_open_btn = gr.Button("📂 開啟此圖資料夾", size="sm")
                        gal_open_root_btn = gr.Button("📁 開啟總資料夾", size="sm")
            with gr.Accordion("📦 匯出訓練資料夾（只匯出有 ★ 標記的圖）", open=False):
                with gr.Row():
                    gal_name = gr.Textbox(label="資料集名稱（英數字、底線）", value="my_dataset")
                    gal_trigger = gr.Textbox(label="觸發詞（選填，加在說明最前面）")
                    gal_repeats = gr.Number(label="重複次數（資料夾名前綴）", value=10, precision=0)
                with gr.Row():
                    gal_caption_kind = gr.Radio(GALLERY_CAPTION_CHOICES, value="pony", label="說明文字格式")
                    gal_image_kind = gr.Radio(GALLERY_IMAGE_CHOICES, value="base", label="匯出哪一張圖（訓練臉建議選底圖）")
                gal_export_btn = gr.Button("📦 匯出資料集", variant="primary")
                gal_export_status = gr.Markdown()
            _gal_filters = [gal_filter, gal_marked_only, gal_kind, gal_size, gal_page]
            _gal_view = [gal, gal_ids, gal_status, gal_page]
            gallery_tab.select(gallery_refresh, inputs=_gal_filters, outputs=_gal_view)
            gal_refresh_btn.click(gallery_refresh, inputs=_gal_filters, outputs=_gal_view)
            gal_page.submit(gallery_refresh, inputs=_gal_filters, outputs=_gal_view)
            gal_filter.submit(gallery_first, inputs=_gal_filters, outputs=_gal_view)
            gal_marked_only.change(gallery_first, inputs=_gal_filters, outputs=_gal_view)
            gal_kind.change(gallery_first, inputs=_gal_filters, outputs=_gal_view)
            gal_size.change(gallery_first, inputs=_gal_filters, outputs=_gal_view)
            gal_first_btn.click(gallery_first, inputs=_gal_filters, outputs=_gal_view)
            gal_prev_btn.click(gallery_prev, inputs=_gal_filters, outputs=_gal_view)
            gal_next_btn.click(gallery_next, inputs=_gal_filters, outputs=_gal_view)
            gal_last_btn.click(gallery_last, inputs=_gal_filters, outputs=_gal_view)
            gal_import_btn.click(gallery_import_batches, inputs=_gal_filters, outputs=_gal_view)
            gal.select(gallery_select, inputs=[gal_ids],
                       outputs=[gal_sel, gal_detail, gal_orig, gal_pony, gal_zimg, gal_neg])
            gal_mark_btn.click(gallery_toggle_mark, inputs=[gal_sel, gal_filter, gal_marked_only, gal_kind, gal_size, gal_page], outputs=_gal_view)
            gal_open_btn.click(gallery_open_folder, inputs=[gal_sel, gal_kind], outputs=None)
            gal_open_root_btn.click(gallery_open_root, inputs=None, outputs=None)
            gal_export_btn.click(
                gallery_export,
                inputs=[gal_name, gal_repeats, gal_caption_kind, gal_image_kind, gal_trigger],
                outputs=gal_export_status,
            )

        # =====================================================================
        # 5. ☁️ 雲端算力（Colab Z-Image / H3 ＋ RunPod / Replicate 雲端影片）
        # =====================================================================
        with gr.Tab("☁️ 雲端算力", id="cat_cloud"):
            with gr.Tabs(elem_classes="lab-sub-tabs") as cloud_tabs:
                with gr.Tab("☁️ Colab 生成", id="tab_colab") as colab_tab:
                    gr.Markdown(
                        "☁️ **Colab 雲端生圖（L4 Z-Image）與影片（A100 H3）**：填寫 → 按「預估」→ 勾選確認 → 開始（未確認不會花費 CU；需先開啟 Docker Desktop）。",
                        elem_classes="lab-intro",
                    )
                    with gr.Row(equal_height=True, elem_classes="lab-toolbar"):
                        colab_check_btn = gr.Button("🔍 檢查環境（免費）", size="sm", scale=1)
                        colab_stop_btn = gr.Button("🛑 強制停止 Colab（避免計費）", size="sm", variant="stop", scale=1)
                    with gr.Accordion("🔧 環境檢查與停止結果", open=False):
                        colab_check_out = gr.Textbox(show_label=False, lines=5, interactive=False, visible=True)
                    with gr.Column(elem_classes="lab-card"):
                        gr.Markdown("### 📡 目前進行中的工作", elem_classes="lab-step")
                        colab_card = gr.Markdown(colab_panel.describe_job(colab_panel.current_job()))
                        with gr.Row(visible=False) as colab_consent_row:
                            gr.Markdown("**🙋 Google Drive 同意頁已在瀏覽器開啟。** 按完「允許」後點擊右側按鈕繼續。")
                            colab_consent_btn = gr.Button("✅ 我按好了", variant="primary")
                        colab_cancel_btn = gr.Button("⏹ 取消目前工作（進行中 session 會先跑完）", visible=False, size="sm")
                        with gr.Accordion("📋 即時日誌（每 4 秒自動更新）", open=False):
                            colab_log = gr.Textbox(show_label=False, lines=12, max_lines=22, interactive=False, autoscroll=True)
                    with gr.Row(equal_height=False):
                        with gr.Column(elem_classes="lab-card"):
                            gr.Markdown("### 🖼️ 生圖（Z-Image Turbo，Colab L4）", elem_classes="lab-step")
                            colab_prompt = gr.Textbox(
                                label="Prompt（中英文皆可；人物須為成年人）",
                                lines=3,
                                placeholder="例如：一位三十歲的成年女性在咖啡廳窗邊看書，午後的陽光",
                            )
                            with gr.Row():
                                colab_aspect = gr.Radio(list(studio_api.ASPECTS), value="9:16", label="比例")
                                colab_count = gr.Slider(1, studio_api.MAX_IMAGES, value=2, step=1, label="張數")
                            colab_img_est_btn = gr.Button("💰 預估花費", size="sm")
                            colab_img_est = gr.Markdown()
                            colab_img_sure = gr.Checkbox(value=False, label="我了解會花 Colab 運算單位")
                            colab_img_btn = gr.Button("🖼️ 開始 Colab 生圖", variant="primary", elem_classes="lab-primary")
                        with gr.Column(elem_classes="lab-card"):
                            gr.Markdown("### 🎬 生影片（MiniMax H3，Colab A100）", elem_classes="lab-step")
                            colab_pick_id = gr.State(None)
                            colab_picked = gr.Markdown("先在下方「作品牆」點一張圖當首幀（基於安全規則不開放上傳）。")
                            colab_desc = gr.Textbox(label="影片描述（中英文皆可：動作與運鏡）", lines=3)
                            colab_sound = gr.Textbox(label="環境聲（選填）")
                            with gr.Row():
                                colab_duration = gr.Radio(list(studio_api.DURATIONS), value=5, label="秒數")
                                colab_locked = gr.Checkbox(value=False, label="固定鏡頭")
                                colab_static = gr.Checkbox(value=False, label="人物保持靜止")
                            colab_vid_est_btn = gr.Button("💰 預估花費", size="sm")
                            colab_vid_est = gr.Markdown()
                            colab_vid_sure = gr.Checkbox(value=False, label="我了解會花 Colab 運算單位")
                            colab_vid_btn = gr.Button("🎬 開始 Colab 生影片", variant="primary", elem_classes="lab-primary")
                    gr.Markdown("### 🖼️ 作品牆", elem_classes="lab-step")
                    colab_wall_sig = gr.State([])
                    with gr.Row():
                        colab_img_wall = gr.Gallery(
                            value=colab_panel.wall("image"),
                            label="圖片（點一張選為影片首幀）",
                            columns=4,
                            height=300,
                            object_fit="contain",
                            allow_preview=True,
                        )
                        colab_vid_wall = gr.Gallery(
                            value=colab_panel.wall("video"),
                            label="影片",
                            columns=2,
                            height=300,
                            object_fit="contain",
                            allow_preview=True,
                        )
                    with gr.Accordion("📜 最近的工作紀錄", open=False):
                        colab_jobs = gr.Markdown(colab_panel.jobs_table())
                    colab_timer = gr.Timer(4)
                    colab_timer.tick(colab_refresh, inputs=[colab_wall_sig],
                                     outputs=[colab_card, colab_consent_row, colab_cancel_btn, colab_log, colab_jobs,
                                              colab_img_wall, colab_vid_wall, colab_wall_sig], show_progress="hidden")
                    colab_check_btn.click(colab_check, inputs=None, outputs=colab_check_out)
                    colab_stop_btn.click(colab_stop, inputs=None, outputs=colab_check_out)
                    colab_img_est_btn.click(colab_images_estimate, inputs=[colab_prompt, colab_aspect, colab_count],
                                            outputs=colab_img_est)
                    colab_img_btn.click(colab_images_start, inputs=[colab_prompt, colab_aspect, colab_count, colab_img_sure],
                                        outputs=colab_img_sure)
                    colab_img_wall.select(colab_pick_image, inputs=None, outputs=[colab_pick_id, colab_picked])
                    colab_vid_est_btn.click(
                        colab_video_estimate,
                        inputs=[colab_pick_id, colab_desc, colab_sound, colab_duration, colab_locked, colab_static],
                        outputs=colab_vid_est,
                    )
                    colab_vid_btn.click(
                        colab_video_start,
                        inputs=[colab_pick_id, colab_desc, colab_sound, colab_duration, colab_locked, colab_static, colab_vid_sure],
                        outputs=colab_vid_sure,
                    )
                    colab_consent_btn.click(colab_consent_done, inputs=None, outputs=None)
                    colab_cancel_btn.click(colab_cancel, inputs=None, outputs=None)

                with gr.Tab("☁️ 雲端影片", id="tab_cloud_video"):
                    gr.Markdown(
                        "🌐 **RunPod / Replicate 雲端影片**：支援 Wan 2.2 圖生 720p 影片與雲端高畫質 AnimateDiff（FaceID 鎖臉），不佔本機顯卡，所有 Prompt 照常套用安全負面詞。",
                        elem_classes="lab-intro",
                    )
                    cloud_status = gr.Markdown(cloud_status_markdown())
                    with gr.Accordion("🔑 雲端平台設定（Endpoint ID／模型；API 金鑰請用環境變數）", open=False):
                        _cloud_settings = cloud_video.load_cloud_settings()
                        cloud_endpoint = gr.Textbox(
                            label="RunPod Serverless Endpoint ID", value=_cloud_settings["runpod"]["endpoint_id"]
                        )
                        cloud_replicate_model = gr.Textbox(
                            label="Replicate 模型（owner/name 或 owner/name:version）",
                            value=_cloud_settings["replicate"]["model"],
                        )
                        cloud_save_btn = gr.Button("儲存設定", variant="secondary")
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="lab-card"):
                            with gr.Row():
                                cloud_provider = gr.Radio(CLOUD_PROVIDER_CHOICES, value="runpod", label="雲端平台")
                                cloud_job = gr.Radio([CLOUD_JOB_WAN, CLOUD_JOB_ANIMATEDIFF], value=CLOUD_JOB_WAN, label="工作類型")
                            cloud_character = gr.Dropdown(CHARACTER_CHOICES, value=NO_CHARACTER, label="角色（選填，附加外貌描述）")
                            cloud_first_frame = gr.Image(
                                label="第一幀／臉部參考圖（僅限虛構/AI 生成，禁止真人照片）", type="filepath", height=260
                            )
                            with gr.Row():
                                cloud_use_anchor_btn = gr.Button("用角色 Anchor", size="sm")
                                cloud_use_picker_btn = gr.Button("用「點圖生圖」結果", size="sm")
                            cloud_prompt = gr.Textbox(
                                label="動作 Prompt（Wan 看得懂中文；AnimateDiff 自動翻英文）",
                                lines=3,
                                placeholder="例如：她轉頭看向鏡頭微笑，頭髮被微風吹動",
                            )
                            cloud_negative = gr.Textbox(label="額外負面詞（選填）", lines=1)
                            with gr.Row():
                                cloud_preset = gr.Radio(list(CLOUD_PRESETS), value=CLOUD_PRESET_DEFAULT, label="畫面方向（Wan）")
                                cloud_length = gr.Radio(list(CLOUD_LENGTHS), value=CLOUD_LENGTH_DEFAULT, label="長度（Wan）")
                            with gr.Accordion("⚙️ 進階（分級／Seed／逾時）", open=False):
                                cloud_tier = gr.Radio(["safe", "suggestive"], value="safe", label="內容分級")
                                with gr.Row():
                                    cloud_seed = gr.Number(value=7001, label="Seed", precision=0)
                                    cloud_timeout = gr.Slider(300, 2400, value=1800, step=60, label="最長等待秒數")
                            with gr.Row():
                                cloud_btn = gr.Button("☁️ 在雲端生成", variant="primary", elem_classes="lab-primary")
                                cloud_cancel_btn = gr.Button("⏹ 取消雲端工作", variant="stop")
                        with gr.Column(scale=7):
                            cloud_output = gr.Video(label="影片結果")
                            cloud_info = gr.Markdown()

                    cloud_save_btn.click(save_cloud_config, inputs=[cloud_endpoint, cloud_replicate_model], outputs=cloud_status)
                    cloud_use_anchor_btn.click(cloud_anchor_for, inputs=cloud_character, outputs=cloud_first_frame)
                    cloud_btn.click(
                        generate_cloud_video,
                        inputs=[cloud_provider, cloud_job, cloud_character, cloud_first_frame, cloud_prompt, cloud_tier,
                                cloud_negative, cloud_seed, cloud_preset, cloud_length, cloud_timeout],
                        outputs=[cloud_output, cloud_info],
                        concurrency_id="cloud",
                        concurrency_limit=1,
                    )
                    cloud_cancel_btn.click(cancel_cloud_video, inputs=None, outputs=None)

        # =====================================================================
        # 6. ⚙️ 系統與排程（集中管理：資源排程、全域輸出位置、模型 fp8 切換、執行指標）
        # =====================================================================
        with gr.Tab("⚙️ 系統與排程", id="cat_system"):
            with gr.Tabs(elem_classes="lab-sub-tabs") as system_tabs:
                with gr.Tab("🖥️ 資源排程", id="tab_resource"):
                    _res_settings = rp.load_settings()
                    gr.Markdown(
                        "🖥️ **硬體保護與自動排程**：送出本地任務前依 GPU 溫度、VRAM、RAM 與時段自動決定立即執行、等降溫、延後排程或建議上雲（雲端一律需人工確認）。",
                        elem_classes="lab-intro",
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes="lab-card"):
                            gr.Markdown("### 📡 即時硬體狀態", elem_classes="lab-step")
                            res_status = gr.Markdown(rp.status_markdown(_res_settings))
                            res_refresh_btn = gr.Button("🔄 重新讀取狀態", size="sm")
                        with gr.Column(scale=7, elem_classes="lab-card"):
                            gr.Markdown("### 🌡️ 溫度門檻與執行時段", elem_classes="lab-step")
                            with gr.Row():
                                res_temp = gr.Slider(
                                    40, _res_settings["throttle_temp_c"], value=_res_settings["max_start_temp_c"], step=1,
                                    label=f"批次／排程開始門檻 °C（約 {_res_settings['throttle_temp_c']}°C 降頻）",
                                )
                                res_itemp = gr.Slider(
                                    40, _res_settings["throttle_temp_c"], value=_res_settings["interactive_start_temp_c"], step=1,
                                    label="單張生圖開始門檻 °C",
                                )
                            with gr.Row():
                                res_cooldown = gr.Number(value=_res_settings["cooldown_timeout_s"], precision=0, label="最多等降溫秒數")
                                res_margin = gr.Slider(0, 8, value=_res_settings["ram_margin_gb"], step=0.5, label="保留系統 RAM (GB)")
                                res_wait = gr.Number(value=_res_settings["max_local_wait_s"], precision=0, label="待辦超過幾秒建議上雲")
                            with gr.Row():
                                res_video_windows = gr.Textbox(
                                    value=", ".join(_res_settings["video_windows"]),
                                    label="影片時段（如 23:00-08:00；留空＝隨時）",
                                )
                                res_image_windows = gr.Textbox(
                                    value=", ".join(_res_settings["image_windows"]),
                                    label="圖片時段（留空＝隨時）",
                                )
                            res_save_btn = gr.Button("💾 儲存排程設定", variant="primary")
                    gr.Markdown("### ⏳ 排程中的工作", elem_classes="lab-step")
                    res_table = gr.Dataframe(
                        value=_deferred_rows(),
                        headers=["工作", "來源", "類型", "開始時間", "狀態／原因"],
                        interactive=False,
                        wrap=True,
                    )
                    with gr.Row(equal_height=True):
                        res_job = gr.Textbox(label="工作編號（表格第一欄）", scale=3)
                        res_run_btn = gr.Button("▶️ 立即本地執行", scale=1)
                        res_cancel_btn = gr.Button("🗑 取消", variant="stop", scale=1)

                    res_refresh_btn.click(resource_panel, inputs=None, outputs=[res_status, res_table])
                    gr.Timer(15).tick(resource_panel, inputs=None, outputs=[res_status, res_table])
                    res_save_btn.click(
                        save_resource_settings,
                        inputs=[res_temp, res_itemp, res_cooldown, res_margin, res_wait, res_video_windows, res_image_windows],
                        outputs=[res_status, res_table],
                    )
                    res_run_btn.click(run_deferred_now, inputs=res_job, outputs=[res_status, res_table])
                    res_cancel_btn.click(cancel_deferred, inputs=res_job, outputs=[res_status, res_table])

                with gr.Tab("📁 輸出位置與模型版本", id="tab_global_cfg"):
                    gr.Markdown(
                        "⚙️ **全域系統設定**：這裡集中管理圖片／影片／成片的儲存位置，以及 SDXL / Pony 完整版與量化版 fp8 切換（全站與 CLI 共同套用）。",
                        elem_classes="lab-intro",
                    )
                    with gr.Column(elem_classes="lab-card"):
                        gr.Markdown("### 📁 輸出位置（H3 圖片、影片、導演台成片）", elem_classes="lab-step")
                        with gr.Row(equal_height=True):
                            out_dir_box = gr.Textbox(
                                value=od.current(), label="輸出資料夾（完整路徑）", scale=6,
                                placeholder="例如 D:\\Videos\\H3　（要回到預設請按「恢復預設」）")  # fmt: skip
                            out_apply_btn = gr.Button("套用", variant="primary", scale=1, min_width=80)
                            out_reset_btn = gr.Button("↩ 恢復預設", scale=1, min_width=110)
                            out_open_btn = gr.Button("📂 開啟", scale=1, min_width=80)
                        out_dir_info = gr.Markdown(_output_dir_note(), elem_classes="desk-hint")
                    with gr.Column(elem_classes="lab-card"):
                        gr.Markdown("### 📦 模型版本（完整版 / 量化版 fp8）", elem_classes="lab-step")
                        gr.Markdown(
                            "量化版 fp8 占用較少 VRAM／RAM 且換模型較快（ControlNet 骨架會一律強制使用完整版）。按「儲存」後下一張生效。",
                            elem_classes="desk-hint",
                        )
                        variant_radios = [
                            gr.Radio(
                                [("完整版", "full"), ("量化版 fp8", "quant")],
                                value=_row["chosen"],
                                label=_variant_label(_row),
                                interactive=not _row["unsupported"],
                            )
                            for _row in client.variant_status()
                        ]
                        variant_table = gr.Markdown(_variant_table())
                        with gr.Row():
                            variant_save_btn = gr.Button("💾 儲存模型版本設定", variant="primary")
                            variant_refresh_btn = gr.Button("🔄 重新檢查檔案")
                    variant_save_btn.click(save_variant_choices, inputs=variant_radios, outputs=variant_table)
                    variant_refresh_btn.click(refresh_variant_status, inputs=None, outputs=variant_radios + [variant_table])

                with gr.Tab("📈 執行指標（效能監控）", id="tab_metrics"):
                    gr.Markdown(
                        "📈 **硬體執行折線圖**：檢視每次生圖／H3 影片執行過程的 GPU 溫度、VRAM、系統 RAM 與分頁檔變化，找出瓶頸。",
                        elem_classes="lab-intro",
                    )
                    with gr.Row(equal_height=True, elem_classes="lab-toolbar"):
                        metrics_pick = gr.Dropdown(choices=_metrics_choices(), label="選擇一次執行紀錄（預設最新）", scale=6)
                        metrics_refresh_btn = gr.Button("🔄 重新整理", scale=1, min_width=110)
                    metrics_notes = gr.Markdown()
                    metrics_chart = gr.HTML()
                    _metrics_out = [metrics_pick, metrics_chart, metrics_notes]
                    metrics_refresh_btn.click(metrics_refresh, inputs=None, outputs=_metrics_out)
                    metrics_pick.input(metrics_show, inputs=metrics_pick, outputs=[metrics_chart, metrics_notes])

    # =========================================================================
    # Cross-tab event wiring (all tabs' components exist above)
    # =========================================================================
    # Floating Qwen panel -> generator / persona / colab / header
    _chat_inputs = [pz_chat_msg, pz_chat, pz_chat_auto, pz_denoise, pz_pony_steps, pz_pony_cfg,
                    pz_zimage_steps, pz_zimage_cfg, pz_resolution, pz_skip, pz_per_prompt, pz_qwen,
                    pz_chat_photoreal, pz_agent_on, pz_agent_budget, pz_agent_code, pz_prompt, pz_scene,
                    pz_character, pz_anchor, pz_custom_anchor, pz_use_faceid, pz_tier, pz_negative,
                    pz_seed, pz_ip_weight, pz_pose_library, pz_controlnet_strength, pz_pony,
                    pz_force_local, pz_chat_lang, pz_chat_target,
                    pz_chat_random]
    _chat_outputs = [pz_chat, pz_chat_msg, pz_denoise, pz_pony_steps, pz_pony_cfg, pz_zimage_steps,
                     pz_zimage_cfg, pz_resolution, pz_skip, pz_per_prompt, pz_qwen, pz_chat_prev,
                     pz_prompt, pz_agent_wall]
    # every turn is saved when it ends (.then also runs after a failure, so the user's message is kept)
    pz_chat_send_btn.click(pz_chat_send, inputs=_chat_inputs, outputs=_chat_outputs,
                           concurrency_id=CHAT_QUEUE
                          ).then(pz_chat_save,
                                 inputs=[pz_chat, pz_chat_id, pz_chat_mode, pz_chat_mem, pz_hist_filter],
                                 outputs=[pz_chat_id, pz_chat_mem, pz_hist_html], queue=False)
    pz_chat_msg.submit(pz_chat_send, inputs=_chat_inputs, outputs=_chat_outputs,
                       concurrency_id=CHAT_QUEUE
                      ).then(pz_chat_save,
                             inputs=[pz_chat, pz_chat_id, pz_chat_mode, pz_chat_mem, pz_hist_filter],
                             outputs=[pz_chat_id, pz_chat_mem, pz_hist_html], queue=False)
    _mode_outputs = [pz_agent_on, pz_mode_hint, pz_chat_opts, pz_agent_stop_btn, pz_agent_acc]
    _mode_state_outputs = [pz_chat, pz_chat_id, pz_chat_mode_state, pz_chat_mem, pz_hist_html]
    pz_chat_mode.change(
        pz_chat_switch_mode,
        inputs=[pz_chat_mode, pz_chat, pz_chat_id, pz_chat_mode_state, pz_chat_mem, pz_hist_filter],
        outputs=[*_mode_outputs, *_mode_state_outputs],
        queue=False,
        show_progress="hidden",
    )
    for _qk, _qbtn in pz_quick_btns.items():
        _qbtn.click(
            pz_chat_quick_fill,
            inputs=[gr.State(_qk), pz_chat_mode, pz_chat, pz_chat_id, pz_chat_mode_state, pz_chat_mem, pz_hist_filter],
            outputs=[pz_chat_msg, pz_chat_mode, *_mode_outputs, *_mode_state_outputs],
            queue=False,
            show_progress="hidden",
        )
    # no concurrency_id on the stop and apply buttons: they must work while a task holds the chat queue
    pz_qwen_build.input(qwen_build_change, inputs=pz_qwen_build, outputs=[pz_qwen_build, pz_qwen_where, page_header, pz_qwen_title], queue=False)
    pz_agent_dev_btn.click(qwen_dev_only_mode, inputs=None, outputs=[pz_agent_budget, pz_agent_code], queue=False)
    pz_agent_stop_btn.click(agent_stop, inputs=None, outputs=None)
    pz_agent_apply_btn.click(agent_apply_patch, inputs=None, outputs=None)
    pz_agent_fix_btn.click(
        pz_chat_fix_start,
        inputs=[pz_chat, pz_chat_id, pz_chat_mode_state, pz_chat_mem, pz_hist_filter],
        outputs=[pz_chat_msg, pz_chat_mode, *_mode_outputs, *_mode_state_outputs],
    ).then(pz_chat_send, inputs=_chat_inputs, outputs=_chat_outputs,
           concurrency_id=CHAT_QUEUE
          ).then(pz_chat_save,
                 inputs=[pz_chat, pz_chat_id, pz_chat_mode, pz_chat_mem, pz_hist_filter],
                 outputs=[pz_chat_id, pz_chat_mem, pz_hist_html], queue=False)
    pz_chat_apply_btn.click(
        pz_chat_apply, inputs=[pz_chat, pz_denoise, pz_pony_steps, pz_pony_cfg, pz_zimage_steps,
                               pz_zimage_cfg, pz_resolution, pz_skip, pz_per_prompt, pz_qwen],
        outputs=[pz_denoise, pz_pony_steps, pz_pony_cfg, pz_zimage_steps, pz_zimage_cfg,
                 pz_resolution, pz_skip, pz_per_prompt, pz_qwen, pz_chat_prev])
    pz_chat_undo_btn.click(
        pz_chat_restore, inputs=[pz_chat_prev],  # also puts back the prompt box after an agent task
        outputs=[pz_denoise, pz_pony_steps, pz_pony_cfg, pz_zimage_steps, pz_zimage_cfg,
                 pz_resolution, pz_skip, pz_per_prompt, pz_qwen, pz_chat_prev, pz_prompt])
    pz_chat_prompt_btn.click(pz_chat_use_prompt, inputs=[pz_chat], outputs=[pz_prompt])
    pz_chat_motion_btn.click(pz_chat_use_motion, inputs=[pz_chat], outputs=[pz_v_idea])
    pr_chat_add_btn.click(persona_chat_add, inputs=[pz_chat, pr_prompts], outputs=pr_prompts)
    colab_chat_fill_btn.click(colab_chat_fill, inputs=[pz_chat], outputs=[colab_prompt, colab_desc])
    pz_chat_clear_btn.click(
        pz_chat_new,
        inputs=[pz_chat_mode, pz_chat_mem, pz_hist_filter],
        outputs=[pz_chat, pz_chat_msg, pz_chat_id, pz_chat_mem, pz_hist_html],
        queue=False,
    )
    pz_hist_cmd.change(  # .change: a value set by script fires it, .input does not (each command has a nonce)
        pz_chat_hist_cmd,
        inputs=[pz_hist_cmd, pz_chat, pz_chat_id, pz_chat_mode_state, pz_chat_mem, pz_hist_filter],
        outputs=[pz_chat, pz_chat_id, pz_chat_msg, pz_chat_mode, *_mode_outputs, pz_chat_mode_state, pz_chat_mem,
                 pz_hist_filter, pz_hist_html],
        queue=False,
        show_progress="hidden",
    )
    demo.load(
        pz_chat_reopen,
        inputs=None,
        outputs=[pz_chat, pz_chat_id, pz_chat_mode_state, pz_chat_mem, pz_hist_filter, pz_hist_html],
    )  # F5 / restart

    # Repair tools -> shared checkpoint / seed / style controls from 自訂生圖
    inpaint_btn.click(
        inpaint_region,
        inputs=[inpaint_editor, inpaint_prompt, tier, negative_prompt, seed, inpaint_denoise, inpaint_grow,
                inpaint_adaptive, inpaint_reshape, inpaint_feather, inpaint_soften, inpaint_fooocus, inpaint_mosaic,
                checkpoint_choice, style_positive, style_negative, lora_strength, custom_force_local],
        outputs=inpaint_output,
        concurrency_id="gpu",
    )
    fr_btn.click(
        face_realism_run,
        inputs=[fr_image, fr_strength, tier, negative_prompt, seed, style_positive, style_negative, custom_force_local],
        outputs=[fr_output, fr_status],
        concurrency_id="gpu",
    )
    ai_btn.click(
        auto_inpaint_run,
        inputs=[ai_image, ai_variants, ai_denoise, ai_grow, ai_fooocus, tier, negative_prompt, seed,
                checkpoint_choice, style_positive, style_negative, lora_strength, custom_force_local],
        outputs=[ai_wall, ai_paths, ai_status, ai_log],
        concurrency_id="gpu",
    )
    ai_stop_btn.click(pony_zimage_batch_stop, inputs=None, outputs=ai_status)
    ai_use_btn.click(lambda path: path, inputs=output, outputs=ai_image)
    ai_wall.select(auto_inpaint_toggle, inputs=[ai_paths, ai_kept], outputs=[ai_kept, ai_kept_gallery, ai_kept_text])
    ai_save_btn.click(auto_inpaint_save, inputs=ai_kept, outputs=ai_kept_text)
    rs_btn.click(
        restore_photo_run,
        inputs=[rs_image, rs_color, rs_scale, rs_face, rs_strength, rs_brighten, rs_small, rs_scratches, rs_editor],
        outputs=[rs_output, rs_mask, rs_status],
    )
    ib_btn.click(image_batch_run, inputs=[ib_cwd, ib_selected, ib_max, ib_attest, ib_prompts, ib_photoreal],
                 outputs=[ib_table, ib_status, ib_log, ib_gallery], concurrency_id="gpu")
    ib_stop_btn.click(pony_zimage_batch_stop, inputs=None, outputs=ib_status)
    _ib_load_outputs = [ib_info, ib_wall, ib_files, ib_selected, ib_sel_text]
    ib_pick_btn.click(image_batch_pick, inputs=[ib_cwd, ib_max], outputs=[ib_cwd, *_ib_load_outputs])
    ib_cwd.submit(image_batch_load, inputs=[ib_cwd, ib_max], outputs=_ib_load_outputs)
    ib_wall.select(image_batch_toggle, inputs=[ib_cwd, ib_files, ib_selected, ib_max],
                   outputs=[ib_wall, ib_selected, ib_sel_text])
    ib_all_btn.click(image_batch_select_all, inputs=[ib_cwd, ib_files, ib_max],
                     outputs=[ib_wall, ib_selected, ib_sel_text])
    ib_none_btn.click(image_batch_select_none, inputs=[ib_cwd, ib_files, ib_max],
                      outputs=[ib_wall, ib_selected, ib_sel_text])
    ib_max.change(image_batch_selection_text, inputs=[ib_selected, ib_max], outputs=ib_sel_text)

    # Gallery -> jump straight into target tabs when loading to generator or face swap
    gal_use_btn.click(gallery_use, inputs=[gal_sel], outputs=[pz_prompt, pz_seed, pz_denoise]).success(
        lambda: (gr.Tabs(selected="cat_image"), gr.Tabs(selected="tab_pz")),
        inputs=None,
        outputs=[main_tabs, img_gen_tabs],
        queue=False,
    )
    gal_swap_btn.click(gallery_to_swap, inputs=[gal_sel, gal_kind], outputs=[fs_target, fs_target_origin]).success(
        lambda: (gr.Tabs(selected="cat_edit"), gr.Tabs(selected=0)),
        inputs=None,
        outputs=[main_tabs, edit_tabs],
        queue=False,
    )

    # Cloud video -> picker image
    cloud_use_picker_btn.click(lambda image: image, inputs=pick_output, outputs=cloud_first_frame)

    # Local H3 / Still / Output folder -> Director Desk media bin & Run Metrics
    still_btn.click(
        generate_h3_still_ui,
        inputs=[still_prompt, still_model, still_seed, still_people, still_size, still_negative],
        outputs=[still_output, still_info, still_prompt, still_log],
        concurrency_id="gpu",
    ).then(metrics_refresh, inputs=None, outputs=[metrics_pick, metrics_chart, metrics_notes])
    _h3_run = h3_btn.click(
        generate_h3_local_ui,
        inputs=[h3_image, h3_desc, h3_sound, h3_static, h3_seed, h3_attest, h3_video_size],
        outputs=[h3_output, h3_info, h3_desc, h3_log],
        concurrency_id="gpu",
    )
    _wan_run = wan_btn.click(
        generate_wan_local_ui,
        inputs=[wan_image, wan_prompt, wan_negative, wan_size, wan_seconds, wan_steps, wan_cfg, wan_seed],
        outputs=[wan_output, wan_info, wan_prompt, wan_log],
        concurrency_id="gpu",
    )
    _out_view = [out_dir_box, out_dir_info, desk_library_gallery, desk_media, desk_overlay_pick,
                 desk_sfx_pick, desk_import_info]  # fmt: skip
    out_apply_btn.click(output_dir_apply, inputs=out_dir_box, outputs=_out_view)
    out_dir_box.submit(output_dir_apply, inputs=out_dir_box, outputs=_out_view)
    out_reset_btn.click(output_dir_reset, inputs=None, outputs=_out_view)
    out_open_btn.click(output_dir_open, inputs=None, outputs=out_dir_info)
    demo.load(output_dir_show, inputs=None, outputs=[out_dir_box, out_dir_info])  # F5 shows the saved setting
    _pz_video_run.then(desk_library_refresh, inputs=None,
                       outputs=[desk_library_gallery, desk_media, desk_overlay_pick, desk_sfx_pick]
    ).then(metrics_refresh, inputs=None, outputs=[metrics_pick, metrics_chart, metrics_notes])  # fmt: skip
    _h3_run.then(desk_library_refresh, inputs=None,
                 outputs=[desk_library_gallery, desk_media, desk_overlay_pick, desk_sfx_pick]
    ).then(metrics_refresh, inputs=None, outputs=[metrics_pick, metrics_chart, metrics_notes])  # fmt: skip
    _wan_run.then(desk_library_refresh, inputs=None,
                  outputs=[desk_library_gallery, desk_media, desk_overlay_pick, desk_sfx_pick]
    ).then(metrics_refresh, inputs=None, outputs=[metrics_pick, metrics_chart, metrics_notes])  # fmt: skip

def _recover_unfinished_clips():
    """A clip ComfyUI finished while the GUI that was waiting for it was gone (closed, restarted, crashed) is copied
    into the output folder now, with its record, so it shows up in the desk's media bin."""
    try:
        import h3_local

        h3_local.recover_orphans(log=lambda line: print(f"[recover] {line}", flush=True))
    except Exception as exc:  # noqa: BLE001 - never keep the GUI from starting over a folder that cannot be read
        print(f"[recover] 沒辦法檢查沒複製的影片：{type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    # 7861, not Gradio's default 7860 - kohya_ss's own training GUI (kohya_gui.py, this repo's parent
    # tool) also defaults to 7860 and can auto-start on this machine, silently stealing the port and
    # making this app unreachable at the URL people expect (looks like "the page is missing the anchor
    # upload" when it's actually a different app entirely serving that port).
    # Here, not at import: importing gui.py (the offline build check, a REPL) must not start a thread
    # that could launch ComfyUI and run a queued job.
    _SCHEDULER.start()
    # The Colab tab's jobs: whatever was mid-run when the GUI last stopped is marked interrupted (never re-run), then the
    # one-at-a-time runner starts. studio_api.py started on its own (port 7864) shares this job folder: use one of the two.
    studio_api.store.mark_interrupted()
    studio_api.runner.start()
    _recover_unfinished_clips()
    # Windows: a second press with the same painting read a PNG Gradio was still rewriting (局部重繪, 2026-11-28).
    gradio_upload_fix.install()
    # The picture / video tab writes under <repo>/outputs/h3_local, outside the working directory when the GUI is started
    # from training/ (the documented way): Gradio refuses to show files outside the cwd and the temp dir unless the
    # folder is allowed (2026-10-18: InvalidPathError after a successful render). Only that one folder is opened up.
    # GRADIO_SERVER_PORT moves it when Windows has reserved a range around 7861 (2026-11-09: 7821-7920 was excluded, the
    # same dynamic reservation that moves Ollama's 11434 and ComfyUI's 8188 on this machine).
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("GRADIO_SERVER_PORT") or 7861),
        share=False,
        # the output setting can add more while the GUI runs (_allow_output_dir); the face-swap tab shows <repo>/outputs/face_swap
        allowed_paths=[od.current(), face_swap.OUT_DIR, os.path.abspath(os.path.join(AGENT_ROOT, "runs")),  # runs: the agent's previews
                       os.path.abspath(chat_store.files_dir())],  # the saved chats' pictures
        css=DIRECTOR_CSS,  # only the director desk's own classes (Gradio 6 takes css at launch)
    )
