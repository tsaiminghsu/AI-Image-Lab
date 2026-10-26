"""The logic behind the GUI's "☁️ Colab 生成" tab: trigger Colab pictures and clips from the page and follow them live,
without a Claude session.

Everything real is studio_api's: its JobStore and one-at-a-time runner (the GUI starts the runner), its confirm gate (a
request without confirm only returns an estimate), its H3 first-frame rule (a picture of the wall, checked by sha256;
there is no upload) and its prompt screen. This module only turns those into text for a page, reads each job's log
file, and runs the three free or protective helper scripts of the Colab skills (preflight, status, stop). No gradio
import, so it is tested offline.
"""

import datetime
import glob
import json
import os
import subprocess
import sys

from fastapi import HTTPException

import concept_api as ca
import generate_character as gc
import studio_api as sa

STATUS_LABELS = {
    ca.QUEUED: "⏳ 排隊中",
    ca.RUNNING: "▶️ 執行中",
    ca.WAITING: "🙋 等你動手",
    ca.COMPLETED: "✅ 完成",
    ca.FAILED: "❌ 失敗",
    ca.CANCELLED: "⏹ 已取消",
    ca.INTERRUPTED: "⚠️ 中斷（程式重新啟動）",
}
KIND_LABELS = {"simg": "Colab 生圖（Z-Image）", "svid": "Colab 影片（MiniMax H3）"}
SKILL_SCRIPTS = {
    "z-image": sa.ZIMAGE_SKILL_SCRIPTS,
    "h3": sa.ca.H3_SCRIPTS,
}


def _wrap(call):
    """Run a studio_api function that raises HTTPException and hand its message up as a UsageError (a toast on the page)."""
    try:
        return call()
    except HTTPException as exc:
        raise gc.UsageError(str(exc.detail)) from None


# ---------------------------------------------------------------- requests (estimate first, then confirmed)


def request_images(prompt, aspect, count, confirm):
    """Colab pictures. confirm=False only returns the estimate and the exact English prompt; nothing is queued."""
    body = sa.ImagesBody(prompt=prompt, aspect=aspect, count=int(count), backend="colab", confirm=bool(confirm))
    return _wrap(lambda: sa.make_images(body))


def request_video(image_id, description, soundscape, duration, locked_camera, static_subject, confirm):
    """One clip from a wall picture. confirm=False only returns the estimate; nothing is queued, no CU is spent."""
    if not image_id:
        raise gc.UsageError("請先在作品牆點一張圖當首幀")
    clip = sa.ClipBody(
        image_id=image_id,
        description=description or "",
        soundscape=soundscape or "",
        duration=int(duration),
        locked_camera=bool(locked_camera),
        static_subject=bool(static_subject),
    )
    body = sa.VideosBody(clips=[clip], confirm=bool(confirm))
    return _wrap(lambda: sa.make_videos(body))


def pending_zimage_jobs(jobs_dir=None):
    """How many Z-Image jobs are already PENDING in the Colab queue. The worker runs every pending job when it starts,
    so old ones (from an earlier session, or from the Claude skill) are paid for together with the new request."""
    jobs_dir = jobs_dir or sa.concept_colab.ZIMAGE_JOBS_DIR
    count = 0
    for path in glob.glob(os.path.join(jobs_dir, "*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                if json.load(f).get("status") == "PENDING":
                    count += 1
        except (OSError, ValueError):
            continue
    return count


def queue_warning(count):
    if not count:
        return ""
    return (
        f"\n\n⚠️ **Colab 的 Z-Image 佇列裡已經有 {count} 個待處理的舊工作**：worker 一啟動會連它們一起跑，"
        "會多花時間和運算單位。不要它們的話，先請人清掉（或用 Claude skill 的 cancel.py），再開始。"
    )


def estimate_text(result):
    """The estimate of a not-yet-queued request as Markdown for the page."""
    estimate = result.get("estimate", {})
    lines = ["**預估（還沒開始，也還沒花任何 Colab 運算單位）**"]
    if "images" in estimate:
        lines.append(f"- {estimate['images']} 張，約 {estimate['minutes']} 分鐘")
        lines.append(f"- {estimate['where']}")
    else:
        lines.append(f"- {estimate['clips']} 支影片，{estimate['sessions']} 個 session，約 {estimate['minutes']} 分鐘")
        lines.append(f"- 預估 **{estimate['compute_units']} CU**（{estimate['note']}）")
        lines += [f"- 需要你：{x}" for x in estimate.get("user_actions", [])]
    if result.get("english_prompt"):
        lines.append(f"- 實際送出的英文 prompt：`{result['english_prompt']}`")
    lines.append("\n確認沒問題，勾選「我了解會花 Colab 運算單位」再按「開始」。")
    return "\n".join(lines)


# ---------------------------------------------------------------- following a job


def current_job():
    """The job to show: the one that is active (queued, running or waiting for you), else the newest, else None."""
    jobs = sa.store.all()
    active = [j for j in jobs if j["status"] in ca.ACTIVE]
    return active[-1] if active else (jobs[0] if jobs else None)


def _clock_seconds(stamp, now):
    try:
        return max(0, int((now - datetime.datetime.fromisoformat(stamp)).total_seconds()))
    except (TypeError, ValueError):
        return None


def _minutes(seconds):
    return f"{seconds // 60} 分 {seconds % 60:02d} 秒"


def describe_job(job, now=None):
    """The job as a Markdown card: what it is, where it is, how long, and what is asked of the user."""
    if job is None:
        return "目前沒有工作。填好下面的欄位，按「預估」看花費，再按「開始」。"
    now = now or datetime.datetime.now().astimezone()
    progress = job.get("progress") or {}
    done, total = progress.get("done", 0), progress.get("total", 0)
    lines = [
        f"### {KIND_LABELS.get(job['kind'], job['kind'])}　{STATUS_LABELS.get(job['status'], job['status'])}",
        f"`{job['job_id']}`　{job.get('message') or ''}",
    ]
    if total:
        lines.append(
            f"進度：**{done} / {total}**" + (f"（現在：{progress['current']}）" if progress.get("current") else "")
        )
    started = _clock_seconds(job.get("started_at"), now)
    if job["status"] in ca.ACTIVE and started is not None:
        lines.append(f"已經跑了 {_minutes(started)}")
    elif job.get("finished_at") and job.get("started_at"):
        try:
            span = int(
                (
                    datetime.datetime.fromisoformat(job["finished_at"])
                    - datetime.datetime.fromisoformat(job["started_at"])
                ).total_seconds()
            )
            lines.append(f"總共 {_minutes(span)}")
        except ValueError:
            pass
    if job.get("needs_user_action"):
        lines.append(f"\n> **🙋 需要你：** {job['needs_user_action']}")
    result = job.get("result") or {}
    if result.get("cu_used") is not None:
        lines.append(f"實際用了約 **{result['cu_used']} CU**")
    if job.get("error"):
        lines.append(f"\n> **錯誤：** {job['error']}")
    return "\n\n".join(lines)


def waiting_for_you(job):
    return bool(job and job["status"] == ca.WAITING)


def is_active(job):
    return bool(job and job["status"] in ca.ACTIVE)


def jobs_table(limit=8):
    """Recent jobs as a Markdown table."""
    rows = ["| 時間 | 種類 | 狀態 | 進度 | 說明 |", "|---|---|---|---|---|"]
    for job in sa.store.all()[:limit]:
        p = job.get("progress") or {}
        rows.append(
            f"| {(job.get('created_at') or '')[5:16].replace('T', ' ')} | {KIND_LABELS.get(job['kind'], job['kind'])} | "
            f"{STATUS_LABELS.get(job['status'], job['status'])} | {p.get('done', 0)}/{p.get('total', 0)} | "
            f"{(job.get('error') or job.get('message') or '')[:60]} |"
        )
    return "\n".join(rows)


def wall(kind):
    """(path, caption) of the wall's pictures or clips, newest first; the caption starts with the id."""
    items = []
    for item in sa.library(kind):
        sub = "images" if kind == "image" else "videos"
        ident = item["image_id"] if kind == "image" else item["video_id"]
        path = os.path.join(sa.STUDIO_ROOT, sub, ident + (".png" if kind == "image" else ".mp4"))
        if os.path.isfile(path):
            label = (item.get("prompt") or item.get("description") or "")[:40]
            items.append((path, f"{ident}\n{label}"))
    return items


def id_from_caption(caption):
    """The picture id at the start of a wall caption, or None."""
    first = str(caption or "").split("\n")[0].strip()
    return first if sa.IMAGE_ID_RE.fullmatch(first) else None


# ---------------------------------------------------------------- the user's side of a running session


def consent_done():
    """「我按好了」: tell the waiting job that the Google Drive consent page was approved."""
    job = next((j for j in sa.store.all() if j["status"] == ca.WAITING), None)
    if job is None:
        raise gc.UsageError("目前沒有工作在等 Drive 同意")
    return _wrap(lambda: sa.consent_done(job["job_id"]))


def cancel_current():
    job = current_job()
    if not is_active(job):
        raise gc.UsageError("目前沒有進行中的工作")
    return _wrap(lambda: sa.cancel_job(job["job_id"]))


def run_script(skill, name, *args, timeout=90, run=subprocess.run):
    """Run one script of a Colab skill with the repo's Python and return its output text (never raises on a nonzero exit:
    the text says what happened)."""
    script = os.path.join(SKILL_SCRIPTS[skill], name)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    try:
        done = run(
            [sys.executable, script, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=sa.REPO_ROOT,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"（{name} {timeout} 秒沒有回應，已中止）"
    text = ((done.stdout or "") + (done.stderr or "")).strip()
    return f"exit {done.returncode}\n{text[-30000:]}"


def preflight():
    """Free: Docker, the Colab CLI image, sign-in, and whether another runtime is already on the account."""
    return run_script("z-image", "setup_colab.py", "preflight")


def colab_status():
    """Free: the local view of the Z-Image worker (queue and sessions)."""
    return run_script("z-image", "status.py", "--local")


def stop_colab():
    """Stop the Z-Image worker's Colab runtime so it stops billing (the controller does this itself when it ends; this
    is the manual way out when a page was closed or something looks stuck)."""
    return run_script("z-image", "worker.py", "stop", timeout=120)


# ---------------------------------------------------------------- readable versions of the helper scripts' JSON


def _json_in(text):
    """The first JSON object in a script's output (it may be preceded by 'exit N'), or None."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(text[start:])[0]
    except ValueError:
        return None


def preflight_summary(text):
    """setup_colab.py preflight as one line per check: ✅/❌, the check's name, what it found, what to do."""
    data = _json_in(text)
    if not isinstance(data, dict) or "checks" not in data:
        return "環境檢查沒有回傳可讀的結果：\n" + text[-600:]
    lines = ["✅ 都準備好了，可以開始" if data.get("ok") else "❌ 還不能開始，先處理下面標 ❌ 的項目"]
    for check in data["checks"]:
        detail = check.get("detail")
        if isinstance(detail, dict):
            detail = "、".join(f"{k}: {v}" for k, v in list(detail.items())[:4])
        mark = "✅" if check.get("ok") else "❌"
        lines.append(
            f"{mark} {check.get('check')}：{detail or ''}" + (f"　→ {check['hint']}" if check.get("hint") else "")
        )
    return "\n".join(lines)


def status_summary(text):
    """status.py --local as a few lines: is a controller (a Colab session) alive, and what is in the queue. A queue that
    still holds old pending jobs is called out: the worker runs every pending job when it starts."""
    data = _json_in(text)
    if not isinstance(data, dict):
        return "狀態沒有回傳可讀的結果：\n" + text[-400:]
    controller = data.get("controller") or {}
    lines = [
        f"Colab 控制器：{controller.get('state', '沒有紀錄')}"
        + ("（還在跑，會計費）" if data.get("controller_live") else "（沒有在跑）")
    ]
    if controller.get("heartbeat_at"):
        lines.append(f"最後心跳：{controller['heartbeat_at']}")
    counts = data.get("counts") or {}
    if counts:
        lines.append("Z-Image 佇列：" + "、".join(f"{k} {v}" for k, v in counts.items()))
    pending = counts.get("PENDING", 0)
    if pending:
        lines.append(
            f"⚠️ 佇列裡還有 {pending} 個待處理的舊工作：worker 一啟動會連它們一起跑（多花時間和運算單位），"
            "開始前先確認要不要保留。"
        )
    return "\n".join(lines)
