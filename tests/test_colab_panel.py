"""colab_panel + the job log: the logic behind the GUI's Colab tab, offline (fake subprocesses, tmp folders).

Pinned: nothing is queued without confirm; the log shows every Colab line and every state change; a Drive-consent line
puts the job in waiting_for_user and the page can say so; the first frame of a clip is only ever a wall picture;
the log reader only accepts a job id of the fixed shape."""

import datetime
import io
import os
import subprocess

import concept_api as ca
import colab_panel as cp
import generate_character as gc
import pytest
import studio_api as st
from test_studio_api import env  # noqa: F401  (the fixture: a StudioRunner on tmp folders with fakes)


def make_picture(env, tmp_path):  # noqa: F811
    """A wall picture without any generation: png + sidecar with the hash the first-frame rule checks."""
    image_id = "img-20261026-100000-abcd-1"
    os.makedirs(st.images_dir(), exist_ok=True)
    png = os.path.join(st.images_dir(), image_id + ".png")
    open(png, "wb").write(b"\x89PNG wall")
    st._write_json(
        os.path.join(st.images_dir(), image_id + ".json"),
        {"image_id": image_id, "prompt": "a woman", "image_sha256": st._sha256(png), "created_at": st._now()},
    )
    return image_id


def test_images_without_confirm_only_estimate_and_queue_nothing(env):  # noqa: F811
    result = cp.request_images("a woman in a cafe", "9:16", 2, confirm=False)
    assert result["needs_confirmation"] is True and result["queued"] is False
    assert st.store.all() == [] and env.run_next() is None
    text = cp.estimate_text(result)
    assert "還沒開始" in text and "a woman in a cafe" in text and "Colab L4" in text


def test_confirmed_images_are_a_colab_job_and_the_backend_is_never_local(env):  # noqa: F811
    result = cp.request_images("a woman in a cafe", "9:16", 2, confirm=True)
    (job,) = st.store.all()
    assert result["queued"] and job["params"]["backend"] == "colab" and job["kind"] == "simg"


def test_a_video_needs_a_wall_picture_and_the_estimate_names_the_cost(env, tmp_path):  # noqa: F811
    with pytest.raises(gc.UsageError, match="作品牆"):
        cp.request_video(None, "she smiles", "", 5, False, False, confirm=False)
    with pytest.raises(gc.UsageError):
        cp.request_video("img-not-on-the-wall", "she smiles", "", 5, False, False, confirm=False)
    image_id = make_picture(env, tmp_path)
    result = cp.request_video(image_id, "she smiles", "", 5, True, False, confirm=False)
    assert result["needs_confirmation"] and st.store.all() == []
    text = cp.estimate_text(result)
    assert "CU" in text and "Docker Desktop" in text and "Google Drive" in text


def test_a_changed_picture_cannot_be_a_first_frame(env, tmp_path):  # noqa: F811
    image_id = make_picture(env, tmp_path)
    open(os.path.join(st.images_dir(), image_id + ".png"), "wb").write(b"swapped by hand")
    with pytest.raises(gc.UsageError, match="不一致"):
        cp.request_video(image_id, "she smiles", "", 5, False, False, confirm=True)
    assert st.store.all() == []


def test_the_log_gets_every_state_change_and_only_a_well_formed_id_is_read(env):  # noqa: F811
    job = env.enqueue("simg", {"backend": "colab", "specs": []}, 1)
    env._update(job["job_id"], message="Colab 執行中")
    env._update(job["job_id"], needs_user_action="請按同意")
    env.log_line(job["job_id"], "worker READY")
    text = st.read_log(job["job_id"])
    assert "Colab 執行中" in text and "需要你動手：請按同意" in text and "worker READY" in text
    assert text.splitlines()[0].startswith("[") and "] " in text.splitlines()[0]
    assert st.read_log("../../etc/passwd") == "" and st.read_log("") == "" and st.read_log("nope-nope") == ""
    for number in range(300):
        env.log_line(job["job_id"], f"line {number}")
    assert len(st.read_log(job["job_id"], tail=50).splitlines()) == 50


class FakeProc:
    def __init__(self, lines, code=0):
        self.stdout = io.StringIO("".join(line + "\n" for line in lines))
        self.returncode = code

    def wait(self, timeout=None):
        return self.returncode


def test_the_colab_image_job_logs_every_line_and_waits_on_the_drive_consent(env, tmp_path, monkeypatch):  # noqa: F811
    r = cp.request_images("a woman in a cafe", "9:16", 1, confirm=True)
    seen = []

    def popen(argv, **kw):
        script = os.path.basename(argv[1])
        seen.append(script)
        if script == "submit.py":
            return FakeProc(["queued 1 job"])
        job_id = r["job_id"]
        states = [env.store.get(job_id)["status"]]  # noqa: F841
        return FakeProc(
            ["controller started", "DRIVE_CONSENT_NEEDED: approve the Google Drive page", "worker READY: setup {}"]
        )

    env.popen = popen
    monkeypatch.setattr(st.concept_colab, "find_jobs", lambda batch: [])
    job = env.run_next()
    assert (
        seen == ["submit.py", "worker.py"] and job["status"] == ca.FAILED
    )  # no picture came back: said so, not silent
    log = st.read_log(r["job_id"])
    for needle in (
        "queued 1 job",
        "controller started",
        "DRIVE_CONSENT_NEEDED",
        "worker READY",
        "Colab 沒有回傳任何圖片",
    ):
        assert needle in log or needle in (job["error"] or ""), needle
    assert "等使用者按 Google Drive 同意" in log


def test_an_h3_state_line_is_logged_and_still_drives_the_consent_state(env):  # noqa: F811
    job = env.enqueue("svid", {"clips": []}, 1)
    lines = ["[10:00:01] CONNECTING_COLAB -> x", "DRIVE_CONSENT_NEEDED: approve", "Google Drive mounted"]

    class Proc:
        def __init__(self):
            self.stdout = io.StringIO('{"records": []}\n')
            self.stderr = io.StringIO("".join(x + "\n" for x in lines))
            self.returncode = 0

        def wait(self):
            return 0

    env.popen = lambda *a, **k: Proc()
    summary = env._h3_session(job["job_id"], "manifest.json", {})
    assert summary == {"records": []}
    log = st.read_log(job["job_id"])
    assert all(x in log for x in ("CONNECTING_COLAB", "DRIVE_CONSENT_NEEDED", "Google Drive mounted"))
    assert env.store.get(job["job_id"])["status"] == ca.RUNNING  # consent seen, then mounted: running again


def test_describe_job_says_where_it_is_and_what_is_asked_of_the_user(env):  # noqa: F811
    assert "目前沒有工作" in cp.describe_job(None)
    now = datetime.datetime.now().astimezone()
    job = env.enqueue("svid", {"clips": []}, 2)
    job.update(
        status=ca.WAITING,
        started_at=(now - datetime.timedelta(seconds=125)).isoformat(timespec="seconds"),
        needs_user_action="請在瀏覽器按 Google Drive 的同意",
        progress={"done": 1, "total": 2, "current": "session 1"},
    )
    text = cp.describe_job(job, now)
    for needle in ("Colab 影片", "等你動手", "1 / 2", "2 分 05 秒", "需要你", "Google Drive"):
        assert needle in text, needle
    assert cp.waiting_for_you(job) and cp.is_active(job)
    job.update(status=ca.COMPLETED, result={"cu_used": 1.13}, finished_at=now.isoformat(timespec="seconds"))
    done = cp.describe_job(job, now)
    assert "完成" in done and "1.13 CU" in done and not cp.is_active(job)
    job.update(status=ca.FAILED, error="RuntimeError: x")
    assert "錯誤" in cp.describe_job(job, now)


def test_current_job_prefers_the_active_one_and_the_table_lists_recent_jobs(env):  # noqa: F811
    first = env.enqueue("simg", {"backend": "colab", "specs": []}, 1)
    env.store.save(dict(env.store.get(first["job_id"]), status=ca.COMPLETED))
    second = env.enqueue("svid", {"clips": []}, 1)
    assert cp.current_job()["job_id"] == second["job_id"]
    assert cp.jobs_table().count("\n") >= 3 and "Colab 影片" in cp.jobs_table()


def test_consent_and_cancel_say_so_when_there_is_nothing_to_do(env):  # noqa: F811
    with pytest.raises(gc.UsageError):
        cp.consent_done()
    with pytest.raises(gc.UsageError):
        cp.cancel_current()


def test_consent_done_runs_the_skill_script_for_the_waiting_job(env):  # noqa: F811
    job = env.enqueue("simg", {"backend": "colab", "specs": []}, 1)
    env.store.save(dict(env.store.get(job["job_id"]), status=ca.WAITING))
    calls = []
    env.run = lambda argv, **k: calls.append(argv) or subprocess.CompletedProcess(argv, 0, "ok", "")
    assert cp.consent_done()["message"]
    assert os.path.basename(calls[0][1]) == "worker.py" and calls[0][2] == "consent-done"


def test_the_helper_scripts_return_their_text_and_a_timeout_is_a_message_not_a_crash():
    ok = cp.run_script(
        "z-image",
        "status.py",
        "--local",
        run=lambda argv, **k: subprocess.CompletedProcess(argv, 3, "queue empty", "warn"),
    )
    assert ok.startswith("exit 3") and "queue empty" in ok and "warn" in ok

    def slow(argv, **k):
        raise subprocess.TimeoutExpired(argv, 1)

    assert "沒有回應" in cp.run_script("z-image", "setup_colab.py", "preflight", timeout=1, run=slow)
    assert os.path.basename(cp.SKILL_SCRIPTS["z-image"]) == "scripts"


def test_the_wall_lists_pictures_with_their_id_first_and_ids_come_back_out(env, tmp_path):  # noqa: F811
    image_id = make_picture(env, tmp_path)
    (item,) = cp.wall("image")
    assert item[1].startswith(image_id) and cp.id_from_caption(item[1]) == image_id
    assert cp.id_from_caption("not an id\nx") is None and cp.id_from_caption(None) is None
    assert cp.wall("video") == []


def test_the_gui_tab_is_wired_with_the_confirm_checkbox_and_the_runner_starts_with_the_gui():
    import ast

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training", "gui.py")
    source = open(path, encoding="utf-8").read()
    tree = ast.parse(source)
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for name in ("colab_images_start", "colab_video_start"):
        assert "sure" in [a.arg for a in fns[name].args.args] and "confirm=True" in ast.unparse(fns[name])
        assert "gc.UsageError" in ast.unparse(fns[name])  # no checkbox, no request
    assert "studio_api.runner.start()" in source and "studio_api.store.mark_interrupted()" in source
    assert "colab_timer.tick(colab_refresh" in source


def test_the_preflight_and_status_json_become_a_few_readable_lines():
    bad = 'exit 1\n{"ok": false, "checks": [{"check": "config", "ok": true, "detail": {"gpu": "L4"}, "hint": ""}, {"check": "docker", "ok": false, "detail": "Docker Desktop is not running.", "hint": "start it"}]}'
    text = cp.preflight_summary(bad)
    assert (
        text.startswith("❌ 還不能開始")
        and "✅ config：gpu: L4" in text
        and "❌ docker：Docker Desktop is not running.　→ start it" in text
    )
    assert cp.preflight_summary('{"ok": true, "checks": []}').startswith("✅")
    assert "沒有回傳可讀" in cp.preflight_summary("exit 2\ntraceback...")
    status = 'exit 0\n{"counts": {"PENDING": 16, "COMPLETED": 1048}, "controller": {"state": "stopped", "heartbeat_at": "2026-10-11T16:48:01+0800"}, "controller_live": false}'
    out = cp.status_summary(status)
    assert "stopped（沒有在跑）" in out and "PENDING 16" in out and "16 個待處理的舊工作" in out
    clean = cp.status_summary('{"counts": {"COMPLETED": 3}, "controller_live": false}')
    assert "舊工作" not in clean and "COMPLETED 3" in clean
    assert "還在跑，會計費" in cp.status_summary('{"controller": {"state": "running"}, "controller_live": true}')
    assert "沒有回傳可讀" in cp.status_summary("nothing")


def test_a_long_script_output_is_not_cut_in_the_middle_of_its_json():
    big = (
        '{"checks": ['
        + ",".join('{"check": "c%d", "ok": true, "detail": "' % i + "x" * 100 + '"}' for i in range(40))
        + "]}"
    )
    out = cp.run_script("z-image", "status.py", run=lambda argv, **k: subprocess.CompletedProcess(argv, 0, big, ""))
    assert cp._json_in(out)["checks"][-1]["check"] == "c39"


def test_old_pending_zimage_jobs_are_counted_and_the_estimate_warns_about_them(tmp_path):
    (tmp_path / "a.json").write_text('{"status": "PENDING"}', encoding="utf-8")
    (tmp_path / "b.json").write_text('{"status": "COMPLETED"}', encoding="utf-8")
    (tmp_path / "c.json").write_text('{"status": "PENDING"}', encoding="utf-8")
    (tmp_path / "broken.json").write_text("{ half", encoding="utf-8")
    assert cp.pending_zimage_jobs(str(tmp_path)) == 2
    assert "2 個待處理的舊工作" in cp.queue_warning(2) and cp.queue_warning(0) == ""
    assert cp.pending_zimage_jobs(str(tmp_path / "missing")) == 0
