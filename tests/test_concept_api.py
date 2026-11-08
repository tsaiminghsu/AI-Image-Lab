"""training/concept_api.py - the OpenAPI tool server Open WebUI drives - plus gpu_guard and concept_cut, offline.

Pinned here: a chat model cannot spend GPU time or compute units without confirm=true; it cannot send an
unapproved scene to H3; H3 always runs with H3_MODEL_SOURCE=download and at most four clips per session; the
chat model is unloaded before the batch and before every image; the file route cannot leave its two folders;
a restart resumes nothing."""

import json
import os
import shutil
import subprocess

import concept_api as api
import concept_cut as cc
import concept_stills as cs
import gpu_guard
import pytest
import requests
from fastapi.testclient import TestClient

TOOLS = {
    "list_stories",
    "list_scenes",
    "generate_candidates",
    "review_scene",
    "set_video_prompt",
    "set_scene_visual",
    "show_images",
    "make_videos",
    "make_cut",
    "list_jobs",
    "get_job",
    "cancel_job",
    "consent_done",
}


REAL_KILL_ORPHAN_RUNNERS = gpu_guard.kill_orphan_runners  # the autouse fixture below replaces the module attribute


@pytest.fixture(autouse=True)
def _never_touch_real_processes(monkeypatch):
    """before_batch sweeps orphaned Ollama runners; a test must not stop a real one on the machine running the suite."""
    monkeypatch.setattr(gpu_guard, "kill_orphan_runners", lambda *a, **k: [])


class FakeGuard:
    GpuBusy = gpu_guard.GpuBusy

    def __init__(self, busy=None):
        self.calls, self.busy = [], busy

    def before_batch(self, **kw):
        self.calls.append(("batch", kw))
        if self.busy:
            raise gpu_guard.GpuBusy(self.busy)

    def before_image(self, **kw):
        self.calls.append(("image", kw))

    def wait_until_cool(self, max_c=None, **kw):
        self.calls.append(("cool", max_c))
        return {"waited_seconds": 30.0, "temp_c": 58.0}


class FakeThermalLog:
    def __init__(self, path):
        self.path, self.marks = path, []

    def start(self):
        return self

    def mark(self, event):
        self.marks.append(event)

    def stop(self):
        return {"samples": 3, "peak_c": 79.0, "mean_c": 66.0, "seconds_at_throttle": 0, "log": self.path}


class FakeComfy:
    def __init__(self):
        self.terminated = False

    def terminate(self):
        self.terminated = True


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A scratch repo root: projects/ai_short_drama (specs only), output/, a job store, and a runner whose GPU,
    ComfyUI and subprocess pieces are fakes."""
    root = tmp_path / "projects" / "ai_short_drama"
    shutil.copytree(
        cs.PROJECT_ROOT,
        root,
        ignore=shutil.ignore_patterns(
            "*.png",
            "*.mp4",
            "videos",
            "review.json",
            "master.json",
            "candidate_*.json",
            "clips.json",
            "candidate_index.json",
            "*.html",
        ),
    )
    monkeypatch.setattr(api, "REPO_ROOT", str(tmp_path))
    monkeypatch.setattr(api, "OUTPUT_ROOT", str(tmp_path / "output"))
    monkeypatch.delenv("CONCEPT_API_TOKEN", raising=False)
    # The local-or-Colab choice reads the real card: pin a roomy, idle 16 GB one so tests never depend on this machine.
    monkeypatch.setattr(
        gpu_guard, "gpu_state", lambda run=None: {"temp_c": 45.0, "used_mib": 900.0, "total_mib": 16311.0}
    )
    monkeypatch.setattr(gpu_guard, "loaded_vram_mib", lambda http=None, url=None: 0.0)
    store = api.JobStore(str(tmp_path / "jobs"))
    runner = api.Runner(store, root=str(root))
    made = []

    def submit(**kw):
        path = tmp_path / f"raw_{len(made)}.png"
        path.write_bytes(b"\x89PNG fake")
        made.append(kw)
        return str(path)

    runner.submit = submit
    runner.submitted = made
    runner.guard = FakeGuard()
    runner.thermal_log = FakeThermalLog
    runner.comfy = FakeComfy()
    runner.server_state = {"up": False}
    runner.server_up = lambda: runner.server_state["up"]

    def start():
        runner.server_state["up"] = True
        return runner.comfy

    runner.start_comfyui = start
    monkeypatch.setattr(api, "store", store)
    monkeypatch.setattr(api, "runner", runner)
    return runner


@pytest.fixture
def web(env):
    return TestClient(api.app)


def approve_body(candidate, scene, **extra):
    """A review request carrying the user's own words, the way the chat model must send it."""
    return {
        "decision": "approve",
        "candidate": candidate,
        "user_quote": f"Scene {scene} 核准第 {candidate} 張",
        **extra,
    }


def approve_all(web, runner, story=1):
    assert web.post(f"/stories/{story}/candidates", json={"candidates": [1, 2], "confirm": True}).json()["queued"]
    assert runner.run_next()["status"] == api.COMPLETED
    for scene in range(1, 8):
        r = web.post(f"/stories/{story}/scenes/{scene}/review", json=approve_body(2, scene))
        assert r.status_code == 200, r.text


# --- surface ---------------------------------------------------------------------------------------------


def test_the_openapi_document_offers_exactly_these_tools(web):
    spec = web.get("/openapi.json").json()
    ids = {op["operationId"] for path in spec["paths"].values() for op in path.values()}
    assert ids == TOOLS  # the file route is not a tool
    assert "never choose or approve" in spec["info"]["description"]


def test_stories_and_scenes_are_listed_with_images_as_markdown(web, env):
    stories = web.get("/stories").json()["stories"]
    assert [s["story"] for s in stories] == [1, 2, 3, 4, 5] and stories[0]["images"] == 0
    web.post("/stories/1/candidates", json={"candidates": [1, 2], "scenes": [1], "confirm": True})
    env.run_next()
    scene = web.get("/stories/1/scenes").json()["scenes"][0]
    assert scene["status"] == cs.HUMAN_REVIEW and [c["candidate"] for c in scene["candidates"]] == [1, 2]
    assert scene["candidates"][0]["markdown"].startswith("![Scene 1 候選 1](http://localhost:7863/files/projects/")
    assert "23:46" in scene["text_to_verify"]
    assert web.get("/stories/9/scenes").status_code == 404


# --- spending needs a yes ---------------------------------------------------------------------------------


def test_generation_without_confirm_only_quotes_an_estimate(web, env):
    r = web.post("/stories/3/candidates", json={}).json()
    assert r["queued"] is False and r["needs_confirmation"] is True
    # the default is one image per scene: look first, then decide which scenes need a second
    assert r["estimate"]["images"] == 7
    assert web.post("/stories/3/candidates", json={"candidates": [1, 2]}).json()["estimate"]["images"] == 14
    assert web.post("/stories/3/candidates", json={"candidates": [5]}).status_code == 422
    assert api.store.all() == [] and env.run_next() is None and env.submitted == []


def test_confirmed_generation_unloads_the_chat_model_before_the_batch_and_every_image(web, env):
    job_id = web.post("/stories/2/candidates", json={"candidates": [1, 2], "scenes": [3], "confirm": True}).json()[
        "job_id"
    ]
    job = env.run_next()
    assert job["status"] == api.COMPLETED and job["result"]["images"] == 2 and len(env.submitted) == 2
    # per image: unload the chat model, then wait for the card to cool, then render
    assert [c[0] for c in env.guard.calls] == ["batch", "image", "cool", "image", "cool"]
    assert job["result"]["temperature"]["peak_c"] == 79.0
    assert job["result"]["temperature"]["cooldown_wait_seconds"] == 60
    assert env.guard.calls[0][1]["max_start_temp_c"] > 0
    assert env.comfy.terminated  # the ComfyUI this job started is stopped again
    assert web.get(f"/jobs/{job_id}").json()["progress"] == {"done": 2, "total": 2, "current": None}
    assert os.path.isfile(os.path.join(env.root, "review_sheet.html"))


def test_a_comfyui_someone_else_started_is_left_running(web, env):
    env.server_state["up"] = True
    web.post("/stories/2/candidates", json={"candidates": [1, 2], "scenes": [1], "confirm": True})
    assert env.run_next()["status"] == api.COMPLETED
    assert env.comfy.terminated is False


def test_a_busy_card_fails_the_job_without_starting_comfyui(web, env):
    env.guard = FakeGuard(busy="VRAM 已用 7000 MiB")
    web.post("/stories/2/candidates", json={"candidates": [1, 2], "scenes": [1], "confirm": True})
    job = env.run_next()
    assert job["status"] == api.FAILED and "7000" in job["error"]
    assert env.submitted == [] and env.server_state["up"] is False


def test_extra_candidates_need_the_users_regenerate_decision(web, env):
    web.post("/stories/1/candidates", json={"candidates": [1, 2], "scenes": [4], "confirm": True})
    env.run_next()
    r = web.post("/stories/1/candidates", json={"candidates": [3, 4], "scenes": [4], "confirm": True})
    assert r.status_code == 409 and "REGENERATE" in r.json()["detail"]
    web.post(
        "/stories/1/scenes/4/review",
        json={"decision": "regenerate", "user_quote": "Scene 4 重生", "notes": "手機看不清楚"},
    )
    assert (
        web.post("/stories/1/candidates", json={"candidates": [3, 4], "scenes": [4]}).json()["estimate"]["images"] == 2
    )


def test_only_one_job_at_a_time(web, env):
    assert web.post("/stories/1/candidates", json={"candidates": [1, 2], "confirm": True}).json()["queued"]
    assert web.post("/stories/2/candidates", json={"candidates": [1, 2], "confirm": True}).status_code == 409


# --- review -------------------------------------------------------------------------------------------------


def test_approval_needs_the_candidate_number_and_is_tagged_as_coming_from_the_chat(web, env):
    web.post("/stories/1/candidates", json={"candidates": [1, 2], "scenes": [2], "confirm": True})
    env.run_next()
    assert (
        web.post("/stories/1/scenes/2/review", json={"decision": "approve", "user_quote": "Scene 2 核准"}).status_code
        == 422
    )
    assert web.post("/stories/1/scenes/2/review", json={"decision": "pick the best"}).status_code == 422
    r = web.post("/stories/1/scenes/2/review", json=approve_body(1, 2, notes="表情對"))
    assert r.json() == {"story": 1, "scene": 2, "status": cs.APPROVED, "approved_candidate": "candidate_01.png"}
    story = cs.load_stories(env.root)[0]
    assert cs.load_review(story, 2)["decided_via"] == "open-webui"
    assert "Scene 2 核准第 1 張" in cs.load_review(story, 2)["notes"]  # the user's words stay in the record
    assert os.path.isfile(os.path.join(story.scene_dir(2), "master.png"))
    assert web.post("/stories/1/scenes/3/review", json=approve_body(1, 3)).status_code == 409


HESITANT_OR_UNCLEAR = [
    "Scene 3 看起來還不錯",  # the sentence a 9B model turned into an approval
    "Scene 3 的第 2 張好像比較好看",  # a comparison, not a decision
    "Scene 3 要不要核准第 2 張？",  # a question
    "我覺得第 2 張可以",  # no decision word
    "",  # nothing said
]


@pytest.mark.parametrize("quote", HESITANT_OR_UNCLEAR)
def test_a_hesitant_or_missing_quote_is_not_an_approval(web, env, quote):
    web.post("/stories/1/candidates", json={"candidates": [1, 2], "scenes": [3], "confirm": True})
    env.run_next()
    r = web.post("/stories/1/scenes/3/review", json={"decision": "approve", "candidate": 2, "user_quote": quote})
    assert r.status_code == 422
    story = cs.load_stories(env.root)[0]
    assert cs.load_review(story, 3)["status"] == cs.HUMAN_REVIEW and not cs.load_review(story, 3)["approved_candidate"]


def test_the_quote_must_match_the_scene_and_the_candidate_that_were_sent(web, env):
    web.post("/stories/1/candidates", json={"candidates": [1, 2], "scenes": [3], "confirm": True})
    env.run_next()
    wrong_scene = {"decision": "approve", "candidate": 2, "user_quote": "Scene 5 核准第 2 張"}
    assert "不是 Scene 3" in web.post("/stories/1/scenes/3/review", json=wrong_scene).json()["detail"]
    wrong_candidate = {"decision": "approve", "candidate": 1, "user_quote": "Scene 3 核准第 2 張"}
    assert web.post("/stories/1/scenes/3/review", json=wrong_candidate).status_code == 422
    assert (
        web.post(
            "/stories/1/scenes/3/review", json={"decision": "regenerate", "user_quote": "Scene 3 核准第 2 張"}
        ).status_code
        == 422
    )  # an approval quote cannot justify a regenerate
    assert web.post("/stories/1/scenes/3/review", json=approve_body(2, 3)).status_code == 200


@pytest.mark.parametrize("quote", ["Scene 3 核准第 2 張", "核准第二張", "scene 3 核准候選 2", "場景 3 批准第 2 張"])
def test_the_ways_a_user_plainly_approves_are_accepted(quote):
    assert api.quote_problem("approve", 2, 3, quote) is None


@pytest.mark.parametrize("quote", ["Scene 3 重生", "scene 3 重新生成", "幫我重做 Scene 3"])
def test_the_ways_a_user_plainly_asks_for_a_regenerate_are_accepted(quote):
    assert api.quote_problem("regenerate", None, 3, quote) is None


def test_the_access_log_records_calls_but_never_bodies_or_file_requests(env, tmp_path):
    log = tmp_path / "logs" / "access.log"
    web = TestClient(api.AccessLog(api.app, str(log)))
    assert web.get("/stories").status_code == 200
    web.post("/stories/1/scenes/3/review", json={"decision": "approve", "candidate": 1, "user_quote": "SECRET-WORDS"})
    web.get("/files/anything.png")
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2  # /files/ is skipped
    assert " GET /stories 200 " in lines[0] and " POST /stories/1/scenes/3/review " in lines[1]
    assert "SECRET-WORDS" not in log.read_text(encoding="utf-8")


def visual_body(**fields):
    return {"user_quote": "Scene 2 的男主要抓著被子，手機在床邊亮著藍光", **fields}


def read_scene(env, story_number, scene):
    story = cs.select_stories(cs.load_stories(env.root), story_number)[0]
    return story, story.scene(scene)


def test_a_scene_description_can_be_changed_from_the_chat_and_the_edit_is_logged(web, env):
    r = web.put(
        "/stories/4/scenes/2/visual",
        json=visual_body(
            action="The man bolts upright in bed, one hand gripping the blanket, mouth slightly open.",
            lighting="cold blue phone light on his face, warm lamp glow from the right",
            compositions={"C": "low angle close-up of his hand on the blanket"},
        ),
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["changed"] == ["action", "composition_C", "lighting"] and body["status"] == cs.NO_CANDIDATES
    story, scene = read_scene(env, 4, 2)
    assert "gripping the blanket" in scene["action"] and scene["compositions"]["C"].startswith("low angle")
    assert scene["setting"] and scene["solo"] is True  # untouched fields and solo stay
    line = json.loads(open(os.path.join(story.dir, api.VISUAL_EDIT_LOG), encoding="utf-8").read().splitlines()[-1])
    assert line["user_quote"].startswith("Scene 2") and line["before"]["action"].startswith("The man bolts upright")
    assert line["decided_via"] == "open-webui"
    cs.validate_story(story)  # the edited spec is still a usable story


def test_the_new_description_reaches_the_prompt_of_the_next_image(web, env):
    web.put(
        "/stories/4/scenes/2/visual", json=visual_body(setting="a narrow Taipei apartment bedroom with a red quilt")
    )
    story, _ = read_scene(env, 4, 2)
    request = cs.build_request(cs.load_bible(env.root), story, 2, "A")
    assert "red quilt" in request["prompt"]


@pytest.mark.parametrize(
    "fields",
    [
        {},  # nothing to change
        {"action": ""},  # an English field cannot be emptied
        {"action": "男主坐在床上"},  # English fields stay English
        {"compositions": {"E": "wide shot"}},  # not a candidate letter
        {"setting": "x" * (api.MAX_VISUAL_FIELD_CHARS + 1)},
    ],
)
def test_a_malformed_visual_edit_is_refused_and_changes_nothing(web, env, fields):
    before = read_scene(env, 4, 2)[1]["action"]
    assert web.put("/stories/4/scenes/2/visual", json=visual_body(**fields)).status_code == 422
    assert read_scene(env, 4, 2)[1]["action"] == before


def test_a_visual_edit_needs_the_users_words(web, env):
    r = web.put("/stories/4/scenes/2/visual", json={"user_quote": "  ", "action": "The man sits on the bed."})
    assert r.status_code == 422 and "user_quote" in r.json()["detail"]
    assert web.put("/stories/4/scenes/2/visual", json={"action": "The man sits."}).status_code == 422


def test_screened_terms_cannot_be_written_into_a_scene(web, env):
    r = web.put("/stories/4/scenes/2/visual", json=visual_body(action="A schoolgirl sits on the bed."))
    assert r.status_code == 422 and "never sends" in r.json()["detail"]
    for young in ("A girl aged 15 sits.", "A woman, age 16, sits.", "A woman at the age of 12 sits."):
        assert web.put("/stories/4/scenes/2/visual", json=visual_body(action=young)).status_code == 422
    assert web.put("/stories/4/scenes/2/visual", json=visual_body(action="A woman aged 28 sits.")).status_code == 200
    assert (
        "schoolgirl" not in read_scene(env, 4, 2)[1]["action"] and "aged 15" not in read_scene(env, 4, 2)[1]["action"]
    )


def test_an_approved_scene_a_rendered_composition_and_a_running_job_block_the_edit(web, env):
    web.post("/stories/4/candidates", json={"candidates": [1, 2], "scenes": [2], "confirm": True})
    assert web.put("/stories/4/scenes/2/visual", json=visual_body(action="The man sits.")).status_code == 409  # queued
    env.run_next()
    taken = web.put("/stories/4/scenes/2/visual", json=visual_body(compositions={"A": "wide shot"}))
    assert taken.status_code == 409 and "已經生成" in taken.json()["detail"]
    sat = web.put("/stories/4/scenes/2/visual", json=visual_body(action="The man sits up."))
    assert sat.status_code == 200 and "Scene 2 重生" in sat.json()["next"]  # images exist: only the user can start over
    assert web.post("/stories/4/scenes/2/review", json=approve_body(1, 2)).status_code == 200
    approved = web.put("/stories/4/scenes/2/visual", json=visual_body(action="The man stands."))
    assert approved.status_code == 409 and "已經核准" in approved.json()["detail"]


def test_the_qwen_model_is_a_choice_with_a_licence_warning_and_the_default_stays_z_image(web, env):
    plain = web.post("/stories/5/candidates", json={"scenes": [2]}).json()["estimate"]
    assert plain["image_model"].startswith("Z-Image") and "license_warning" not in plain
    qwen = web.post("/stories/5/candidates", json={"scenes": [2], "image_model": "qwen_image_2_1"}).json()["estimate"]
    assert qwen["image_model"].startswith("Qwen-Image 2.1") and "內部測試" in qwen["license_warning"]
    assert qwen["minutes"] > plain["minutes"]  # cfg 2.0 costs two passes per step
    assert web.post("/stories/5/candidates", json={"image_model": "flux"}).status_code == 422


def test_a_confirmed_qwen_job_renders_with_qwen_and_the_scene_listing_carries_the_warning(web, env):
    r = web.post("/stories/5/candidates", json={"scenes": [2], "image_model": "qwen_image_2_1", "confirm": True})
    assert r.json()["queued"]
    assert env.run_next()["status"] == api.COMPLETED
    assert env.submitted and all(call["model"] == "qwen_image_2_1" for call in env.submitted)
    assert all(call["cfg"] >= api.client.SAFETY_MIN_CFG for call in env.submitted)
    candidate = web.get("/stories/5/scenes").json()["scenes"][1]["candidates"][0]
    assert candidate["image_model"].startswith("Qwen-Image 2.1") and "內部測試" in candidate["license_warning"]
    plain = web.get("/stories/5/scenes").json()["scenes"][2]
    assert plain["candidates"] == []  # nothing else was drawn


def test_show_images_answers_with_an_inline_html_gallery_that_open_webui_embeds(web, env):
    web.post(
        "/stories/5/candidates",
        json={"scenes": [2], "candidates": [1, 2], "image_model": "qwen_image_2_1", "confirm": True},
    )
    assert env.run_next()["status"] == api.COMPLETED
    r = web.get("/stories/5/gallery", params={"scene": 2})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "inline" in r.headers["content-disposition"]  # the header that makes Open WebUI show it in the chat
    page = r.text
    assert page.count("<img ") == 2 and "Scene 2 候選 1" in page and "Scene 2 候選 2" in page
    assert "/files/" in page and "Qwen-Image 2.1" in page and "內部測試" in page  # the licence warning travels along
    assert "<script" not in page.lower()


def test_show_images_can_show_only_the_newest_picture_and_handles_a_scene_without_any(web, env):
    web.post("/stories/5/candidates", json={"scenes": [2, 3], "candidates": [1, 2], "confirm": True})
    env.run_next()
    one = web.get("/stories/5/gallery", params={"scene": 2, "newest_only": True}).text
    assert one.count("<img ") == 1
    every_scene_newest = web.get("/stories/5/gallery", params={"newest_only": True}).text
    assert every_scene_newest.count("<img ") == 2  # scenes 2 and 3 only: the others have no picture yet
    empty = web.get("/stories/5/gallery", params={"scene": 6})
    assert empty.status_code == 200 and "還沒有候選圖" in empty.text and "<img " not in empty.text
    assert web.get("/stories/5/gallery", params={"scene": 9}).status_code == 404


def test_the_finished_image_job_tells_the_assistant_to_show_the_pictures(web, env):
    web.post("/stories/5/candidates", json={"scenes": [2], "confirm": True})
    job = env.run_next()
    assert "show_images" in job["result"]["next"]


# --- local first, Colab when the card cannot hold the render ---------------------------------------------------


def card(monkeypatch, used, chat=0.0, total=16311.0):
    monkeypatch.setattr(
        gpu_guard, "gpu_state", lambda run=None: {"temp_c": 45.0, "used_mib": float(used), "total_mib": total}
    )
    monkeypatch.setattr(gpu_guard, "loaded_vram_mib", lambda http=None, url=None: float(chat))


def test_a_card_the_chat_model_is_the_only_thing_filling_still_draws_locally_at_full_size(web, env, monkeypatch):
    card(monkeypatch, used=9000, chat=8200)  # what the chat model holds is unloaded before the batch
    estimate = web.post("/stories/5/candidates", json={"scenes": [2]}).json()["estimate"]
    assert estimate["backend"] == "本機顯示卡" and estimate["resolution"] == "720×1280"
    assert "resolution_reduced" not in estimate and "compute_units" not in estimate


@pytest.mark.parametrize(
    "used,size",
    [(4000, "720×1280"), (7500, "576×1024"), (11000, "576×1024"), (12500, "432×768")],  # free: 12.3, 8.8, 5.3, 3.8 GB,
)
def test_a_card_partly_held_by_something_else_shrinks_the_picture_and_stays_local(web, env, monkeypatch, used, size):
    card(monkeypatch, used=used)
    r = web.post("/stories/5/candidates", json={"scenes": [2, 3]}).json()
    estimate = r["estimate"]
    assert r["queued"] is False and estimate["backend"] == "本機顯示卡" and "compute_units" not in estimate
    assert estimate["resolution"] == size
    if size != "720×1280":
        assert "降到" in estimate["resolution_reduced"] and "H3" in estimate["resolution_warning"]
    else:
        assert "resolution_reduced" not in estimate


def test_the_tiers_are_the_project_canvas_then_80_and_60_percent_in_multiples_of_16():
    assert api._scaled(720, 1280, 1.0) == (720, 1280)
    assert api._scaled(720, 1280, 0.8) == (576, 1024)
    assert api._scaled(720, 1280, 0.6) == (432, 768)
    assert api._scaled(1080, 1920, 0.8) == (864, 1536)
    assert all(side % 16 == 0 for side in api._scaled(1000, 1777, 0.8))


def test_one_small_local_picture_is_quoted_as_a_couple_of_minutes_not_four(web, env, monkeypatch):
    """The quote used to add the old graphics card's 200 s cool-down to every picture: one 576x1024 image read as 4 minutes."""
    card(monkeypatch, used=7500)
    estimate = web.post("/stories/5/candidates", json={"scenes": [3], "candidates": [2]}).json()["estimate"]
    assert estimate["minutes"] <= 3 and api.COOLDOWN_SECONDS_PER_IMAGE <= 30


def test_a_reduced_local_job_draws_at_the_smaller_size_and_the_record_says_so(web, env, monkeypatch):
    card(monkeypatch, used=7500)
    queued = web.post("/stories/5/candidates", json={"scenes": [3], "confirm": True}).json()
    assert queued["queued"] is True and queued["estimate"]["resolution"] == "576×1024"
    job = env.run_next()
    assert job["status"] == api.COMPLETED, job["error"]
    assert [(c["width"], c["height"]) for c in env.submitted] == [(576, 1024)]
    story = cs.load_stories(env.root)[4]
    meta = cs._read_json(cs.candidate_paths(story, 3, "A")["meta"])
    assert (meta["width"], meta["height"]) == (576, 1024) and meta["resolution_reduced_from"] == [720, 1280]
    page = web.get("/stories/5/gallery", params={"scene": 3}).text
    assert "576×1024" in page and "降低過解析度" in page  # the user sees which pictures are smaller


def test_a_full_size_job_has_no_reduction_note(web, env):
    web.post("/stories/5/candidates", json={"scenes": [3], "confirm": True})
    env.run_next()
    story = cs.load_stories(env.root)[4]
    meta = cs._read_json(cs.candidate_paths(story, 3, "A")["meta"])
    assert (meta["width"], meta["height"]) == (720, 1280) and "resolution_reduced_from" not in meta


def test_only_a_practically_full_card_switches_the_estimate_to_colab_and_says_what_it_costs(web, env, monkeypatch):
    card(monkeypatch, used=15500, chat=0)  # 0.8 GB left: below the 1.5 GB nobody measured
    r = web.post("/stories/5/candidates", json={"scenes": [2, 3]}).json()
    estimate = r["estimate"]
    assert r["queued"] is False and r["needs_confirmation"] is True  # spending compute units always waits for a yes
    assert "Colab" in estimate["backend"] and "幾乎全滿" in estimate["why_not_local"]
    assert estimate["compute_units"] > 0 and "Docker Desktop 要開著" in estimate["user_actions"]
    assert "花 Colab 運算單元" in estimate["cost_note"] and "local_memory" not in estimate
    assert api.store.all() == []  # nothing was queued


def test_qwen_draws_locally_while_the_card_has_room_and_is_never_sent_to_colab(web, env, monkeypatch):
    card(monkeypatch, used=9000)  # 7.3 GB left: Qwen still draws locally (slower), at the full size
    ok = web.post("/stories/5/candidates", json={"scenes": [2], "image_model": "qwen_image_2_1"}).json()["estimate"]
    assert ok["backend"] == "本機顯示卡" and ok["resolution"] == "720×1280" and "license_warning" in ok
    card(monkeypatch, used=15500)
    refused = web.post("/stories/5/candidates", json={"scenes": [2], "image_model": "qwen_image_2_1"})
    assert refused.status_code == 409 and "沒有雲端版本" in refused.json()["detail"]
    explicit = web.post(
        "/stories/5/candidates", json={"scenes": [2], "image_model": "qwen_image_2_1", "backend": "colab"}
    )
    assert explicit.status_code == 422
    forced = web.post("/stories/5/candidates", json={"scenes": [2], "backend": "local"}).json()["estimate"]
    assert forced["backend"] == "本機顯示卡"
    assert web.post("/stories/5/candidates", json={"scenes": [2], "backend": "cloud"}).status_code == 422


def test_an_unreadable_card_is_not_a_reason_to_leave_the_machine(web, env, monkeypatch):
    monkeypatch.setattr(gpu_guard, "gpu_state", lambda run=None: None)
    estimate = web.post("/stories/5/candidates", json={"scenes": [2]}).json()["estimate"]
    assert estimate["backend"] == "本機顯示卡" and "local_memory" not in estimate


class FakeZimage:
    """The z-image-colab scripts as the runner calls them. `worker.py up` stands in for the whole Colab session: it
    marks every submitted job COMPLETED with a PNG on this machine, the way the controller does."""

    def __init__(self, env, tmp_path, preflight_rc=0, states=("running",)):
        self.calls, self.env, self.tmp, self.preflight_rc = [], env, tmp_path, preflight_rc
        self.states, self.manifest = list(states), None
        env.zimage_jobs_dir = str(tmp_path / "zimage_jobs")
        env.zimage_sessions_log = str(tmp_path / "sessions.jsonl")
        env.sleep = lambda seconds: None
        with open(env.zimage_sessions_log, "w", encoding="utf-8") as f:
            f.write(json.dumps({"cu_used_measured": 0.27}) + "\n")

    def __call__(self, cmd, **kw):
        script, args = os.path.basename(cmd[1]), cmd[2:]
        self.calls.append((script, *args))
        out, rc = {"ok": True}, 0
        if script == "setup_colab.py":
            rc = self.preflight_rc
        elif script == "submit.py":
            self.manifest = json.load(open(args[1], encoding="utf-8"))
        elif script == "worker.py" and args[0] == "up":
            os.makedirs(self.env.zimage_jobs_dir, exist_ok=True)
            for i, spec in enumerate(self.manifest["jobs"]):
                png = self.tmp / f"colab_{i}.png"
                png.write_bytes(b"\x89PNG colab " + str(i).encode())
                job = {
                    "job_id": f"zj-{i}",
                    "batch": self.manifest["batch"],
                    "seed": spec["seed"],
                    "status": "COMPLETED",
                    "output": str(png),
                    "prompt": spec["prompt"],
                    "negative_prompt": spec["negative"],
                    "cfg": spec["cfg"],
                    "gpu": "NVIDIA L4",
                    "generation_seconds": 18.0,
                }
                with open(os.path.join(self.env.zimage_jobs_dir, f"zj-{i}.json"), "w", encoding="utf-8") as f:
                    json.dump(job, f)
        elif script == "status.py":
            state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
            out = {"controller": {"state": state}, "controller_live": True}
        return subprocess.CompletedProcess(cmd, rc, stdout=json.dumps(out), stderr="")


def test_a_confirmed_colab_job_exports_submits_starts_the_worker_and_files_the_pictures(
    web, env, monkeypatch, tmp_path
):
    card(monkeypatch, used=15500)
    env.run = fake = FakeZimage(env, tmp_path)
    r = web.post("/stories/5/candidates", json={"scenes": [2, 3], "confirm": True}).json()
    assert r["queued"] is True and "Colab" in r["estimate"]["backend"]
    job = env.run_next()
    assert job["status"] == api.COMPLETED, job["error"]
    order = [c[0] + ("-" + c[1] if c[0] == "worker.py" else "") for c in fake.calls]
    assert order[:3] == ["setup_colab.py", "submit.py", "worker.py-up"]  # the free steps first, the paid one last
    assert fake.calls[0][1] == "preflight" and fake.calls[1][1] == "--manifest"
    assert env.guard.calls == [] and env.submitted == [] and not env.server_state["up"]  # the local card is untouched
    assert job["result"]["backend"] == "colab" and job["result"]["images"] == 2 and job["result"]["cu_used"] == 0.27
    assert "show_images" in job["result"]["next"]
    story = cs.load_stories(env.root)[4]
    for scene in (2, 3):
        meta = cs._read_json(cs.candidate_paths(story, scene, "A")["meta"])
        assert meta["backend"] == "colab" and os.path.isfile(cs.candidate_paths(story, scene, "A")["png"])
        assert cs.load_review(story, scene)["status"] == cs.HUMAN_REVIEW  # handed to the user, as for a local render


def test_a_failed_colab_preflight_spends_nothing_and_never_starts_the_worker(web, env, monkeypatch, tmp_path):
    card(monkeypatch, used=15500)
    env.run = fake = FakeZimage(env, tmp_path, preflight_rc=1)
    web.post("/stories/5/candidates", json={"scenes": [2], "confirm": True})
    job = env.run_next()
    assert job["status"] == api.FAILED and "沒有花 CU" in job["error"]
    assert [c[0] for c in fake.calls] == ["setup_colab.py"]


def test_the_drive_consent_pause_is_shown_to_the_user_and_cleared_afterwards(web, env, monkeypatch, tmp_path):
    card(monkeypatch, used=15500)
    seen = []
    env.run = fake = FakeZimage(env, tmp_path, states=("drive_consent", "running"))
    original_update = env._update

    def spy(job_id, **fields):
        if "status" in fields:
            seen.append(fields["status"])
        return original_update(job_id, **fields)

    env._update = spy
    original_script = env._zimage_script

    def script_that_delays_the_jobs(name, *args):
        # the controller only finishes the jobs after the first status poll
        done = original_script(name, *args)
        if name == "worker.py" and args[0] == "up":
            for path in os.listdir(env.zimage_jobs_dir):
                p = os.path.join(env.zimage_jobs_dir, path)
                job = json.load(open(p, encoding="utf-8"))
                job["status"] = "RUNNING"
                json.dump(job, open(p, "w", encoding="utf-8"))
            fake.finish_after_polls = 2
        if name == "status.py" and getattr(fake, "finish_after_polls", 0):
            fake.finish_after_polls -= 1
            if fake.finish_after_polls == 0:
                for path in os.listdir(env.zimage_jobs_dir):
                    p = os.path.join(env.zimage_jobs_dir, path)
                    job = json.load(open(p, encoding="utf-8"))
                    job["status"] = "COMPLETED"
                    json.dump(job, open(p, "w", encoding="utf-8"))
        return done

    env._zimage_script = script_that_delays_the_jobs
    web.post("/stories/5/candidates", json={"scenes": [2], "confirm": True})
    job = env.run_next()
    assert job["status"] == api.COMPLETED, job["error"]
    assert (
        api.WAITING in seen
        and seen.index(api.WAITING) < len(seen) - 1
        and api.RUNNING in seen[seen.index(api.WAITING) :]
    )
    assert api.store.get(job["job_id"])["needs_user_action"] is None


def test_cancelling_a_colab_job_stops_the_session(web, env, monkeypatch, tmp_path):
    card(monkeypatch, used=15500)
    env.run = fake = FakeZimage(env, tmp_path, states=("running",))
    original_script = env._zimage_script

    def script(name, *args):
        done = original_script(name, *args)
        if name == "worker.py" and args[0] == "up":
            for path in os.listdir(env.zimage_jobs_dir):  # a session that never delivers
                os.remove(os.path.join(env.zimage_jobs_dir, path))
            env.cancel_requested.add(job_id)
        return done

    env._zimage_script = script
    job_id = web.post("/stories/5/candidates", json={"scenes": [2], "confirm": True}).json()["job_id"]
    env.run_next()
    assert ("worker.py", "stop") in fake.calls  # the VM must not keep billing


# --- H3 -----------------------------------------------------------------------------------------------------


class FakeH3:
    """Stands in for `run.py --manifest`: records the call, emits the consent line, reports every clip done."""

    def __init__(self, runner, tmp_output):
        self.runner, self.calls, self.statuses, self.out = runner, [], [], tmp_output

    def __call__(self, cmd, **kw):
        manifest = json.load(open(cmd[-1], encoding="utf-8"))
        self.calls.append({"cmd": cmd, "env": kw["env"], "manifest": manifest})
        fake = self

        class Proc:
            returncode = 0

            def wait(self):
                return 0

            @property
            def stderr(self):
                yield "t [CONNECTING_COLAB] DRIVE_CONSENT_NEEDED: approve Google Drive access\n"
                fake.statuses.append(next(j for j in api.store.all() if j["kind"] == "videos")["status"])
                yield "t [CONNECTING_COLAB] Google Drive mounted in 100 s\n"
                fake.statuses.append(next(j for j in api.store.all() if j["kind"] == "videos")["status"])

            @property
            def stdout(self):
                records = []
                for job in manifest["jobs"]:
                    os.makedirs(os.path.dirname(job["output"]), exist_ok=True)
                    open(job["output"], "wb").write(b"mp4")
                    records.append({"scene_id": job["scene_id"], "status": "COMPLETED", "output": job["output"]})
                yield json.dumps({"batch_id": manifest["batch_id"], "records": records, "cu_used_settled": 1.25}) + "\n"

        return Proc()


def ok_run(calls):
    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ready", stderr="")

    return run


def test_unapproved_scenes_and_scenes_without_a_shot_description_cannot_go_to_h3(web, env):
    assert web.post("/stories/1/videos", json={"confirm": True}).status_code == 409  # nothing approved yet
    web.post("/stories/1/candidates", json={"candidates": [1, 2], "scenes": [1, 2], "confirm": True})
    env.run_next()
    web.post("/stories/1/scenes/1/review", json=approve_body(2, 1))
    r = web.post("/stories/1/videos", json={"scenes": [1, 2], "confirm": True})
    assert r.status_code == 409 and "Scene 2 還沒有核准的 master" in r.json()["detail"]
    approve_all(web, env, story=2)  # story 2 has no video blocks
    r = web.post("/stories/2/videos", json={"confirm": True})
    assert r.status_code == 409 and "set_video_prompt" in r.json()["detail"]
    assert api.store.all()[0]["kind"] == "images"  # no video job was ever queued


def png_header(width, height):
    """The first 33 bytes of a PNG: all that png_size reads."""
    return (
        b"\x89PNG\r\n\x1a\n"
        + (13).to_bytes(4, "big")
        + b"IHDR"
        + width.to_bytes(4, "big")
        + height.to_bytes(4, "big")
        + b"\x08\x02\x00\x00\x00"
    )


def set_master_size(env, story_number, scene, size):
    story = cs.select_stories(cs.load_stories(env.root), story_number)[0]
    with open(os.path.join(story.scene_dir(scene), "master.png"), "wb") as f:
        f.write(png_header(*size))


def test_png_size_reads_the_header_and_ignores_anything_else(tmp_path):
    good = tmp_path / "a.png"
    good.write_bytes(png_header(576, 1024))
    assert api.png_size(str(good)) == (576, 1024)
    fake = tmp_path / "b.png"
    fake.write_bytes(b"\x89PNG fake")
    assert api.png_size(str(fake)) is None and api.png_size(str(tmp_path / "missing.png")) is None


def test_h3_estimate_warns_about_small_first_frames_and_stays_quiet_about_full_size_ones(web, env):
    approve_all(web, env)
    for scene, size in ((1, (720, 1280)), (2, (576, 1024)), (3, (432, 768))):
        set_master_size(env, 1, scene, size)
    quote = web.post("/stories/1/videos", json={"scenes": [1, 2, 3]}).json()
    estimate = quote["estimate"]
    assert quote["queued"] is False and len(estimate["first_frame_warnings"]) == 2  # scene 1 is full size
    mild, strong = estimate["first_frame_warnings"]
    assert "Scene 2" in mild and "576×1024" in mild and "1.3 倍" in mild and "很高" not in mild
    assert "Scene 3" in strong and "432×768" in strong and "1.7 倍" in strong and "糊掉" in strong
    assert "告訴使用者" in estimate["first_frame_note"]
    full = web.post("/stories/1/videos", json={"scenes": [1]}).json()["estimate"]
    assert "first_frame_warnings" not in full


def test_the_warning_levels_follow_the_enlargement_factor_h3_has_to_apply():
    story = cs.load_stories()[0]
    assert api.H3_UPSCALE_WARN < 1.3 < api.H3_UPSCALE_STRONG < 1.74  # 576x1024 is mild, 432x768 is strong
    assert abs((1_000_000 / (720 * 1280)) ** 0.5 - 1.04) < 0.01 and story.number == 1


def test_videos_quote_cost_first_then_run_in_sessions_of_four_with_downloaded_models(web, env, tmp_path):
    approve_all(web, env)
    quote = web.post("/stories/1/videos", json={}).json()
    assert quote["queued"] is False and quote["estimate"]["clips"] == 7 and quote["estimate"]["sessions"] == 2
    assert quote["estimate"]["compute_units"] > 0 and "Docker Desktop 要開著" in quote["estimate"]["user_actions"]
    checks = []
    env.run = ok_run(checks)
    env.popen = FakeH3(env, tmp_path)
    job_id = web.post("/stories/1/videos", json={"confirm": True}).json()["job_id"]
    job = env.run_next()
    assert job["status"] == api.COMPLETED, job["error"]
    assert checks[0][-1].endswith("check.py")  # preflight before any session
    calls = env.popen.calls
    assert [len(c["manifest"]["jobs"]) for c in calls] == [4, 3]
    assert all(c["env"]["H3_MODEL_SOURCE"] == "download" for c in calls)
    first = calls[0]["manifest"]["jobs"][0]
    assert first["input"]["image"].endswith(os.path.join("images", "scene_01", "master.png"))
    assert first["settings"]["duration"] == 5 and first["prompt"]["constraints"] == ["locked-camera"]
    assert env.popen.statuses[:2] == [api.WAITING, api.RUNNING]  # consent asked, then cleared by the mount line
    assert job["result"]["clips_completed"] == 7 and job["result"]["cu_used"] == 2.5
    story = cs.load_stories(env.root)[0]
    assert sorted(api.load_clips(story)) == [f"scene_0{i}" for i in range(1, 8)]
    assert web.get(f"/jobs/{job_id}").json()["needs_user_action"] is None


def test_a_failed_preflight_spends_nothing(web, env, tmp_path):
    approve_all(web, env)
    env.run = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="[FAIL] transport:docker", stderr="")
    env.popen = FakeH3(env, tmp_path)
    web.post("/stories/1/videos", json={"confirm": True})
    job = env.run_next()
    assert job["status"] == api.FAILED and "transport:docker" in job["error"] and env.popen.calls == []


def test_consent_done_is_refused_unless_a_job_is_waiting_for_it(web, env):
    web.post("/stories/1/candidates", json={"candidates": [1, 2], "scenes": [1], "confirm": True})
    job_id = api.store.all()[0]["job_id"]
    assert web.post(f"/jobs/{job_id}/consent-done").status_code == 409
    calls = []
    env.run = ok_run(calls)
    # an image job that waits is a Colab render: the z-image-colab worker waits for the same click
    api.store.save(dict(api.store.get(job_id), status=api.WAITING))
    assert web.post(f"/jobs/{job_id}/consent-done").status_code == 200
    assert calls[0][-2].endswith("worker.py") and calls[0][-1] == "consent-done"
    # a video job that waits is an H3 session
    calls.clear()
    api.store.save(dict(api.store.get(job_id), kind="videos", status=api.WAITING))
    assert web.post(f"/jobs/{job_id}/consent-done").status_code == 200 and calls[0][-1].endswith("consent_done.py")


def test_a_shot_description_can_be_saved_from_the_chat_and_is_validated(web, env):
    body = {"description": "The engineer in the first frame leans toward the monitor.", "duration": 6}
    assert web.put("/stories/2/scenes/1/video-prompt", json=body).json()["saved"] is True
    video = cs.load_stories(env.root)[1].scene(1)["video"]
    assert video["duration"] == 6 and video["constraints"] == [] and video["ambience"] is False
    assert web.put("/stories/2/scenes/1/video-prompt", json={"description": " ", "duration": 6}).status_code == 422
    assert web.put("/stories/2/scenes/1/video-prompt", json={"description": "x", "duration": 60}).status_code == 422


# --- cut ----------------------------------------------------------------------------------------------------


def test_the_cut_needs_every_scene_and_keeps_story_order_ambience_and_the_scripts_subtitle(web, env, tmp_path):
    assert web.post("/stories/1/cut", json={}).status_code == 409
    approve_all(web, env)
    env.run = ok_run([])
    env.popen = FakeH3(env, tmp_path)
    web.post("/stories/1/videos", json={"confirm": True})
    env.run_next()
    seen = {}

    def assemble(clips, out, *, subtitle=None):
        seen.update(clips=clips, out=out, subtitle=subtitle)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        open(out, "wb").write(b"mp4")
        return {"output": out, "final_loudness_lufs": -14.2}

    env.assemble = assemble
    web.post("/stories/1/cut", json={})
    job = env.run_next()
    assert job["status"] == api.COMPLETED and job["result"]["url"].startswith(
        "http://localhost:7863/files/projects/ai_short_drama/story_01_2347/videos/cut/"
    )
    assert [c["path"].replace("\\", "/").split("/")[-3:] for c in seen["clips"]] == [
        ["videos", f"scene_0{i}", "clip_v1.mp4"] for i in range(1, 8)
    ]
    assert os.path.basename(seen["out"]) == "story_01_2347_cut_v1.mp4"
    assert [c["ambience"] for c in seen["clips"]] == [False] * 6 + [True]
    assert seen["subtitle"] == "第十八次，開始。"
    web.post("/stories/1/cut", json={"subtitle": ""})
    env.run_next()
    assert seen["subtitle"] is None


# --- files, jobs, auth ----------------------------------------------------------------------------------


def test_the_file_route_serves_project_images_and_story_output_only(web, env, tmp_path):
    web.post("/stories/1/candidates", json={"candidates": [1, 2], "scenes": [1], "confirm": True})
    env.run_next()
    ok = "/files/projects/ai_short_drama/story_01_2347/images/scene_01/candidate_01.png"
    assert web.get(ok).status_code == 200
    (tmp_path / "output" / "story_x").mkdir(parents=True)
    (tmp_path / "output" / "story_x" / "a.mp4").write_bytes(b"x")
    (tmp_path / "output" / "logs").mkdir()
    (tmp_path / "output" / "logs" / "a.png").write_bytes(b"x")
    (tmp_path / "secret.png").write_bytes(b"x")
    assert web.get("/files/output/story_x/a.mp4").status_code == 200
    for bad in (
        "/files/output/logs/a.png",
        "/files/secret.png",
        "/files/projects/ai_short_drama/story_01_2347/story.json",
        "/files/projects/ai_short_drama/%2e%2e/%2e%2e/secret.png",
    ):
        assert web.get(bad).status_code == 404, bad


def test_a_restart_marks_unfinished_jobs_interrupted_and_resumes_nothing(web, env):
    job_id = web.post("/stories/1/candidates", json={"candidates": [1, 2], "confirm": True}).json()["job_id"]
    assert api.store.mark_interrupted() == [job_id]
    assert web.get(f"/jobs/{job_id}").json()["status"] == api.INTERRUPTED
    assert env.run_next()["status"] == api.INTERRUPTED and env.submitted == []  # the queued id is not run
    assert web.post("/stories/2/candidates", json={"candidates": [1, 2], "confirm": True}).json()[
        "queued"
    ]  # and nothing is blocked


def test_a_queued_job_can_be_cancelled_and_a_running_image_job_stops_after_the_current_image(web, env):
    job_id = web.post("/stories/1/candidates", json={"candidates": [1, 2], "confirm": True}).json()["job_id"]
    assert web.post(f"/jobs/{job_id}/cancel").json()["status"] == api.CANCELLED
    assert env.run_next()["status"] == api.CANCELLED and env.submitted == []
    job_id = web.post("/stories/1/candidates", json={"candidates": [1, 2], "confirm": True}).json()["job_id"]
    real = env.submit

    def submit_then_cancel(**kw):
        api.runner.cancel_requested.add(job_id)
        return real(**kw)

    env.submit = submit_then_cancel
    job = env.run_next()
    assert job["status"] == api.CANCELLED and job["result"]["images"] == 1
    assert web.get("/jobs/nope").status_code == 404 and web.get("/jobs").json()["jobs"][0]["job_id"] == job_id


def test_a_token_guards_the_tools_but_not_the_image_route(web, env, monkeypatch):
    monkeypatch.setenv("CONCEPT_API_TOKEN", "s3cret")
    assert web.get("/stories").status_code == 401
    assert web.get("/stories", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert web.get("/stories", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert web.get("/files/nope.png").status_code == 404  # reaches the route, not a 401


def test_a_network_bind_without_a_token_is_refused():
    api.check_bind("127.0.0.1", None)
    api.check_bind("0.0.0.0", "token")
    with pytest.raises(api.gc.UsageError):
        api.check_bind("0.0.0.0", None)


# --- gpu_guard ----------------------------------------------------------------------------------------------


class FakeOllama:
    def __init__(self, loaded, sticky=False, down=False):
        self.loaded, self.sticky, self.down, self.posts = list(loaded), sticky, down, []

    def get(self, url, timeout=0):
        if self.down:
            raise requests.exceptions.ConnectionError("refused")
        models = [{"name": n} for n in self.loaded]

        class R:
            def raise_for_status(self):
                pass

            def json(self):
                return {"models": models}

        return R()

    def post(self, url, json=None, timeout=0):
        self.posts.append(json)
        if not self.sticky:
            self.loaded.remove(json["model"])


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def test_loaded_chat_models_are_unloaded_with_keep_alive_zero():
    ollama = FakeOllama(["qwen3.5:9b"])
    assert gpu_guard.unload_models(ollama, sleep=lambda s: None) == ["qwen3.5:9b"]
    assert ollama.posts == [{"model": "qwen3.5:9b", "keep_alive": 0}] and gpu_guard.loaded_models(ollama) == []


def test_no_ollama_or_nothing_loaded_is_not_an_error():
    assert gpu_guard.unload_models(FakeOllama([], down=True)) == []
    assert gpu_guard.before_image(http=FakeOllama([]), log=lambda m: None) == []


def test_a_model_that_stays_loaded_stops_the_step_instead_of_rendering_into_a_full_card():
    clock = Clock()
    with pytest.raises(gpu_guard.GpuBusy, match="qwen3.5:9b"):
        gpu_guard.unload_models(FakeOllama(["qwen3.5:9b"], sticky=True), timeout=30, sleep=clock.sleep, clock=clock)
    assert clock.t >= 30


def smi(rows):
    rows = list(rows)

    def run(cmd, **kw):
        row = rows.pop(0) if len(rows) > 1 else rows[0]
        if row is None:
            raise OSError("no nvidia-smi")
        return subprocess.CompletedProcess(cmd, 0, stdout=row + "\n", stderr="")

    return run


def test_the_batch_waits_for_a_free_cool_card_and_gives_up_with_the_reason():
    clock = Clock()
    got = gpu_guard.before_batch(
        max_start_temp_c=55,
        http=FakeOllama([]),
        run=smi(["70, 7000, 8192", "60, 900, 8192", "50, 900, 8192"]),
        sleep=clock.sleep,
        clock=clock,
        log=lambda m: None,
    )
    assert got["gpu"] == {"temp_c": 50.0, "used_mib": 900.0, "total_mib": 8192.0} and clock.t > 0
    clock = Clock()
    with pytest.raises(gpu_guard.GpuBusy, match="7000 MiB"):
        gpu_guard.before_batch(
            max_start_temp_c=55,
            http=FakeOllama([]),
            run=smi(["50, 7000, 8192"]),
            sleep=clock.sleep,
            clock=clock,
            wait_seconds=20,
            log=lambda m: None,
        )
    assert (
        gpu_guard.before_batch(max_start_temp_c=55, http=FakeOllama([]), run=smi([None]), log=lambda m: None)["gpu"]
        is None
    )


class FakePsutil:
    """Just enough of psutil: a list of (pid, ppid, name) processes, of which `alive` pids exist."""

    class NoSuchProcess(Exception):
        pass

    class AccessDenied(Exception):
        pass

    def __init__(self, processes, alive):
        self.processes, self.alive, self.killed = processes, set(alive), []

    def process_iter(self, attrs=None):
        fake = self

        class P:
            def __init__(self, pid, ppid, name):
                self.info = {"pid": pid, "ppid": ppid, "name": name}

            def kill(self):
                fake.killed.append(self.info["pid"])

        return [P(*p) for p in self.processes]

    def pid_exists(self, pid):
        return pid in self.alive


def test_a_model_runner_whose_ollama_is_gone_is_stopped_and_a_live_one_is_left_alone():
    """2026-10-17: a restart killed Ollama but not its llama-server, which kept the 7.4 GB chat model in video memory
    where no unload could reach it, while /api/ps said nothing was loaded."""
    ps = FakePsutil(
        [
            (100, 1, "llama-server.exe"),
            (200, 20, "llama-server.exe"),
            (300, 1, "chrome.exe"),
            (400, 1, "LLAMA-SERVER.EXE"),
        ],
        alive=[20],  # pid 200's parent is a running Ollama; the parents of 100 and 400 are gone; chrome is not a runner
    )
    logged = []
    assert REAL_KILL_ORPHAN_RUNNERS(ps, log=logged.append) == [100, 400]
    assert ps.killed == [100, 400] and "100, 400" in logged[0]
    assert REAL_KILL_ORPHAN_RUNNERS(FakePsutil([(200, 20, "llama-server.exe")], alive=[20]), log=logged.append) == []


def test_the_batch_sweeps_orphaned_runners_before_it_looks_at_the_card(monkeypatch):
    order = []
    monkeypatch.setattr(gpu_guard, "kill_orphan_runners", lambda *a, **k: order.append("sweep") or [])
    gpu_guard.before_batch(
        max_start_temp_c=55,
        http=FakeOllama([]),
        run=lambda cmd, **kw: (
            order.append("smi") or subprocess.CompletedProcess(cmd, 0, stdout="45, 800, 16311\n", stderr="")
        ),
        sleep=lambda s: None,
        log=lambda m: None,
    )
    assert order[0] == "sweep" and "smi" in order


def test_a_half_held_16_gb_card_is_not_refused_by_the_batch_check_but_a_practically_full_one_is():
    """2026-10-17: the estimate said 'draw locally at 576x1024' while the batch refused with 'VRAM 8002 MiB used (limit
    2500)', a limit from the 8 GB card. The batch check now asks for free memory, the same 1,500 MiB the estimate uses."""
    got = gpu_guard.before_batch(
        max_start_temp_c=55, http=FakeOllama([]), run=smi(["45, 8002, 16311"]), sleep=lambda s: None, log=lambda m: None
    )
    assert got["gpu"]["used_mib"] == 8002.0
    clock = Clock()
    with pytest.raises(gpu_guard.GpuBusy, match="只剩 811 MiB"):
        gpu_guard.before_batch(
            max_start_temp_c=55,
            http=FakeOllama([]),
            run=smi(["45, 15500, 16311"]),
            sleep=clock.sleep,
            clock=clock,
            wait_seconds=20,
            log=lambda m: None,
        )
    assert gpu_guard.START_MIN_FREE_MIB == api.LOCAL_MIN_FREE_MIB  # the estimate and the batch can no longer disagree


def test_a_model_reloaded_by_the_chat_reply_during_the_wait_is_unloaded_again():
    """2026-10-17: the model was unloaded when the job started, the chat reply loaded it again, and the batch waited
    out Ollama's 5-minute keep_alive and failed one second early with GpuBusy."""
    clock = Clock()
    ollama = FakeOllama([])
    seen = {"n": 0}

    def run(cmd, **kw):
        seen["n"] += 1
        if seen["n"] == 1:
            ollama.loaded.append("qwen3.5:9b")  # the chat reply loads the model right after the first unload
        used = 16200 if ollama.loaded else 8000  # another program holds 8 GB; with the chat model back the card is full
        return subprocess.CompletedProcess(cmd, 0, stdout=f"45, {used}, 16311\n", stderr="")

    logged = []
    got = gpu_guard.before_batch(
        max_start_temp_c=55, http=ollama, run=run, sleep=clock.sleep, clock=clock, log=logged.append
    )
    assert got["gpu"]["used_mib"] == 8000 and clock.t < 30  # seconds, not the 300 s of the wait window
    assert {"model": "qwen3.5:9b", "keep_alive": 0} in ollama.posts and any("再卸載" in line for line in logged)


def test_a_card_held_by_something_else_still_stops_the_batch_after_re_unloading():
    clock = Clock()
    with pytest.raises(gpu_guard.GpuBusy, match="15500 MiB"):
        gpu_guard.before_batch(
            max_start_temp_c=55,
            http=FakeOllama([]),
            run=smi(["45, 15500, 16311"]),
            sleep=clock.sleep,
            clock=clock,
            wait_seconds=20,
            log=lambda m: None,
        )


# --- concept_cut --------------------------------------------------------------------------------------------


def test_clip_gains_level_speech_to_the_reference_and_keep_ambience_lower():
    assert cc.clip_gain_db(-14.6) == -8.4
    assert cc.clip_gain_db(-35.1, ambience=True) == 4.1  # to -31, not -23
    assert cc.clip_gain_db(None) == 0.0 and cc.clip_gain_db(-70.0) == 0.0  # silence is not amplified


def test_the_cut_command_joins_in_order_levels_and_shows_the_subtitle_at_the_end():
    cmd = cc.final_command(
        "ffmpeg",
        ["a.mp4", "b.mp4"],
        [-2.9, 4.1],
        -24.1,
        "out.mp4",
        subtitle_file="s.txt",
        subtitle_start=6.5,
        font="C:\\f.ttc",
    )
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "[0:a]volume=-2.90dB[a0];[1:a]volume=4.10dB[a1]" in graph
    assert "[0:v][a0][1:v][a1]concat=n=2:v=1:a=1" in graph
    assert "enable='gte(t,6.500)'" in graph and "textfile='s.txt'" in graph
    assert "volume=10.10dB,alimiter" in graph and "loudnorm" not in graph
    assert cmd[cmd.index("-map") + 1] == "[v]" and cmd[-1] == "out.mp4"
    plain = cc.final_command("ffmpeg", ["a.mp4"], [0.0], None, "out.mp4")
    assert "drawtext" not in " ".join(plain) and plain[plain.index("-map") + 1] == "[v0]"


def test_assemble_measures_each_clip_then_the_mix_and_refuses_a_missing_clip(tmp_path):
    clips = []
    for name in ("a.mp4", "b.mp4"):
        (tmp_path / name).write_bytes(b"x")
        clips.append({"path": str(tmp_path / name), "ambience": name == "b.mp4"})
    logs = iter(
        [
            "Duration: 00:00:05.17,\nSummary:\n I: -20.1 LUFS",
            "Duration: 00:00:08.00,\nSummary:\n I: -35.1 LUFS",
            "Summary:\n I: -24.0 LUFS",
            "",
            "Summary:\n I: -14.2 LUFS",
        ]
    )
    cmds = []

    def run(cmd, **kw):
        cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=next(logs))

    out = str(tmp_path / "cut" / "x.mp4")
    result = cc.assemble(clips, out, subtitle="完", ffmpeg="ffmpeg", font="f.ttc", run=run)
    assert result["clip_gain_db"] == [-2.9, 4.1] and result["mix_loudness_lufs"] == -24.0
    assert result["final_loudness_lufs"] == -14.2 and result["seconds"] == 13.17
    assert result["subtitle_start"] == round(13.17 - cc.SUBTITLE_SECONDS, 2) and len(cmds) == 5
    assert open(os.path.splitext(out)[0] + ".subtitle.txt", encoding="utf-8").read() == "完"
    with pytest.raises(api.gc.UsageError, match="找不到片段"):
        cc.assemble([{"path": str(tmp_path / "nope.mp4")}], out, ffmpeg="ffmpeg", run=run)


def test_start_server_listens_on_the_port_of_comfyui_url(monkeypatch):
    """Windows can reserve 8188 after a restart (2026-10-04); COMFYUI_URL then moves both the client and the
    server it starts."""
    import comfyui_client as client

    seen = []
    monkeypatch.setattr(
        client.subprocess, "Popen", lambda cmd, **kw: seen.append(cmd) or type("P", (), {"poll": lambda s: None})()
    )
    monkeypatch.setattr(client, "is_server_running", lambda *a, **k: True)
    for url, port in (
        ("http://127.0.0.1:9188", "9188"),
        ("http://127.0.0.1:8188", "8188"),
        ("http://localhost", "8188"),
    ):
        monkeypatch.setattr(client, "COMFYUI_URL", url)
        client.start_server(extra_args=["--disable-smart-memory"])
        cmd = seen[-1]
        assert cmd[cmd.index("--port") + 1] == port and cmd[-1] == "--disable-smart-memory"


def test_a_hung_comfyui_is_restarted_and_the_batch_resumes_where_it_stopped(web, env):
    """2026-10-04: sampling stuck at step 0/8 three times (Model Initializing, ComfyUI's HTTP server silent).
    The job's own ComfyUI is restarted and finished images are not redone; the 20-minute library timeout is
    cut for the job and restored afterwards."""
    import comfyui_client as client

    real, calls, starts, limits = env.submit, {"n": 0}, {"n": 0}, []

    def flaky(**kw):
        calls["n"] += 1
        limits.append(client.POLL_TIMEOUT_SECONDS_ZIMAGE)
        if calls["n"] == 3:
            raise client.ComfyUIUnavailable("ComfyUI 伺服器連續 7 次沒有回應")
        return real(**kw)

    def start():
        starts["n"] += 1
        env.server_state["up"] = True
        return env.comfy

    env.submit, env.start_comfyui = flaky, start
    before = client.POLL_TIMEOUT_SECONDS_ZIMAGE
    web.post("/stories/2/candidates", json={"candidates": [1, 2], "scenes": [1, 2], "confirm": True})
    job = env.run_next()
    assert job["status"] == api.COMPLETED, job["error"]
    assert job["result"]["images"] == 4 and job["result"]["comfyui_restarts"] == 1 and starts["n"] == 2
    assert len({c["seed"] for c in env.submitted}) == len(env.submitted) == 4  # nothing rendered twice
    assert set(limits) == {api.IMAGE_STALL_SECONDS} and client.POLL_TIMEOUT_SECONDS_ZIMAGE == before
    assert [c[0] for c in env.guard.calls].count("batch") == 2  # the card is checked again before the restart


def test_a_comfyui_the_job_did_not_start_is_never_restarted_and_restarts_are_capped(web, env):
    import comfyui_client as client

    def hang(**kw):
        raise client.ComfyUIUnavailable("no answer")

    env.submit = hang
    env.server_state["up"] = True  # someone else's ComfyUI
    web.post("/stories/2/candidates", json={"candidates": [1, 2], "scenes": [1], "confirm": True})
    job = env.run_next()
    assert job["status"] == api.FAILED and "no answer" in job["error"] and env.comfy.terminated is False
    env.server_state["up"] = False  # now it is the job's own, but it never recovers
    web.post("/stories/2/candidates", json={"candidates": [1, 2], "scenes": [1], "confirm": True})
    job = env.run_next()
    assert job["status"] == api.FAILED and env.comfy.terminated is True


def test_the_first_batch_is_one_image_per_scene_and_that_is_enough_to_review(web, env):
    """The card throttles after about three images and a batch can die part-way, so the default batch covers
    every scene once. A scene with one candidate can be approved, or given a second one on request."""
    web.post("/stories/4/candidates", json={"confirm": True})
    job = env.run_next()
    assert job["status"] == api.COMPLETED and job["result"]["images"] == 7
    scenes = web.get("/stories/4/scenes").json()["scenes"]
    assert [len(s["candidates"]) for s in scenes] == [1] * 7 and {s["status"] for s in scenes} == {cs.HUMAN_REVIEW}
    assert web.post("/stories/4/scenes/1/review", json=approve_body(1, 1)).status_code == 200
    # the second batch skips the approved scene: it already has its master
    r = web.post("/stories/4/candidates", json={"candidates": [2], "scenes": [1, 2, 3]}).json()
    assert r["estimate"]["images"] == 2
    web.post("/stories/4/candidates", json={"candidates": [2], "scenes": [1, 2, 3], "confirm": True})
    env.run_next()
    scenes = web.get("/stories/4/scenes").json()["scenes"]
    assert [len(s["candidates"]) for s in scenes[:3]] == [1, 2, 2] and scenes[0]["status"] == cs.APPROVED


def test_stills_and_clips_live_apart_and_new_clips_never_overwrite_old_ones(web, env, tmp_path):
    """One story folder, two sides: images/scene_NN for stills and their records, videos/scene_NN for clips,
    videos/cut for cuts. A redone clip becomes clip_v2 next to clip_v1."""
    approve_all(web, env)
    env.run = ok_run([])
    env.popen = FakeH3(env, tmp_path)
    for _ in range(2):
        web.post("/stories/1/videos", json={"scenes": [5], "confirm": True})
        assert env.run_next()["status"] == api.COMPLETED
    story = cs.load_stories(env.root)[0]
    assert sorted(os.listdir(story.clip_dir(5))) == ["clip_v1.mp4", "clip_v2.mp4"]
    assert api.load_clips(story)["scene_05"]["path"].endswith("videos/scene_05/clip_v2.mp4")  # the cut uses the newest
    assert not [f for f in os.listdir(story.scene_dir(5)) if f.endswith(".mp4")]
    assert os.path.isfile(os.path.join(story.scene_dir(5), "master.png"))
    assert os.listdir(os.path.join(story.dir, "videos", "_batches"))  # the manifests that were sent


# --- keeping the card cool ----------------------------------------------------------------------------------


def test_an_image_waits_until_the_card_has_cooled_and_gives_up_if_it_never_does():
    """The owner would rather wait than run the card at its throttle point: every image starts at or below the
    limit. A card that never cools means something else is heating it, and that stops the batch."""
    clock = Clock()
    got = gpu_guard.wait_until_cool(
        60,
        run=smi(["81, 900, 8192", "70, 900, 8192", "60, 900, 8192"]),
        sleep=clock.sleep,
        clock=clock,
        log=lambda m: None,
    )
    assert got == {"waited_seconds": 2 * gpu_guard.SAMPLE_SECONDS, "temp_c": 60.0}
    clock = Clock()
    with pytest.raises(gpu_guard.GpuBusy, match="沒有降到 60"):
        gpu_guard.wait_until_cool(
            60, run=smi(["75, 900, 8192"]), sleep=clock.sleep, clock=clock, timeout=40, log=lambda m: None
        )
    # an unreadable nvidia-smi or a gate of 0 never blocks
    assert gpu_guard.wait_until_cool(60, run=smi([None]))["temp_c"] is None
    assert gpu_guard.wait_until_cool(0, run=smi(["90, 900, 8192"]))["waited_seconds"] == 0.0


def test_the_thermal_summary_counts_time_at_the_throttle_point():
    samples = [(0, 55.0), (5, 70.0), (10, 83.0), (15, 84.0), (20, None), (25, 62.0)]
    assert gpu_guard.summarize(samples) == {"samples": 5, "peak_c": 84.0, "mean_c": 70.8, "seconds_at_throttle": 10}
    assert gpu_guard.summarize([])["peak_c"] is None


def test_the_thermal_log_writes_a_curve_with_the_power_limit_and_image_marks(tmp_path):
    def run(cmd, **kw):
        out = "130.00" if "power.limit" in cmd[1] else "64, 1200, 8192"
        return subprocess.CompletedProcess(cmd, 0, stdout=out + "\n", stderr="")

    log = gpu_guard.ThermalLog(str(tmp_path / "t" / "log.csv"), run=run, interval=0.05).start()
    log.mark("start scene_01 A")
    import time

    time.sleep(0.2)
    summary = log.stop()
    lines = open(summary["log"], encoding="utf-8").read().splitlines()
    assert lines[0].startswith("# power_limit_w=130.0") and lines[1] == "elapsed_s,temp_c,used_mib,event"
    assert any(line.endswith(",start scene_01 A") for line in lines)
    assert summary["peak_c"] == 64.0 and summary["samples"] >= 1 and summary["seconds_at_throttle"] == 0


def test_the_estimate_includes_the_cooldown_wait(web, env):
    r = web.post("/stories/4/candidates", json={}).json()
    assert r["estimate"]["minutes"] == round(
        (api.LOCAL_BATCH_STARTUP_SECONDS + 7 * (api.SECONDS_PER_IMAGE + api.COOLDOWN_SECONDS_PER_IMAGE)) / 60
    )
    assert "60°C" in r["estimate"]["gpu"]


def _metrics(**kw):
    m = {
        "width": 720,
        "height": 1280,
        "sharpness": 120.0,
        "luma": 120.0,
        "clipped": 0.0,
        "faces": 0,
        "det_score": 0.0,
        "face_height_frac": 0.0,
        "yaw": 0.0,
        "embedding": None,
    }
    m.update(kw)
    return m


def test_a_blurry_master_stops_the_h3_quote_before_any_cu(web, env, monkeypatch):
    import frame_check

    approve_all(web, env)
    monkeypatch.setattr(
        frame_check,
        "run_measure_subprocess",
        lambda paths: [_metrics(sharpness=2.0) if "scene_02" in p else _metrics() for p in paths],
    )
    r = web.post("/stories/1/videos", json={"scenes": [1, 2], "confirm": True})
    assert r.status_code == 409 and "Scene 2" in r.json()["detail"] and "Scene 1" not in r.json()["detail"]
    assert all(j["kind"] != "videos" for j in api.store.all()) if hasattr(api, "store") else True


def test_a_master_that_looks_like_someone_else_only_warns_in_the_quote(web, env, monkeypatch):
    import frame_check

    approve_all(web, env)
    face = {"faces": 1, "det_score": 0.9, "face_height_frac": 0.2}
    embeddings = {"scene_01": [1.0, 0.0], "scene_02": [0.95, 0.31], "scene_03": [0.0, 1.0]}
    monkeypatch.setattr(
        frame_check,
        "run_measure_subprocess",
        lambda paths: [_metrics(embedding=next(v for k, v in embeddings.items() if k in p), **face) for p in paths],
    )
    quote = web.post("/stories/1/videos", json={"scenes": [1, 2, 3]}).json()
    assert quote["queued"] is False
    assert any("Scene 3" in w for w in quote["estimate"]["frame_check_warnings"])
