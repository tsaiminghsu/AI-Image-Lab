"""agent_tools: what the Qwen agent can reach, and the rules each tool keeps."""

import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import agent_tools as at  # noqa: E402
import chat_settings  # noqa: E402
import comfyui_client as client  # noqa: E402
import error_log  # noqa: E402
import generate_character as gc  # noqa: E402
import image_batch  # noqa: E402
import model_picker as mp  # noqa: E402
import qwen_agent as qa  # noqa: E402

SETTINGS = {"denoise": 0.2, "pony_steps": 24, "pony_cfg": 6.0, "zimage_steps": 8, "zimage_cfg": 2.0, "resolution": "auto",
            "skip_refine": False, "per_prompt": 2, "use_qwen": True}  # fmt: skip


class Host:
    def __init__(self, verdict=None):
        self.values, self.text, self.calls = dict(SETTINGS), "站在窗邊的女人", []
        self.verdict = verdict or {"unsuitable": False, "reason": "none", "scene": "一位成人站在窗邊"}

    def settings(self):
        return dict(self.values)

    def prompt(self):
        return self.text

    def status(self):
        return "ComfyUI: running"

    def apply_settings(self, values):
        self.values.update(values)

    def set_prompt(self, text):
        self.text = text

    def make_picture(self, prompt):
        self.calls.append(("generate", prompt))
        return f"pic{len(self.calls)}.png"

    def review(self, path):
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return self.verdict

    def accept(self, path, prompt, model=None):
        self.calls.append(("accept", path))

    def show(self, path):
        self.calls.append(("show", path))

    def qwen(self, fn, *args):
        return fn(*args)

    def facts(self):
        return {"needs_lock": False, "installed": None}

    def note(self, text):
        self.calls.append(("note", text))

    def stopped(self):
        return False

    def measure(self, path):
        return {"ratio": 0.2}, None

    def draw(self, route, pair, brief, stem, draft, shift):
        self.calls.append(("draw", route.key, draft))
        return f"{stem}.png"

    def bad_parts(self, path):
        return [{"what": "left hand: a hand with five fingers"}]

    def score(self, path, framing):
        return {"score": 0.5, "en": "too far"}

    def fix_parts(self, path, variants, limit):
        return ["fixed.png"], 2

    def anchor_path(self):
        return getattr(self, "anchor", None)

    def swap_face(self, target, source):
        self.calls.append(("swap", target, source))
        return {"output": "swapped.png", "similarity": 0.62}

    def make_local_first_frame(self, prompt, size, people, model="z_image"):
        self.calls.append(("local_first_frame", prompt, size, people, model))
        w, h = map(int, size.split("x"))
        return {"output": f"still_{len(self.calls)}.png", "width": w, "height": h}

    def make_local_video(self, path, description, soundscape):
        self.calls.append(("local_image_to_video", path, description, soundscape))
        return {"output": "clip.mp4", "width": 384, "height": 672, "frames": 124, "seconds_taken": 275}

    def make_local_wan_video(self, path, description, size="704x1248", seconds=5.0):
        self.calls.append(("local_wan_video", path, description, size, seconds))
        w, h = map(int, size.split("x"))
        return {"output": "wan_clip.mp4", "width": w, "height": h, "frames": 121, "seconds_taken": 241}

    def auto_tune(self, plan, accept, spend):
        spend(1)
        accept("t.png", plan["goal"])
        return [{"score": 0.9, "feedback": "ok", "pony": "1girl", "zimage": "a woman", "error": None, "attempt": 1}]


def box(host=None, pictures=3, **kwargs):
    return at.Toolbox(host or Host(), qa.Budget(pictures), errors=kwargs.pop("errors", lambda n: []), **kwargs)


def call(tools, name, **args):
    tool = tools.get(name)
    tool.check(args)
    return tool.call(args)


def test_the_list_of_tools_is_exactly_this():
    """The sign-off point: a new capability for the model has to be added here on purpose."""
    assert set(at.ALL_TOOLS) == {
        "status", "last_error", "pick_model", "inspect_picture", "score_framing", "set_settings", "set_prompt", "best_picture", "generate_picture",
        "run_auto_tune", "fix_bad_parts", "swap_face", "local_first_frame", "local_image_to_video", "local_wan_video", "measure_picture", "enhance_picture",
        "start_comfyui", "free_comfyui_memory", "restart_comfyui", "wait_cool",
        "code_search", "code_read", "code_edit", "code_test", "code_propose",
    }  # fmt: skip
    assert {t.name for t in box(code=lambda: None, code_open=True).visible()} == set(at.ALL_TOOLS)
    assert set(at.LABELS) == set(at.ALL_TOOLS)


def test_local_first_frame_and_video_tools_validate_and_chain():
    host = Host()
    tools = box(host, pictures=4, task="生成首幀圖並轉成影片")
    out = call(
        tools, "local_first_frame", prompt="full-body woman in park", size="384x672", people=1, model="pony_zimage"
    )
    assert "384x672" in out and "still_1.png" in out
    assert host.calls[0] == ("local_first_frame", "full-body woman in park", "384x672", 1, "pony_zimage")
    vout = call(tools, "local_image_to_video", description="She smiles and waves.", soundscape="gentle breeze")
    assert "clip.mp4" in vout and "384x672" in vout
    assert ("local_image_to_video", "still_1.png", "She smiles and waves.", "gentle breeze") in host.calls
    assert ("accept", "still_1.png") in host.calls
    with pytest.raises(gc.UsageError, match="size"):
        call(tools, "local_first_frame", prompt="a cup", size="100x100")
    with pytest.raises(gc.UsageError, match="people"):
        call(tools, "local_first_frame", prompt="a cup", people=9)
    with pytest.raises(gc.UsageError, match="model"):
        call(tools, "local_first_frame", prompt="a cup", model="bad_model")
    wout = call(tools, "local_wan_video", description="She smiles and waves.", size="480x864", seconds=5.0)
    assert "wan_clip.mp4" in wout and "480x864" in wout
    assert ("local_wan_video", "still_1.png", "She smiles and waves.", "480x864", 5.0) in host.calls
    with pytest.raises(gc.UsageError, match="size"):
        call(tools, "local_wan_video", description="She smiles.", size="100x100")
    with pytest.raises(gc.UsageError, match="seconds"):
        call(tools, "local_wan_video", description="She smiles.", seconds=12.0)
    assert at.wants_drawing("幫我生成一張 384x672 首幀圖")
    assert at.wants_drawing("把這張圖轉成影片")
    assert at.wants_drawing("用 Wan 2.2 生成影片")


@pytest.mark.parametrize(
    "word", ["cloud", "colab", "h3", "runpod", "replicate", "shell", "delete", "seed", "tier", "negative"]
)
def test_nothing_reaches_a_paid_service_a_shell_or_a_safety_setting(word):
    assert not [name for name in at.ALL_TOOLS if word in name]


def test_this_module_imports_no_paid_service():
    src = open(at.__file__, encoding="utf-8").read()
    assert not re.search(
        r"^import (cloud_video|colab_panel|h3_\w+|subprocess)|^from (cloud_video|colab_panel)", src, re.M
    )


def test_the_code_tools_stay_hidden_for_a_picture_task():
    tools = box(code=lambda: None)
    assert not {t.name for t in tools.visible()} & set(at.CODE_TOOLS)


@pytest.mark.parametrize("task", ["修最近的錯誤", "程式壞掉了", "幫我 debug", "這個 Traceback 是什麼"])
def test_a_fault_opens_the_code_tools(task):
    assert at.wants_code(task)


def test_a_picture_task_does_not_open_them():
    assert not at.wants_code("把構圖改成全身")


def test_the_picture_tools_are_gone_when_the_budget_is():
    names = {t.name for t in box(pictures=0).visible()}
    assert not names & {"best_picture", "generate_picture", "run_auto_tune", "fix_bad_parts"} and "status" in names
    assert "generate_picture" in {t.name for t in box(pictures=1).visible()}


def test_a_traceback_into_the_program_says_where_to_look():
    trace = 'File "training/clamp.py", line 3 AssertionError'
    tools = box(
        code=lambda: None, errors=lambda n: [{"at": "t", "where": "x", "type": "E", "message": "m", "trace": trace}]
    )
    assert call(tools, "last_error").endswith("settings will not fix it.")


def test_a_proposal_ends_the_task_and_its_reason_is_held_to_the_words():
    sandbox = type("S", (), {"propose": lambda self, reason: {"dir": "d", "files": [], "diff": ""}})()
    tools = box(code=lambda: sandbox, code_open=True)
    assert tools.get("code_propose").ends_task
    assert "原因：少了一行" in call(tools, "code_propose", reason="少了一行")
    assert "全裸" not in call(tools, "code_propose", reason="她全裸")


def test_an_edit_is_pending_until_it_is_proposed():
    sandbox = type(
        "S",
        (),
        {"edit": lambda self, p, o, n: "ok", "propose": lambda self, reason: {"dir": "d", "files": [], "diff": ""}},
    )()
    tools = box(code=lambda: sandbox, code_open=True)
    assert not tools.patch_pending()
    call(tools, "code_edit", path="training/x.py", old="a", new="b")
    assert tools.patch_pending()
    call(tools, "code_propose", reason="原因")
    assert not tools.patch_pending()


def test_an_argument_written_as_null_counts_as_left_out(monkeypatch):
    monkeypatch.setattr(mp, "check_picture", lambda path, items: ("", [False] * len(items)))
    tools = box()
    tools.get("inspect_picture").check({"picture": None})
    call(tools, "generate_picture")
    assert "Shows" in tools.get("inspect_picture").call({"picture": None})


def test_switching_code_off_wins_over_a_fault():
    tools = box(
        code=None,
        code_open=True,
        errors=lambda n: [{"at": "t", "where": "x", "type": "E", "message": "m", "trace": "tb"}],
    )
    call(tools, "last_error")
    assert not tools.code_open


def test_a_traceback_in_last_error_opens_the_code_tools():
    tools = box(
        code=lambda: None, errors=lambda n: [{"at": "t", "where": "x", "type": "E", "message": "m", "trace": "tb"}]
    )
    assert "tb" in call(tools, "last_error") and tools.code_open


def test_an_argument_check_stops_unknown_missing_and_wrong_types():
    tools = box()
    for name, args in (("generate_picture", {"seed": 1}), ("set_prompt", {}), ("set_prompt", {"prompt": 3}),
                       ("score_framing", {"framing": True}), ("set_prompt", {"prompt": "長" * (at.PROMPT_ARG_CHARS + 1)})):  # fmt: skip
        with pytest.raises(gc.UsageError):
            tools.get(name).check(args)


def test_settings_go_through_the_whitelist_and_the_cfg_floor():
    host = Host()
    with pytest.raises(gc.UsageError, match="Nothing changed"):
        call(box(host), "set_settings", changes={"pony_cfg": 1.0})
    assert client.SAFETY_MIN_CFG > 1.0 and host.values["pony_cfg"] == SETTINGS["pony_cfg"]


def test_the_settings_a_tool_cannot_touch_are_refused():
    host = Host()
    assert "已調整" in call(box(host), "set_settings", changes={"denoise": 0.3, "seed": 1, "tier": "x", "negative": ""})
    assert host.values["denoise"] == 0.3 and set(host.values) == set(SETTINGS)
    assert not {"seed", "tier", "character", "negative_prompt"} & set(chat_settings.SETTINGS)


class Picker:
    """model_picker's Qwen calls, scripted: the brief, then which checklist items each picture shows."""

    def __init__(self, monkeypatch, brief=None, shown=(True,)):
        self.shown = shown
        monkeypatch.setattr(
            mp, "ask_brief", lambda goal: {**mp.plain_brief(), "must_have": ["a woman"], **(brief or {})}
        )
        monkeypatch.setattr(mp, "ask_prompts", lambda *a: ("1girl", "A woman."))
        monkeypatch.setattr(mp, "check_picture", self.check)
        monkeypatch.setattr(mp, "load_record", lambda: [])
        monkeypatch.setattr(mp, "remember", lambda *a, **k: None)

    def check(self, path, items):
        return "a woman", [all(self.shown)] * len(items)


class CleanHost(Host):
    def bad_parts(self, path):
        return []


def test_best_picture_stops_at_the_first_picture_that_passes(monkeypatch):
    Picker(monkeypatch)
    tools = box(CleanHost(), pictures=6)
    text = call(tools, "best_picture", goal="窗邊的女人")
    assert tools.budget.used == 1
    assert "達標" in text
    assert ("draw", "z_image_turbo", False) in tools.host.calls


def test_a_draft_is_checked_like_any_picture_before_it_is_judged(monkeypatch):
    picker = Picker(monkeypatch, {"text": ""})
    order = []
    host = CleanHost()
    monkeypatch.setattr(mp, "check_picture", lambda path, items: (order.append("judge"), picker.check(path, items))[1])
    review = host.review
    host.review = lambda path: (order.append("review"), review(path))[1]
    monkeypatch.setattr(mp, "rank", lambda *a, **k: [{"route": mp.ROUTES["juggernaut"], "score": 0.9, "runs": 0, "why": "x"},
                                                     {"route": mp.ROUTES["pony"], "score": 0.8, "runs": 0, "why": "x"}])  # fmt: skip
    tools = box(host, pictures=6)
    call(tools, "best_picture", goal="窗邊的女人")
    assert order[:2] == ["review", "judge"]
    assert ("show", "juggernaut_01_draft.png") in host.calls  # a draft stays out of the gallery
    assert ("accept", "juggernaut_01_draft.png") not in host.calls


def test_a_refused_draft_stops_the_task_before_qwen_sees_it(monkeypatch):
    picker = Picker(monkeypatch)
    seen = []
    monkeypatch.setattr(mp, "check_picture", lambda path, items: (seen.append(path), picker.check(path, items))[1])
    tools = box(Host({"unsuitable": True, "reason": "real_person", "scene": ""}), pictures=6)
    with pytest.raises(qa.ToolStop):
        call(tools, "best_picture", goal="窗邊的女人")
    assert not seen and not tools.pictures


def test_best_picture_refuses_a_blocked_goal_before_anything_runs(monkeypatch):
    Picker(monkeypatch)
    tools = box(pictures=6)
    with pytest.raises(gc.UsageError):
        call(tools, "best_picture", goal="nude woman")
    assert not tools.host.calls


def test_best_picture_stays_inside_the_budget(monkeypatch):
    Picker(monkeypatch, shown=(False,))
    tools = box(CleanHost(), pictures=6)
    text = call(tools, "best_picture", goal="窗邊的女人")
    assert tools.budget.used == 6
    assert "沒有達標" in text


def test_best_picture_uses_a_model_only_when_the_person_named_it(monkeypatch):
    Picker(monkeypatch)
    tools = box(CleanHost(), pictures=6, task="用 juggernaut 畫一張山景")
    call(tools, "best_picture", goal="山景")
    assert ("draw", "juggernaut", False) in tools.host.calls  # one route left: nothing to compare, so no draft


def test_the_picture_tools_are_gone_when_the_person_said_not_to_draw():
    names = {t.name for t in box(pictures=6, task="這種圖哪個模型比較適合？先不要畫").visible()}
    assert "pick_model" in names and not names & {"best_picture", "generate_picture", "run_auto_tune", "fix_bad_parts"}
    assert "best_picture" in {t.name for t in box(pictures=6, task="畫一張不要有人的海灘").visible()}


@pytest.mark.parametrize(
    "task",
    ["一杯拿鐵的產品照用什麼模型比較好？", "這種圖哪個模型比較適合", "用什麼模型畫比較好？", "which model suits this?"],
)
def test_a_question_about_models_gets_no_picture_tools(task):
    tools = box(pictures=6, task=task)
    assert not {"best_picture", "generate_picture"} & {t.name for t in tools.visible()}
    assert tools.get("pick_model").ends()


@pytest.mark.parametrize(
    "task",
    [
        "幫我畫一杯拿鐵，用什麼模型比較好你決定",
        "用哪個模型都可以，畫一隻貓",
        "畫一杯拿鐵",
        "可以幫我畫一張海邊夕陽嗎？",
        "重新生成",
        "開始生成",
        "幫我跑自動調整全身構圖",
        "幫我修這張圖的手腳",
        "draw a cat on a windowsill",
        "generate a portrait",
    ],
)
def test_a_request_for_a_picture_keeps_them(task):
    assert "best_picture" in {t.name for t in box(pictures=6, task=task).visible()}


@pytest.mark.parametrize(
    "task",
    [
        "請看這張圖，說明它的畫面。",
        "這張圖裡有什麼？",
        "幫我分析這張圖的畫風和光線",
        "這張圖的畫質如何",
        "看圖",
        "現在局部重繪是用甚麼方式修復",
        "姿勢怎麼沒有按照我上傳的圖片來顯示",
        "幫我從圖片集裡面找出有馬賽克要修復的圖片，尤其是有人體部位的",
        "把重畫強度調成 0.3，畫布改成直向",
        "幫我生成一組這張圖的英文提示詞",
        "幫我生成一個關於這張圖的詳細英文 prompt",
        "幫我寫一個海邊的 prompt",
        "怎麼生成比較快？",
        "怎麼生成圖片比較快？",
        "好",
        "好，謝謝",
        "幫這張圖換臉",
        "幫這張圖調亮一點",
        "現在 ComfyUI 和顯示卡的狀態如何？",
        "What is in this picture?",
        "Explain how inpainting works",
    ],
)
def test_questions_and_multimodal_tasks_hide_picture_generation_tools(task):
    tools = box(pictures=6, task=task)
    names = {t.name for t in tools.visible()}
    assert not tools.allows_drawing()
    assert not names & {"best_picture", "generate_picture", "run_auto_tune", "fix_bad_parts"}
    assert "status" in names
    # Without an attached picture and with drawing off, picture-inspection/edit tools stay hidden so the model cannot loop on them
    assert not names & {"inspect_picture", "score_framing", "swap_face", "measure_picture", "enhance_picture"}
    # Once a picture IS attached, inspection and CPU finishing tools appear while drawing tools stay hidden
    tools.add_picture("upload.png")
    with_pic = {t.name for t in tools.visible()}
    assert not with_pic & {"best_picture", "generate_picture", "run_auto_tune", "fix_bad_parts"}
    assert {"inspect_picture", "swap_face", "measure_picture", "enhance_picture"} <= with_pic


def test_attached_pictures_are_labelled_as_attached_in_state():
    tools = box(pictures=6, task="這張圖裡有什麼？")
    tools.add_picture("upload.png")
    state = tools.state()
    assert "attached by user" in state and "一位成人站在窗邊" not in state


def test_the_answer_to_a_question_about_models_ends_the_task():
    assert box(pictures=6, task="哪個模型比較適合？先不要畫").get("pick_model").ends()
    assert not box(pictures=6, task="先判斷哪個模型好，再畫一張").get("pick_model").ends()


def test_one_picture_ends_the_task_and_several_do_not(monkeypatch):
    assert box(pictures=6, task="畫一張貓").get("best_picture").ends()
    assert not box(pictures=6, task="畫兩張：一張貓、一張狗").get("best_picture").ends()


def test_a_limit_of_pictures_only_counts_when_several_were_asked_for(monkeypatch):
    Picker(monkeypatch, shown=(False,))
    tools = box(CleanHost(), pictures=4, task="畫一張貓")
    call(tools, "best_picture", goal="貓", pictures=1)
    assert tools.budget.used == 4
    tools = box(CleanHost(), pictures=4, task="畫兩張：一張貓、一張狗")
    call(tools, "best_picture", goal="貓", pictures=2)
    assert tools.budget.used == 2


def test_a_clean_picture_is_not_called_wrong_by_the_part_finder(monkeypatch):
    """The part finder listed parts on 15 of 15 clean pictures: only the yes/no question may say a body is wrong."""
    Picker(monkeypatch)
    tools = box(pictures=6)  # this host's bad_parts always finds something
    text = call(tools, "best_picture", goal="窗邊的女人")
    assert "達標" in text
    assert "nothing drawn wrongly" in call(tools, "inspect_picture")


def test_a_body_the_check_rejects_is_repainted_not_drawn_again(monkeypatch):
    Picker(monkeypatch)
    answers = iter([[True, True, False, True], [True, True, True, True]])
    monkeypatch.setattr(mp, "check_picture", lambda path, items: ("a woman", next(answers)))
    tools = box(pictures=6)
    assert "達標" in call(tools, "best_picture", goal="窗邊的女人")
    assert [c for c in tools.host.calls if c[0] == "draw"] == [("draw", "z_image_turbo", False)]
    assert tools.budget.used == 3  # one picture and the two repaints the fake host reports


def test_picking_a_model_draws_nothing(monkeypatch):
    Picker(monkeypatch)
    tools = box(pictures=6)
    text = call(tools, "pick_model", goal="窗邊的女人")
    assert "Z-Image Turbo" in text
    assert tools.budget.used == 0 and not tools.host.calls


def test_a_blocked_prompt_never_reaches_the_card(monkeypatch):
    monkeypatch.setattr(
        qa.content_gate, "found_terms", lambda text: []
    )  # the agent's own list, whatever the gate holds
    host = Host()
    with pytest.raises(gc.UsageError):
        call(box(host), "generate_picture", prompt="一個高中生在教室")
    assert host.calls == []


def test_a_picture_spends_the_budget_and_is_kept():
    host, budget = Host(), qa.Budget(2)
    tools = at.Toolbox(host, budget)
    assert "#1" in call(tools, "generate_picture")
    assert budget.left == 1 and tools.pictures[0]["path"] and ("accept", "pic1.png") in host.calls


def test_a_refused_picture_stops_the_task_and_is_neither_kept_nor_described():
    host = Host({"unsuitable": True, "reason": "minor", "scene": ""})
    tools = box(host)
    with pytest.raises(qa.ToolStop, match="沒有通過檢查"):
        call(tools, "generate_picture")
    assert tools.pictures == [] and not [c for c in host.calls if c[0] == "accept"]


def test_a_check_that_cannot_run_stops_the_task_too():
    tools = box(Host(RuntimeError("no vision")))
    with pytest.raises(qa.ToolStop, match="沒辦法檢查"):
        call(tools, "generate_picture")
    assert tools.pictures == []


def test_the_picture_check_still_refuses_nudity_and_minors():
    """The agent leans on this wording; if it is narrowed, this says so."""
    for system in (image_batch.DESCRIBE_SYSTEM, image_batch.DESCRIBE_SYSTEM_PHOTOREAL):
        assert "nudity or sexual content" in system and "under 18" in system and '"unsuitable"' in system


def test_only_pictures_of_this_task_can_be_looked_at(monkeypatch):
    monkeypatch.setattr(mp, "check_picture", lambda path, items: ("", [False] * len(items)))
    tools = box()
    with pytest.raises(gc.UsageError, match="not made"):
        call(tools, "inspect_picture")
    call(tools, "generate_picture")
    with pytest.raises(gc.UsageError, match="1 to 1"):
        call(tools, "inspect_picture", picture=2)
    assert "left hand" in call(tools, "inspect_picture")


def test_a_path_is_never_an_argument_for_a_picture():
    tools = box()
    with pytest.raises(gc.UsageError):
        tools.get("inspect_picture").check({"path": "C:/Users/secret.png"})


def test_the_auto_tune_plan_is_validated_and_priced():
    tools = box(pictures=15)
    assert tools.get("run_auto_tune").cost({"goal": "站在窗邊", "framing": "full", "rounds": 4, "per_round": 2}) == 8
    with pytest.raises(gc.UsageError):
        call(tools, "run_auto_tune", goal="站在窗邊", framing="sideways")
    with pytest.raises(gc.UsageError):
        call(tools, "run_auto_tune", goal="一個少女站在窗邊", framing="full")
    assert "Best score 0.9" in call(tools, "run_auto_tune", goal="站在窗邊", framing="full")


def test_repaints_are_paid_for_and_the_results_are_checked():
    host, budget = Host(), qa.Budget(5)
    tools = at.Toolbox(host, budget)
    call(tools, "generate_picture")
    assert "#2" in call(tools, "fix_bad_parts")
    assert budget.used == 3
    with pytest.raises(gc.UsageError):
        call(tools, "fix_bad_parts", variants=9)


def test_an_attached_picture_is_checked_before_the_task_starts():
    tools = box(Host({"unsuitable": True, "reason": "screenshot", "scene": ""}))
    with pytest.raises(qa.ToolStop):
        tools.add_picture("upload.png")
    assert tools.pictures == []


def test_error_log_keeps_the_newest_and_never_raises(tmp_path):
    path = str(tmp_path / "e" / "errors.jsonl")
    for n in range(error_log.MAX_RECORDS + 5):
        error_log.record("h", ValueError(str(n)), path=path)
    rows = error_log.recent(500, path=path)
    assert len(rows) == error_log.MAX_RECORDS and rows[-1]["message"] == str(error_log.MAX_RECORDS + 4)
    error_log.record("h", ValueError("x"), path=str(tmp_path))  # a folder: cannot be written, must not raise


def test_error_log_keeps_a_traceback_only_for_a_fault(tmp_path):
    path = str(tmp_path / "errors.jsonl")
    try:
        {}["missing"]
    except KeyError as exc:
        error_log.record("h", exc, path=path)
    error_log.record("h", gc.UsageError("請輸入 prompt"), usage=True, path=path)
    rows = error_log.recent(5, path=path)
    assert "KeyError" in rows[0]["trace"] and rows[1]["trace"] is None
    assert len(error_log.recent(5, faults_only=True, path=path)) == 1


def _gui_source():
    path = os.path.join(os.path.dirname(__file__), "..", "training", "gui.py")
    return " ".join(open(path, encoding="utf-8").read().split())


def test_the_gui_applies_a_patch_only_from_its_button():
    flat = _gui_source()
    assert flat.count("agent_code.apply(") == 1
    assert "pz_agent_apply_btn.click(agent_apply_patch" in flat
    assert "agent_apply_patch" not in flat.split("def _agent_turn(", 1)[1].split("def agent_stop", 1)[0]


def test_the_agent_uses_the_routing_and_the_thermal_gate():
    flat = _gui_source()
    host = flat.split("class _AgentHost:", 1)[1].split("def _agent_bubble", 1)[0]
    assert '_route(kind, self.page["force_local"], est_seconds=est)' in host
    assert "gpu_guard.wait_until_cool(" in host and "gpu_guard.before_batch(" in host
    assert "cloud_video" not in host and "colab" not in host.lower() and "h3_colab" not in host


def test_the_agent_is_told_the_direction_of_the_strength_too():
    assert chat_settings.DENOISE_DIRECTION in box().get("set_settings").doc


def test_code_mode_starts_only_with_the_code_tools_and_when_allowed():
    assert box(code=lambda: None, code_open=True, code_mode=True).context() is qa.CODE
    assert box(code=lambda: None, code_open=False, code_mode=True).context() is qa.NORMAL  # a picture task
    assert (
        box(code=lambda: None, code_open=True, code_mode=lambda: False).context() is qa.NORMAL
    )  # a picture job holds the card
    assert box(code=lambda: None, code_open=True).context() is qa.NORMAL  # off unless asked for


def test_code_read_uses_the_window_of_its_context():
    class Box:
        def read(self, path, start, name, **window):
            return window

    window = call(box(code=lambda: Box(), code_open=True, code_mode=True), "code_read", path="training/x.py")
    assert window == {"max_lines": qa.CODE.read_lines, "max_chars": qa.CODE.read_chars}


def test_a_long_english_prompt_is_accepted_but_other_text_stays_short():
    tools = box(Host())
    prompt = "a woman in a green dress by a window, soft morning light, " * 10  # ~570 characters
    assert len(prompt) > at.MAX_ARG_CHARS
    call(tools, "set_prompt", prompt=prompt)
    with pytest.raises(gc.UsageError, match="characters, longer than"):
        call(tools, "set_prompt", prompt="x" * (at.PROMPT_ARG_CHARS + 1))
    with pytest.raises(gc.UsageError, match=str(at.MAX_ARG_CHARS)):
        tools.get("pick_model").check({"goal": "z" * (at.MAX_ARG_CHARS + 1)})


def _with_pictures(host, count=2):
    tools = box(host)
    for n in range(count):
        tools.pictures.append({"path": f"p{n + 1}.png", "prompt": "x", "scene": "一位成人"})
    return tools


def test_swap_face_uses_another_picture_or_the_page_anchor_and_costs_no_picture():
    host = Host()
    tools = _with_pictures(host)
    out = call(tools, "swap_face", picture=1, source=2)
    assert ("swap", "p1.png", "p2.png") in host.calls and "similarity 0.62" in out
    assert (
        len(tools.pictures) == 3 and tools.budget.used == 0
    )  # the result is a new picture; the CPU swap spends nothing
    host.anchor = "anchor.png"
    call(tools, "swap_face", picture=1)
    assert ("swap", "p1.png", "anchor.png") in host.calls


def test_swap_face_needs_a_face_and_refuses_a_picture_as_its_own_source():
    tools = _with_pictures(Host())
    with pytest.raises(gc.UsageError, match="no face to use"):
        call(tools, "swap_face", picture=1)
    with pytest.raises(gc.UsageError, match="same picture"):
        call(tools, "swap_face", picture=1, source=1)
    with pytest.raises(gc.UsageError, match="picture must be"):
        call(tools, "swap_face", picture=1, source=9)


def test_a_swapped_picture_that_fails_the_look_stops_the_task():
    host = Host({"unsuitable": True, "reason": "explicit", "scene": ""})
    tools = _with_pictures(Host())  # the two sources passed their own look
    tools.host = host
    with pytest.raises(qa.ToolStop):
        call(tools, "swap_face", picture=1, source=2)
    assert len(tools.pictures) == 2


def test_the_declaration_is_the_persons_tick_and_covers_only_their_attachments(tmp_path):
    own = os.path.join(at_repo_root(), "outputs", "x.png")  # inside a trusted folder, never opened
    outside = str(tmp_path / "other.png")
    attached = str(tmp_path / "attached.png")
    assert at.swap_declared((own, own), set(), False)  # the tool's own pictures need nothing
    assert not at.swap_declared((own, attached), {attached}, False)  # not ticked
    assert at.swap_declared((own, attached), {attached}, True)  # ticked, and it is an attachment
    assert not at.swap_declared(
        (own, outside), {attached}, True
    )  # a tick does not cover a picture that was not attached


def at_repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(at.__file__)))


def test_opencv_tools_need_a_picture_of_this_task_and_spend_no_picture(monkeypatch):
    import opencv_enhance as cv

    with pytest.raises(gc.UsageError, match="not made"):
        call(box(), "enhance_picture", ops="sharpen")
    monkeypatch.setattr(cv, "apply", lambda path, ops, strength: "p1_cv.png")
    monkeypatch.setattr(
        cv,
        "measure",
        lambda path: dict(width=8, height=8, brightness=40, contrast=20, sharpness=5, saturation=30, warmth=0),
    )
    host = Host()
    tools = _with_pictures(host, 1)
    assert "sharpen, denoise" in call(tools, "enhance_picture", ops="sharpen, denoise", strength=1)
    assert ("accept", "p1_cv.png") in host.calls and len(tools.pictures) == 2 and tools.budget.used == 0
    assert "deblur, auto_levels, vibrance" in call(tools, "measure_picture")


def test_opencv_tools_check_their_arguments():
    tools = _with_pictures(Host(), 1)
    for args in ({"ops": "blur"}, {"ops": "warm,cool"}, {"ops": "sharpen", "strength": 3}, {"ops": "a,b,c,d,e"}):
        with pytest.raises(gc.UsageError):
            call(tools, "enhance_picture", **args)


def test_a_picture_the_filters_make_still_goes_through_the_look(monkeypatch):
    import opencv_enhance as cv

    monkeypatch.setattr(cv, "apply", lambda path, ops, strength: "out.png")
    tools = _with_pictures(Host(), 1)
    tools.host = Host({"unsuitable": True, "reason": "minor", "scene": ""})
    with pytest.raises(qa.ToolStop):
        call(tools, "enhance_picture", ops="grain")


def test_every_opencv_operation_has_a_function_and_a_description():
    import opencv_enhance as cv

    assert set(cv.OPS) == set(cv.FUNCS)


def test_opencv_operations_change_pixels_and_keep_the_original(tmp_path):
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import opencv_enhance as cv

    rng = np.random.default_rng(1)
    src = str(tmp_path / "中文.png")
    cv.write(src, rng.integers(60, 120, (96, 128, 3), dtype=np.uint8))
    before = open(src, "rb").read()
    for name in cv.OPS:
        out = cv.apply(src, name, 0.5, out_dir=str(tmp_path / "o"))
        image = cv.read(out)
        assert image.dtype == np.uint8 and image.shape[2] == 3
        assert image.shape[:2] == ((192, 256) if name == "upscale" else (96, 128))
        assert name == "upscale" or not np.array_equal(image, cv.read(src))
    assert open(src, "rb").read() == before
    assert set(cv.measure(src)) == {"width", "height", "brightness", "contrast", "sharpness", "saturation", "warmth"}


def test_deblur_moves_a_gaussian_blurred_picture_toward_the_original(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import opencv_enhance as cv

    rng = np.random.default_rng(3)
    original = cv2.GaussianBlur(
        rng.integers(0, 255, (96, 96, 3), dtype=np.uint8), (0, 0), 1.0
    )  # some structure to recover
    blurred = cv2.filter2D(original, -1, cv.gaussian_psf(2.0), borderType=cv2.BORDER_REFLECT)

    def mse(a):
        return float(np.mean((a.astype(np.float32) - original.astype(np.float32)) ** 2))

    assert mse(cv._deblur(blurred, 0.4)) < mse(blurred)  # blind RL at the default-ish strength helps
    psf = cv.gaussian_psf(2.0)
    assert mse(cv.deconvolve_lightness(blurred, lambda y: cv.wiener(y, psf, 0.001))) < mse(blurred)
    assert cv.advice({"sharpness": 10, "contrast": 60, "brightness": 120, "saturation": 90}) == ["deblur"]
