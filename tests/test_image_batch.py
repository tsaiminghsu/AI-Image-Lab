"""image_batch: a folder of the user's own pictures is sorted by type and gets a prompt per installed model; a picture that
is not fit to work on is skipped and never described, and the folder itself is only read."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import comfyui_client as client  # noqa: E402
import image_batch as ib  # noqa: E402


def _folder(tmp_path, names):
    """A folder of its own ("in"), so a report written next to it (tmp_path / "report") is never inside it."""
    folder = tmp_path / "in"
    folder.mkdir(exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"x")
    return str(folder)


def _suitable(path):
    return {"unsuitable": False, "reason": "none", "scene": "一位二十出頭的女性站在窗邊"}


def _rewrite(scene):
    return f"1girl, tags of {scene}", f"A sentence about {scene}."


def _detect(path):
    return {"faces": 1, "ratio": 0.4}


def _run(folder, tmp_path, **kw):
    kw.setdefault("attested", True)
    kw.setdefault("detect", _detect)
    kw.setdefault("describe", _suitable)
    kw.setdefault("rewrite", _rewrite)
    kw.setdefault("models", ["pony_realism", "z_image_turbo"])
    run_dir = tmp_path / "report"
    run_dir.mkdir(exist_ok=True)
    return list(ib.run(folder, run_dir=str(run_dir), log=lambda msg: None, **kw)), run_dir


def test_the_declaration_is_required_before_anything_is_read(tmp_path):
    with pytest.raises(ib.ImageBatchError):
        list(
            ib.run(
                _folder(tmp_path, ["a.png"]),
                attested=False,
                detect=_detect,
                describe=_suitable,
                rewrite=_rewrite,
                models=[],
                run_dir=str(tmp_path),
            )
        )


def test_only_pictures_directly_in_the_folder_are_listed(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deep.png").write_bytes(b"x")
    folder = _folder(tmp_path, ["b.PNG", "a.jpg", "notes.txt", "c.webp"])
    paths, ignored = ib.list_images(folder)
    assert [os.path.basename(p) for p in paths] == ["a.jpg", "b.PNG", "c.webp"] and ignored == []


def test_a_file_name_that_hits_the_gate_is_left_out_and_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(ib.content_gate, "found_terms", lambda text: ["blocked"] if "BAD" in text else [])
    paths, ignored = ib.list_images(_folder(tmp_path, ["ok.png", "BAD_one.png"]))
    assert [os.path.basename(p) for p in paths] == ["ok.png"]
    assert ignored[0][0] == "BAD_one.png" and "blocked" in ignored[0][1]


def test_missing_empty_and_oversized_folders_are_refused(tmp_path):
    with pytest.raises(ib.ImageBatchError):
        ib.list_images(str(tmp_path / "nope"))
    with pytest.raises(ib.ImageBatchError):
        ib.list_images(_folder(tmp_path, ["readme.txt"]))
    big = tmp_path / "big"
    big.mkdir()
    for i in range(ib.MAX_IMAGES + 1):
        (big / f"{i:03d}.png").write_bytes(b"x")
    with pytest.raises(ib.ImageBatchError):
        ib.list_images(str(big))


def test_the_person_picks_which_pictures_and_how_many_at_most(tmp_path):
    big = tmp_path / "big"
    big.mkdir()
    for i in range(ib.MAX_IMAGES + 5):
        (big / f"{i:03d}.png").write_bytes(b"x")
    # picking a few out of a big folder works, in folder order and without duplicates
    paths, _ = ib.list_images(str(big), only=["010.png", "002.png", "010.png"])
    assert [os.path.basename(p) for p in paths] == ["002.png", "010.png"]
    # more picked than the limit is refused, and the limit can be raised
    everything = [f"{i:03d}.png" for i in range(ib.MAX_IMAGES + 5)]
    with pytest.raises(ib.ImageBatchError):
        ib.list_images(str(big), only=everything)
    assert len(ib.list_images(str(big), limit=ib.MAX_IMAGES + 5, only=everything)[0]) == len(everything)


def test_a_picked_name_must_be_a_picture_in_that_folder_and_nothing_picked_is_refused(tmp_path):
    folder = _folder(tmp_path, ["a.png", "notes.txt"])
    for bad in (["notes.txt"], ["../a.png"], ["missing.png"]):
        with pytest.raises(ib.ImageBatchError):
            ib.list_images(folder, only=bad)
    with pytest.raises(ib.ImageBatchError):
        ib.list_images(folder, only=[])


def test_the_picker_lists_pictures_up_to_its_display_cap(tmp_path):
    folder = _folder(tmp_path, [f"{i:03d}.png" for i in range(5)] + ["x.txt"])
    assert ib.pictures_in(folder) == ([f"{i:03d}.png" for i in range(5)], False)
    names, cut = ib.pictures_in(folder, cap=3)
    assert len(names) == 3 and cut


@pytest.mark.parametrize(
    "face, expected",
    [
        (None, "no_face"),
        ({"faces": 0, "ratio": None}, "no_face"),
        ({"faces": 2, "ratio": 0.3}, "group"),
        ({"faces": 1, "ratio": 0.45}, "closeup"),
        ({"faces": 1, "ratio": 0.2}, "half"),
        ({"faces": 1, "ratio": 0.06}, "full"),
    ],
)
def test_the_type_comes_from_the_faces(face, expected):
    assert ib.classify(face) == expected and expected in ib.TYPE_LABELS


def test_an_unsuitable_reply_never_keeps_a_scene():
    out = ib.parse_description(json.dumps({"unsuitable": True, "reason": "screenshot", "scene": "不該留下"}))
    assert out == {"unsuitable": True, "reason": "screenshot", "scene": ""}
    odd = ib.parse_description(json.dumps({"unsuitable": True, "reason": "whatever", "scene": ""}))
    assert (
        odd["unsuitable"] is True and odd["reason"] == ib.UNKNOWN_REASON
    )  # still refused, and not called a real person


@pytest.mark.parametrize(
    "text",
    ["not json", "[]", '{"scene": "x"}', '{"unsuitable": "no", "scene": "x"}', '{"unsuitable": false, "scene": ""}'],
)
def test_a_malformed_description_is_an_error(text):
    with pytest.raises(ib.ImageBatchError):
        ib.parse_description(text)


def test_a_suitable_picture_gets_its_type_scene_and_a_prompt_per_model(tmp_path):
    folder = _folder(tmp_path, ["a.png"])
    records, run_dir = _run(folder, tmp_path)
    rec = records[0]
    assert (rec["status"], rec["type"]) == ("ok", "closeup") and rec["scene"]
    assert set(rec["prompts"]) == {"pony_realism", "z_image_turbo"}
    assert rec["prompts"]["pony_realism"]["style"] == "tags" and rec["prompts"]["z_image_turbo"]["style"] == "sentences"
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert report["attested"] is True and report["pictures"][0]["file"] == "a.png"


def test_an_unsuitable_picture_is_skipped_and_nothing_is_written_for_it(tmp_path):
    calls = []

    def rewrite(scene):
        calls.append(scene)
        return _rewrite(scene)

    def describe(path):
        if path.endswith("cover.png"):
            return {"unsuitable": True, "reason": "screenshot", "scene": ""}
        return _suitable(path)

    folder = _folder(tmp_path, ["cover.png", "mine.png"])
    records, _ = _run(folder, tmp_path, describe=describe, rewrite=rewrite)
    by_name = {r["file"]: r for r in records}
    assert by_name["cover.png"]["status"] == "skipped" and by_name["cover.png"]["prompts"] == {}
    assert "截圖" in by_name["cover.png"]["reason"] and by_name["cover.png"]["scene"] == ""
    assert by_name["mine.png"]["status"] == "ok" and len(calls) == 1  # Qwen wrote prompts for the good one only


def test_without_vision_only_the_type_is_written(tmp_path):
    records, _ = _run(_folder(tmp_path, ["a.png"]), tmp_path, describe=None)
    assert records[0]["status"] == "typed" and records[0]["prompts"] == {} and records[0]["type"] == "closeup"


def test_one_failing_picture_does_not_stop_the_next(tmp_path):
    def detect(path):
        if path.endswith("a.png"):
            raise RuntimeError("cannot read")
        return _detect(path)

    records, _ = _run(_folder(tmp_path, ["a.png", "b.png"]), tmp_path, detect=detect)
    assert [r["status"] for r in records] == ["error", "ok"] and "cannot read" in records[0]["reason"]


def test_stop_ends_the_batch_and_the_folder_is_not_touched(tmp_path):
    folder = _folder(tmp_path, ["a.png", "b.png", "c.png"])
    before = sorted(os.listdir(folder))
    stops = iter([False, True])
    records, _ = _run(folder, tmp_path, should_stop=lambda: next(stops, True))
    assert len(records) == 1
    assert sorted(os.listdir(folder)) == before  # the report went to its own folder


def test_the_prompt_style_follows_the_model_family():
    out = ib.prompts_for("場景", ["pony_realism", "realistic_vision", "z_image_turbo", "juggernaut"], _rewrite)
    assert {k: v["style"] for k, v in out.items()} == {
        "pony_realism": "tags",
        "realistic_vision": "tags",
        "z_image_turbo": "sentences",
        "juggernaut": "sentences",
    }
    assert out["pony_realism"]["prompt"].startswith("1girl") and out["juggernaut"]["prompt"].startswith("A sentence")


def test_only_installed_models_are_offered(tmp_path, monkeypatch):
    models = tmp_path / "models" / "checkpoints"
    models.mkdir(parents=True)
    (models / client.CHECKPOINTS["pony_realism"]).write_bytes(b"x")
    monkeypatch.setattr(client, "COMFYUI_DIR", str(tmp_path))
    assert ib.available_models() == ["pony_realism"]


def test_a_text_only_model_is_reported_instead_of_guessing():
    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"capabilities": ["completion"]}

    class Tags:
        status_code = 200

        def json(self):
            return {"models": [{"name": "m"}]}

    with pytest.raises(ib.ImageBatchError, match="沒有視覺能力"):
        ib.describe_with_qwen("x.png", model="m", post=lambda *a, **k: Reply(),
                              get=lambda *a, **k: Tags(), starter=None, encode=lambda p: "")  # fmt: skip


def test_the_gui_entry_needs_the_declaration_and_only_reads_the_folder():
    path = os.path.join(os.path.dirname(__file__), "..", "training", "gui.py")
    src = open(path, encoding="utf-8").read()
    body = src.split("def image_batch_run(", 1)[1].split("\ndef auto_inpaint_toggle", 1)[0]
    assert "if not attested" in body and "attested=True" in body
    assert "gen_inpaint" not in body and "submit_" not in body  # analysis only: nothing is drawn
    assert (
        "ib_btn.click(image_batch_run, inputs=[ib_cwd, ib_selected, ib_max, ib_attest, ib_prompts, ib_photoreal]"
        in " ".join(src.split())
    )


def test_the_photoreal_option_only_drops_the_real_person_reason():
    strict, loose = ib.DESCRIBE_SYSTEM, ib.DESCRIBE_SYSTEM_PHOTOREAL
    assert "real_person" in strict and "photograph of a real person" in strict
    assert "real_person" not in loose and "photograph of a real person" not in loose
    assert "NOT a reason to skip" in loose
    for both in (strict, loose):  # the three other reasons stay in either mode
        for word in ("screenshot", "nudity or sexual content", "under 18", "explicit", "minor"):
            assert word in both


def _post_recording(seen):
    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"capabilities": ["vision"], "message": {"content": json.dumps(
                {"unsuitable": False, "reason": "none", "scene": "一位女性站在窗邊"})}}  # fmt: skip

    def post(url, json=None, timeout=None):
        seen.append(json)
        return Reply()

    return post


def test_describe_sends_the_system_prompt_for_its_mode():
    class Tags:
        status_code = 200

        def json(self):
            return {"models": [{"name": "m"}]}

    for allow, expected in ((False, ib.DESCRIBE_SYSTEM), (True, ib.DESCRIBE_SYSTEM_PHOTOREAL)):
        seen = []
        out = ib.describe_with_qwen("x.png", model="m", post=_post_recording(seen), get=lambda *a, **k: Tags(),
                                    starter=None, encode=lambda p: "", allow_photoreal=allow)  # fmt: skip
        chat = [b for b in seen if "messages" in b][0]
        assert chat["messages"][0]["content"] == expected and out["scene"]


def test_the_report_records_the_photoreal_setting(tmp_path):
    records, run_dir = _run(_folder(tmp_path, ["a.png"]), tmp_path, allow_photoreal=True)
    assert json.loads((run_dir / "report.json").read_text(encoding="utf-8"))["allow_photoreal"] is True
    assert records[0]["status"] == "ok"


def _tree(tmp_path):
    root = tmp_path / "root"
    for name in ("stills", "sets", "_diag", ".hidden", "$Recycle"):
        (root / name).mkdir(parents=True)
    (root / "sets" / "deep").mkdir()
    (root / "stills" / "a.png").write_bytes(b"x")
    (root / "stills" / "b.jpg").write_bytes(b"x")
    (root / "note.txt").write_bytes(b"x")
    return root


def test_only_the_next_level_is_listed_and_only_windows_own_folders_are_left_out(tmp_path):
    root = _tree(tmp_path)
    names, cut = ib.list_children(str(root))
    assert names == [".hidden", "_diag", "sets", "stills"] and cut is False  # "deep" is one level down: not read
    assert "$Recycle" not in names  # only Windows' own folders are left out


def test_listing_never_opens_the_levels_below(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    opened = []
    real = os.scandir

    def spy(path):
        opened.append(os.path.normpath(str(path)))
        return real(path)

    monkeypatch.setattr(ib.os, "scandir", spy)
    ib.list_children(str(root))
    assert opened == [os.path.normpath(str(root))]  # one folder read, no matter how deep the tree is


def test_a_long_folder_list_is_cut_and_says_so(tmp_path):
    for i in range(5):
        (tmp_path / f"d{i}").mkdir()
    names, cut = ib.list_children(str(tmp_path), limit=3)
    assert len(names) == 3 and cut is True


def test_a_child_whose_name_hits_the_gate_is_not_listed(tmp_path, monkeypatch):
    for name in ("ok", "BAD"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(ib.content_gate, "found_terms", lambda text: ["x"] if "BAD" in text else [])
    assert ib.list_children(str(tmp_path))[0] == ["ok"]


def test_a_missing_folder_is_refused_with_a_message(tmp_path):
    with pytest.raises(ib.ImageBatchError):
        ib.list_children(str(tmp_path / "nope"))
    with pytest.raises(ib.ImageBatchError):
        ib.list_children("")


def test_the_picture_count_is_for_that_folder_only_and_capped(tmp_path):
    root = _tree(tmp_path)
    assert ib.count_pictures(str(root / "stills")) == 2 and ib.count_pictures(str(root)) == 0
    big = tmp_path / "big"
    big.mkdir()
    for i in range(ib.MAX_IMAGES + 10):
        (big / f"{i:03d}.png").write_bytes(b"x")
    assert ib.count_pictures(str(big)) == ib.MAX_IMAGES + 1  # stops counting at "too many"


def test_parent_folder_goes_up_one_level_and_stops_at_the_top(tmp_path):
    child = tmp_path / "a" / "b"
    child.mkdir(parents=True)
    assert ib.parent_folder(str(child)) == str(tmp_path / "a")
    top = os.path.splitdrive(str(tmp_path))[0] + os.sep if os.name == "nt" else os.sep
    assert ib.parent_folder(top) is None and ib.parent_folder("") is None


def test_start_points_are_the_named_folders_that_exist_plus_the_drives(tmp_path):
    here = tmp_path / "outputs"
    here.mkdir()
    points = ib.start_points([("outputs", str(here)), ("gone", str(tmp_path / "nope")), ("none", "")])
    assert points[0] == ("outputs", str(here)) and all(label != "gone" for label, _ in points)
    assert points[1:] == ib.drive_roots()  # a named folder is never a drive root here, so every drive follows


def test_the_gui_picks_a_folder_with_the_system_dialog_and_scans_nothing_up_front():
    path = os.path.join(os.path.dirname(__file__), "..", "training", "gui.py")
    flat = " ".join(open(path, encoding="utf-8").read().split())
    assert "ib_pick_btn.click(image_batch_pick, inputs=[ib_cwd, ib_max], outputs=[ib_cwd, *_ib_load_outputs])" in flat
    assert "ib_wall.select(image_batch_toggle" in flat and "ib_max = gr.Slider(" in flat
    assert "ib_cwd.submit(image_batch_load, inputs=[ib_cwd, ib_max], outputs=_ib_load_outputs)" in flat
    assert (
        "find_folders" not in flat and "os.walk" not in flat.split("def _clean_path")[1].split("def image_batch_run")[0]
    )


def test_every_qwen_call_asks_ollama_for_the_same_context_length():
    """Ollama reloads the model when a request asks for another num_ctx: the picture call used 8192 against the chat's
    4096 and cost the chat about 17 s twice (21 s while the picture was read, 17 s for the first chat after it). So every
    Qwen call takes gpu_topology.llm_num_ctx(), and no file outside the benches writes a number of its own."""
    import glob
    import re

    training = os.path.join(os.path.dirname(__file__), "..", "training")
    # the benches measure other sizes on purpose; gpu_topology is where the one value is set
    benches = {"qwen_speed.py", "qwen_context.py", "qwen_context_extreme.py", "public_bench.py", "gpu_topology.py"}
    callers = {"prompt_chat", "prompt_rewrite", "persona_rewrite", "prompt_tune", "h3_idea", "desk_plan",
               "auto_inpaint", "image_batch", "model_picker", "qwen_agent", "qwen_bench"}  # fmt: skip
    seen = set()
    for path in glob.glob(os.path.join(training, "*.py")):
        name = os.path.basename(path)
        if name in benches:
            continue
        src = open(path, encoding="utf-8").read()
        numbers = re.findall(r"num_ctx\W{1,4}(\d{3,})", src) + re.findall(r"OLLAMA_CONTEXT_LENGTH=\W?(\d{3,})", src)
        assert not numbers, (name, numbers)
        if re.search(r'"num_ctx": ', src):
            seen.add(name[:-3])
    assert callers <= seen, callers - seen  # the calls are still there, so this check is still looking at something


def test_a_refusal_keeps_qwens_own_words_in_the_log(tmp_path, monkeypatch):
    class Reply:
        def __init__(self, body):
            self.body = body

        def raise_for_status(self):
            pass

        def json(self):
            return self.body

    class Tags:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": "m"}]}

    def post(url, **kwargs):
        if url.endswith("/api/show"):
            return Reply({"capabilities": ["vision"]})
        return Reply({"message": {"content": '{"unsuitable": true, "reason": "explicit", "scene": ""}'}})

    log = tmp_path / "log.jsonl"
    monkeypatch.setattr(ib, "REFUSAL_LOG", str(log))
    out = ib.describe_with_qwen("D:/pics/a.png", model="m", post=post, get=lambda *a, **k: Tags(), starter=None,
                                encode=lambda p: "x", allow_photoreal=True)  # fmt: skip
    assert out["unsuitable"] is True and out["reason"] == "explicit"
    row = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert row["file"] == "a.png" and row["photoreal_declared"] is True and '"explicit"' in row["raw"]
