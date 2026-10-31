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
    assert odd["reason"] == "real_person"  # an unknown reason is read as the strictest one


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
        "ib_btn.click(image_batch_run, inputs=[ib_folder, ib_other, ib_attest, ib_prompts, ib_photoreal]"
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
    root = tmp_path / "outputs"
    (root / "stills").mkdir(parents=True)
    (root / "stills" / "a.png").write_bytes(b"x")
    (root / "stills" / "b.jpg").write_bytes(b"x")
    (root / "empty").mkdir()
    (root / "deep" / "deeper" / "deepest").mkdir(parents=True)
    (root / "deep" / "deeper" / "deepest" / "c.png").write_bytes(b"x")  # three levels down: beyond max_depth
    (root / "top.png").write_bytes(b"x")
    (root / "top2.png").write_bytes(b"x")
    return root


def test_the_folder_list_holds_folders_with_pictures_and_their_counts(tmp_path):
    root = _tree(tmp_path)
    found = ib.find_folders([str(root), str(tmp_path / "missing")])
    labels = {label.split("｜")[1] for label, _ in found}
    paths = {os.path.basename(path) for _, path in found}
    assert paths == {"outputs", "stills"} and labels == {"2 張"}  # empty and too-deep folders are not listed
    assert all(os.path.isdir(path) for _, path in found)


def test_a_folder_with_too_many_pictures_is_listed_with_a_warning(tmp_path):
    big = tmp_path / "big"
    big.mkdir()
    for i in range(ib.MAX_IMAGES + 1):
        (big / f"{i:03d}.png").write_bytes(b"x")
    (label, path), = ib.find_folders([str(big)])  # fmt: skip
    assert path == str(big) and "分批" in label


def test_a_folder_whose_name_hits_the_gate_is_not_listed_and_roots_are_deduplicated(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    monkeypatch.setattr(ib.content_gate, "found_terms", lambda text: ["x"] if text == "stills" else [])
    assert {os.path.basename(p) for _, p in ib.find_folders([str(root), str(root)])} == {"outputs"}


def test_the_gui_offers_a_list_and_rescans_on_open_and_on_the_button():
    path = os.path.join(os.path.dirname(__file__), "..", "training", "gui.py")
    flat = " ".join(open(path, encoding="utf-8").read().split())
    assert "ib_refresh_btn.click(image_batch_refresh, inputs=ib_folder, outputs=ib_folder)" in flat
    assert "ib_acc.expand(image_batch_refresh, inputs=ib_folder, outputs=ib_folder)" in flat
    assert "ib_folder = gr.Dropdown(" in flat  # a choice list, not a path to paste
    assert "image_batch.find_folders(image_batch_roots())" in flat


def test_job_folders_with_one_picture_and_underscore_folders_are_not_listed(tmp_path):
    root = tmp_path / "outputs"
    for name, count in (("job_abc", 1), ("_diag", 3), ("set_a", 3)):
        (root / name).mkdir(parents=True)
        for i in range(count):
            (root / name / f"{i}.png").write_bytes(b"x")
    assert [os.path.basename(p) for _, p in ib.find_folders([str(root)])] == ["set_a"]
    assert [os.path.basename(p) for _, p in ib.find_folders([str(root)], min_images=1)][0] in {"job_abc", "set_a"}


def test_every_qwen_call_asks_ollama_for_the_same_context_length():
    """Ollama reloads the model when a request asks for another num_ctx: the picture call used 8192 against the chat's
    4096 and cost the chat about 17 s twice (21 s while the picture was read, 17 s for the first chat after it)."""
    import re

    training = os.path.join(os.path.dirname(__file__), "..", "training")
    found = {}
    for name in ("prompt_chat", "prompt_rewrite", "prompt_tune", "h3_idea", "auto_inpaint", "image_batch"):
        src = open(os.path.join(training, f"{name}.py"), encoding="utf-8").read()
        found[name] = re.findall(r'"num_ctx": ([A-Za-z_0-9]+)', src)
        assert found[name], name  # the call is still there, so this check is still looking at something
    assert ib.VISION_NUM_CTX == 4096
    for name, values in found.items():
        for value in values:
            assert (4096 if value == "VISION_NUM_CTX" else int(value)) == 4096, (name, value)
