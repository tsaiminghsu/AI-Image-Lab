"""First + last frame (FL2VA): the optional end picture reaches the prompt, the job file, the staged files and the
remote graph, and a job without one is byte-for-byte what it was before."""

import json

import pytest

from minimax_h3_fakes import FakeProber, h3, import_remote, make_config, make_image

remote = import_remote()


def prepare(tmp_path, **kw):
    first = make_image(tmp_path)
    kw.setdefault("description", "She smiles.")
    spec = h3.JobSpec(image=first, **kw)
    return h3.prepare(spec, make_config(tmp_path), FakeProber(), job_id="j1")


def test_without_an_end_picture_nothing_changes(tmp_path):
    p = prepare(tmp_path)
    assert p.end_image is None and "<Picture 2>" not in p.prompt
    assert not {"remote_end_image", "comfy_end_image_name"} & set(p.remote_job())
    graph = remote.build_graph(p.remote_job(), remote.DIFFUSION_FP8)
    assert set(graph) == {str(i) for i in (*range(1, 17),)}
    assert "last_frame" not in graph["7"]["inputs"]


def test_end_picture_adds_the_second_picture_line_and_the_job_fields(tmp_path):
    p = prepare(tmp_path, end_image=make_image(tmp_path, "end.png"), mode="first_last_frame")
    assert p.prompt.startswith(h3.I2VA_ALIGNMENT + " " + h3.FL2VA_END_ALIGNMENT + "\n\n")
    job = p.remote_job()
    assert job["remote_end_image"] == "/content/h3_j1_end_frame.png"
    assert job["comfy_end_image_name"] == "h3_j1_end_frame.png"
    json.dumps(job, ensure_ascii=True)


def test_end_picture_is_wired_into_the_h3_node(tmp_path):
    job = prepare(tmp_path, end_image=make_image(tmp_path, "end.png"), mode="first_last_frame").remote_job()
    graph = remote.build_graph(job, remote.DIFFUSION_FP8)
    assert graph["17"]["inputs"]["image"] == "h3_j1_end_frame.png"
    assert graph["18"]["inputs"]["image"] == ["17", 0]
    assert graph["7"]["inputs"]["first_frame"] == ["16", 0] and graph["7"]["inputs"]["last_frame"] == ["18", 0]
    assert {n["class_type"] for n in graph.values()} == set(remote.REQUIRED_NODES)


def test_mode_and_end_image_must_agree(tmp_path):
    end = make_image(tmp_path, "end.png")
    with pytest.raises(h3.InputError, match="go together"):
        prepare(tmp_path, end_image=end)  # mode left at first_frame
    with pytest.raises(h3.InputError, match="go together"):
        prepare(tmp_path, mode="first_last_frame")


def test_a_missing_or_unreadable_end_picture_is_rejected(tmp_path):
    with pytest.raises(h3.InputError, match="not found"):
        prepare(tmp_path, end_image=tmp_path / "nope.png", mode="first_last_frame")


def test_a_different_aspect_ratio_only_warns(tmp_path):
    class Prober(FakeProber):
        def image_info(self, path):
            return (1080, 1080, "png") if path.name == "end.png" else (1920, 1080, "png")

    spec = h3.JobSpec(
        image=make_image(tmp_path), end_image=make_image(tmp_path, "end.png"), mode="first_last_frame",
        description="She smiles.",
    )  # fmt: skip
    p = h3.prepare(spec, make_config(tmp_path), Prober(), job_id="j1")
    assert any("center-cropped" in w for w in p.warnings)


def test_prompt_file_must_name_both_pictures(tmp_path):
    two = h3.build_i2va_prompt("She waves.", "Wind.", "N/A", end_frame=True)
    path = tmp_path / "p.txt"
    path.write_text(two, encoding="utf-8")
    spec = h3.JobSpec(prompt_file=path, end_image="x.png", mode="first_last_frame")
    assert h3.build_prompt(spec) == two
    with pytest.raises(h3.InputError, match="Picture 2"):
        h3.build_prompt(
            h3.JobSpec(prompt_file=_write(tmp_path, h3.build_i2va_prompt("a", "b", "c")), end_image="x.png")
        )
    with pytest.raises(h3.InputError, match="no other picture"):
        h3.build_prompt(h3.JobSpec(prompt_file=path))


def _write(tmp_path, text):
    path = tmp_path / "one.txt"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_end_picture_goes_through_the_same_prompt_screen(tmp_path):
    with pytest.raises(h3.InputError, match="never sends"):
        prepare(
            tmp_path,
            description="a schoolgirl smiles",
            end_image=make_image(tmp_path, "e.png"),
            mode="first_last_frame",
        )


def test_spec_round_trips_and_a_manifest_job_with_end_image_infers_the_mode():
    spec = h3.JobSpec.from_dict(
        {"job_id": "a", "input": {"image": "f.png", "end_image": "e.png"}, "prompt": {"description": "x"}}
    )
    assert spec.mode == "first_last_frame" and str(spec.end_image) == "e.png"
    again = h3.JobSpec.from_dict(spec.to_dict())
    assert again.end_image == spec.end_image and again.mode == "first_last_frame"
    assert h3.JobSpec.from_dict({"input": {"image": "f.png"}, "prompt": "x"}).end_image is None


def test_staging_copies_the_end_picture_next_to_the_first(tmp_path):
    p = prepare(tmp_path, end_image=make_image(tmp_path, "end.png"), mode="first_last_frame")
    files = h3.stage_work_dir(p)
    assert files["end_image"].name == "end_frame.png" and files["end_image"].is_file()
    assert h3.stage_work_dir(prepare(tmp_path))["end_image"] is None
