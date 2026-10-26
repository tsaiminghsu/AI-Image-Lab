"""persona_templates: templates from picked batch pictures. Offline, in tmp folders."""

import json

import generate_character as gc
import persona_templates as pt
import pytest


def make_batch(root, stamp, jobs):
    folder = root / f"ponyz_batch_{stamp}"
    folder.mkdir(parents=True)
    records = []
    for index, (seed, status) in enumerate(jobs, 1):
        picture = folder / f"p{index}_s{seed}.png"
        picture.write_bytes(b"png" + bytes([index]))
        records.append({
            "index": index, "prompt_no": index, "prompt": f"zh {index}", "seed": seed, "status": status,
            "english": {"pony": f"1woman, prompt {seed}", "zimage": None}, "base": None, "final": str(picture),
        })  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps({"jobs": records}), encoding="utf-8")
    return folder


def test_the_seed_comes_out_of_a_wall_caption():
    assert pt.seed_from_caption("#2 · prompt 2 · seed 163692658") == 163692658
    for bad in (None, "", "no number", 12):
        assert pt.seed_from_caption(bad) is None


def test_a_job_is_found_by_its_seed_in_the_newest_manifest_and_failed_jobs_are_ignored(tmp_path):
    make_batch(tmp_path, "20261024_100000", [(111, "ok"), (222, "ok")])
    make_batch(tmp_path, "20261025_100000", [(222, "ok"), (333, "error")])
    assert pt.find_job(111, str(tmp_path))["prompt"] == "1woman, prompt 111"
    assert pt.find_job(222, str(tmp_path))["batch"].endswith("20261025_100000")  # the newest batch wins
    assert pt.find_job(333, str(tmp_path)) is None  # an error has no picture
    assert pt.find_job(999, str(tmp_path)) is None


def test_a_missing_picture_or_a_broken_manifest_is_a_miss_not_a_crash(tmp_path):
    folder = make_batch(tmp_path, "20261025_100000", [(111, "ok")])
    (folder / "p1_s111.png").unlink()
    (tmp_path / "ponyz_batch_20261026_100000").mkdir()
    (tmp_path / "ponyz_batch_20261026_100000" / "manifest.json").write_text("{ half", encoding="utf-8")
    assert pt.find_job(111, str(tmp_path)) is None


def test_save_copies_the_picture_and_lists_it_with_prompt_and_seed(tmp_path):
    make_batch(tmp_path / "batches", "20261025_100000", [(111, "ok")])
    job = pt.find_job(111, str(tmp_path / "batches"))
    store = str(tmp_path / "templates")
    template = pt.save("  咖啡廳女生  ", job, store, now=1_800_000_000)
    assert template["name"] == "咖啡廳女生" and template["seed"] == 111 and template["prompt"] == "1woman, prompt 111"
    (listed,) = pt.list_templates(store)
    assert listed["id"] == template["id"] and open(listed["path"], "rb").read() == open(job["image"], "rb").read()
    assert listed["path"] != job["image"]  # the template owns a copy: clearing the batch folder does not empty it
    assert pt.gallery_items(store) == [(listed["path"], "咖啡廳女生")]


def test_save_needs_a_name_a_short_one_and_a_picked_picture(tmp_path):
    make_batch(tmp_path / "b", "20261025_100000", [(111, "ok")])
    job = pt.find_job(111, str(tmp_path / "b"))
    store = str(tmp_path / "t")
    for name in ("", "   ", "x" * (pt.MAX_NAME + 1)):
        with pytest.raises(gc.UsageError):
            pt.save(name, job, store)
    with pytest.raises(gc.UsageError, match="點一張圖"):
        pt.save("ok", None, store)


def test_templates_are_listed_newest_first_and_a_bad_file_is_skipped(tmp_path):
    make_batch(tmp_path / "b", "20261025_100000", [(111, "ok"), (222, "ok")])
    store = str(tmp_path / "t")
    pt.save("old", pt.find_job(111, str(tmp_path / "b")), store, now=1_800_000_000)
    pt.save("new", pt.find_job(222, str(tmp_path / "b")), store, now=1_800_100_000)
    (tmp_path / "t" / "broken.json").write_text("{ half", encoding="utf-8")
    (tmp_path / "t" / "20261025_100000_1.json").write_text('{"id": "../evil", "name": "x"}', encoding="utf-8")
    assert [t["name"] for t in pt.list_templates(store)] == ["new", "old"]


def test_delete_removes_the_json_and_the_picture_and_refuses_an_unknown_or_unsafe_id(tmp_path):
    make_batch(tmp_path / "b", "20261025_100000", [(111, "ok")])
    store = tmp_path / "t"
    template = pt.save("x", pt.find_job(111, str(tmp_path / "b")), str(store), now=1_800_000_000)
    for bad in ("../../etc/passwd", "nope", ""):
        with pytest.raises(gc.UsageError):
            pt.delete(bad, str(store))
    assert (store / (template["id"] + ".json")).exists()
    pt.delete(template["id"], str(store))
    assert not list(store.iterdir()) and pt.list_templates(str(store)) == []


def test_add_to_lines_appends_once_and_respects_the_limit():
    assert pt.add_to_lines("a\n\nb\n", "c", 5) == "a\nb\nc"
    assert pt.add_to_lines("", "c", 5) == "c"
    with pytest.raises(gc.UsageError, match="已經有"):
        pt.add_to_lines("a\nc", "c", 5)
    with pytest.raises(gc.UsageError, match="最多 2 行"):
        pt.add_to_lines("a\nb", "c", 2)


def test_the_limit_the_gui_uses_is_the_batch_box_limit():
    import persona_roll
    import pony_zimage_batch

    assert persona_roll.MAX_PEOPLE <= pony_zimage_batch.MAX_PROMPTS


def test_find_job_returns_the_pony_base_when_there_is_one(tmp_path):
    folder = make_batch(tmp_path, "20261025_100000", [(111, "ok")])
    base = folder / "p1_s111_pony.png"
    base.write_bytes(b"base")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    manifest["jobs"][0]["base"] = str(base)
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    job = pt.find_job(111, str(tmp_path))
    assert job["base"] == str(base) and job["image"].endswith("p1_s111.png")
    base.unlink()
    assert pt.find_job(111, str(tmp_path))["base"] is None  # a missing base is not offered


def test_the_qwen_chat_is_outside_every_tab_so_it_is_on_all_of_them():
    import ast
    import os

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training", "gui.py")
    tree = ast.parse(open(path, encoding="utf-8").read())

    def parents_of(name):
        found = []

        def visit(node, chain):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.Assign) and any(getattr(t, "id", None) == name for t in child.targets):
                    found.append(chain)
                new = chain
                if isinstance(child, ast.With):
                    new = chain + [ast.unparse(item.context_expr) for item in child.items]
                visit(child, new)

        visit(tree, [])
        return found

    (chain,) = parents_of("pz_chat")
    assert any("qwen-float" in c for c in chain) and not any("gr.Tab(" in c for c in chain), chain
    assert parents_of("pr_chat_add_btn") and parents_of("pr_prev_base")
