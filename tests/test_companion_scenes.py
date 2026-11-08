"""companion_scenes: the ai-companion backdrops and ruoxi pictures, rendered locally with Z-Image."""

import os
import subprocess

import pytest

import companion_scenes as cs_
import comfyui_client as client
import generate_character as gc
import gpu_guard
import gpu_topology


@pytest.fixture
def entries():
    return cs_.build_entries()


def test_twelve_places_and_four_ruoxi_pictures_with_unique_ids_and_seeds(entries):
    assert sum(e["kind"] == "place" for e in entries) == 12
    people = [e for e in entries if e["kind"] == "person"]
    assert len(people) == 4 and {e["character"] for e in people} == {"ruoxi"}
    seeds = [cs_.seed_for(e, letter) for e in entries for letter in cs_.LETTERS]
    assert len(set(seeds)) == len(seeds)
    assert all(not (4_000_000 <= s < 5_000_000) for s in seeds)  # ad_keyvisuals' range


def test_every_person_picture_belongs_to_a_place_of_this_set(entries):
    places = {e["id"] for e in entries if e["kind"] == "place"}
    assert {e["place"] for e in entries if e["kind"] == "person"} <= places


def test_the_safety_negatives_and_cfg_floor_survive_every_request(entries):
    for e in entries:
        for letter in cs_.LETTERS:
            req = cs_.build_request(e, letter)
            for term in gc.AGE_SAFETY_NEGATIVE.split(", "):
                assert term in req["negative_prompt"], (e["id"], term)
            assert req["cfg"] >= client.SAFETY_MIN_CFG
            assert req["model"] == "z_image_turbo"


def test_places_forbid_people_and_lettering(entries):
    for e in entries:
        if e["kind"] == "place":
            neg = cs_.build_request(e, "A")["negative_prompt"]
            for term in ("person", "pedestrian", "silhouette", "text", "chinese characters", "watermark"):
                assert term in neg, (e["id"], term)
            assert e["size"] == cs_.PLACE_SIZE


def test_ruoxi_is_worded_as_an_adult_in_her_early_twenties_and_alone(entries):
    assert gc.CHARACTERS["ruoxi"]["age"] >= 21
    for e in entries:
        if e["kind"] == "person":
            req = cs_.build_request(e, "B")
            assert "early twenties" in req["prompt"] and "aged" not in req["prompt"]
            assert "only person in the frame" in req["prompt"]
            assert "second person" in req["negative_prompt"] and "selfie" in req["negative_prompt"]
            assert e["size"] == cs_.PERSON_SIZE


def test_render_skips_finished_pictures_runs_the_gate_first_and_writes_a_record(tmp_path, entries):
    pick = [e for e in entries if e["id"] in ("fitting_room", "ruoxi_photo_booth")]
    os.makedirs(tmp_path / "fitting_room")
    (tmp_path / "fitting_room" / "A.png").write_bytes(b"old")
    calls = []

    def submit(**kw):
        calls.append(("submit", kw["seed"], kw["width"], kw["height"], kw["cfg"]))
        raw = tmp_path / f"raw_{kw['seed']}.png"
        raw.write_bytes(b"png")
        return str(raw)

    def gate(entry, letter):
        calls.append(("gate", entry["id"], letter))
        return {"waited_seconds": 3.0, "temp_c": 58.0}

    made = cs_.render(
        pick,
        ("A", "B"),
        images_dir=str(tmp_path),
        submit=submit,
        server_up=lambda: True,
        before_each=gate,
        log=lambda *_: None,
    )
    assert [m[:2] for m in made] == [("fitting_room", "B"), ("ruoxi_photo_booth", "A"), ("ruoxi_photo_booth", "B")]
    assert (tmp_path / "fitting_room" / "A.png").read_bytes() == b"old"
    assert [c[0] for c in calls] == ["gate", "submit"] * 3  # the gate before every picture
    meta = cs_.cs._read_json(str(tmp_path / "ruoxi_photo_booth" / "A.json"))
    assert meta["start_temp_c"] == 58.0 and meta["width"] == 720 and meta["license"].startswith("Apache")


def test_render_refuses_without_comfyui(tmp_path, entries):
    with pytest.raises(gc.UsageError):
        cs_.render(entries[:1], ("A",), images_dir=str(tmp_path), submit=None, server_up=lambda: False)


def test_a_review_needs_the_picture_and_a_known_verdict(tmp_path, entries):
    path = str(tmp_path / "review.json")
    with pytest.raises(gc.UsageError):
        cs_.review("hilltop_bench", "A", cs_.OK, path=path, images_dir=str(tmp_path), entries=entries)
    os.makedirs(tmp_path / "hilltop_bench")
    (tmp_path / "hilltop_bench" / "A.png").write_bytes(b"png")
    with pytest.raises(gc.UsageError):
        cs_.review("hilltop_bench", "A", "maybe", path=path, images_dir=str(tmp_path), entries=entries)
    cs_.review(
        "hilltop_bench", "A", cs_.REJECT, "a figure on the bench", path=path, images_dir=str(tmp_path), entries=entries
    )
    assert cs_.load_review(path)["hilltop_bench"]["A"]["verdict"] == "reject"
    md = cs_.catalog_markdown(entries, cs_.load_review(path), images_dir=str(tmp_path))
    assert "❌ a figure on the bench" in md and "未生成" in md


def test_the_cli_surface(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(cs_, "IMAGES_DIR", str(tmp_path))
    monkeypatch.setattr(cs_, "pending", lambda entries, letters, **kw: [(entries[0], "A")])
    cs_.main(["render", "--ids", "fitting_room", "--dry-run"])
    assert "1 張待生成（未動用 GPU）" in capsys.readouterr().out
    with pytest.raises(gc.UsageError):
        cs_.main(["render", "--ids", "nowhere", "--dry-run"])


# ---------------------------------------------------------------- gpu_guard fixes found on the way


def test_the_power_limit_is_read_from_the_picture_card(monkeypatch):
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="180.00\n", stderr="")

    monkeypatch.setattr(gpu_topology, "smi_command", lambda: ["nvidia-smi", "-i", "1"])
    assert gpu_guard.power_limit_w(run) == 180.0
    assert seen[0][-2:] == ["-i", "1"] and "--query-gpu=power.limit" in seen[0]


def test_the_thermal_log_reports_the_video_memory_peak(tmp_path):
    used = iter(["1200", "9800", "4000"] + ["4000"] * 50)

    def run(cmd, **kw):
        out = "130.00" if "power.limit" in cmd[1] else f"64, {next(used)}, 16384"
        return subprocess.CompletedProcess(cmd, 0, stdout=out + "\n", stderr="")

    log = gpu_guard.ThermalLog(str(tmp_path / "log.csv"), run=run, interval=0.02).start()
    log.mark("a")
    log.mark("b")
    log.mark("c")
    summary = log.stop()
    assert summary["peak_used_mib"] == 9800.0 and summary["peak_c"] in (64.0, None)


# ---------------------------------------------------------------- the fix after the first batch, and the Qwen pick


def test_person_pictures_say_the_background_is_empty(entries):
    for e in entries:
        if e["kind"] == "person":
            req = cs_.build_request(e, "C")
            assert "the place behind her is completely empty" in req["prompt"]
            assert "passers-by" in req["negative_prompt"] and "people in the background" in req["negative_prompt"]


def test_redo_letters_get_new_seeds_but_the_first_round_stays_a_and_b(entries):
    e = entries[0]
    assert [cs_.seed_for(e, x) for x in "ABCD"] == [e["seed_base"] + n for n in (1, 2, 3, 4)]
    assert cs_.FIRST_ROUND == ("A", "B")


def _pictures(tmp_path, ident, letters):
    os.makedirs(tmp_path / ident, exist_ok=True)
    for letter in letters:
        (tmp_path / ident / f"{letter}.png").write_bytes(b"png")


def test_qwen_pick_fails_a_knock_out_and_picks_the_other(tmp_path, entries):
    e = next(x for x in entries if x["id"] == "cafe_storefront")
    _pictures(tmp_path, e["id"], "AB")
    answers = {"A": [True, True, True, True], "B": [True, False, True, True]}  # B: readable text

    def check(path, items):
        assert items[0] == "no people anywhere in the picture" and len(items) == 4
        return "a cafe", answers[os.path.basename(path)[0]]

    judged = cs_.judge_entry(e, check, str(tmp_path))
    assert judged["pick"] == "A" and judged["why"] == "唯一過關"
    assert judged["pictures"]["B"]["failed"] == [cs_.NO_TEXT_ITEM]


def test_qwen_pick_reports_a_tie_and_a_double_failure(tmp_path, entries):
    e = next(x for x in entries if x["id"] == "ruoxi_photo_booth")
    _pictures(tmp_path, e["id"], "AB")
    judged = cs_.judge_entry(e, lambda p, items: ("", [True] * len(items)), str(tmp_path))
    assert judged["pick"] is None and judged["why"] == "平手，要人來選"
    judged = cs_.judge_entry(e, lambda p, items: ("", [False] + [True] * (len(items) - 1)), str(tmp_path))
    assert judged["pick"] is None and judged["why"] == "沒有一張過關"


def test_qwen_pick_counts_disagreement_with_the_human_review(tmp_path, entries):
    e = next(x for x in entries if x["id"] == "ruoxi_old_street_lanterns")
    _pictures(tmp_path, e["id"], "AB")
    reviews = {e["id"]: {"A": {"verdict": "reject", "note": "passers-by"}, "B": {"verdict": "reject", "note": ""}}}
    answers = {"A": [True] * 7, "B": [False] + [True] * 6}  # Qwen misses A's passers-by, sees B's

    out = cs_.qwen_pick(
        [e],
        lambda p, items: ("", answers[os.path.basename(p)[0]]),
        images_dir=str(tmp_path),
        reviews=reviews,
        log=lambda *_: None,
    )
    assert out["pictures"] == 2 and out["agreement"] == 0.5
    assert [(d["letter"], d["human"]) for d in out["disagree_with_human"]] == [("A", "reject")]


def test_a_tie_is_broken_only_by_an_answer_that_survives_swapping_the_order(tmp_path, entries):
    e = next(x for x in entries if x["id"] == "hilltop_bench")
    _pictures(tmp_path, e["id"], "AB")
    passing = lambda p, items: ("", [True] * len(items))  # noqa: E731
    prefers_b = lambda first, second, d: ("first" if second.endswith("A.png") else "second", "b is sharper")  # noqa: E731
    judged = cs_.judge_entry(e, passing, str(tmp_path), compare=prefers_b)
    assert judged["pick"] == "B" and "並排比較選 B" in judged["why"]
    always_first = lambda first, second, d: ("first", "")  # noqa: E731  position bias
    judged = cs_.judge_entry(e, passing, str(tmp_path), compare=always_first)
    assert judged["pick"] is None and "分不出" in judged["why"]


def test_a_pick_over_some_ids_keeps_the_other_entries():
    old = {"entries": {"a": {"pictures": {"A": {}, "B": {}}}, "b": {"pictures": {"A": {}}}},
           "disagree_with_human": [{"id": "a"}, {"id": "b"}]}  # fmt: skip
    new = {"entries": {"a": {"pictures": {"A": {}, "B": {}, "C": {}}}}, "disagree_with_human": [], "seconds": 5}
    merged = cs_.merge_picks(old, new)
    assert set(merged["entries"]) == {"a", "b"} and merged["pictures"] == 4
    assert merged["disagree_with_human"] == [{"id": "b"}] and merged["agreement"] == 0.75
