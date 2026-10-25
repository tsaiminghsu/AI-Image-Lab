"""h3_local.recover_orphans: a clip ComfyUI finished while the GUI that waited for it was gone is copied into the output
folder with a rebuilt record. Nothing here starts ComfyUI."""

import json
import os
import re

import director as d
import pytest

import h3_local as hl

PROMPT = (
    "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
    "integrated_multimodal_description: [Shot 1] She smiles. says: <d>[Chinese] 你好</d>\n\n"
    "overall_soundscape: Soft ambient sound.\n\nnon_diegetic_music: N/A"
)


class Rig:
    def __init__(self, tmp_path):
        self.out = tmp_path / "out"
        self.comfy = tmp_path / "comfy"
        (self.comfy / "output" / "video").mkdir(parents=True)
        self.out.mkdir()
        self.now = 1_800_000_000.0

    def clip(self, tag, n=1, age=3600, size=3):
        path = self.comfy / "output" / "video" / f"h3local_{tag}_{n:05d}_.mp4"
        path.write_bytes(b"x" * size)
        os.utime(path, (self.now - age, self.now - age))
        return path

    def graph(self, tag, prompt=PROMPT, seed=8201):
        g = hl.build_graph(
            prompt, f"{tag}.png", seed=seed, width=576, height=1024, frames=124, megapixels=0.59, tag=tag
        )
        path = self.out / f"graph_{tag}.json"
        path.write_text(json.dumps(g), encoding="utf-8")
        return path

    def find(self):
        return hl.find_orphans(str(self.out), str(self.comfy), now=self.now)

    def recover(self, log=None):
        return hl.recover_orphans(str(self.out), str(self.comfy), now=self.now, log=log or (lambda line: None))


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def test_only_a_finished_clip_with_a_graph_and_no_copy_is_an_orphan(rig):
    rig.clip("lost")
    rig.graph("lost")
    rig.clip("copied")
    rig.graph("copied")
    (rig.out / "h3_local_copied.mp4").write_bytes(b"x")  # the normal path worked: the copy and its record exist
    (rig.out / "h3_local_copied.json").write_text("{}", encoding="utf-8")
    rig.clip("nograph")  # not made by this tool's output folder
    rig.clip("young", age=30)  # may be about to be copied by a render that is still alive
    rig.graph("young")
    (rig.comfy / "output" / "video" / "unrelated.mp4").write_bytes(b"x")
    assert [tag for tag, _, _ in rig.find()] == ["lost"]


def test_a_clip_copied_by_hand_gets_its_missing_record_and_keeps_its_file(rig):
    rig.clip("hand", size=5)
    rig.graph("hand")
    (rig.out / "h3_local_hand.mp4").write_bytes(b"mine")
    assert [tag for tag, _, _ in rig.find()] == ["hand"]
    assert rig.recover() == [str(rig.out / "h3_local_hand.mp4")]
    assert (rig.out / "h3_local_hand.mp4").read_bytes() == b"mine"  # not overwritten
    assert json.loads((rig.out / "h3_local_hand.json").read_text(encoding="utf-8"))["recovered"] is True
    assert rig.find() == []


def test_when_a_tag_was_saved_twice_the_newest_file_is_used(rig):
    old = rig.clip("t", n=1, age=7200)
    new = rig.clip("t", n=2, age=3600)
    rig.graph("t")
    assert [clip for _, clip, _ in rig.find()] == [str(new)] and old != new


def test_recovering_copies_the_clip_and_writes_a_record_the_desk_can_read(rig):
    rig.clip("lost", size=11)
    rig.graph("lost", seed=8201)
    logged = []
    done = rig.recover(logged.append)
    dest = rig.out / "h3_local_lost.mp4"
    assert done == [str(dest)] and dest.read_bytes() == b"x" * 11 and "補回" in logged[0]
    record = json.loads((rig.out / "h3_local_lost.json").read_text(encoding="utf-8"))
    assert record["tag"] == "lost" and record["seed"] == 8201 and record["frames"] == 124
    assert (record["width"], record["height"], record["recovered"]) == (576, 1024, True)
    assert record["description_used"] == "She smiles. says: <d>[Chinese] 你好</d>" and record["output"] == str(dest)
    assert re.match(r"\d{4}-\d\d-\d\dT", record["created_at"]) and record["seconds_taken"] is None
    row = d.list_clips(str(rig.out))[0]  # the desk's media bin reads this record
    assert row["seconds"] == 5.17 and row["line"] == "你好"


def test_recovering_twice_does_nothing_the_second_time(rig):
    rig.clip("lost")
    rig.graph("lost")
    assert len(rig.recover()) == 1 and rig.recover() == []


def test_a_broken_graph_is_reported_and_the_others_are_still_recovered(rig):
    rig.clip("bad")
    (rig.out / "graph_bad.json").write_text("{not json", encoding="utf-8")
    rig.clip("good")
    rig.graph("good")
    logged = []
    assert [os.path.basename(p) for p in rig.recover(logged.append)] == ["h3_local_good.mp4"]
    assert any("bad" in line and "略過" in line for line in logged)
    assert not (rig.out / "h3_local_bad.mp4").exists()  # no clip without its record


def test_a_graph_without_the_description_markers_still_gives_a_record(rig):
    rig.clip("plain")
    rig.graph("plain", prompt="just a prompt")
    rig.recover()
    record = json.loads((rig.out / "h3_local_plain.json").read_text(encoding="utf-8"))
    assert record["description_used"] is None and record["prompt"] == "just a prompt"
    assert d.list_clips(str(rig.out))[0]["line"] == ""


def test_the_gui_checks_for_unfinished_clips_when_it_starts_and_not_when_it_is_imported():
    gui = open(os.path.join(os.path.dirname(__file__), "..", "training", "gui.py"), encoding="utf-8").read()
    main = gui.split('if __name__ == "__main__":\n    # 7861', 1)[1]
    assert "_recover_unfinished_clips()" in main
    assert gui.count("\n    _recover_unfinished_clips()\n") == 1  # called once, in the start-up block only
