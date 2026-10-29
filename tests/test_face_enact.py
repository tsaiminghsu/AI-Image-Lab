"""face_enact + the enactment option of face_swap.swap: LivePortrait, detection and the swap model are replaced by fakes, so no
weights, no numpy and no GPU are needed. The rule under test: the swap runs on the re-enacted target and the swapped picture is
enacted back to the ORIGINAL target's angle and expression, and nothing changes when the option is off."""

import os
import subprocess
from types import SimpleNamespace

import face_enact as fe
import face_swap as fs
import pytest

import generate_character as gc


class Img(str):
    def copy(self):
        return Img(self)


class Analyser:
    def __init__(self, faces):
        self.faces = faces

    def get(self, img):
        return list(self.faces.get(str(img).split("+")[0], []))

    def prepare(self, ctx_id, det_size):
        pass


class Swapper:
    def __init__(self):
        self.seen = []

    def get(self, img, target_face, source_face, paste_back=True):
        self.seen.append(str(img))
        return Img(img + "+swapped")


class Enactor:
    def __init__(self):
        self.calls = []

    def reenact(self, source, driving, out_path):
        self.calls.append((os.path.basename(source), os.path.basename(driving)))
        return out_path


def face(x1, y1, x2, y2, emb=(1.0, 0.0)):
    return SimpleNamespace(bbox=(x1, y1, x2, y2), normed_embedding=emb)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    mine = tmp_path / "mine"
    mine.mkdir()
    monkeypatch.setattr(fs, "TRUSTED_ROOTS", (str(mine),))
    monkeypatch.setattr(fs, "OUT_DIR", str(mine / "out"))
    (mine / "t.png").write_bytes(b"t")
    (mine / "s.png").write_bytes(b"s")
    return mine


def run_swap(mine, enact, enactor=None, frontal_has_face=True):
    names = {"t.png": "target", "s.png": "source", "frontal.png": "frontal", "swapped.png": "swapped",
             "restored.png": "restored"}  # fmt: skip
    faces = {
        "target": [face(0, 0, 100, 100)],
        "source": [face(0, 0, 80, 80)],
        "frontal": [face(5, 5, 105, 105)] if frontal_has_face else [],
        "frontal+swapped": [face(5, 5, 105, 105, emb=(0.8, 0.6))],
        "target+swapped": [face(0, 0, 100, 100, emb=(0.8, 0.6))],
        "restored": [face(0, 0, 100, 100, emb=(0.8, 0.6))],
    }
    swapper, written = Swapper(), {}
    result = fs.swap(
        str(mine / "t.png"), str(mine / "s.png"), analyser=Analyser(faces), swapper=swapper,
        read=lambda p: Img(names[os.path.basename(p)]), write=lambda p, img: written.update({os.path.basename(p): img}),
        model_ok=(True, ""), enact=enact, enactor=enactor, now=1_800_000_000,
    )  # fmt: skip
    return result, swapper, written


def test_enactment_is_off_by_default_and_changes_nothing(setup):
    result, swapper, written = run_swap(setup, enact=False)
    assert swapper.seen == ["target"] and result["enacted"] is False
    assert list(written.values()) == ["target+swapped"]


def test_the_swap_runs_on_the_enacted_target_and_is_enacted_back_to_the_original(setup):
    enactor = Enactor()
    result, swapper, written = run_swap(setup, enact=True, enactor=enactor)
    # 1: the target takes the source's angle/expression; 2: the swapped picture takes the ORIGINAL target's
    assert enactor.calls == [("t.png", "s.png"), ("swapped.png", "t.png")]
    assert swapper.seen == ["frontal"]  # inswapper never saw the original side-on face
    assert written["swapped.png"] == "frontal+swapped"
    assert result["enacted"] is True and result["faces_swapped"] == 1
    assert written[result["output"].split(os.sep)[-1]] == "restored"


def test_a_target_that_has_no_face_after_enactment_says_so_and_cleans_up(setup):
    with pytest.raises(gc.UsageError, match="找不到臉"):
        run_swap(setup, enact=True, enactor=Enactor(), frontal_has_face=False)


def test_a_missing_liveportrait_stops_before_anything_is_swapped(setup, monkeypatch):
    monkeypatch.setattr(fe, "status", lambda root=fe.LP_DIR: (False, "還沒有 LivePortrait"))
    with pytest.raises(gc.UsageError, match="LivePortrait"):
        run_swap(setup, enact=True)


def test_status_names_what_is_missing(tmp_path):
    ok, message = fe.status(str(tmp_path))
    assert not ok and "git clone" in message
    (tmp_path / "inference.py").write_text("")
    assert "Python 環境" in fe.status(str(tmp_path))[1]
    py = tmp_path / ".venv" / "Scripts"
    py.mkdir(parents=True)
    (py / "python.exe").write_text("")
    ok, message = fe.status(str(tmp_path))
    assert not ok and "缺權重檔" in message and fe.LP_WEIGHTS_REPO in message
    for rel in fe.LP_REQUIRED_WEIGHTS:
        path = tmp_path / "pretrained_weights" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("w")
    assert fe.status(str(tmp_path)) == (True, "LivePortrait 就緒")


def test_the_command_is_absolute_motion_with_paste_back_and_no_half_precision():
    cmd = fe.command("a.png", "b.png", "out")
    assert "--no_flag_relative_motion" in cmd and "--flag_pasteback" in cmd and "--no_flag_use_half_precision" in cmd
    assert cmd[cmd.index("-s") + 1].endswith("a.png") and cmd[cmd.index("-d") + 1].endswith("b.png")
    assert "--no_flag_stitching" in fe.command("a", "b", "o", stitching=False)


def test_reenact_moves_the_one_picture_liveportrait_wrote_and_reports_failures(tmp_path):
    def ok_run(cmd, **kw):
        out = cmd[cmd.index("-o") + 1]
        for name in ("a--b.jpg", "a--b_concat.jpg"):
            open(os.path.join(out, name), "wb").write(b"img")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    target = str(tmp_path / "x" / "r.png")
    assert fe.reenact("a", "b", target, run=ok_run, ready=(True, "")) == target
    assert open(target, "rb").read() == b"img"

    def no_face(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, "", "Exception: No face detected in the source image!")

    with pytest.raises(gc.UsageError, match="找不到臉"):
        fe.reenact("a", "b", target, run=no_face, ready=(True, ""))
    with pytest.raises(gc.UsageError, match="還沒"):
        fe.reenact("a", "b", target, ready=(False, "還沒有 LivePortrait"))


def test_the_gui_has_the_toggle_off_by_default_and_passes_it_to_the_swap():
    gui = open(os.path.join(os.path.dirname(__file__), "..", "training", "gui.py"), encoding="utf-8").read()
    assert 'fs_enact = gr.Checkbox(value=False, label="用角度／表情校正換臉")' in gui
    assert "fs_fix_eyes, fs_enact," in gui and "enact=bool(enact)" in gui
