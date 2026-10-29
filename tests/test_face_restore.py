"""face_restore + the restore option of face_swap.swap, with fakes for the model and the detector. The geometry (aligned crop and
paste-back) is checked with real numpy / cv2 only where they exist."""

import os
from types import SimpleNamespace

import face_restore as fr
import face_swap as fs
import pytest

import generate_character as gc


def test_status_names_the_download_and_spots_a_broken_file(tmp_path):
    ok, message = fr.status("gfpgan", str(tmp_path))
    assert not ok and fr.MODELS["gfpgan"]["file"] in message and fr.ASSETS in message
    path = tmp_path / fr.MODELS["gfpgan"]["file"]
    path.write_bytes(b"x" * 1000)
    ok, message = fr.status("gfpgan", str(tmp_path))
    assert not ok and "下載沒完成" in message
    with pytest.raises(gc.UsageError):
        fr.status("nope", str(tmp_path))


def test_the_licence_of_each_model_is_in_its_label():
    labels = dict((key, label) for label, key in fr.CHOICES)
    assert "Apache" in labels["gfpgan"] and "非商用" in labels["codeformer"]


def test_the_strength_must_be_above_zero_and_at_most_one():
    for bad in (0, -0.1, 1.5):
        with pytest.raises(gc.UsageError, match="強度"):
            fr.restore_faces(None, [], "gfpgan", bad, session=object())


def test_a_crop_goes_back_where_it_came_from_and_strength_zero_point_five_averages():
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    kps = (
        np.array(fr.FFHQ_TEMPLATE, np.float32) * 400 + 50
    )  # a face whose landmarks sit at the template, scaled and shifted
    frame = np.full((600, 600, 3), 100, np.uint8)
    matrix = fr.align_matrix(kps)
    restored = np.full((512, 512, 3), 200, np.uint8)
    full = fr.paste_back(frame, restored, matrix, 1.0)
    half = fr.paste_back(frame, restored, matrix, 0.5)
    assert full[250, 250, 0] == 200 and frame[250, 250, 0] == 100  # the middle of the face is replaced
    assert full[5, 5, 0] == 100  # far outside the crop nothing changes
    assert abs(int(half[250, 250, 0]) - 150) <= 1
    assert cv2.invertAffineTransform(matrix).shape == (2, 3)


def test_a_model_session_is_fed_the_normalised_crop_and_codeformer_gets_its_weight():
    np = pytest.importorskip("numpy")
    seen = {}

    class Session:
        def run(self, names, feed):
            seen.update(feed)
            return [np.zeros((1, 3, 512, 512), np.float32)]

    crop = np.full((512, 512, 3), 255, np.uint8)
    out = fr.restore_crop(Session(), crop, "codeformer")
    assert seen["input"].shape == (1, 3, 512, 512) and float(seen["input"].max()) == 1.0
    assert seen["weight"].dtype == np.float64 and float(seen["weight"]) == fr.CODEFORMER_FIDELITY
    assert out.shape == (512, 512, 3) and int(out[0, 0, 0]) in (127, 128)  # a model output of 0 is mid grey
    seen.clear()
    fr.restore_crop(Session(), crop, "gfpgan")
    assert "weight" not in seen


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
    def get(self, img, target_face, source_face, paste_back=True):
        return Img(img + "+swapped")


class Restorer:
    def __init__(self):
        self.calls = []

    def restore_faces(self, frame, faces, key, strength):
        self.calls.append((str(frame), len(faces), key, strength))
        return Img(frame + "+restored")


def _swap(tmp_path, monkeypatch, restore, restorer=None):
    mine = tmp_path / "mine"
    mine.mkdir()
    monkeypatch.setattr(fs, "TRUSTED_ROOTS", (str(mine),))
    monkeypatch.setattr(fs, "OUT_DIR", str(mine / "out"))
    (mine / "t.png").write_bytes(b"t")
    (mine / "s.png").write_bytes(b"s")
    box = SimpleNamespace(bbox=(0, 0, 100, 100), normed_embedding=(1.0, 0.0), kps=None)
    faces = {"target": [box], "source": [box], "target+swapped": [box], "target+swapped+restored": [box]}
    written, lines = {}, []
    result = fs.swap(
        str(mine / "t.png"), str(mine / "s.png"), analyser=Analyser(faces), swapper=Swapper(),
        read=lambda p: Img("target" if os.path.basename(p) == "t.png" else "source"),
        write=lambda p, img: written.update({os.path.basename(p): img}), model_ok=(True, ""), restore=restore,
        restorer=restorer or Restorer(), log=lines.append, now=1_800_000_000,
    )  # fmt: skip
    return result, written, lines


def test_restoration_is_off_by_default_and_changes_nothing(tmp_path, monkeypatch):
    restorer = Restorer()
    result, written, _ = _swap(tmp_path, monkeypatch, None, restorer)
    assert restorer.calls == [] and result["restored_with"] is None
    assert list(written.values()) == ["target+swapped"]


def test_the_swapped_face_is_restored_before_the_picture_is_saved(tmp_path, monkeypatch):
    restorer = Restorer()
    result, written, lines = _swap(tmp_path, monkeypatch, {"model": "gfpgan", "strength": 0.7}, restorer)
    assert restorer.calls == [("target+swapped", 1, "gfpgan", 0.7)]
    assert list(written.values()) == ["target+swapped+restored"] and result["restored_with"] == "gfpgan"
    assert any("臉部修復" in line for line in lines)


def test_a_missing_restore_model_stops_before_anything_is_swapped(tmp_path, monkeypatch):
    monkeypatch.setattr(fr, "MODEL_DIR", str(tmp_path / "none"))
    with pytest.raises(gc.UsageError, match="臉部修復模型"):
        _swap(tmp_path, monkeypatch, {"model": "codeformer", "strength": 0.7}, restorer=fs.face_restore)


def test_the_gui_has_the_restore_controls_off_by_default_and_passes_them_on():
    gui = open(os.path.join(os.path.dirname(__file__), "..", "training", "gui.py"), encoding="utf-8").read()
    assert 'value="none", label="臉部修復模型"' in gui
    assert "fs_enact, fs_restore_model, fs_restore_strength]" in gui
    assert '"strength": float(restore_strength)' in gui
