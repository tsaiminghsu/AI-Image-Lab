"""face_swap: put a fictional character's face on a picture. Detection and the swap model are replaced by fakes, so no model
file, no numpy and no GPU are needed. The rule under test: pictures that were not made by this tool need the user's
declaration, and every swap leaves a record."""

import json
import os
from types import SimpleNamespace

import face_swap as fs
import pytest

import generate_character as gc


@pytest.fixture
def folders(tmp_path, monkeypatch):
    mine = tmp_path / "mine"  # stands for reference_candidates / outputs
    mine.mkdir()
    monkeypatch.setattr(fs, "TRUSTED_ROOTS", (str(mine),))
    monkeypatch.setattr(fs, "OUT_DIR", str(mine / "face_swap"))
    return SimpleNamespace(mine=mine, other=tmp_path / "uploads")


def picture(folder, name, content=b"x"):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(content)
    return str(path)


def face(x1, y1, x2, y2, emb=(1.0, 0.0)):
    return SimpleNamespace(bbox=(x1, y1, x2, y2), normed_embedding=emb)


class Img(str):
    """A picture stand-in: a string with the .copy() a numpy array has."""

    def copy(self):
        return Img(self)


class Analyser:
    """get(img): the faces registered for that 'image' (images are just strings in these tests)."""

    def __init__(self, faces):
        self.faces, self.prepared = faces, []

    def get(self, img):
        return list(self.faces.get(img, []))

    def prepare(self, ctx_id, det_size):
        self.prepared.append(det_size)


class Swapper:
    def __init__(self):
        self.calls = []

    def get(self, img, target_face, source_face, paste_back=True):
        self.calls.append((img, target_face, source_face))
        return img + "+swapped"


def run(folders, faces, *, declared=True, which="largest", target_dir=None, source_dir=None, **kw):
    target = picture(target_dir or folders.mine, "t.png", b"target")
    source = picture(source_dir or folders.mine, "s.png", b"source")
    analyser = Analyser(
        faces if isinstance(faces, dict) else {"target": faces[0], "source": faces[1], "target+swapped": faces[2]}
    )
    swapper = Swapper()
    written = {}
    result = fs.swap(
        target, source, which=which, declared=declared, analyser=analyser, swapper=swapper,
        read=lambda p: Img("target" if p == target else "source"), write=lambda p, img: written.update({p: img}),
        model_ok=(True, ""), now=1_800_000_000, **kw,
    )  # fmt: skip
    return result, analyser, swapper, written, target, source


STANDARD = (
    [face(0, 0, 100, 100), face(300, 0, 340, 40)],  # the target: a big face and a small one
    [face(10, 10, 90, 90, emb=(1.0, 0.0))],  # the source
    [face(0, 0, 100, 100, emb=(0.8, 0.6))],  # what is found in the result
)


def test_pictures_made_by_this_tool_need_no_declaration(folders):
    mine_a, mine_b = picture(folders.mine, "a.png"), picture(folders.mine, "b.png")
    fs.check_sources(mine_a, mine_b, declared=False)  # does not raise


def test_an_uploaded_picture_needs_the_declaration_and_the_message_names_which_one(folders):
    mine, up = picture(folders.mine, "a.png"), picture(folders.other, "u.png")
    with pytest.raises(gc.UsageError, match="臉的來源圖") as exc:
        fs.check_sources(mine, up, declared=False)
    assert "要換臉的圖是上傳" not in str(exc.value) and "不是本工具生成的" in str(exc.value)
    with pytest.raises(gc.UsageError, match="要換臉的圖、臉的來源圖"):
        fs.check_sources(up, up, declared=False)
    fs.check_sources(up, up, declared=True)  # declared: allowed
    with pytest.raises(gc.UsageError, match="找不到臉的來源圖"):
        fs.check_sources(mine, str(folders.other / "gone.png"), declared=True)


def test_a_folder_that_only_starts_like_a_trusted_one_is_not_trusted(folders, tmp_path):
    lookalike = picture(tmp_path / "mine_evil", "x.png")  # shares the prefix "mine" but is another folder
    assert fs.is_trusted(picture(folders.mine, "ok.png")) and not fs.is_trusted(lookalike)


def test_a_gallery_picture_copied_to_gradios_cache_is_trusted_only_while_the_bytes_are_the_same(folders):
    origin = picture(folders.mine, "made_here.png", b"pixels")
    cached = picture(folders.other, "cache_copy.png", b"pixels")  # what the handler gets: a copy in a temp folder
    assert fs.original_if_same(cached, origin) == origin and fs.is_trusted(fs.original_if_same(cached, origin))
    swapped_in = picture(folders.other, "someone_elses.png", b"other pixels")  # the user put another picture in the box
    assert fs.original_if_same(swapped_in, origin) == swapped_in and not fs.is_trusted(swapped_in)
    assert fs.original_if_same(cached, "") == cached and fs.original_if_same(cached, None) == cached
    assert fs.original_if_same(cached, str(folders.mine / "gone.png")) == cached  # the original is gone: no trust
    assert fs.original_if_same(None, origin) is None


def test_the_similarity_of_a_finished_picture_is_measured_on_that_picture():
    faces = {
        "shown": [face(0, 0, 50, 50, emb=(0.6, 0.8)), face(100, 0, 120, 20, emb=(0.0, 1.0))],  # the larger face counts
        "source": [face(0, 0, 40, 40, emb=(1.0, 0.0))],
        "empty": [],
    }
    analyser = Analyser(faces)
    read = lambda path: Img(path)  # noqa: E731
    assert fs.similarity_between("shown", "source", analyser=analyser, read=read) == 0.6
    assert fs.similarity_between("empty", "source", analyser=analyser, read=read) is None
    assert fs.similarity_between("shown", "empty", analyser=analyser, read=read) is None


def test_the_model_status_says_how_to_get_the_missing_file_and_spots_a_broken_download(tmp_path, monkeypatch):
    path = tmp_path / "inswapper_128.onnx"
    ok, message = fs.model_status(str(path))
    assert not ok and fs.MODEL_URL in message and "不會自己下載" in message
    monkeypatch.setattr(fs, "MODEL_BYTES", 1000)
    path.write_bytes(b"x" * 100)
    assert "沒完成" in fs.model_status(str(path))[1]
    path.write_bytes(b"x" * 1000)
    assert fs.model_status(str(path)) == (True, "換臉模型就緒")


def test_which_face_picks_the_largest_all_or_the_nth_from_the_left():
    big, small, right = face(100, 0, 300, 200), face(0, 0, 40, 40), face(500, 0, 560, 60)
    faces = [big, small, right]
    assert fs.pick_faces(faces, "largest") == [big]
    assert fs.pick_faces(faces, "all") == [small, big, right]  # left to right
    assert fs.pick_faces(faces, "2") == [big] and fs.pick_faces(faces, 3) == [right]
    assert fs.pick_faces([], "largest") == []
    with pytest.raises(gc.UsageError, match="只有 3 張臉"):
        fs.pick_faces(faces, "4")
    with pytest.raises(gc.UsageError):
        fs.pick_faces(faces, "middle")


def test_a_swap_changes_the_largest_face_saves_the_picture_and_scores_the_result(folders):
    result, _, swapper, written, target, source = run(folders, STANDARD)
    assert result["faces_swapped"] == 1 and result["faces_in_target"] == 2
    assert len(swapper.calls) == 1 and swapper.calls[0][1].bbox == (0, 0, 100, 100)
    assert written == {result["output"]: "target+swapped"}
    assert result["similarity"] == 0.8  # cosine of (1, 0) and (0.8, 0.6)
    assert os.path.dirname(result["output"]) == str(folders.mine / "face_swap")


def test_all_faces_can_be_swapped_in_one_go(folders):
    result, _, swapper, _, _, _ = run(folders, STANDARD, which="all")
    assert result["faces_swapped"] == 2 and len(swapper.calls) == 2


def test_every_swap_leaves_a_record_with_where_the_pictures_came_from(folders):
    up = folders.other
    result, _, _, _, target, source = run(folders, STANDARD, declared=True, source_dir=up)
    record = json.loads(open(result["record"], encoding="utf-8").read())
    assert record["target"] == os.path.abspath(target) and record["source"] == os.path.abspath(source)
    assert (record["target_trusted"], record["source_trusted"], record["declared_fictional_adults"]) == (
        True,
        False,
        True,
    )
    assert len(record["target_sha256_16"]) == 16 and record["target_sha256_16"] != record["source_sha256_16"]
    assert record["model"] == "inswapper_128.onnx" and record["faces_swapped"] == 1 and record["similarity"] == 0.8


def test_an_upload_without_the_declaration_stops_before_anything_is_read(folders):
    with pytest.raises(gc.UsageError, match="聲明"):
        run(folders, STANDARD, declared=False, target_dir=folders.other)


def test_a_missing_model_stops_before_anything_is_read(folders):
    target, source = picture(folders.mine, "t.png"), picture(folders.mine, "s.png")

    def boom(path):
        raise AssertionError("must not read")

    with pytest.raises(gc.UsageError, match="inswapper_128.onnx"):
        fs.swap(target, source, read=boom, model_ok=(False, "還沒有換臉模型 inswapper_128.onnx"))


def test_no_face_in_either_picture_is_said_in_plain_words(folders):
    with pytest.raises(gc.UsageError, match="來源圖裡找不到臉"):
        run(folders, ([face(0, 0, 9, 9)], [], []))
    with pytest.raises(gc.UsageError, match="要換臉的圖裡找不到臉"):
        run(folders, ([], [face(0, 0, 9, 9)], []))


def test_when_no_face_is_found_it_looks_again_at_a_larger_detection_size(folders):
    analyser = Analyser({})
    assert fs._faces(analyser, "img") == [] and analyser.prepared == [(1280, 1280), (640, 640)]  # tried, then reset
    found = Analyser({"img": [face(0, 0, 5, 5)]})
    assert len(fs._faces(found, "img")) == 1 and found.prepared == []  # no second look when the first found one


def test_a_swap_whose_result_has_no_detectable_face_still_succeeds_without_a_score(folders):
    result, *_ = run(folders, ([face(0, 0, 100, 100)], [face(0, 0, 80, 80)], []))
    assert result["similarity"] is None and os.path.isfile(result["record"])


def test_the_gui_has_the_tab_the_bridge_and_the_declaration_wired():
    gui = open(os.path.join(os.path.dirname(__file__), "..", "training", "gui.py"), encoding="utf-8").read()
    for needle in ('gr.Tab("🔄 換臉（虛構角色）")', "gal_swap_btn", "declared=bool(declared)", "face_swap.DECLARATION"):
        assert needle in gui, needle
    assert "face_swap.swap(" in gui and "fs_tab.select(face_swap_status" in gui
