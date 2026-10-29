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


# --- is this a good face to swap onto? -------------------------------------------------------------------------------


def pface(size=300, yaw=0, pitch=0, roll=0, gap=0.0, x=0):
    """A fake analysed face with the landmarks and pose the advice reads (mouth gap in px, face height = size)."""
    landmarks = [(0.0, 0.0, 0.0)] * 68
    landmarks[62], landmarks[66] = (0.0, 0.0, 0.0), (0.0, float(gap), 0.0)
    return SimpleNamespace(
        bbox=(x, 0, x + size, size),
        landmark_3d_68=landmarks,
        pose=(pitch, yaw, roll),
        det_score=0.9,
        normed_embedding=(1.0, 0.0),
    )


def test_describe_reads_size_angle_and_mouth_opening_off_a_face():
    m = fs.describe(pface(size=400, yaw=-19.4, pitch=11.2, roll=0.4, gap=60))
    assert m == {"size": 400, "score": 0.9, "pitch": 11, "yaw": -19, "roll": 0, "mouth_open": 0.15}


@pytest.mark.parametrize(
    ("change", "level"),
    [
        ({}, "good"),
        ({"yaw": 24}, "good"),
        ({"yaw": 25}, "caution"),
        ({"yaw": -39}, "caution"),
        ({"yaw": 40}, "poor"),
        ({"yaw": 54}, "poor"),
        ({"pitch": 19}, "good"),
        ({"pitch": -20}, "caution"),
        ({"pitch": 30}, "poor"),
        ({"roll": 25}, "caution"),
        ({"roll": 40}, "poor"),
        ({"mouth_open": 0.119}, "good"),
        ({"mouth_open": 0.12}, "caution"),
        ({"mouth_open": 0.19}, "caution"),  # an open mouth alone is a warning, never "very likely"
        ({"size": 161}, "good"),
        ({"size": 160}, "caution"),
        ({"size": 100}, "poor"),
        ({"yaw": 30, "size": 100}, "poor"),  # the worst thing decides
        ({"yaw": 45, "mouth_open": 0.15}, "poor"),
    ],
)
def test_the_limits_where_a_face_turns_from_good_to_caution_to_poor(change, level):
    m = {"size": 400, "score": 0.9, "pitch": 0, "yaw": 0, "roll": 0, "mouth_open": 0.02} | change
    got, reasons = fs.assess(m)
    assert got == level and bool(reasons) == (level != "good")


def test_the_sort_key_puts_frontal_closed_mouth_big_faces_first():
    base = {"size": 400, "score": 0.9, "pitch": 0, "yaw": 0, "roll": 0, "mouth_open": 0.02}
    frontal, turned, profile = base, base | {"yaw": 25}, base | {"yaw": 54}
    open_mouth, small = base | {"mouth_open": 0.16}, base | {"size": 80}
    assert fs.penalty(frontal) < fs.penalty(turned) < fs.penalty(profile)
    assert fs.penalty(frontal) < fs.penalty(open_mouth) and fs.penalty(frontal) < fs.penalty(small)


def advisor(faces_by_picture):
    return Analyser(faces_by_picture)


def advice(analyser, picture, which="largest"):
    return fs.advice(picture, which, analyser=analyser, read=lambda p: Img(p))


def test_the_advice_is_about_the_faces_that_would_be_swapped_and_the_worst_one_decides():
    analyser = advisor({"two": [pface(size=300, x=0), pface(size=250, yaw=50, x=400)], "none": []})
    assert advice(analyser, "two", "largest")["level"] == "good"  # only the big, frontal face is changed
    both = advice(analyser, "two", "all")
    assert both["level"] == "poor" and len(both["faces"]) == 2 and any("頭轉了 50°" in r for r in both["reasons"])
    assert advice(analyser, "two", "2")["level"] == "poor"  # the second from the left is the turned one
    assert advice(analyser, "none") is None


def test_the_advice_line_says_what_to_expect_in_plain_words():
    good = fs.advice_text(advice(advisor({"a": [pface(size=300, yaw=3)]}), "a"))
    assert good.startswith("✅") and "頭轉 3°" in good and "300 像素" in good
    caution = fs.advice_text(advice(advisor({"a": [pface(yaw=28)]}), "a"))
    assert caution.startswith("⚠️") and "可能會有點變形" in caution and "頭轉了 28°" in caution
    poor = fs.advice_text(advice(advisor({"a": [pface(yaw=60)]}), "a"))
    assert poor.startswith("⛔") and "建議換一張" in poor
    assert "找不到臉" in fs.advice_text(None)


def test_scanning_a_gallery_ranks_the_pictures_and_remembers_what_it_measured(tmp_path):
    pictures = {}
    for name in ("frontal", "turned", "profile", "noface"):
        path = tmp_path / f"{name}.png"
        path.write_bytes(name.encode())
        pictures[name] = str(path)
    measured = []
    faces = {"frontal": pface(yaw=2), "turned": pface(yaw=28), "profile": pface(yaw=60), "noface": None}

    def measure(path):
        measured.append(path)
        name = os.path.splitext(os.path.basename(path))[0]
        return [fs.describe(faces[name])] if faces[name] else []

    cache, seen = str(tmp_path / "cache.json"), []
    rows = fs.suitability(
        list(pictures.values()), cache_path=cache, measure=measure, progress=lambda d, n: seen.append((d, n))
    )
    assert [os.path.basename(p) for p, *_ in rows] == ["frontal.png", "turned.png", "profile.png"]  # no face: left out
    assert [level for *_, level, _ in rows] == ["good", "caution", "poor"] and seen[-1] == (4, 4)
    assert len(measured) == 4
    fs.suitability(list(pictures.values()), cache_path=cache, measure=measure)
    assert len(measured) == 4  # the second scan costs nothing: everything is in the cache
    (tmp_path / "turned.png").write_bytes(b"a different picture now")
    fs.suitability(list(pictures.values()), cache_path=cache, measure=measure)
    assert [os.path.basename(p) for p in measured[4:]] == ["turned.png"]  # only the changed one is measured again
    missing = fs.suitability([str(tmp_path / "gone.png")], cache_path=cache, measure=measure)
    assert missing == []


def test_the_gui_shows_the_advice_and_lets_the_user_pick_from_the_best_gallery_pictures():
    gui = open(os.path.join(os.path.dirname(__file__), "..", "training", "gui.py"), encoding="utf-8").read()
    for needle in ("face_swap.advice(", "face_swap.advice_text(", "face_swap.suitability(", "fs_check", "fs_cands"):
        assert needle in gui, needle


class Np:
    """Stands in for a numpy scalar: not a float subclass (so round() keeps it a Np), arithmetic keeps it a Np, and json
    cannot save it - which is what happened with real float32 values."""

    def __init__(self, value):
        self.value = float(value)

    def __float__(self):
        return self.value

    def __int__(self):
        return int(self.value)

    def _wrap(self, other, op):
        return Np(op(self.value, float(other)))

    def __sub__(self, other):
        return self._wrap(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return Np(float(other) - self.value)

    def __truediv__(self, other):
        return self._wrap(other, lambda a, b: a / b)

    def __rtruediv__(self, other):
        return Np(float(other) / self.value)

    def __mul__(self, other):
        return self._wrap(other, lambda a, b: a * b)

    def __abs__(self):
        return Np(abs(self.value))

    def __pow__(self, power):
        return Np(self.value**power)

    def __round__(self, ndigits=None):
        return Np(round(self.value, ndigits))

    def __lt__(self, other):
        return self.value < float(other)

    def __gt__(self, other):
        return self.value > float(other)


def test_what_describe_returns_is_plain_python_so_it_can_be_cached_as_json(tmp_path):
    landmarks = [(Np(0.0), Np(0.0), Np(0.0))] * 68
    landmarks[66] = (Np(0.0), Np(30.0), Np(0.0))
    face = SimpleNamespace(
        bbox=(Np(0), Np(0), Np(300), Np(300)), landmark_3d_68=landmarks, pose=(Np(1), Np(2), Np(3)), det_score=Np(0.9)
    )
    m = fs.describe(face)
    assert all(type(v) in (int, float) for v in m.values()), m
    cache = tmp_path / "c.json"
    path = tmp_path / "p.png"
    path.write_bytes(b"x")
    fs.suitability([str(path)], cache_path=str(cache), measure=lambda p: [m])  # must not raise
    assert json.loads(cache.read_text(encoding="utf-8"))[str(path)]["m"] == m and not (tmp_path / "c.json.tmp").exists()


@pytest.mark.parametrize(
    ("mode", "anchor", "upload", "expected"),
    [
        ("anchor", "a.png", None, ("a.png", "anchor")),
        ("anchor", "a.png", "u.png", ("a.png", "anchor")),  # both given: the mode decides
        ("upload", "a.png", "u.png", ("u.png", "upload")),
        ("anchor", None, "u.png", ("u.png", "upload")),  # uploaded, but the option still on its default: not ignored
        ("upload", "a.png", None, ("a.png", "anchor")),  # a character chosen, the option on "upload": not ignored
        ("anchor", None, None, (None, None)),
        ("upload", "", "", (None, None)),
    ],
)
def test_a_face_that_was_really_put_in_is_never_ignored_because_of_the_option(mode, anchor, upload, expected):
    assert fs.choose_source(mode, anchor, upload) == expected


def test_the_gui_picks_the_source_from_what_is_there_and_keeps_its_complaints_on_the_page():
    gui = open(os.path.join(os.path.dirname(__file__), "..", "training", "gui.py"), encoding="utf-8").read()
    start = gui.index("def face_swap_run(")
    handler = gui[start : gui.index("def gallery_toggle_mark(", start)]
    assert (
        "face_swap.choose_source(" in handler and "raise gr.Error" not in handler
    )  # complaints are returned, not raised
    assert "gr.Warning(text)" in handler and 'f"⚠️ {text}"' in handler
    assert 'fs_upload.upload(lambda: "upload"' in gui and "outputs=fs_source_mode" in gui


# --- the picture the face is taken FROM; the step log ------------------------------------------------------------------


def src_m(**change):
    return {"size": 300, "score": 0.85, "pitch": 0, "yaw": 0, "roll": 0, "mouth_open": 0.02} | change


@pytest.mark.parametrize(
    ("change", "faces", "level"),
    [
        ({}, 1, "good"),
        ({"yaw": 30}, 1, "good"),  # measured: a turned source swaps as well as a frontal one
        ({"mouth_open": 0.19}, 1, "good"),  # and so does an open mouth: it does not show in the result
        ({"size": 101}, 1, "good"),
        ({"size": 100}, 1, "caution"),
        ({"size": 60}, 1, "poor"),
        ({"yaw": 49}, 1, "good"),
        ({"yaw": 50}, 1, "caution"),
        ({"yaw": -70}, 1, "poor"),
        ({"pitch": 40}, 1, "caution"),
        ({"score": 0.6}, 1, "good"),
        ({"score": 0.59}, 1, "caution"),
        ({"score": 0.44}, 1, "poor"),
        ({}, 2, "caution"),  # several faces: only the largest is used
        ({"size": 60, "yaw": 55}, 3, "poor"),  # the worst thing decides
    ],
)
def test_what_makes_a_picture_a_poor_place_to_take_a_face_from(change, faces, level):
    got, reasons = fs.assess_source(src_m(**change), faces)
    assert got == level and bool(reasons) == (level != "good")


def test_the_source_advice_uses_the_largest_face_and_says_how_many_there_were():
    analyser = Analyser({"group": [pface(size=120, x=0), pface(size=300, x=200), pface(size=90, x=600)], "none": []})
    a = fs.source_advice("group", analyser=analyser, read=lambda p: Img(p))
    assert a["count"] == 3 and a["faces"][0]["size"] == 300 and a["level"] == "caution"
    assert any("3 張臉" in r and "最大" in r for r in a["reasons"])
    assert fs.source_advice("none", analyser=analyser, read=lambda p: Img(p)) is None


def test_the_source_advice_line_for_the_page():
    ok = fs.source_advice_text({"level": "good", "reasons": [], "faces": [src_m(yaw=6, size=342)], "count": 1})
    assert ok.startswith("✅") and "可以當來源" in ok and "342 像素" in ok
    side = fs.source_advice_text({"level": "caution", "reasons": ["幾乎是側臉"], "faces": [src_m(yaw=56)], "count": 1})
    assert side.startswith("⚠️") and "可以用，但要注意" in side and "幾乎是側臉" in side
    assert fs.source_advice_text(
        {"level": "poor", "reasons": ["太小"], "faces": [src_m(size=50)], "count": 1}
    ).startswith("⛔")
    assert "找不到臉" in fs.source_advice_text(None)


def test_the_swap_reports_each_step_so_the_page_and_the_terminal_can_show_them(folders):
    lines = []
    run(folders, STANDARD, declared=True, which="all", log=lines.append, target_dir=folders.other)
    text = "\n".join(lines)
    for expected in ("來源檢查通過", "上傳的（已聲明）", "臉的來源圖：找到 1 張臉", "要換臉的圖：找到 2 張臉，要換其中 2 張",
                     "換第 1/2 張臉", "換第 2/2 張臉", "換臉完成", "已存檔", "量它和來源臉的相似度"):  # fmt: skip
        assert expected in text, expected
    assert lines.index(next(x for x in lines if "換第 1/2" in x)) < lines.index(next(x for x in lines if "已存檔" in x))
    run(folders, STANDARD)  # no log given: still fine


def test_the_gui_streams_the_swap_and_checks_the_source_picture():
    gui = open(os.path.join(os.path.dirname(__file__), "..", "training", "gui.py"), encoding="utf-8").read()
    start = gui.index("def face_swap_run(")
    handler = gui[start : gui.index("def gallery_toggle_mark(", start)]
    assert (
        "for kind, value in _live(work)" in handler and "_Heartbeat(log" in handler
    )  # log page + terminal + GPU/RAM line
    assert "client.progress_reporter(_step_logger(progress, log))" in handler  # the ComfyUI step bar of the repaint
    assert "face_swap.source_advice(" in handler and "log=log" in handler
    for needle in ("face_swap_source_check", "fs_source_check", "fs_log", "fs_upload.upload, fs_upload.clear"):
        assert needle in gui, needle


def test_the_gui_lets_gradio_show_the_swap_results_folder():
    """Gradio refuses to show a file outside the cwd (training/) and the temp dir unless its folder is allowed: a swap that
    finished fine ended in InvalidPathError on 2026-10-28 because outputs/face_swap was not in allowed_paths."""
    gui = open(os.path.join(os.path.dirname(__file__), "..", "training", "gui.py"), encoding="utf-8").read()
    assert "allowed_paths=[od.current(), face_swap.OUT_DIR]" in gui


def test_the_swap_button_does_not_cover_its_own_log_box_while_running():
    gui = open(os.path.join(os.path.dirname(__file__), "..", "training", "gui.py"), encoding="utf-8").read()
    start = gui.index("fs_btn.click(")
    assert 'show_progress="minimal"' in gui[start : gui.index(")  # fmt: skip", start)]
