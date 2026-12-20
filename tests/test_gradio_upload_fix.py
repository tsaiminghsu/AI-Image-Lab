"""Re-uploading the same picture must never leave Gradio's cached file half written."""

import os
from pathlib import Path

import gradio_upload_fix as fix

GUI = Path(__file__).resolve().parents[1] / "training" / "gui.py"


def _pair(tmp_path, new, old=None):
    source, dest = tmp_path / "upload.tmp", tmp_path / "composite.png"
    source.write_bytes(new)
    if old is not None:
        dest.write_bytes(old)
    return source, dest


def test_an_identical_upload_leaves_the_cached_file_untouched(tmp_path):
    source, dest = _pair(tmp_path, b"picture", old=b"picture")
    os.utime(dest, (1000, 1000))
    fix.move_uploaded_files([str(source)], [str(dest)])
    assert dest.read_bytes() == b"picture" and dest.stat().st_mtime == 1000
    assert not source.exists()


def test_a_missing_destination_is_created(tmp_path):
    source, dest = _pair(tmp_path, b"picture")
    fix.move_uploaded_files([str(source)], [str(dest)])
    assert dest.read_bytes() == b"picture"
    assert os.listdir(tmp_path) == [dest.name]


def test_a_truncated_destination_is_swapped_in_whole(tmp_path, monkeypatch):
    source, dest = _pair(tmp_path, b"picture", old=b"pic")
    seen = []
    real_replace = os.replace

    def spy(partial, target):
        seen.append((Path(partial).read_bytes(), Path(target).read_bytes()))
        real_replace(partial, target)

    monkeypatch.setattr(fix.os, "replace", spy)
    fix.move_uploaded_files([str(source)], [str(dest)])
    assert seen == [(b"picture", b"pic")]  # complete beside it, the old file not written into
    assert dest.read_bytes() == b"picture"
    assert os.listdir(tmp_path) == [dest.name]


def test_the_gui_installs_the_fix_before_it_launches():
    text = GUI.read_text(encoding="utf-8")
    main = text[text.rindex('if __name__ == "__main__":') :]
    assert 0 <= main.find("gradio_upload_fix.install()") < main.find("demo.launch(")
