"""Files attached or pasted into the Qwen chat box are told apart by their content (chat_images.sort_files)."""

import os

import pytest

import chat_images as ci
import prompt_chat as pc


def test_files_are_told_apart_by_their_content_not_their_extension(tmp_path):
    png = tmp_path / "photo.txt"  # a picture with the wrong extension is still a picture
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    note = tmp_path / "notes.md"
    note.write_text("第一行\n第二行", encoding="utf-8")
    big5 = tmp_path / "old.log"
    big5.write_bytes("舊編碼的文字".encode("cp950"))
    pictures, documents = ci.sort_files([str(png), str(note), str(big5)])
    assert pictures == [str(png)]
    assert documents == [("notes.md", "第一行\n第二行"), ("old.log", "舊編碼的文字")]
    assert ci.with_documents("請整理", documents[:1]) == "請整理\n\n【附檔 notes.md】\n第一行\n第二行"
    assert ci.document_note(documents[:1]) == "📄 notes.md（7 字）"


def test_a_file_that_is_neither_picture_nor_text_or_is_too_big_is_refused(tmp_path):
    binary = tmp_path / "x.bin"
    binary.write_bytes(b"\x00\x01\x02" * 10)
    big = tmp_path / "big.txt"
    big.write_text("a" * (ci.TEXT_MAX_BYTES + 1), encoding="utf-8")
    with pytest.raises(pc.ChatError, match="看不出是圖片或文字檔"):
        ci.sort_files([str(binary)])
    with pytest.raises(pc.ChatError, match="最多"):
        ci.sort_files([str(big)])


def _no_network(*args, **kwargs):
    raise AssertionError("the content gate must stop the message before Ollama is asked")


def test_a_text_file_is_part_of_the_message_so_the_content_gate_reads_it(tmp_path):
    doc = tmp_path / "a.txt"
    doc.write_text("a nude woman", encoding="utf-8")
    _, documents = ci.sort_files([str(doc)])
    with pytest.raises(pc.ChatBlocked):
        pc.chat([], ci.with_documents("看一下", documents), model="m", starter=None, get=_no_network, post=_no_network)


def test_the_chat_box_accepts_any_file_and_sorts_it_by_content():
    path = os.path.join(os.path.dirname(__file__), "..", "training", "gui.py")
    flat = " ".join(open(path, encoding="utf-8").read().split())
    box = flat.split("pz_chat_msg = gr.MultimodalTextbox(", 1)[1].split(")", 1)[0]
    assert "file_types" not in box
    assert "chat_images.sort_files(files)" in flat
