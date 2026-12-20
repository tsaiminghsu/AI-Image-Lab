"""Tests for multimodal image, PDF, and text attachment processing."""

from __future__ import annotations

import base64

import pytest
from PIL import Image

from core.attachments import AttachmentError, prepare_attachments


def test_prepare_images_and_magic_bytes(tmp_path):
    img_path = tmp_path / "photo.png"
    Image.new("RGB", (1600, 900), color=(40, 120, 200)).save(img_path)

    # Also test PNG magic bytes with non-standard extension
    weird_path = tmp_path / "uploaded_blob.bin"
    weird_path.write_bytes(img_path.read_bytes())

    res = prepare_attachments([img_path, weird_path])
    assert len(res.images_b64) == 2
    assert res.image_names == ["photo.png", "uploaded_blob.bin"]
    decoded = base64.b64decode(res.images_b64[0])
    assert decoded.startswith(b"\xff\xd8\xff")


def test_prepare_text_and_unsupported_warning(tmp_path):
    md = tmp_path / "notes.md"
    md.write_text("# 標題\n這是中文筆記內容。", encoding="utf-8")
    csv = tmp_path / "data.csv"
    csv.write_text("name,score\nAlice,95\nBob,88\n", encoding="utf-8")
    unknown = tmp_path / "archive.zip"
    unknown.write_bytes(b"PK\x03\x04dummy")

    res = prepare_attachments([md, csv, unknown])
    assert len(res.document_blocks) == 2
    ctx = res.document_context()
    assert "這是中文筆記內容" in ctx
    assert "Alice,95" in ctx
    assert any("archive.zip" in w for w in res.warnings)


def test_too_many_files_rejected(tmp_path):
    files = []
    for i in range(7):
        f = tmp_path / f"f{i}.txt"
        f.write_text("hi", encoding="utf-8")
        files.append(f)
    with pytest.raises(AttachmentError):
        prepare_attachments(files)
