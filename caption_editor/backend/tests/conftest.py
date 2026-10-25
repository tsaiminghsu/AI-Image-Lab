import hashlib
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import create_app  # noqa: E402

GUARD = {"X-Caption-Editor": "1"}


def make_image(path: Path, fmt: str, color=(200, 80, 40), size=(640, 480)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, fmt)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A dataset with every case the editor has to handle."""
    root = tmp_path / "dataset"
    make_image(root / "a_captioned.png", "PNG")
    (root / "a_captioned.txt").write_text("photo of ruoxi, 1girl, smile", encoding="utf-8")
    make_image(root / "b_nocaption.jpg", "JPEG")
    make_image(root / "c_empty.webp", "WEBP")
    (root / "c_empty.txt").write_text("  \n", encoding="utf-8")
    make_image(root / "d_bom.png", "PNG")
    (root / "d_bom.txt").write_bytes("﻿bom tag, outdoors".encode("utf-8"))
    make_image(root / "e_badenc.png", "PNG")
    (root / "e_badenc.txt").write_bytes("caf\xe9, big5 \xa7\xda".encode("latin-1"))
    make_image(root / "f_dup.png", "PNG")
    make_image(root / "f_dup.jpg", "JPEG")
    make_image(root / "10_ruoxi" / "g_sub.png", "PNG")
    (root / "10_ruoxi" / "g_sub.txt").write_text("sub tag", encoding="utf-8")
    (root / "notes.md").write_text("not an image", encoding="utf-8")
    return root


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    app = create_app(data_dir=tmp_path / "appdata", serve_frontend=False)
    return TestClient(app, base_url="http://127.0.0.1", headers=GUARD)


@pytest.fixture
def image_hashes(folder: Path) -> dict[str, str]:
    return {str(p): sha(p) for p in folder.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".webp"}}
