"""Thumbnails and image metadata, decoded one image at a time.

The thumbnail list asks for every visible thumbnail at once and FastAPI runs sync endpoints on
a 40-thread pool, so without a limit a folder of large PNGs could be decoded 40 at a time.
The semaphore keeps at most two full-size decodes in memory; results are cached on disk.
"""

from __future__ import annotations

import hashlib
import os
import threading
import uuid
from pathlib import Path

from PIL import Image, ImageOps

THUMB_SIZE = 256
_decode_slots = threading.Semaphore(2)


def thumbnail(image: Path, cache_dir: Path) -> Path:
    st = image.stat()
    key = hashlib.sha1(f"{image.resolve()}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()
    out = cache_dir / key[:2] / f"{key}.jpg"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with _decode_slots:
        with Image.open(image) as im:
            # JPEG can decode at reduced scale directly, which avoids the full-size bitmap.
            im.draft("RGB", (THUMB_SIZE * 2, THUMB_SIZE * 2))
            im = ImageOps.exif_transpose(im)
            im.thumbnail((THUMB_SIZE, THUMB_SIZE))
            if im.mode != "RGB":
                im = im.convert("RGB")
            tmp = out.with_name(f"{out.name}.{uuid.uuid4().hex}.tmp")
            im.save(tmp, "JPEG", quality=85)
    os.replace(tmp, out)
    return out


def metadata(image: Path) -> dict:
    # Image.open only parses the header; no pixel data is decoded here.
    with Image.open(image) as im:
        width, height = im.size
        orientation = im.getexif().get(0x0112, 1)
        if orientation in (5, 6, 7, 8):
            width, height = height, width
        return {"width": width, "height": height, "format": im.format}
