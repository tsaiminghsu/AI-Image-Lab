"""One loaded image folder: scanning, caption read/write and export.

Safety rules this module enforces (the frontend cannot bypass them, it only ever sends `rel`):
- Images are only ever opened for reading. Nothing here writes to an image path.
- A caption path is always derived from a scanned image (same stem, `.txt`); a `rel` that was not
  produced by the scan is rejected, so `..` or absolute paths never reach the filesystem.
- Writes are atomic (temp file in the same folder + os.replace) and the previous TXT is copied
  to the backup folder first.
- Every write carries the etag the client last saw; a file changed on disk in between is a
  conflict, not a silent overwrite.
- Two images that would share one TXT (a.png + a.jpg) are flagged and cannot be saved or exported.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .caption_ops import normalize

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
NO_CAPTION_ETAG = "none"


class DatasetError(Exception):
    """Base class; `code` is machine-readable, the message is user-facing zh-TW."""

    code = "error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class NotFound(DatasetError):
    code = "not_found"


class Blocked(DatasetError):
    code = "blocked"


class Conflict(DatasetError):
    code = "conflict"

    def __init__(self, message: str, current_text: str | None, current_etag: str):
        super().__init__(message)
        self.current_text = current_text
        self.current_etag = current_etag


def caption_etag(data: bytes | None) -> str:
    return NO_CAPTION_ETAG if data is None else hashlib.sha256(data).hexdigest()


def _natural_key(rel: str) -> list:
    return [int(p) if p.isdigit() else p.casefold() for p in re.split(r"(\d+)", rel)]


@dataclass
class Entry:
    rel: str
    image: Path
    caption_path: Path
    size: int
    status: str = "uncaptioned"  # captioned | uncaptioned | read_error | conflict
    caption: str | None = None
    etag: str = NO_CAPTION_ETAG
    error: str | None = None

    def to_dict(self) -> dict:
        text = self.caption or ""
        return {
            "rel": self.rel,
            "name": self.image.name,
            "dir": str(Path(self.rel).parent.as_posix()) if "/" in self.rel else "",
            "size": self.size,
            "status": self.status,
            "caption": text,
            "etag": self.etag,
            "error": self.error,
            # kohya's sd-scripts reads only the first line of a caption file.
            "multiline": "\n" in text.strip(),
        }


def read_caption_file(path: Path) -> tuple[str | None, str, str | None]:
    """Returns (text, etag, error). text is None when the file does not exist."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None, NO_CAPTION_ETAG, None
    except OSError as exc:
        return None, NO_CAPTION_ETAG, f"無法讀取 TXT：{exc}"
    try:
        return data.decode("utf-8-sig"), caption_etag(data), None
    except UnicodeDecodeError:
        return None, caption_etag(data), "TXT 不是 UTF-8 編碼，為避免寫壞內容，這張不能在此修改"


def atomic_write_text(path: Path, text: str) -> bytes:
    data = text.encode("utf-8")
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return data


class Dataset:
    def __init__(self, root: Path, backup_dir: Path):
        self.root = root.resolve()
        self.backup_dir = backup_dir / hashlib.sha1(str(self.root).casefold().encode()).hexdigest()[:12]
        self.entries: dict[str, Entry] = {}
        self.lock = threading.RLock()

    # ---- scanning ----------------------------------------------------------------------------

    def scan(self) -> None:
        if not self.root.is_dir():
            raise NotFound(f"資料夾不存在：{self.root}")
        found: list[Entry] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "__pycache__")
            for name in filenames:
                p = Path(dirpath) / name
                if p.suffix.lower() not in IMAGE_EXTS or name.startswith("."):
                    continue
                try:
                    size = p.stat().st_size
                except OSError:
                    continue
                rel = p.relative_to(self.root).as_posix()
                found.append(Entry(rel=rel, image=p, caption_path=p.with_suffix(".txt"), size=size))
        found.sort(key=lambda e: _natural_key(e.rel))

        # NTFS is case-insensitive, so A.png and a.jpg also share one a.txt.
        groups: dict[str, list[Entry]] = {}
        for e in found:
            groups.setdefault(str(e.caption_path).casefold(), []).append(e)

        with self.lock:
            self.entries = {}
            for e in found:
                self._refresh(e)
                siblings = groups[str(e.caption_path).casefold()]
                if len(siblings) > 1:
                    others = "、".join(s.image.name for s in siblings if s is not e)
                    e.status = "conflict"
                    e.error = f"與 {others} 共用同一個 TXT，請先改檔名"
                self.entries[e.rel] = e

    def _refresh(self, e: Entry) -> None:
        text, etag, error = read_caption_file(e.caption_path)
        e.caption, e.etag, e.error = text, etag, error
        if error:
            e.status = "read_error"
        else:
            e.status = "captioned" if text and text.strip() else "uncaptioned"

    def get(self, rel: str) -> Entry:
        e = self.entries.get(rel)
        if e is None:
            raise NotFound(f"找不到圖片：{rel}（資料夾可能已變更，請重新載入）")
        # Defence in depth: scanned paths are always inside root, but check anyway.
        if not e.image.resolve().is_relative_to(self.root):
            raise NotFound(f"路徑不在資料夾內：{rel}")
        return e

    def reload(self, rel: str) -> Entry:
        with self.lock:
            e = self.get(rel)
            if e.status != "conflict":
                self._refresh(e)
            return e

    def counts(self) -> dict:
        statuses = [e.status for e in self.entries.values()]
        return {
            "total": len(statuses),
            "captioned": statuses.count("captioned"),
            "uncaptioned": statuses.count("uncaptioned"),
            # read_error + conflict: neither labelled nor fixable in this tool until renamed/re-encoded.
            "problem": statuses.count("read_error") + statuses.count("conflict"),
        }

    # ---- writing -----------------------------------------------------------------------------

    def _check_writable(self, e: Entry) -> None:
        if e.status == "conflict":
            raise Blocked(f"{e.image.name}：{e.error}")

    def save_caption(self, rel: str, text: str, expected_etag: str, force: bool = False) -> Entry:
        text = text.strip()
        with self.lock:
            e = self.get(rel)
            self._check_writable(e)
            current_text, current_etag, error = read_caption_file(e.caption_path)
            if error:
                e.status, e.error = "read_error", error
                raise Blocked(f"{e.image.name}：{error}")
            if current_etag != expected_etag and not force:
                raise Conflict(
                    f"{e.caption_path.name} 在載入後被其他程式修改過",
                    current_text=current_text,
                    current_etag=current_etag,
                )
            if current_text is not None and current_text.strip() == text:
                self._refresh(e)
                return e  # nothing to write
            if current_text is None and not text:
                return e  # don't create an empty TXT for an image that never had one
            if current_text is not None:
                self._backup(e)
            atomic_write_text(e.caption_path, text)
            self._refresh(e)
            return e

    def _backup(self, e: Entry) -> None:
        dest = self.backup_dir / f"{e.rel}.{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(e.caption_path, dest)

    # ---- export ------------------------------------------------------------------------------

    def export(self, target: Path, only_captioned: bool = True) -> dict:
        target = target.resolve()
        if target == self.root or target.is_relative_to(self.root):
            raise Blocked("匯出資料夾不能是來源資料夾或它底下的資料夾")
        if self.root.is_relative_to(target):
            raise Blocked("匯出資料夾不能是來源資料夾的上層資料夾")
        if target.exists():
            if not target.is_dir():
                raise Blocked(f"匯出目標已存在而且不是資料夾：{target}")
            if any(target.iterdir()):
                raise Blocked(f"匯出資料夾必須是空的或還不存在：{target}")

        exported: list[str] = []
        skipped: list[dict] = []
        flattened: list[str] = []
        with self.lock:
            target.mkdir(parents=True, exist_ok=True)
            for e in self.entries.values():
                if e.status == "conflict":
                    skipped.append({"rel": e.rel, "reason": e.error})
                    continue
                text, _etag, error = read_caption_file(e.caption_path)
                if error:
                    skipped.append({"rel": e.rel, "reason": error})
                    continue
                has_caption = bool(text and text.strip())
                if only_captioned and not has_caption:
                    skipped.append({"rel": e.rel, "reason": "未標註"})
                    continue
                dest = target / e.rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(e.image, dest)  # streamed copy; the source is only read
                if has_caption:
                    caption = text.strip()
                    if "\n" in caption:
                        # sd-scripts reads only the first line; join the lines rather than lose them.
                        caption = normalize(caption.replace("\r", "").replace("\n", ","))
                        flattened.append(e.rel)
                    # Re-encoded without a BOM: sd-scripts opens captions as plain utf-8, so a BOM
                    # would end up glued to the first tag.
                    dest.with_suffix(".txt").write_bytes(caption.encode("utf-8"))
                exported.append(e.rel)
        return {"target": str(target), "exported": len(exported), "skipped": skipped, "flattened": flattened}
