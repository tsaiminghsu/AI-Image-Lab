"""The only database: recently opened folders and the last image selected in each.

Captions never go in here - they live in the TXT next to each image.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS recent_folders ("
                " path TEXT PRIMARY KEY, opened_at REAL NOT NULL, last_rel TEXT)"
            )

    @contextmanager
    def _connect(self):
        # sqlite3's own context manager commits but never closes; close so Windows can delete the file.
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                yield db
        finally:
            db.close()

    def touch(self, folder: str) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO recent_folders(path, opened_at) VALUES(?, ?)"
                " ON CONFLICT(path) DO UPDATE SET opened_at = excluded.opened_at",
                (folder, time.time()),
            )

    def set_last(self, folder: str, rel: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE recent_folders SET last_rel = ? WHERE path = ?", (rel, folder))

    def last(self, folder: str) -> str | None:
        with self._connect() as db:
            row = db.execute("SELECT last_rel FROM recent_folders WHERE path = ?", (folder,)).fetchone()
        return row[0] if row else None

    def recent(self, limit: int = 10) -> list[str]:
        with self._connect() as db:
            rows = db.execute("SELECT path FROM recent_folders ORDER BY opened_at DESC LIMIT ?", (limit,)).fetchall()
        return [r[0] for r in rows]
