"""Durable, single-consumer receipts for an approved sync workspace."""

from __future__ import annotations

import os
import sqlite3
import stat
import threading
from contextlib import closing, contextmanager
from pathlib import Path

from . import drafts
from .incremental import exclusive
from .workflow import Held


class Inbox:
    """Serialise short transactions only. Never hold this lock during a scan."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self.lock = threading.Lock()
        self.wake = threading.Event()
        db.execute("PRAGMA synchronous = FULL")
        db.execute("PRAGMA trusted_schema = OFF")
        db.execute(
            "CREATE TABLE IF NOT EXISTS receipts ("
            "seq INTEGER PRIMARY KEY, digest BLOB UNIQUE NOT NULL, "
            "pending INTEGER NOT NULL DEFAULT 1)"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS waiting ON receipts(seq) WHERE pending = 1"
        )

    def accept(self, receipt: str) -> bool:
        # The transaction commits before the HTTP response, including while
        # another batch is being published. A redelivery cannot rearm a row.
        with self.lock:
            with self.db:
                result = self.db.execute(
                    "INSERT INTO receipts(digest) VALUES (?) "
                    "ON CONFLICT(digest) DO NOTHING",
                    (bytes.fromhex(receipt),),
                )
            if result.rowcount:
                self.wake.set()
                return True
            return False

    def snapshot(self) -> tuple[int, int]:
        with self.lock:
            self.wake.clear()
            through, count = self.db.execute(
                "SELECT coalesce(max(seq), 0), count(*) FROM receipts WHERE pending = 1"
            ).fetchone()
            return through, count

    def complete(self, through: int) -> None:
        # A receipt accepted after snapshot() always has a higher sequence.
        with self.lock, self.db:
            self.db.execute(
                "UPDATE receipts SET pending = 0 WHERE pending = 1 AND seq <= ?",
                (through,),
            )


def _database(folder: Path, *, create=False) -> Path:
    drafts.directory(folder, create=create)
    path = folder / "receipts.sqlite3"
    flags = os.O_RDWR | os.O_CREAT if create else os.O_RDONLY
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
        ):
            raise Held("unsafe event receipts")
    finally:
        os.close(fd)
    return path


def counts(root: Path) -> dict[str, int]:
    """Read local totals only, without creating a database or acknowledging work."""
    folder = root / "events"
    if not os.path.lexists(folder):
        return {}
    path = _database(folder)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema = OFF")
        received, pending = db.execute(
            "SELECT count(*), coalesce(sum(pending), 0) FROM receipts"
        ).fetchone()
        return {"events_received": received, "events_pending": pending}


@contextmanager
def inbox(root: Path):
    """One event worker per workspace, independent of the short sync lock."""
    folder = root / "events"
    drafts.directory(folder, create=True)
    with exclusive(folder):
        path = _database(folder, create=True)
        with closing(sqlite3.connect(path, check_same_thread=False)) as db:
            yield Inbox(db)
