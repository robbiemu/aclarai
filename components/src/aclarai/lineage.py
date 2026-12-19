"""Private immutable storage for optional evidence history capabilities."""

import json
import os
import re
import tempfile
from functools import cached_property
from pathlib import Path

from aclarai_contracts import Continuity, Scope
from aclarai_obsidian import canonical

from .profile import component


class JournalStore:
    """The progress checkpoint is the only root of the committed object chains."""

    def __init__(self, scope: Scope, state: Path) -> None:
        self.scope = scope
        self.state = state
        self.directory = state / "lineage-v1"

    @cached_property
    def plugin(self) -> Continuity | None:
        factory = getattr(component(self.scope.provider), "EvidenceJournal", None)
        return factory(self.scope, self.read, self.write) if factory else None

    def _path(self, key: str, *, create: bool = False) -> Path:
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("invalid lineage key")
        if create:
            self.directory.mkdir(mode=0o700, exist_ok=True)
        info = self.directory.lstat()
        if (
            self.directory.is_symlink()
            or not self.directory.is_dir()
            or info.st_mode & 0o077
            or info.st_uid != os.getuid()
        ):
            raise ValueError("unsafe lineage directory")
        path = self.directory / (key + ".json")
        if path.is_symlink():
            raise ValueError("unsafe lineage file")
        if path.exists():
            stat = path.stat()
            if (
                not path.is_file()
                or stat.st_nlink != 1
                or stat.st_mode & 0o077
                or stat.st_uid != os.getuid()
            ):
                raise ValueError("unsafe lineage file")
        return path

    def read(self, key: str) -> dict[str, object]:
        record: dict[str, object] = json.loads(self._path(key).read_bytes())
        return record

    def write(self, key: str, record: dict[str, object]) -> None:
        path = self._path(key, create=True)
        data = canonical(record).encode()
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError("lineage object content conflict")
            return
        # The workspace lock serializes writers. A crash must not leave two
        # links to the object, which would make the retry fail the safety check.
        with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as stream:
            staged = self.directory / stream.name
            try:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(staged, path)
            finally:
                staged.unlink(missing_ok=True)
        fd = os.open(self.directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
