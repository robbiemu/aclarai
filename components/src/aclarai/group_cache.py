"""Reusable private group receipts shared by incremental drafts and sync."""

import os
from pathlib import Path

from aclarai_contracts import Page, from_dict
from aclarai_obsidian import atomic_file, canonical

from . import drafts
from .handoff import load
from .workflow import PROCESSING, Held, fingerprint


class GroupCache:
    """Keep raw, unresolved groups private. Never use a vault file as an input."""

    def __init__(self, root: Path):
        self.root = root / "groups"
        drafts.directory(self.root, create=True)
        self.path = root / "groups.json"
        self.raw = None
        self.pins: dict[str, str] = {}
        if os.path.lexists(self.path):
            data = load(self.path, 64 * 1024**2)
            self.pins = data["pins"]
            if data["checksum"] != fingerprint(self.pins):
                raise Held("changed group receipts")
            self.raw = canonical(data)

    @staticmethod
    def key(key, payload, reading=None) -> str:
        return fingerprint(["groups-v1", PROCESSING, key, payload, reading])

    def read(self, key: str) -> tuple[Page, ...]:
        path = self.root / (key + ".json")
        data = load(path, 64 * 1024**2)
        pages = from_dict(tuple[Page, ...], data)
        if not pages or fingerprint([key, pages]) != self.pins[key]:
            raise Held("changed reference group")
        return pages

    def save(self, key: str, pages: tuple[Page, ...]):
        content = canonical(pages)
        path = self.root / (key + ".json")
        if len(content.encode()) > 64 * 1024**2:
            raise Held("reference group exceeds storage limit")
        if os.path.lexists(path):
            # A crash between the two writes can leave an unpinned group.
            # Only independent regeneration of its exact bytes may adopt it.
            if drafts.private_file(path, 64 * 1024**2).decode() != content:
                raise Held("conflicting reference group")
        else:
            atomic_file(self.root, path, content, None)
        self.pins[key] = fingerprint([key, pages])
        new = canonical({"pins": self.pins, "checksum": fingerprint(self.pins)})
        if len(new.encode()) > 64 * 1024**2:
            raise Held("reference receipts exceed storage limit")
        atomic_file(self.path.parent, self.path, new, self.raw)
        self.raw = new

    def combine(self, reason, scope, evidence, groups) -> tuple[Page, ...]:
        """Reuse the last higher tiers only for byte-equivalent verified inputs."""
        key = fingerprint(["combined-v1", PROCESSING, scope, evidence, groups])
        path = self.root.parent / "combined.json"
        limit = 64 * 1024**2
        old = None
        if os.path.lexists(path):
            record = load(path, limit)
            if record["checksum"] != fingerprint([record["key"], record["pages"]]):
                raise Held("changed combined references")
            if record["key"] == key:
                cached: tuple[Page, ...] = from_dict(tuple[Page, ...], record["pages"])
                return cached
            old = canonical(record)
        pages: tuple[Page, ...] = reason.consolidate_references(evidence, groups)
        content = canonical(
            {"key": key, "pages": pages, "checksum": fingerprint([key, pages])}
        )
        # Keep one replaceable snapshot. Large views still work without this
        # optimization. Every pass checks the groups, links and live evidence.
        if len(content.encode()) <= limit:
            atomic_file(self.root.parent, path, content, old)
        return pages
