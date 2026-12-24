"""Reusable private group receipts shared by incremental drafts and sync."""

import os
from pathlib import Path

from aclarai_contracts import Page, from_dict
from aclarai_obsidian import atomic_file, canonical

from . import drafts
from .handoff import load
from .workflow import PROCESSING, Held, fingerprint

COMBINED_VERSION = "combined-v5"


def _sectioned(pages: tuple[Page, ...]) -> bool:
    if tuple(p.kind for p in pages) != ("synthesis", "topic", "subject"):
        return False
    source, topic, subject = pages
    return topic.body == (
        f"Check the [[generated:{source.id}|source readings]] for conflicting results "
        f"and differences in conditions. See [[generated:{subject.id}|{subject.title}]]."
    )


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

    def key(self, key, payload, reading=None, *, for_view=False) -> str:
        original = fingerprint(["groups-v1", PROCESSING, key, payload, reading])
        current = fingerprint(["full-source-v2", original])
        if original not in self.pins:
            return current
        # Only the early 0.6.2 preview joined partial pages. Preserve the
        # original pin for checking its immutable screened draft. Give just
        # this rendering a separate slot in the ordinary bounded work queue.
        if (
            for_view
            and not isinstance(payload, Page)
            and len(payload) > 1
            and (current in self.pins or _sectioned(self.read(original)))
        ):
            return current
        return original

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

    def combine(
        self, reason, scope, evidence, groups, *, correction_scopes=None
    ) -> tuple[Page, ...]:
        """Reuse the last higher tiers only for byte-equivalent verified inputs."""
        key = fingerprint([COMBINED_VERSION, PROCESSING, scope, evidence, groups])
        if correction_scopes:
            key = fingerprint(["joined-corrections-v1", key, correction_scopes])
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
        options = {"correction_scopes": correction_scopes} if correction_scopes else {}
        pages: tuple[Page, ...] = reason.consolidate_references(
            evidence, groups, **options
        )
        content = canonical(
            {"key": key, "pages": pages, "checksum": fingerprint([key, pages])}
        )
        # Keep one replaceable snapshot. Large views still work without this
        # optimization. Every pass checks the groups, links and live evidence.
        if len(content.encode()) <= limit:
            atomic_file(self.root.parent, path, content, old)
        return pages
