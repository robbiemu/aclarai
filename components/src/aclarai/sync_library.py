"""Verified input groups and consolidated updates for an approved Hindsight view."""

from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from aclarai_contracts import Evidence, Knowledge, Page, Ref, from_dict
from aclarai_obsidian import (
    Conflict,
    atomic_file,
    basename,
    canonical,
    digest,
    render_updates,
)

from . import drafts
from .handoff import Handoff, load
from .incremental import DRAFT_RENDERER, IncrementalWorkspace, checked_handoff
from .profile import component
from .publication import _links
from .workflow import (
    PROCESSING,
    Batch,
    Held,
    Workspace,
    WorkspaceCycle,
    fingerprint,
)

if TYPE_CHECKING:
    from .sync import Session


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


def _assemble(space, selected, records=()) -> tuple[dict[str, bytes], dict[str, int]]:
    """Join only current, verified groups, checking links before and after."""
    groups = []
    evidence: dict[Ref, Evidence] = {e.ref: e for e in records}
    for payload, group in selected:
        if isinstance(payload, Page):
            if group != (payload,):
                raise Held("stock Page changed")
            refs = set(payload.citations)
        else:
            evidence.update((e.ref, e) for e in payload)
            refs = {e.ref for e in payload}
        names = {basename(space.scope, p) + ".md" for p in group}
        for page in space.link_pages(group):
            if not page.citations or not set(page.citations) <= refs:
                raise Held("unverified group citation")
            _links(page, names)
        groups.append(group)
    pages: tuple[Page, ...] = ()
    if groups:
        library = space.cache.combine(
            space.reason, space.scope, tuple(evidence.values()), tuple(groups)
        )
        pages = space.link_pages(library)
        names = {basename(space.scope, p) + ".md" for p in pages}
        for page in pages:
            if not page.citations or not evidence.keys() >= set(page.citations):
                raise Held("unverified library citation")
            _links(page, names)
    return render_updates(space.scope, pages), dict(Counter(p.kind for p in pages))


class ReaderUpdates(WorkspaceCycle[Knowledge]):
    """A full current view, independent of historical scratch and delivery state."""

    def __init__(self, session: Session):
        self.session = session
        self.scope = session.profile.scope
        self.stop = session.stop
        self.reason = component("reasoning", "synthesize", "consolidate_references")
        self.cache = GroupCache(session.root)
        self.keys: dict[str, str] = {}
        self.readings: dict[str, str] = {}

    @staticmethod
    def _version(inv) -> str:
        # Include native display titles here, as the view renders them anew.
        return fingerprint([inv.scope, inv.evidence, inv.pages, inv.holds])

    def start(self):
        self.session.check()

    def save(self):
        # The immutable group and its pin are synced together by _deliver.
        pass

    def _prepare(self, run: Batch, _provider):
        if run.inventory.holds:
            raise Held("reader inventory contains holds")
        self.readings = self.session.readings(run.inventory)
        self.keys = {
            k: self.cache.key(k, payload, self.readings.get(k))
            for k, payload in run.tasks.items()
        }
        run.queue = [k for k, key in self.keys.items() if key not in self.cache.pins]

    def _expired(self, run: Batch) -> bool:
        seconds: int = self.session.args.seconds
        return time.monotonic() - run.started >= seconds

    def _ready(self, _run, _key) -> bool:
        return True

    @staticmethod
    def _verified(provider, refs) -> bool:
        return Workspace._verified(provider, refs)

    def _stale(self):
        raise Held("changed evidence")

    def _hold(self, _key, exc):
        if isinstance(exc, Conflict):
            raise exc
        raise Held("unable to verify a reference group") from exc

    def _deliver(self, _run, _provider, key, payload, _expected):
        pages = self.references(key, payload, resolve_links=False)
        if key in self.readings:
            assisted = self.references(
                key, payload, model=lambda _: self.readings[key], resolve_links=False
            )
            if tuple((p.id, p.kind, p.citations, p.tags) for p in pages) != tuple(
                (p.id, p.kind, p.citations, p.tags) for p in assisted
            ):
                raise Held("reading changed provenance")
            pages = assisted
        self.cache.save(self.keys[key], pages)

    def _finish(self, run, provider) -> dict[str, object]:
        self.session.check()
        remaining = len(run.queue) - run.done
        summary = {
            "processed": run.done,
            "pending": remaining,
            "groups": len(run.tasks),
            "assisted_groups": len(self.readings),
        }
        if remaining:
            return self.session.catching_up(summary)

        def verify():
            self.session.check()
            if self._version(self._stable(provider)) != run.version:
                raise Held("inventory changed before refresh")
            refs = tuple(e.ref for e in run.inventory.evidence)
            if refs and not self._verified(provider, refs):
                raise Held("unverified evidence")
            if self.readings != self.session.readings(run.inventory):
                raise Held("reviewed readings changed")
            self.session.check()

        selected = [
            (payload, self.cache.read(self.keys[k])) for k, payload in run.tasks.items()
        ]
        pages, kinds = _assemble(self, selected, run.inventory.evidence)
        return self.session.finish(run.version, pages, kinds, summary, verify)

    def _retry(self, err):
        raise err


class ScreenedUpdates(IncrementalWorkspace):
    """A rolling view of cleared revisions, never a replay of a frozen campaign."""

    def __init__(self, session: Session, profile: Handoff):
        super().__init__(profile, "drafts", session.args.seconds)
        self.session = session
        self.cache = GroupCache(session.root)

    def _uncached_drafts(self, run) -> list[str]:
        return [
            key
            for key, row in self._active().items()
            if row["state"] == "staged"
            and self.cache.key(key, run.tasks[key]) not in self.cache.pins
        ]

    def _prepare(self, run, provider):
        super()._prepare(run, provider)
        # Older and independently staged drafts need a rendering for the
        # combined view. Budget that work exactly like new source groups.
        run.queue.extend(sorted(self._uncached_drafts(run)))

    def _deliver(self, run, provider, key, payload, expected):
        if self._row(key)["state"] == "staged":
            self._group(key, payload)
        else:
            super()._deliver(run, provider, key, payload, expected)

    def _hold(self, key, exc):
        if self._row(key)["state"] == "staged":
            # A failed cache rebuild cannot invalidate a verified draft.
            raise exc
        super()._hold(key, exc)

    def _group(self, key, payload) -> tuple[Page, ...]:
        cache_key = self.cache.key(key, payload)
        if cache_key not in self.cache.pins:
            pages = super().references(key, payload, resolve_links=False)
            self.cache.save(cache_key, pages)
        return self.cache.read(cache_key)

    def references(
        self, key, payload, *, model=None, resolve_links=True
    ) -> tuple[Page, ...]:
        if model is not None or not resolve_links:
            raise Held("unsupported screened rendering")
        return self.link_pages(self._group(key, payload))

    def _checked_groups(self, run):
        for key, row in sorted(self._active().items()):
            if row["state"] != "staged":
                continue
            payload = run.tasks[key]
            pages = self.cache.read(self.cache.key(key, payload))
            receipt = drafts.inspect(self.state, key, row["rev"], row["receipt"])
            if "renderer" not in row:
                # The original handoff pinned a different Markdown rendering.
                # Keep it immutable and preview fresh pages from verified facts.
                drafts.verify_legacy(self.state, key, row["rev"], receipt, payload)
            elif row["renderer"] == DRAFT_RENDERER:
                content = drafts._markdown(self.scope, self.link_pages(pages))
                expected = {
                    n: [kind, digest(text)] for n, (kind, text) in content.items()
                }
                if receipt["files"] != expected:
                    raise Held("draft no longer matches its evidence")
            else:
                raise Held("unsupported draft renderer")
            yield payload, pages

    def _finish(self, run, provider) -> dict[str, object]:
        status = super()._finish(run, provider)
        summary = {
            k: status[k]
            for k in (
                "processed",
                "pending",
                "held",
                "missing",
                "frozen",
                "blocked",
                "deferred",
                "historical_review",
                "excluded",
                "staged",
            )
        }
        summary.update(groups=status["staged"], assisted_groups=0)
        summary["pending"] += len(self._uncached_drafts(run))
        if summary["pending"]:
            return self.session.catching_up(summary)

        def verify():
            self.session.check()
            if self._version(self._stable(provider)) != run.version:
                raise Held("screened selection changed before refresh")
            provider.verify_selection(self.data["coverage"])
            if checked_handoff(self.p.path, self.state).identity != self.p.identity:
                raise Held("screened profile changed")
            for key, row in self._active().items():
                if row["state"] == "staged":
                    drafts.inspect(self.state, key, row["rev"], row["receipt"])
                    if not self._verified(
                        provider, tuple(e.ref for e in run.tasks[key])
                    ):
                        raise Held("expired draft citations")
            self.session.check()

        pages, kinds = _assemble(self, self._checked_groups(run))
        return self.session.finish(run.version, pages, kinds, summary, verify)

    def _retry(self, err):
        status = super()._retry(err)
        if isinstance(err, Conflict):
            raise err
        raise Held(status["reason"]) from err
