"""Verified input groups and consolidated updates for an approved Hindsight view."""

from __future__ import annotations

import time
from collections import Counter
from typing import TYPE_CHECKING

from aclarai_contracts import Evidence, Knowledge, Page, Ref
from aclarai_obsidian import (
    Conflict,
    basename,
    digest,
    render_updates,
)
from aclarai_reasoning import correction_support

from . import drafts
from .batches import Readings, Rotation, assisted_pages
from .group_cache import GroupCache
from .handoff import Handoff
from .incremental import DRAFT_RENDERER, IncrementalWorkspace, checked_handoff
from .profile import component
from .publication import _links
from .workflow import (
    Batch,
    Held,
    Workspace,
    WorkspaceCycle,
    fingerprint,
)

if TYPE_CHECKING:
    from .sync import Session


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
            space.reason,
            space.scope,
            tuple(evidence.values()),
            tuple(groups),
            correction_scopes=space.correction_scopes,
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
        self.readings: Readings = {}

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
            k: self.cache.key(k, payload, self.readings.get(k), for_view=True)
            for k, payload in run.tasks.items()
        }
        run.queue = [k for k, key in self.keys.items() if key not in self.cache.pins]

    def _rotation(self, run) -> Rotation:
        return Rotation(
            self.session.state,
            run,
            override=getattr(self.session.args, "facts_per_batch", None),
            interrupt=getattr(self.session.args, "incoming", None),
        )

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
        pages = _run.rotation.finished or self.references(
            key, payload, resolve_links=False
        )
        if key in self.readings:
            assisted = assisted_pages(self, key, payload, pages, self.readings[key])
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
            "staged": len(run.tasks) - remaining,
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
        self.facts_per_batch = getattr(session.args, "facts_per_batch", None)
        self.interrupt = getattr(session.args, "incoming", None)
        self.session = session
        self.cache = GroupCache(session.root)
        self.draft_cache = self.cache
        self.views: dict[str, str] = {}

    def _uncached_drafts(self, run) -> list[str]:
        missing = []
        for key, row in self._active().items():
            if row["state"] != "staged":
                continue
            if key not in self.views:
                self.views[key] = self.cache.key(key, run.tasks[key], for_view=True)
            if self.views[key] not in self.cache.pins:
                missing.append(key)
        return missing

    def _prepare(self, run, provider):
        super()._prepare(run, provider)
        # Older and independently staged drafts need a rendering for the
        # combined view. Budget that work exactly like new source groups.
        self.views.clear()
        run.queue.extend(sorted(self._uncached_drafts(run)))

    def _rotation(self, run) -> Rotation:
        rotation = super()._rotation(run)
        assert rotation is not None
        for key in rotation.skip.copy():
            # A sectioned preview already has its draft. Budget the corrected
            # view in turns, without changing the original draft or receipt.
            if key in self.views and self.views[key] != self.cache.key(
                key, run.tasks[key]
            ):
                rotation.skip.remove(key)
        return rotation

    def _deliver(self, run, provider, key, payload, expected):
        row = self._row(key)
        if row["state"] == "staged":
            # Rebuild a pre-0.6.2 receipt exactly, regardless of current sizing.
            pages = run.rotation.finished or self.references(
                key, payload, resolve_links=False
            )
            # A standalone draft may predate this sync cache. Pin only a
            # rendering that matches its verified private receipt. Consolidation
            # refreshes any historical conflict for the public view.
            original = self.cache.key(key, payload)
            if row.get("renderer") == DRAFT_RENDERER and self.views[key] == original:
                receipt = drafts.inspect(self.state, key, row["rev"], row["receipt"])
                if not self._matches_draft(pages, receipt):
                    # Standalone drafts from the first 0.6.3 candidate used
                    # physical correction scopes. Accept only an exact receipt
                    # match. Consolidation reinterprets the verified group.
                    if any(e.ref.source_id in self.correction_scopes for e in payload):
                        prior = self.reason.synthesize(payload, group_id=key)
                    else:
                        prior = self.reason.prior_omission_checkpoint(
                            payload, group_id=key
                        )
                    if not prior or not self._matches_draft(prior, receipt):
                        raise Held("draft no longer matches its evidence")
                    pages = prior
            self.cache.save(self.views[key], pages)
        else:
            super()._deliver(run, provider, key, payload, expected)

    def _hold(self, key, exc):
        if self._row(key)["state"] == "staged":
            # A failed cache rebuild cannot invalidate a verified draft.
            raise exc
        super()._hold(key, exc)

    def _matches_draft(self, pages, receipt) -> bool:
        content = drafts._markdown(self.scope, self.link_pages(pages))
        expected = {n: [kind, digest(text)] for n, (kind, text) in content.items()}
        return bool(receipt["files"] == expected)

    def _checked_groups(self, run):
        for key, row in sorted(self._active().items()):
            if row["state"] != "staged":
                continue
            payload = run.tasks[key]
            original = self.cache.key(key, payload)
            pages = self.cache.read(original)
            receipt = drafts.inspect(self.state, key, row["rev"], row["receipt"])
            if "renderer" not in row:
                # The original handoff pinned a different Markdown rendering.
                # Keep it immutable and preview fresh pages from verified facts.
                drafts.verify_legacy(self.state, key, row["rev"], receipt, payload)
            elif row["renderer"] == DRAFT_RENDERER:
                if not self._matches_draft(pages, receipt):
                    raise Held("draft no longer matches its evidence")
            else:
                raise Held("unsupported draft renderer")
            if self.views[key] != original:
                pages = self.cache.read(self.views[key])
            yield payload, pages

    def _frozen_corrections(self, run) -> tuple[Evidence, ...]:
        """Give staged observations just the relevant frozen correction support."""
        active = self._active()
        parents = {
            parent
            for row in active.values()
            if row["state"] == "staged"
            for parent in row["parents"]
            if active[parent]["state"] == "frozen"
        }
        if not parents:
            return ()
        cited = {
            e.ref
            for key, row in active.items()
            if row["state"] == "staged" and parents.intersection(row["parents"])
            for e in run.tasks[key]
        }
        # Inspect complete parents, then keep only the corrections for the
        # original facts a staged observation actually cites.
        support = {
            fact.ref: fact
            for parent in sorted(parents)
            for ref, fact in correction_support(
                run.tasks[parent], correction_scopes=self.correction_scopes
            ).items()
            if ref in cited
        }
        return tuple(support.values())

    def _finish(self, run, provider) -> dict[str, object]:
        if run.rotation.interrupted:
            # Re-scan immediately. Pending intents are private until rechecked.
            return self.session.catching_up(
                {
                    "processed": run.done,
                    "pending": len(run.queue) - run.done,
                    "staged": self.status()["staged"],
                }
            )
        status = super()._finish(run, provider)
        summary = {
            k: status[k]
            for k in (
                "processed",
                "pending",
                "held",
                "output_too_large",
                "output_limit_bytes",
                "largest_rejected_bytes",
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

        support = self._frozen_corrections(run)
        extra_refs = tuple(e.ref for e in support)

        def verify():
            self.session.check()
            if self._version(self._stable(provider)) != run.version:
                raise Held("screened selection changed before refresh")
            provider.verify_selection(self.data["coverage"])
            if checked_handoff(self.p.path, self.state).identity != self.p.identity:
                raise Held("screened profile changed")
            if extra_refs and not self._verified(provider, extra_refs):
                raise Held("expired correction citations")
            for key, row in self._active().items():
                if row["state"] == "staged":
                    drafts.inspect(self.state, key, row["rev"], row["receipt"])
                    if not self._verified(
                        provider, tuple(e.ref for e in run.tasks[key])
                    ):
                        raise Held("expired draft citations")
            self.session.check()

        pages, kinds = _assemble(self, self._checked_groups(run), support)
        return self.session.finish(run.version, pages, kinds, summary, verify)

    def _retry(self, err):
        status = super()._retry(err)
        if isinstance(err, Conflict):
            raise err
        raise Held(status["reason"]) from err
