"""Round-robin local synthesis, with one private, replaceable resume checkpoint."""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any

import aclarai_reasoning as reasoning
from aclarai_contracts import Evidence, Page, from_dict, to_dict
from aclarai_obsidian import atomic_file, canonical

from . import drafts
from .handoff import load
from .sizing import Sizing
from .workflow import PROCESSING, Held, fingerprint

LIMIT = 64 * 1024**2
Readings = dict[str, str | tuple[tuple[int, str], ...]]


def ordered(rows) -> tuple[Evidence, ...]:
    return tuple(sorted(rows, key=lambda e: (e.ref.source_id, e.ref.unit_id)))


def assisted_pages(space, key, payload, local, reading) -> tuple[Page, ...]:
    """Keep the full source graph and attach only complete, reviewed readings."""
    if isinstance(reading, str):
        pages: tuple[Page, ...] = space.references(
            key, payload, model=lambda _: reading, resolve_links=False
        )
        return pages
    rows = ordered(payload)
    source = next(p for p in local if p.kind == "synthesis")
    if source.citations != tuple(e.ref for e in rows) or reasoning.requires_correction(
        rows
    ):
        raise Held("inconsistent reviewed source")
    offset = 0
    blocks = [source.body]
    for count, result in reading:
        end = offset + count
        if count <= 0 or end > len(rows):
            raise Held("invalid reading coverage")
        # Replaying the adapter validates the response and ordinal citations.
        pages = space.references(
            key,
            rows[offset:end],
            model=lambda _, value=result: value,
            resolve_links=False,
        )
        part = next(p for p in pages if p.kind == "synthesis")
        body, sep, _ = part.body.rpartition("\n\n")
        if not sep or "[[" in body or part.citations != source.citations[offset:end]:
            raise Held("invalid reviewed section")
        blocks.append(f"## Reviewed reading (citations {offset + 1}–{end})\n\n{body}")
        offset = end
    if offset != len(rows):
        raise Held("incomplete reading coverage")
    return tuple(
        replace(p, body="\n\n".join(blocks)) if p is source else p for p in local
    )


def local_chunk(
    key, rows: tuple[Evidence, ...], offset, target, *, screened: bool
) -> tuple[Evidence, ...]:
    chunk = rows[offset : offset + target]
    # Screened tag eligibility belongs to the fact, regardless of its
    # neighbours. Ordinary native records can carry large unused metadata.
    if screened and any(
        len(canonical(e.tags).encode()) > drafts.MAX_INPUT // 2 for e in chunk
    ):
        raise Held("oversized renderer tags")
    while len(canonical([key, chunk]).encode()) > drafts.MAX_INPUT:
        if len(chunk) == 1:
            if screened:
                raise Held("oversized renderer input")
            break
        chunk = chunk[: len(chunk) // 2]
    return chunk


def _checkpoint(path) -> tuple[dict[str, Any], str]:
    record = load(path, LIMIT)
    prior = record["data"]
    if (
        record["checksum"] != fingerprint(prior)
        or prior["schema"] != 1
        or len(set(prior["order"])) != len(prior["order"])
    ):
        raise Held("invalid batch checkpoint")
    return prior, canonical(record)


def _progress(parts) -> dict[str, int]:
    return {
        "unfinished": len(parts),
        "facts_checkpointed": sum(
            x["count"] for group in parts.values() for x in group
        ),
    }


def batch_status(state, override=None) -> dict[str, Any]:
    path = state / "batches.json"
    parts = _checkpoint(path)[0]["parts"] if os.path.lexists(path) else {}
    return {**Sizing(state, override=override).report(), **_progress(parts)}


class Rotation:
    """Private state contains unfinished revisions only. Work never grants eligibility."""

    def __init__(
        self,
        state: Path,
        run,
        *,
        override=None,
        interrupt=None,
        skip=(),
        versions=None,
        sizing=None,
        screened=False,
        recover=(),
        correction_scopes=None,
    ):
        self.path = state / "batches.json"
        self.sizing = sizing or Sizing(state, override=override)
        self.screened = screened
        self.correction_scopes = correction_scopes
        self.interrupt = interrupt
        self.interrupted = False
        self.raw = None
        prior: dict[str, Any] = {"order": [], "parts": {}, "last": None}
        if os.path.lexists(self.path):
            prior, self.raw = _checkpoint(self.path)
        self.revisions = {
            key: fingerprint(
                [
                    "parts-v3",
                    PROCESSING,
                    key,
                    versions[key] if versions else run.tasks[key],
                ]
            )
            for key in run.queue
        }
        active = {v: k for k, v in self.revisions.items()}
        self.parts = {
            rev: parts for rev, parts in prior["parts"].items() if rev in active
        }
        self.offsets = {
            rev: sum(part["count"] for part in group)
            for rev, group in self.parts.items()
        }
        self.recover = set(recover)
        self.skip = set(skip) | self.recover
        old = [rev for rev in prior["order"] if rev in active]
        known = set(old)
        new = [rev for rev in active if rev not in known]
        # Newly arrived documents get a turn before the just-serviced document
        # returns, behind anyone already waiting.
        if old and old[-1] == prior["last"] and old[-1] in self.parts:
            new.append(old.pop())
        self.waiting = deque(active[rev] for rev in old + new)
        self.last: str | None = None
        self.rows: dict[str, tuple] = {}
        self.turns = 0
        self.finished: tuple[Page, ...] | None = None
        if self.raw and len(self.parts) != len(prior["parts"]):
            self.save()

    def __iter__(self):
        while self.waiting:
            if (
                self.turns
                and self.interrupt
                and self.interrupt()
                and self.waiting[0] not in self.recover
            ):
                # Even a completed single-turn draft remains an intent until
                # the next verified scan. Preserve unserved work ahead of it.
                self.interrupted = True
                self.save()
                return
            self.finished = None
            yield self.waiting.popleft()

    def pause(self, key) -> None:
        # The loop fetched this key but did no work. Keep it ahead of
        # later arrivals even when every document fits into a single turn.
        self.waiting.appendleft(key)
        self.save()

    def save(self):
        data = {
            "schema": 1,
            "parts": self.parts,
            "last": self.last,
            "order": [self.revisions[k] for k in self.waiting],
        }
        text = canonical({"data": data, "checksum": fingerprint(data)})
        if len(text.encode()) > LIMIT:
            raise OSError("batch checkpoint too large")
        if text != self.raw:
            atomic_file(self.path.parent, self.path, text, self.raw)
            self.raw = text

    def window(
        self, key, payload: Page | tuple[Evidence, ...]
    ) -> Page | tuple[Evidence, ...]:
        """Only resolve the references about to be processed on this turn.

        Fresh complete inventories and final verification still gate publication.
        Cached and stock deliveries retain the original verification path.
        """
        if key not in self.recover:
            self.turns += 1
        if key in self.skip or isinstance(payload, Page):
            return payload
        rev = self.revisions[key]
        offset = self.offsets.get(rev, 0)
        if not 0 <= offset <= len(payload):
            raise ValueError("invalid batch offset")
        if key not in self.rows:
            self.rows[key] = ordered(payload)
        rows = self.rows[key]
        if offset == len(rows):
            # Recover after the last checkpoint but before delivery.
            return rows
        return local_chunk(
            key, rows, offset, self.sizing.target, screened=self.screened
        )

    def advance(self, key, chunk, synthesize) -> bool:
        """Perform one bounded operation. A completed group can now be staged."""
        if key in self.skip or isinstance(chunk, Page):
            return True
        rev = self.revisions[key]
        rows = self.rows[key]
        offset = self.offsets.get(rev, 0)
        if offset < len(rows):
            start = time.monotonic()
            try:
                if len(chunk) == len(rows):
                    self.finished = synthesize(key, chunk, resolve_links=False)
                else:
                    analysis = reasoning.analyze_batch(chunk)
            except ValueError as exc:
                self.sizing.observe(len(chunk), time.monotonic() - start, ok=False)
                raise Held("local batch rejected") from exc
            self.sizing.observe(len(chunk), time.monotonic() - start)
            if self.finished:
                return True
            self.parts.setdefault(rev, []).append(
                {"count": len(chunk), "analysis": to_dict(analysis)}
            )
            offset += len(chunk)
            self.offsets[rev] = offset
            self.last = rev
            if offset < len(rows):
                self.waiting.append(key)
            self.save()
            if offset < len(rows):
                return False
        analyses = tuple(
            from_dict(reasoning.BatchAnalysis, part["analysis"])
            for part in self.parts[rev]
        )
        options = (
            {"correction_scopes": self.correction_scopes}
            if self.correction_scopes
            else {}
        )
        self.finished = reasoning.finish_batches(
            rows, analyses, group_id=key, **options
        )
        if not self.finished:
            raise Held("insufficient grounded material")
        return True

    def complete(self, key):
        self.rows.pop(key, None)
        self.offsets.pop(self.revisions[key], None)
        removed = self.parts.pop(self.revisions[key], None)
        self.last = None
        if removed is not None or self.parts or (self.raw and not self.waiting):
            self.save()

    def report(self) -> dict[str, Any]:
        return {
            **self.sizing.report(),
            "turns": self.turns,
            **_progress(self.parts),
        }
