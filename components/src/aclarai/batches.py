"""Round-robin local synthesis, with one private, replaceable resume checkpoint."""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any

from aclarai_contracts import Page
from aclarai_obsidian import atomic_file, canonical

from . import drafts
from .handoff import load
from .sizing import Sizing
from .workflow import PROCESSING, Held, fingerprint

LIMIT = 64 * 1024**2
Readings = dict[str, str | tuple[tuple[int, str], ...]]


def section(pages, rows):
    """Keep the grounded reading, omitting the slice's private navigation links."""
    kinds = {p.kind: p for p in pages}
    refs = tuple(e.ref for e in rows)
    if not {"subject", "topic", "synthesis"} <= kinds.keys() or any(
        p.citations != refs or p.origin != "derived" for p in pages
    ):
        raise Held("incomplete batch citations")
    body, sep, _ = kinds["synthesis"].body.rpartition("\n\n")
    if not sep or not body or "[[" in body:
        raise Held("invalid batch reading")
    return {
        "count": len(rows),
        "subject": kinds["subject"].title,
        "reading": body,
        "evidence": fingerprint(refs),
        "ids": {k: kinds[k].id for k in ("subject", "topic", "synthesis")},
    }


def corrected(rows):
    # A correction in a later part must still qualify the original account.
    from aclarai_reasoning.frames import disputed_result
    from aclarai_reasoning.population import contested_sources

    return bool(contested_sources(rows)) or any(
        disputed_result(e.text, e.conditions) for e in rows
    )


def reduce_sections(sections, rows):
    """Combine complete, disjoint sections without another unbounded inference."""
    refs = tuple(e.ref for e in rows)
    ids = sections[0]["ids"]
    subjects = list(dict.fromkeys(part["subject"] for part in sections))
    title = " · ".join(subjects[:2]) + (
        " and related findings" if len(subjects) > 2 else ""
    )
    disputed = corrected(rows)
    if disputed:
        title = "Conflicting accounts of the result"
    topic = f"Which findings about {title} apply across these records?"
    blocks = []
    offset = 0
    for part in sections:
        end = offset + part["count"]
        if (
            part["ids"] != ids
            or end <= offset
            or end > len(rows)
            or fingerprint(refs[offset:end]) != part["evidence"]
        ):
            raise Held("batch does not match this source revision")
        blocks.append(
            f"## {part['subject']} (citations {offset + 1}–{end})\n\n{part['reading']}"
        )
        offset = end
    if offset != len(rows):
        raise Held("incomplete batch coverage")
    tags = tuple(sorted({t for e in rows for t in e.tags}))

    def link(k, label):
        return f"[[generated:{ids[k]}|{label}]]"

    def page(k, name, body):
        return Page(ids[k], name, body, k, refs, tags)

    overview = (
        f"The {len(refs)} records cover "
        + ", ".join(subjects[:5])
        + (" and other subjects" if len(subjects) > 5 else "")
        + ". Compare the conditions and corrections in each section before drawing a shared conclusion."
    )
    if disputed:
        overview = "The source calls the result into question. Check the original observations against the correction before drawing a conclusion."
        blocks = []
    basis = link("synthesis", "source readings")
    return (
        page(
            "synthesis",
            f"Evidence on {title}",
            "\n\n".join(
                [
                    "### Interpretation",
                    overview,
                    *blocks,
                    link("subject", title) + " · " + link("topic", topic),
                ]
            ),
        ),
        page(
            "topic",
            topic,
            f"Check the {basis} for conflicting results and differences in conditions. See {link('subject', title)}.",
        ),
        page(
            "subject",
            title,
            f"{overview}\n\nSee the {basis}.\n\n{link('topic', topic)}",
        ),
    )


def ordered(rows):
    return tuple(sorted(rows, key=lambda e: (e.ref.source_id, e.ref.unit_id)))


def assisted_pages(space, key, payload, local, reading):
    """Replay only fully reviewed, independently validated model results."""
    if isinstance(reading, str):
        return space.references(
            key, payload, model=lambda _: reading, resolve_links=False
        )
    rows = ordered(payload)
    offset = 0
    sections = []
    for count, result in reading:
        chunk = rows[offset : offset + count]
        pages = space.references(
            key, chunk, model=lambda _, value=result: value, resolve_links=False
        )
        sections.append(section(pages, chunk))
        offset += count
    combined = reduce_sections(sections, rows)[0]
    # Preserve the existing page graph and its exact citation order.
    if not any(
        p.id == combined.id and p.citations == combined.citations for p in local
    ):
        raise Held("incomplete reviewed group")
    return tuple(
        replace(p, body=combined.body) if p.kind == "synthesis" else p for p in local
    )


def local_chunk(key, rows, offset, target):
    chunk = rows[offset : offset + target]
    while len(canonical([key, chunk]).encode()) > drafts.MAX_INPUT:
        # Keep the metadata guard even when the text is small.
        if len(chunk) == 1 or any(
            len(canonical(e.tags).encode()) > drafts.MAX_INPUT // 2 for e in chunk
        ):
            raise Held("oversized renderer input")
        chunk = chunk[: len(chunk) // 2]
    return chunk


def _checkpoint(path):
    record = load(path, LIMIT)
    prior = record["data"]
    if (
        record["checksum"] != fingerprint(prior)
        or prior["schema"] != 1
        or len(set(prior["order"])) != len(prior["order"])
    ):
        raise Held("invalid batch checkpoint")
    return prior, canonical(record)


def _progress(parts):
    return {
        "unfinished": len(parts),
        "facts_checkpointed": sum(
            x["count"] for group in parts.values() for x in group
        ),
    }


def batch_status(state, override=None):
    path = state / "batches.json"
    parts = _checkpoint(path)[0]["parts"] if os.path.lexists(path) else {}
    return {**Sizing(state, override=override).report(), **_progress(parts)}


class Rotation:
    """Private state contains unfinished revisions only. Work never grants eligibility."""

    def __init__(
        self, state: Path, run, *, override=None, interrupt=None, skip=(), versions=None
    ):
        self.path = state / "batches.json"
        self.sizing = Sizing(state, override=override)
        self.interrupt = interrupt
        self.interrupted = False
        self.raw = None
        prior: dict[str, Any] = {"order": [], "parts": {}, "last": None}
        if os.path.lexists(self.path):
            prior, self.raw = _checkpoint(self.path)
        self.revisions = {
            key: fingerprint(
                [
                    "parts-v1",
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
        self.skip = set(skip)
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
        self.finished = None
        if self.raw and len(self.parts) != len(prior["parts"]):
            self.save()

    def __iter__(self):
        while self.waiting:
            if self.turns and self.interrupt and self.interrupt():
                self.interrupted = True
                return
            self.finished = None
            yield self.waiting.popleft()

    def save(self):
        data = {
            "schema": 1,
            "parts": self.parts,
            "last": self.last,
            "order": [self.revisions[k] for k in self.waiting] if self.parts else [],
        }
        text = canonical({"data": data, "checksum": fingerprint(data)})
        if len(text.encode()) > LIMIT:
            raise Held("batch checkpoint too large")
        if text != self.raw:
            atomic_file(self.path.parent, self.path, text, self.raw)
            self.raw = text

    def advance(self, key, payload, synthesize):
        """Perform one bounded operation. A completed group can now be staged."""
        self.turns += 1
        if key in self.skip or isinstance(payload, Page):
            return True
        rev = self.revisions[key]
        parts = self.parts.get(rev, [])
        offset = sum(p["count"] for p in parts)
        if not 0 <= offset <= len(payload):
            raise Held("invalid batch offset")
        if key not in self.rows:
            self.rows[key] = ordered(payload)
        rows = self.rows[key]
        if offset < len(rows):
            chunk = local_chunk(key, rows, offset, self.sizing.target)
            start = time.monotonic()
            try:
                pages = synthesize(key, chunk, resolve_links=False)
            except (Held, ValueError) as exc:
                self.sizing.observe(len(chunk), time.monotonic() - start, ok=False)
                raise Held("local batch rejected") from exc
            # Preserve the exact single-pass renderer and receipt format.
            if len(chunk) == len(rows):
                self.finished = pages
                self.sizing.observe(len(chunk), time.monotonic() - start)
                return True
            part = section(pages, chunk)
            self.sizing.observe(len(chunk), time.monotonic() - start)
            self.parts.setdefault(rev, []).append(part)
            offset += len(chunk)
            self.last = rev
            if offset < len(rows):
                self.waiting.append(key)
            self.save()
            if offset < len(rows):
                return False
        self.finished = reduce_sections(self.parts[rev], rows)
        return True

    def complete(self, key):
        self.rows.pop(key, None)
        removed = self.parts.pop(self.revisions[key], None)
        self.last = None
        if removed is not None or self.parts:
            self.save()

    def report(self):
        return {
            **self.sizing.report(),
            "turns": self.turns,
            **_progress(self.parts),
        }
