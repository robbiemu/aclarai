"""One reconciliation path for catch-up, bounded scans and interactive following."""

from __future__ import annotations

import fcntl
import json
import os
import re
import stat
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType
from typing import (
    TYPE_CHECKING,
    NotRequired,
    Protocol,
    Self,
    TypeAlias,
    TypedDict,
    TypeVar,
)

from aclarai_contracts import (
    Continuity,
    EditGroup,
    Evidence,
    Hold,
    Inventory,
    Knowledge,
    Page,
    Ref,
    Scope,
    Status,
    from_dict,
    to_dict,
)
from aclarai_obsidian import (
    Conflict,
    Publisher,
    atomic_file,
    basename,
    canonical,
    digest,
)

from .lineage import JournalStore
from .profile import Profile, component, private_directory

if TYPE_CHECKING:
    from .batches import Rotation

PROCESSING = "v1.0.2"
KINDS = {"synthesis", "concept", "topic", "subject"}
_Payload: TypeAlias = Page | tuple[Evidence, ...]


class _Publication(TypedDict):
    revision: str
    files: dict[str, str]
    links: dict[str, str]
    dependencies: NotRequired[list[list[str]]]


class _Head(TypedDict):
    head: str
    pending: int
    without_target: int


class _Sweep(TypedDict):
    inventory: str
    held: dict[str, str]
    verification_failed: bool


class _Progress(TypedDict):
    private_references: NotRequired[bool]
    library: NotRequired[str]
    sweep: NotRequired[_Sweep]
    identity: str
    completed: dict[str, _Publication]
    holds: dict[str, str]
    pending: dict[str, dict[str, object]]
    declined: list[str]
    applied: dict[str, str]
    checkpoint: str | None
    remaining: int
    phase: str
    started_before_scan: NotRequired[int]
    lineage: NotRequired[dict[str, _Head]]
    lineage_checkpoint: NotRequired[str]
    lineage_root: NotRequired[str]
    superseded: NotRequired[dict[str, dict[str, object]]]
    reversals: NotRequired[list[str]]
    support: NotRequired[list[dict[str, object]]]
    intents: NotRequired[dict[str, list[list[str]]]]
    retired: NotRequired[dict[str, str]]


class Held(ValueError):
    """An incomplete read cannot authorize a destructive inference."""


def check_workspace_lock(path: Path, fd: int) -> None:
    """Tighten only a verified, empty lock created by an older workspace."""
    info = os.fstat(fd)
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_uid != os.getuid()
        or info.st_size
        or not os.path.samestat(info, path.lstat())
    ):
        raise Held("unsafe workspace lock")
    mode = stat.S_IMODE(info.st_mode)
    if mode in (0o640, 0o644):
        os.fchmod(fd, 0o600)
    elif mode != 0o600:
        raise Held("unsafe workspace lock permissions")


def fingerprint(data: object) -> str:
    value: str = digest(canonical(data))
    return value


def validated(inv: Inventory, scope: Scope) -> Inventory:
    if not inv.complete or inv.scope != scope:
        raise Held("incomplete or unauthorized inventory")
    records: dict[tuple[Scope, str, str], Evidence] = {}
    for item in inv.evidence:
        if (
            item.ref.scope != scope
            or not item.valid
            or not set(scope.tags) <= set(item.tags)
            or records.setdefault(item.ref.identity, item) != item
        ):
            raise Held("unauthorized, invalid or conflicting evidence")
    contaminated = {
        e.ref.source_id
        for e in records.values()
        if {"hindsight-generated", "aclarai-generated"}.intersection(e.tags)
        or re.search(
            r"(?:hindsight|aclarai)-generated|<!--\s*aclarai:review",
            e.text,
            flags=re.IGNORECASE,
        )
    }
    while True:
        affected = {
            e.ref.source_id
            for e in records.values()
            if any(r.source_id in contaminated for r in e.sources)
        }
        if affected <= contaminated:
            break
        contaminated.update(affected)
    inv = replace(
        inv,
        holds=inv.holds
        + tuple(Hold(k, "excluded generated material") for k in contaminated),
    )
    items = tuple(
        sorted(
            (e for e in records.values() if e.ref.source_id not in contaminated),
            key=lambda v: canonical(v.ref),
        )
    )
    if len({e.ref.unit_id for e in items}) != len(items):
        raise Held("ambiguous local citation link")
    originals = component("reasoning", "originals").originals(items)
    if originals.status != Status.COMPLETE:
        raise Held("unresolved source evidence")
    pages: dict[str, Page] = {}
    refs = {e.ref for e in items}
    held = {h.id for h in inv.holds}
    for page in inv.pages:
        if (
            any(r.source_id in contaminated for r in page.citations)
            or {"hindsight-generated", "aclarai-generated"}.intersection(page.tags)
            or "aclarai-generated" in page.body.casefold()
            or "<!-- aclarai:review" in page.body
        ):
            inv = replace(
                inv, holds=(*inv.holds, Hold(page.id, "excluded generated material"))
            )
            continue
        if page.kind not in KINDS:
            continue
        if (
            page.origin != "stock"
            or not set(scope.tags) <= set(page.tags)
            or not page.citations
            or not set(page.citations) <= refs
            or page.id in held
            or pages.setdefault(page.id, page) != page
        ):
            raise Held("unverified stock Page")
    return replace(
        inv,
        evidence=items,
        pages=tuple(pages[k] for k in sorted(pages)),
        holds=tuple(sorted(set(inv.holds), key=lambda h: (h.id, h.reason))),
    )


def token(inv: Inventory) -> str:
    # Ignore transport cursors, read times and cosmetic renames.
    return fingerprint(
        [
            inv.scope,
            inv.evidence,
            [replace(p, title="", revision="") for p in inv.pages],
            inv.holds,
        ]
    )


def _observation_key(scope: Scope, pairs: Iterable[tuple[str, str]]) -> str:
    # Re-extraction can replace the representation. Only its backing occurrence
    # identities determine this group. The revision still covers every leaf.
    return "observation-set/" + fingerprint([scope, sorted(set(pairs))])


def work(inv: Inventory) -> Iterator[tuple[str, _Payload]]:
    grouped: defaultdict[str, list[Evidence]] = defaultdict(list)
    for e in inv.evidence:
        if not e.sources:
            grouped[e.ref.source_id].append(e)
    # Consolidation can establish a new neighborhood across several documents.
    # Use its grounding, never the paraphrase as an extra observation.
    if any(item.kind == "observation" for item in inv.evidence):
        reason = component("reasoning", "observation_support")
        support = reason.observation_support(inv.evidence)
        if support.status != Status.COMPLETE:
            raise Held("unresolved observation support")
        groups: dict[str, tuple[Evidence, ...]] = {}
        for _, leaves in support.items:
            if len({item.ref.source_id for item in leaves}) < 2:
                continue
            key = _observation_key(
                inv.scope, ((item.ref.source_id, item.ref.unit_id) for item in leaves)
            )
            if key not in groups:
                groups[key] = tuple(
                    sorted(leaves, key=lambda item: canonical(item.ref))
                )
        yield from sorted(groups.items())
    for src, items in sorted(grouped.items()):
        yield "source/" + src, tuple(items)
    for page in inv.pages:
        yield "page/" + page.id, page


def revision(payload: _Payload) -> str:
    return fingerprint(
        [
            PROCESSING,
            replace(payload, title="", revision="")
            if isinstance(payload, Page)
            else payload,
        ]
    )


class InventoryReader(Protocol):
    def inventory(self) -> Inventory: ...


_Reader = TypeVar("_Reader", bound=InventoryReader, contravariant=True)


def scan(provider: InventoryReader, scope: Scope) -> Inventory:
    return validated(provider.inventory(), scope)


def preview(provider: Knowledge, scope: Scope) -> dict[str, object]:
    inv = scan(provider, scope)
    return {
        "fingerprint": token(inv),
        "scope": to_dict(scope),
        "evidence": len(inv.evidence),
        "stock": len(inv.pages),
        "holds": to_dict(inv.holds),
        "work": [{"id": key, "revision": revision(data)} for key, data in work(inv)],
    }


def check_scratch(profile: Profile, *, bind: bool = False) -> None:
    """Inspect just the scratch marker. Only a writer may bind an empty marker."""
    vault = profile.vault
    if vault.stat().st_dev != profile.state.stat().st_dev or not os.access(
        vault, os.R_OK | os.W_OK | os.X_OK
    ):
        raise Held("scratch and state must be accessible on one filesystem")
    marker = vault / ".aclarai-scratch"
    binding = fingerprint([profile.scope, str(profile.state)]).encode("ascii")
    flags = (os.O_RDWR if bind else os.O_RDONLY) | os.O_NOFOLLOW | os.O_NONBLOCK
    if not os.access(marker, os.R_OK | os.W_OK) or not stat.S_ISREG(
        marker.lstat().st_mode
    ):
        raise Held("unsafe workspace marker")
    with os.fdopen(os.open(marker, flags), "r+b" if bind else "rb") as fd:
        info = os.fstat(fd.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise Held("unsafe workspace marker")
        if bind:
            fcntl.flock(fd, fcntl.LOCK_EX)
        current = fd.read(len(binding) + 1)
        if current and current != binding:
            raise Held(
                "scratch workspace already bound to a different authority or state"
            )
        if bind and not current:
            fd.write(binding)
            fd.flush()
            os.fsync(fd.fileno())


@dataclass
class Batch:
    inventory: Inventory
    version: str
    tasks: dict[str, _Payload]
    queue: list[str] = field(default_factory=list)
    replacements: set[str] = field(default_factory=set)
    verified: set[Ref] = field(default_factory=set)
    started: float = 0.0
    done: int = 0
    rotation: Rotation | None = None


class WorkspaceCycle(Protocol[_Reader]):
    """A single scan, planning and delivery loop for distinct workspace stores."""

    scope: Scope
    stop: Path
    reason: ModuleType
    correction_scopes: dict[str, str] | None = None

    def start(self) -> None: ...
    def save(self) -> None: ...
    def _prepare(self, run: Batch, provider: _Reader, /) -> None: ...
    def _expired(self, run: Batch, /) -> bool: ...
    def _ready(self, run: Batch, key: str, /) -> bool: ...
    def _stale(self) -> None: ...
    def _hold(self, key: str, exc: Exception, /) -> None: ...
    def _deliver(
        self,
        run: Batch,
        provider: _Reader,
        key: str,
        payload: _Payload,
        expected: tuple[Ref, ...],
        /,
    ) -> None: ...
    def _finish(self, run: Batch, provider: _Reader, /) -> dict[str, object]: ...
    def _retry(self, err: Exception, /) -> dict[str, object]: ...

    @staticmethod
    def _verified(provider: _Reader, refs: tuple[Ref, ...]) -> bool: ...

    @staticmethod
    def _version(inv: Inventory) -> str:
        return token(inv)

    def _stable(self, provider: _Reader) -> Inventory:
        first = scan(provider, self.scope)
        second = scan(provider, self.scope)
        if self._version(first) != self._version(second):
            raise Held("inventory changed during scan")
        return second

    def references(
        self, key: str, payload: _Payload, *, model=None, resolve_links: bool = True
    ) -> tuple[Page, ...]:
        """Rebuild a complete group from cited evidence, without reading any notes."""
        pages: tuple[Page, ...]
        if isinstance(payload, Page):
            if model is not None:
                raise Held("cannot replace a stock Page")
            pages = (payload,)
        else:
            options = (
                {"correction_scopes": self.correction_scopes}
                if self.correction_scopes
                else {}
            )
            pages = self.reason.synthesize(
                payload, group_id=key, model=model, **options
            )
        if not pages:
            raise Held("insufficient grounded material")
        names: dict[str, str] = {p.id: basename(self.scope, p) for p in pages}
        refs = (
            set(payload.citations)
            if isinstance(payload, Page)
            else {e.ref for e in payload}
        )
        if len(names) != len(pages) or any(not set(p.citations) <= refs for p in pages):
            raise Held("unresolved generated reference")

        if not resolve_links:
            return pages
        return self.link_pages(pages)

    def link_pages(self, pages: tuple[Page, ...]) -> tuple[Page, ...]:
        names: dict[str, str] = {
            p.id: basename(self.scope, p) for p in pages if p.origin == "derived"
        }
        if len(names) != sum(p.origin == "derived" for p in pages):
            raise Held("duplicate generated library page")

        def resolve(m: re.Match[str]) -> str:
            if m[1] not in names:
                raise Held("missing generated link")
            return "[[" + names[m[1]]

        prepared = []
        for page in pages:
            if page.origin == "derived":
                page = replace(
                    page, body=re.sub(r"\[\[generated:([^|\]]+)", resolve, page.body)
                )
            prepared.append(page)
        return tuple(prepared)

    def _rotation(self, _run: Batch) -> Rotation | None:
        return None

    def cycle(self, provider: _Reader, batch: int) -> dict[str, object]:
        """Use the same stable scan, task graph and bounded loop for each output policy."""
        if batch <= 0:
            raise ValueError("batch must be positive")
        self.start()
        try:
            inv = self._stable(provider)
            run = Batch(inv, self._version(inv), dict(work(inv)))
            self._prepare(run, provider)
            self.save()
            attempts = 0
            run.rotation = self._rotation(run)
            run.started = time.monotonic()
            for key in run.rotation if run.rotation is not None else run.queue:
                if attempts >= batch or self.stop.exists() or self._expired(run):
                    if run.rotation is not None:
                        run.rotation.pause(key)
                    break
                if not self._ready(run, key):
                    continue
                attempts += 1
                try:
                    payload = run.tasks[key]
                    turn = (
                        run.rotation.window(key, payload)
                        if run.rotation is not None
                        else payload
                    )
                    expected = (
                        turn.citations
                        if isinstance(turn, Page)
                        else tuple(e.ref for e in turn)
                    )
                    if not self._verified(provider, expected):
                        self._stale()
                        raise Held("changed before publication")
                    run.verified.update(expected)
                    if run.rotation is not None and not run.rotation.advance(
                        key, turn, self.references
                    ):
                        continue
                    self._deliver(run, provider, key, payload, expected)
                    run.done += 1
                except (Conflict, Held) as exc:
                    self._hold(key, exc)
                self.save()
                if run.rotation is not None:
                    run.rotation.complete(key)
            result = self._finish(run, provider)
            if run.rotation is not None:
                result["batching"] = run.rotation.report()
            return result
        except (Held, OSError, ValueError) as err:
            return self._retry(err)


class Workspace(WorkspaceCycle[Knowledge]):
    def __init__(self, profile: Profile) -> None:
        self.p = profile
        self.scope = profile.scope
        component("obsidian", "Publisher")
        self.reason = component(
            "reasoning", "synthesize", "originals", "consolidate_references"
        )
        self.editor = (
            component("editor", "plan_edits") if profile.incorporation else None
        )
        self.state = profile.state
        self.state.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not private_directory(self.state):
            raise ValueError("private state directory required")
        self.file = self.state / "progress.json"
        self.stop = self.state / "STOP"
        self.journal = JournalStore(profile.scope, self.state)

    def __enter__(self) -> Self:
        flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
        self.lock = os.fdopen(os.open(self.state / "lock", flags, 0o600), "r+b")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX)
            check_workspace_lock(self.state / "lock", self.lock.fileno())
            self.data = self.read()
            check_scratch(self.p, bind=True)
            self.pub = Publisher(
                self.p.vault,
                self.state,
                self.p.scope,
                private_references=self.data.get("private_references", False),
            )
            self.reconcile_journal()
            return self
        except BaseException:
            self.lock.close()
            raise

    def __exit__(self, *exc) -> None:
        self.lock.close()

    def read(self) -> _Progress:
        identity = fingerprint([self.p.scope, str(self.p.vault)])
        if self.file.exists():
            data: _Progress = json.loads(self.file.read_bytes())
            if data["identity"] != identity:
                raise Held("workspace migration requires explicit identity mapping")
            if ("lineage" in data or "lineage_root" in data) and data.get(
                "lineage_root"
            ) != fingerprint(
                [identity, data.get("lineage_checkpoint"), data.get("lineage")]
            ):
                raise Held("evidence checkpoint mismatch")
            return data
        return {
            "private_references": True,
            "identity": identity,
            "completed": {},
            "holds": {},
            "pending": {},
            "declined": [],
            "applied": {},
            "checkpoint": None,
            "remaining": 0,
            "phase": "new",
        }

    def save(self) -> None:
        old = self.file.read_text() if self.file.exists() else None
        new = canonical(self.data)
        if old != new:
            atomic_file(self.state, self.file, new, old)

    def _commit_lineage(self, version, heads) -> None:
        self.data["lineage"] = heads
        self.data["lineage_checkpoint"] = version
        self.data["lineage_root"] = fingerprint([self.data["identity"], version, heads])

    def reconcile_journal(self) -> None:
        applied = {a: g.id for a, g in self.pub.history()}
        for gid in applied.values():
            self.data["pending"].pop(gid, None)
        self.data["applied"] = applied
        self.save()

    def status(self, *, verify_history: bool = False) -> dict[str, object]:
        d = self.read()
        summary: dict[str, object] = {
            "phase": d["phase"],
            "remaining": d["remaining"],
            "checkpoint": d["checkpoint"],
            "holds": d["holds"],
            "applied": d["applied"],
            "paused": self.stop.exists(),
            "superseded_for_review": sorted(d.get("superseded", {})),
            "lineage_for_review": {
                source: row["pending"]
                for source, row in d.get("lineage", {}).items()
                if row["pending"]
            },
            "lineage_without_target": {
                source: row["without_target"]
                for source, row in d.get("lineage", {}).items()
                if row["without_target"]
            },
            "lineage_checkpoint": d.get("lineage_checkpoint"),
            "completed": len(d["completed"]),
            "pending": list(d["pending"]),
        }
        if "library" in d:
            summary["library"] = d["library"]
        if verify_history:
            heads = d.get("lineage", {})
            for source, row in heads.items():
                plugin = self.journal.plugin
                if plugin is None:
                    raise Held("missing evidence history capability")
                plugin.describe(source, row["head"])
            summary["history_sources_verified"] = len(heads)
        return summary

    def start(self) -> None:
        self.data["phase"] = "scanning"
        self.data.setdefault("started_before_scan", time.time_ns())
        self.save()

    def _current(self, entry: _Publication) -> bool:
        for stem, sha in entry["files"].items():
            path = self.pub.generated / (stem + ".md")
            if (
                path.is_symlink()
                or not path.is_file()
                or digest(path.read_bytes().decode()) != sha
            ):
                return False
        return True

    def _emit(self, key: str, payload: _Payload) -> _Publication:
        prepared = self.references(key, payload)
        outputs: dict[str, str] = {}
        links: dict[str, str] = {}
        for page in prepared:
            self.pub.publish(page, preflight=True)
        for page in prepared:
            stem, changed, sha = self.pub.publish(page)
            outputs[stem] = sha
            if page.kind == "synthesis":
                links.update({r.unit_id: stem for r in page.citations})
        return {"revision": revision(payload), "files": outputs, "links": links}

    @staticmethod
    def _intent(group: EditGroup) -> str:
        # A fallback link alone must never resurrect a rejected comparison.
        return fingerprint(
            [
                (e.target.path, e.target.text, e.citations, e.rationale)
                for e in group.edits
            ]
        )

    def _basis(self, group: EditGroup) -> str:
        def source_revision(source_id: str) -> str:
            completed = self.data["completed"]
            key = "source/" + source_id
            return completed[key].get("revision", "") if key in completed else ""

        return fingerprint(
            [
                group.id,
                sorted(
                    {
                        source_revision(r.source_id)
                        for e in group.edits
                        for r in e.citations
                    }
                ),
            ]
        )

    def _plan(self, inv: Inventory) -> None:
        d = self.data
        links = {}
        for key, value in sorted(d["completed"].items(), reverse=True):
            if key.startswith("source/") and key not in d["holds"]:
                links.update(value["links"])
        pending = {}
        # Private checkpoints may have advanced while the visible collection
        # remains at its last complete revision. Never offer links into it then.
        if self.editor and not (d.get("private_references") and d["holds"]):
            result = self.editor.plan_edits(inv.evidence, self.pub.passages(), links)
            if result.status != Status.COMPLETE:
                d["holds"]["editor"] = result.reason
            else:
                for group in result.items:
                    if (
                        self._intent(group) not in d["declined"]
                        and not any(
                            "source/" + r.source_id in d["holds"]
                            for e in group.edits
                            for r in e.citations
                        )
                        and group.id not in d["applied"].values()
                        and not self.pub.withdrawn(group)
                        and self._basis(group) not in d.get("reversals", [])
                    ):
                        pending[group.id] = to_dict(group)
        d["pending"] = pending
        supports = {
            r
            for group in pending.values()
            for e in from_dict(EditGroup, group).edits
            for r in e.citations
        }
        d["support"] = [
            {
                "ref": to_dict(e.ref),
                "text": e.text,
                "span": [0, len(e.text)],
                "conditions": e.conditions,
            }
            for e in inv.evidence
            if e.ref in supports
        ]
        refs = {e.ref for e in inv.evidence}
        for approval, group in self.pub.history():
            if not self.pub.intact(approval):
                d["holds"]["edit/" + approval] = (
                    "applied target moved or changed; review links"
                )
            if any(not set(e.citations) <= refs for e in group.edits):
                d["holds"]["edit/" + approval] = (
                    "source withdrawn or changed; review applied text"
                )

    def _replacement(self, key, prior, payload, inv) -> bool:
        """A provider may authorize a new source synthesis, never an applied edit."""
        if not key.startswith("source/") or not prior or inv.holds:
            return False
        policy = self.journal.plugin
        old = frozenset(tuple(pair) for pair in prior["dependencies"])
        if not policy or not policy.can_supersede(
            key.removeprefix("source/"), old, payload, inv
        ):
            return False
        return not any(
            (r.source_id, r.unit_id) in old
            for _, group in self.pub.history()
            for edit in group.edits
            for r in edit.citations
        )

    def _archive(self, key: str, entry: _Publication) -> None:
        # Retain immutable last-good bytes and the old dependency set before
        # publishing a new document revision. Recovery can resume the same intent.
        archive = self.state / "superseded" / fingerprint([key, entry["revision"]])
        archive.mkdir(parents=True, mode=0o700, exist_ok=True)
        for stem, expected in entry["files"].items():
            target = archive / (stem + ".md")
            if not target.exists():
                path = self.pub.generated / target.name
                if path.is_symlink() or not path.is_file():
                    raise Conflict("missing previous revision")
                text = path.read_bytes().decode()
                if digest(text) != expected:
                    raise Conflict("previous revision changed")
                atomic_file(self.state, target, text, None)
            if target.is_symlink() or digest(target.read_bytes().decode()) != expected:
                raise Conflict("archive verification failed")
        self.data.setdefault("superseded", {})[archive.name] = {
            "key": key,
            "previous": entry,
        }

    def _preserve_observation_links(self, tasks: dict[str, _Payload]) -> None:
        """Use a private 1.x filename only for a single exact prior support set."""
        completed = self.data["completed"]
        intents = self.data.get("intents", {})
        by_group: defaultdict[str, set[str]] = defaultdict(set)
        ambiguous: set[str] = set()
        for key in completed.keys() | intents.keys():
            if not key.startswith("observation/"):
                continue
            prior = []
            if key in completed:
                prior.append(completed[key].get("dependencies", []))
            if key in intents:
                prior.append(intents[key])
            if not all(prior):
                raise Held("legacy observation has no recorded backing identities")
            groups = {
                _observation_key(self.p.scope, ((s, u) for s, u in deps))
                for deps in prior
            }
            if len(groups) > 1:
                ambiguous.update(groups)
            for group in groups:
                by_group[group].add(key)
        for group, keys in by_group.items():
            if group not in tasks:
                continue
            if group in completed or group in intents:
                keys.add(group)
            payload = tasks.pop(group)
            if len(keys) == 1 and group not in ambiguous:
                tasks[next(iter(keys))] = payload
            else:
                for key in keys:
                    self.data["holds"][key] = "ambiguous legacy observation links"

    def _prepare(self, run, _provider):
        d = self.data
        inv, tasks, version = run.inventory, run.tasks, run.version
        previous_holds = d["holds"]
        d["holds"] = {"page/" + h.id: h.reason for h in inv.holds}
        completed = d["completed"]
        intents = d.setdefault("intents", {})
        self._preserve_observation_links(tasks)
        available = {(e.ref.source_id, e.ref.unit_id) for e in inv.evidence}
        for key in (completed.keys() | intents.keys()) - tasks.keys():
            d["holds"].setdefault(
                key, "absent from complete inventory; review deletion separately"
            )
        replacements = set()
        for key in tasks:
            pinned = (
                completed[key].get("dependencies", []) if key in completed else []
            ) + intents.get(key, [])
            if any(tuple(pair) not in available for pair in pinned):
                if self._replacement(key, completed.get(key), tasks[key], inv):
                    replacements.add(key)
                    continue
                d["holds"][key] = (
                    "previous supporting unit withdrawn; review deletion separately"
                )
        queue = [
            k
            for k, v in tasks.items()
            if k not in d["holds"]
            and (
                k in intents
                or k not in completed
                or completed[k]["revision"] != revision(v)
                or not self._current(completed[k])
            )
        ]
        # A failed attempt consumes one slot. Defer it until this inventory
        # has had one full pass, including across a stop or process restart.
        sweep = d.get("sweep")
        if sweep is None or sweep["inventory"] != version:
            sweep = {"inventory": version, "held": {}, "verification_failed": False}
            d["sweep"] = sweep
        queue.sort(key=lambda k: k in previous_holds)
        for key in queue:
            if key in sweep["held"]:
                d["holds"][key] = sweep["held"][key]
        d["remaining"] = len(queue)
        d["phase"] = "publishing"
        if version != d["checkpoint"]:
            d["pending"] = {}
        run.queue = queue
        run.replacements = replacements

    def _expired(self, _run) -> bool:
        return False

    def _ready(self, _run, key) -> bool:
        return key not in self.data["sweep"]["held"]

    def _stale(self):
        self.data["sweep"]["verification_failed"] = True

    def _hold(self, key, exc):
        self.data["sweep"]["held"][key] = self.data["holds"][key] = str(exc)

    def _deliver(self, run, provider, key, payload, expected):
        d = self.data
        intents, completed = d["intents"], d["completed"]
        version, replacements = run.version, run.replacements
        if isinstance(payload, Page) and token(scan(provider, self.p.scope)) != version:
            raise Held("stock Page changed during verification")
        if key in replacements:
            if token(scan(provider, self.p.scope)) != version:
                raise Held("replacement changed during verification")
            self._archive(key, completed[key])
        intents[key] = [[r.source_id, r.unit_id] for r in expected]
        self.save()
        entry = self._emit(key, payload)
        entry["dependencies"] = intents.pop(key)
        old_files = completed[key].get("files", {}) if key in completed else {}
        retired = set(old_files) - entry["files"].keys()
        for stem in retired:
            d.setdefault("retired", {})[stem] = (
                "purpose changed; review superseded reference"
            )
        for stem in entry["files"]:
            d.get("retired", {}).pop(stem, None)
        completed[key] = entry
        d["remaining"] -= 1

    def _finish(self, run, provider) -> dict[str, object]:
        d = self.data
        inv, version, queue, sweep = run.inventory, run.version, run.queue, d["sweep"]
        d["holds"].update(d.get("retired", {}))
        emitted = time.monotonic()
        if token(scan(provider, self.p.scope)) != version:
            raise Held("changed during publication; reconciling")
        if self.stop.exists():
            d["phase"] = "paused"
        elif d["remaining"] > len(set(queue) & d["holds"].keys()):
            d["phase"] = "catching_up"
        else:
            heads = None
            if (
                not inv.holds
                and not sweep["verification_failed"]
                and self.journal.plugin
            ):
                if version != d.get("lineage_checkpoint"):
                    remaining = tuple(
                        e.ref for e in inv.evidence if e.ref not in run.verified
                    )
                    if remaining and not self._verified(provider, remaining):
                        raise Held("unverified evidence history")
                heads = self.journal.plugin.advance(
                    d.get("lineage", {}),
                    inv,
                    provider,
                    unchanged=version == d.get("lineage_checkpoint"),
                )
                if (
                    heads != d.get("lineage")
                    and token(scan(provider, self.p.scope)) != version
                ):
                    raise Held("changed during evidence reconciliation")
            if not d["holds"] and run.tasks:
                from .publication import refresh_library

                try:
                    refresh_library(self, inv, run.tasks)
                except (Conflict, Held) as exc:
                    d["holds"]["library"] = str(exc)
            self._plan(inv)
            if heads is not None:
                self._commit_lineage(version, heads)
            d["phase"] = "held" if d["holds"] else "settled"
            d["checkpoint"] = version
            d.pop("sweep", None)
        self.save()
        return {
            **self.status(),
            "processed": run.done,
            "publication_seconds": emitted - run.started,
            "review_seconds": time.monotonic() - run.started,
        }

    def _retry(self, err) -> dict[str, object]:
        d = self.data
        d["phase"] = "retry"
        d["pending"] = {}
        d["holds"]["inventory"] = (
            str(err) if isinstance(err, Held) else "read or validation failure"
        )
        self.save()
        return {**self.status(), "processed": 0}

    @staticmethod
    def _verified(provider: Knowledge, refs: tuple[Ref, ...]) -> bool:
        answer = provider.resolve_evidence(refs)
        if answer.status == Status.FAILED:
            raise OSError("provider unavailable")
        return (
            answer.status == Status.COMPLETE
            and len(answer.items) == len(refs)
            and {e.ref for e in answer.items if e.valid} == set(refs)
        )

    def _binding(self, source: str) -> tuple[Continuity, str]:
        binding = self.data.get("lineage", {}).get(source)
        if not binding or not (plugin := self.journal.plugin):
            raise Held("no evidence history for this source")
        return plugin, binding["head"]

    def lineage(self, source: str) -> dict[str, object]:
        """Local history is a record of a scan. It cannot attest currentness."""
        plugin, head = self._binding(source)
        return {
            "checkpoint": self.data["lineage_checkpoint"],
            **plugin.describe(source, head),
        }

    def _live_inventory(self, provider: Knowledge) -> Inventory:
        inv = self._stable(provider)
        version = token(inv)
        if (
            self.data["phase"] not in ("held", "settled")
            or inv.holds
            or version != self.data.get("lineage_checkpoint")
            or version != self.data["checkpoint"]
            or not self._verified(provider, tuple(e.ref for e in inv.evidence))
        ):
            raise Held("evidence changed or unverified, reconcile first")
        return inv

    def resolve_identity(
        self, provider: Knowledge, source: str, logical_id: str
    ) -> dict[str, object]:
        """Resolve only a logical ID. Never accept or redirect a native citation."""
        plugin, head = self._binding(source)
        inv = self._live_inventory(provider)
        result: dict[str, object] | None = plugin.resolve(
            source, head, logical_id, inv, provider
        )
        if result and token(scan(provider, self.p.scope)) == self.data["checkpoint"]:
            return result
        raise Held("identity has no verified current binding")

    def relate(
        self,
        provider: Knowledge,
        source: str,
        head: str,
        relation: str,
        before: list[str],
        after: list[str],
        confirm_occurrence: bool = False,
        base: str | None = None,
    ) -> dict[str, object]:
        plugin, current_head = self._binding(source)
        if current_head != head:
            raise Held("evidence review has changed")
        inv = self._live_inventory(provider)
        result: dict[str, object] = plugin.decide(
            source,
            head,
            inv,
            provider,
            relation,
            before,
            after,
            confirm_occurrence,
            base,
        )
        if token(scan(provider, self.p.scope)) != self.data["checkpoint"]:
            raise Held("changed during evidence review")
        self._commit_lineage(
            self.data["checkpoint"], {**self.data["lineage"], source: result}
        )
        self.save()
        return result

    def review(self) -> list[dict[str, object]]:
        reviews = []
        for item in self.data["pending"].values():
            group = from_dict(EditGroup, item)
            refs = [to_dict(r) for e in group.edits for r in e.citations]
            support = [s for s in self.data["support"] if s["ref"] in refs]
            reviews.append({**self.pub.review(group), "evidence": support})
        return reviews

    def reject(self, gid: str) -> dict[str, object]:
        if gid in self.data["pending"]:
            group = from_dict(EditGroup, self.data["pending"].pop(gid))
            self.data["declined"].append(self._intent(group))
            self.save()
        return self.status()

    def apply(self, provider: Knowledge, approval: str) -> str:
        if approval in self.data["applied"]:
            return "applied"
        group = next(
            (
                from_dict(EditGroup, g)
                for g in self.data["pending"].values()
                if fingerprint(g) == approval
            ),
            None,
        )
        if not group:
            raise Conflict("no matching approved group")

        def verify(refs: tuple[Ref, ...]) -> bool:
            inv = self._stable(provider)
            if (
                not self._verified(provider, tuple(e.ref for e in inv.evidence))
                or token(inv) != self.data["checkpoint"]
                or not set(refs) <= {e.ref for e in inv.evidence}
            ):
                return False
            if any(
                not self._current(entry) for entry in self.data["completed"].values()
            ):
                return False
            if self.data.get("private_references"):
                from .publication import verify_library

                if self.data["phase"] != "settled" or self.data["holds"]:
                    return False
                verify_library(self, inv)
            # Reconsider the whole current note context, including newly added guards.
            self._plan(inv)
            return group.id in self.data["pending"]

        result: str = self.pub.apply(group, approval, verify)
        self.reconcile_journal()
        return result

    def rollback(self, approval: str) -> str:
        previous = next((g for a, g in self.pub.history() if a == approval), None)
        result: str = self.pub.rollback(approval)
        if previous:
            self.data.setdefault("reversals", []).append(self._basis(previous))
        self.reconcile_journal()
        return result
