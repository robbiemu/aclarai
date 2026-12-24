"""Screened discovery and private output policy for Workspace.cycle."""

import fcntl
import os
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from aclarai_contracts import Answer, Evidence, Inventory, Page, Ref, Status
from aclarai_obsidian import atomic_file, canonical, digest

from . import drafts
from .batches import Rotation, batch_status, ordered
from .group_cache import GroupCache
from .handoff import Handoff, independent, load
from .lineage import JournalStore
from .onboarding import check_installation
from .profile import component
from .sizing import Sizing
from .workflow import (
    Held,
    InventoryReader,
    WorkspaceCycle,
    _Payload,
    check_workspace_lock,
    fingerprint,
    token,
)

# The handoff recorded these evidence identities before ordinary workspace
# processing moved to v1.0.2. Changing rendering must never reclassify a
# verified occurrence as a different physical copy.
HANDOFF_WIRE = "v1.0.1"
DRAFT_RENDERER = "references-0.5"


@contextmanager
def exclusive(root):
    drafts.directory(root)
    flags = os.O_CREAT | os.O_RDWR | os.O_NONBLOCK | os.O_NOFOLLOW
    with os.fdopen(os.open(root / "lock", flags, 0o600), "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_workspace_lock(root / "lock", lock.fileno())
        yield


def _new(identity) -> dict[str, Any]:
    return {
        "schema": 1,
        "identity": identity,
        "phase": "initialized",
        "checkpoint": None,
        "history": {},
        "active": {},
        "coverage": {},
        "supports": {},
        "confirmed": [],
        "missing": {},
        "initial_matches": {},
        "index": None,
        "suspended": True,
    }


class IncrementalWorkspace(WorkspaceCycle[InventoryReader]):
    """Only digests and counts enter progress.json. Review files stay private."""

    def __init__(self, profile: Handoff, mode: str, seconds: int) -> None:
        self.scope = profile.scope
        self.data: dict[str, Any]
        self.p, self.state, self.mode, self.seconds = (
            profile,
            profile.state,
            mode,
            seconds,
        )
        self.file = self.state / "progress.json"
        self.stop = self.state / "STOP"
        self.marker = self.state / "initialized"
        self.journal = JournalStore(profile.scope, self.state)
        self.reason = component("reasoning", "originals", "synthesize")
        self.prepared: dict[str, str] = {}
        self.correction_scopes: dict[str, str] = {}
        self.dirty = False
        self.facts_per_batch: int | str | None = None
        self.render_policy: str | None = None
        self.interrupt = None
        self.draft_cache: GroupCache | None = None
        self.reusable: dict[str, str] = {}
        self.persisted: str | None = None

    def initialize(self) -> dict[str, Any]:
        if set(self.state.iterdir()) - {self.state / "lock"}:
            raise Held("fresh state required")
        self.data = _new(self.p.identity)
        self._commit()
        atomic_file(self.state, self.marker, self.p.identity, None)
        # A missing or malformed profile must still allow the next scheduled
        # pass to locate the managed index and suspend it without a source read.
        anchor = _anchor(self.p.path)
        with os.fdopen(
            os.open(anchor, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
        ) as out:
            out.write(
                canonical(_locator(self.p.path, self.state, self.p.identity)).encode()
            )
            out.flush()
            os.fsync(out.fileno())
        return self.status()

    def read(self) -> dict[str, Any]:
        if drafts.private_file(self.marker, 64).decode() != self.p.identity:
            raise Held("wrong checkpoint")
        data: dict[str, Any] = load(self.file, 512 * 1024**2)
        checksum = data.pop("checksum")
        if (
            data["schema"] != 1
            or data["identity"] != self.p.identity
            or checksum != fingerprint(data)
            or any(
                data["history"][rid]["key"] != key
                for key, rid in data["active"].items()
            )
        ):
            raise Held("invalid checkpoint")
        self.persisted = checksum
        self.written = digest(canonical(dict(data, checksum=checksum)))
        return data

    def _commit(self):
        self.dirty = True
        self.save()

    def save(self):
        if not self.dirty:
            return
        drafts.directory(self.state / "stage", create=True)
        old = (
            drafts.private_file(self.file, 512 * 1024**2).decode()
            if os.path.lexists(self.file)
            else None
        )
        if (
            (old is None) != (self.persisted is None)
            or old is not None
            and digest(old) != self.written
        ):
            raise Held("checkpoint changed during reconciliation")
        checksum = fingerprint(self.data)
        new = canonical(dict(self.data, checksum=checksum))
        if len(new.encode()) > 512 * 1024**2:
            raise Held("checkpoint limit")
        atomic_file(self.state, self.file, new, old)
        self.persisted, self.written = checksum, digest(new)
        self.dirty = False

    def observe(self, negative):
        # Commit denial coverage even for an empty or failed scan. No discovery
        # or completion receipts are advanced by this operation.
        self.data["coverage"] = negative
        self._commit()

    def start(self):
        drafts.suspend(self.state)
        self.prepared.clear()
        self.data.pop("reason", None)
        self.data.pop("attempt_counts", None)
        self.data.pop("attempt_metrics", None)
        self.data.update(
            suspended=True, phase="scanning", mode=self.mode, checked=int(time.time())
        )
        self._commit()

    @staticmethod
    def _version(inv) -> str:
        if not inv.cursor or inv.holds or inv.pages:
            raise Held("incomplete screening")
        return fingerprint([token(inv), inv.cursor])

    def _active(self) -> dict[str, dict[str, Any]]:
        return {
            key: self.data["history"][rid] for key, rid in self.data["active"].items()
        }

    def _verified_comparison(self, prior, evidence, payload) -> bool:
        """Verify the prior inputs in place, without adopting or moving a draft."""
        pending = "intent" in prior
        if pending:
            # A campaign block suspends a completed intent. Its original
            # revision stays held. Only a new revision can use this proof.
            interrupted = prior["state"] == "pending" and "hold_reason" not in prior
            suspended = (
                prior["state"] == "hold"
                and prior.get("hold_reason") == "campaign_parent"
            )
            if (
                not (interrupted or suspended)
                or prior.get("renderer") != DRAFT_RENDERER
                or "receipt" in prior
                or prior.get("joined_evidence") != evidence
            ):
                return False
        try:
            location, receipt = drafts.inspect_intent(
                self.state,
                prior["key"],
                prior["rev"],
                prior["intent" if pending else "receipt"],
            )
            # Only an interrupted rename may leave the bundle in staging.
            if not pending and location != self.state:
                return False
            drafts.verify_legacy(location, prior["key"], prior["rev"], receipt, payload)
        except (ValueError, KeyError, OSError, TypeError):
            return False
        return True

    def _comparison_aliases(
        self, proof, payload, evidence, old, rows
    ) -> tuple[set[str], bool]:
        """Separate a changed joined parent from a change of physical citations."""
        parents = list(proof.dependencies)

        def unrendered(record) -> bool:
            return (
                record["state"] == "hold"
                and record["key"] == proof.key
                and record["parents"] == parents
                and record.get("joined_evidence", evidence) == evidence
                and not {"receipt", "intent", "renderer", "hold_reason"}.intersection(
                    record
                )
            )

        # An interrupted revision can finish during a temporary revert. Its
        # receipt then replaces the intent as proof for a later retry.
        recovering = any(unrendered(row) for row in rows)
        states = set()
        staged = completed_intent = False
        for prior in rows:
            if prior is old or unrendered(prior):
                continue
            state = "staged" if "intent" in prior else prior["state"]
            if (
                state == "hold"
                and prior.get("hold_reason") == "joined_parent"
                and prior["parents"] == parents
                and "receipt" not in prior
            ):
                # A withheld remapping never owned a rendering. The original
                # aliases still enforce their own receipts and freezes.
                continue
            if prior["key"] == proof.key and prior["parents"] == parents:
                if "intent" in prior:
                    # A notification can interrupt the final recheck. Only
                    # identical verified inputs may proceed to fresh delivery.
                    if self._verified_comparison(prior, evidence, payload):
                        completed_intent = True
                    else:
                        states.add("hold")
                    continue
                if (
                    state == "staged"
                    and prior.get("joined_evidence", evidence) == evidence
                ):
                    # Require the actual receipt for pre-digest records and
                    # for lifting a hold. Ordinary refreshes can use the digest.
                    if recovering or "joined_evidence" not in prior:
                        if not self._verified_comparison(prior, evidence, payload):
                            states.add("hold")
                            continue
                        prior["joined_evidence"] = evidence
                    staged = True
                    continue
                if (
                    state == "hold"
                    and prior.get("hold_reason") == "joined_parent"
                    and prior.get("joined_evidence") == evidence
                ):
                    continue
            states.add(state)

        def recoverable(record) -> bool:
            # Pre-digest holds require a completed predecessor.
            return staged or (completed_intent and "joined_evidence" in record)

        if recovering and any(
            r is not old and unrendered(r) and not recoverable(r) for r in rows
        ):
            states.add("hold")
        retry = bool(old and unrendered(old) and recoverable(old))
        return states, retry

    def _classify(self, provider, tasks) -> dict[str, _Payload]:
        """Plan direct sources first, then their immediate dependency revisions."""
        d = self.data
        by_key, aliases = defaultdict(list), defaultdict(set)
        by_equivalent = defaultdict(list)
        confirmed, live = set(d["confirmed"]), set()
        history = d["history"]
        for record in history.values():
            by_key[record["key"]].append(record)
            # An interrupted bundle already owns a physical citation set.
            # An alternate cannot render the same work while it is unlisted.
            state = "staged" if "intent" in record else record["state"]
            aliases[record["equivalent"]].add(state)
            by_equivalent[record["equivalent"]].append(record)
            if record["family"] == "codex_live":
                live.add(record["turn"])
        active: dict[str, str] = {}
        states: dict[str, str] = {}
        added: dict[str, dict[str, Any]] = {}
        supports, superseded = {}, set()
        matches: Counter[str] = Counter()
        delta: Counter[str] = Counter()
        previous_support = d["supports"]
        replacement = getattr(self.journal.plugin, "screened_replacement", None)
        if not callable(replacement):
            raise Held("screened continuity unavailable")
        for observation in provider.meta["observations"]:
            if observation in previous_support:
                supports[observation] = previous_support[observation]
        actions = {}
        self.correction_scopes.clear()
        for proof, payload in provider.synthesis_groups(
            tasks.values(), self.p.jobs, history
        ):
            if proof.key in actions:
                raise Held("ambiguous source")
            actions[proof.key] = (proof, payload)
            if proof.joined:
                # Only the verified direct group defines a common scope. A
                # comparison and the enclosing session never join sources.
                self.correction_scopes.update(
                    (e.ref.source_id, proof.key) for e in payload
                )
        for key, (proof, payload) in sorted(
            actions.items(), key=lambda pair: bool(pair[1][0].dependencies)
        ):
            parents = proof.dependencies
            evidence = fingerprint([HANDOFF_WIRE, payload])
            rev = fingerprint([evidence, [active[k] for k in parents]])
            rid = fingerprint([key, rev])
            active[key] = rid
            moved = {
                history[previous_support[o]]["key"]
                for o in proof.observations
                if o in previous_support
                and history[previous_support[o]]["key"] != key
                and history[previous_support[o]]["state"]
                in ("pending", "staged", "frozen")
            }
            for obs in proof.observations:
                if obs in previous_support:
                    previous = history[previous_support[obs]]
                    if previous["state"] == "hold" and previous["parents"] == list(
                        parents
                    ):
                        # A remapped, held observation is still present. Retire
                        # its old key without granting catch-up through moved.
                        superseded.add(previous["key"])
                supports[obs] = rid
            blocked = any(states[p] in ("hold", "historical") for p in parents)
            old = history.get(rid)
            joined_parent = any(actions[p][0].joined for p in parents)
            retry_comparison = False
            equivalent = aliases[proof.equivalent]
            if joined_parent and (not old or old["state"] in ("hold", "pending")):
                equivalent, retry_comparison = self._comparison_aliases(
                    proof, payload, evidence, old, by_equivalent[proof.equivalent]
                )
            # A formerly pending copy may now have a completed alternate.
            # Reclassify it before allowing another render after a restart.
            retry_output = (
                self.mode == "drafts"
                and old
                and old["state"] == "hold"
                and old.get("hold_reason")
                in ("output_too_large", "parent_output_too_large")
                and old.get("render_policy") != self.render_policy
                and not blocked
                and "intent" not in old
            )
            if (
                old
                and not retry_output
                and not retry_comparison
                and (old["state"] != "pending" or "intent" in old)
            ):
                row = old.copy()
                if row["state"] == "historical" and moved and not blocked:
                    row["state"] = "pending"
                    delta["changed"] += 1
            else:
                previous_rows = by_key[key]
                if retry_output or retry_comparison:
                    # Ignore only this failed revision. Preserve all other
                    # denials, outstanding intents and frozen decisions.
                    previous_rows = [r for r in previous_rows if r is not old]
                    if not joined_parent:
                        equivalent = {
                            "staged" if "intent" in r else r["state"]
                            for r in by_equivalent[proof.equivalent]
                            if r is not old
                        }
                decision = replacement(
                    proof, previous_rows, equivalent, confirmed, live
                )
                if proof.historical_id in self.p.jobs:
                    decision = "frozen"
                    matches[proof.family] += 1
                if decision is None:
                    catch_up = proof.family == "codex_live" or any(
                        actions[k][0].family == "codex_live" for k in parents
                    )
                    decision = (
                        "pending"
                        if by_key[key]
                        or moved
                        or catch_up
                        or proof.received > self.p.cutoff
                        else "historical"
                    )
                if decision == "pending" and not blocked and not old:
                    delta["changed" if by_key[key] or moved else "new"] += 1
                row = {
                    "key": key,
                    "rev": rev,
                    "state": decision,
                    "family": proof.family,
                    "received": proof.received,
                    "parents": list(parents),
                    "turn": proof.turn,
                    "equivalent": proof.equivalent,
                    "ambiguous": proof.ambiguous,
                }
            # Never backfill or replace the digest of an outstanding intent
            # from a later scan, even if it selects the original revision.
            if joined_parent and "intent" not in row:
                row["joined_evidence"] = evidence
            if proof.turn_conflict:
                # Do not split or replay a joined decision if a protected
                # part reappears. Quarantine only that turn and its dependents.
                row["state"] = "hold"
                # A legacy conflict has no member identity. Even the same
                # winning revision can have a different set of aliases now.
                # Keep the unresolved marker alongside any newly proven jobs.
                if row.get("hold_reason") != "turn_conflict":
                    row["hold_reason"] = (
                        "turn_campaign" if proof.campaign_members else "turn_route"
                    )
                if proof.campaign_members:
                    row["campaign_members"] = [list(g) for g in proof.campaign_members]
                row.pop("intent", None)
            elif (
                proof.historical_id in self.p.jobs
                or "frozen" in aliases[proof.equivalent]
            ):
                # A staged revision can predate the first sighting of a
                # matching campaign alias, including a joint observation.
                row.update(state="frozen")
                row.pop("intent", None)
            if blocked and row["state"] in ("pending", "staged"):
                self._parent_hold(row, [added[active[p]] for p in parents])
            if (
                blocked
                and joined_parent
                and row["state"] == "hold"
                and "intent" not in row
                and (not old or old["state"] != "hold")
            ):
                row.setdefault("hold_reason", "joined_parent")
            if row["state"] != "hold":
                confirmed.update(proof.copies)
            if row["state"] in ("pending", "staged", "frozen"):
                superseded.update(moved)
            states[key] = row["state"]
            added[rid] = row
        if not history and not matches:
            raise Held("no verified campaign intersection")
        if not history:
            d["initial_matches"] = dict(matches)
        missing = d["missing"].copy()
        for key, prior in self._active().items():
            if key not in active:
                missing[key] = prior["equivalent"]
        equivalent = {r["equivalent"] for r in added.values() if r["state"] != "hold"}
        d["missing"] = {
            k: v
            for k, v in missing.items()
            if k not in active and k not in superseded and v not in equivalent
        }
        history.update(added)
        if d["active"] != active:
            d["delta"] = dict(delta)
        d.update(active=active, supports=supports, confirmed=sorted(confirmed))
        return {k: v[1] for k, v in actions.items()}

    def _parent_hold(self, row, parents) -> None:
        blockers = [p for p in parents if p["state"] in ("hold", "historical")]
        if row["state"] == "pending" and blockers:
            if all(p.get("hold_reason") == "output_too_large" for p in blockers):
                row.update(
                    hold_reason="parent_output_too_large",
                    render_policy=self.render_policy,
                )
            elif (
                "intent" in row
                and "joined_evidence" in row
                and "hold_reason" not in row
                and all(
                    p["state"] == "hold"
                    and p.get("hold_reason") == "turn_campaign"
                    and p.get("campaign_members")
                    for p in blockers
                )
            ):
                # Only identified campaign conflicts on joined turns qualify.
                # An unmarked denial or unresolved legacy conflict never does.
                row["hold_reason"] = "campaign_parent"
        row["state"] = "hold"

    def _inspect(self) -> str:
        active = self._active()
        lines = [drafts.HEADING]
        for key, row in sorted(
            active.items(), key=lambda pair: (bool(pair[1]["parents"]), pair[0])
        ):
            if row["state"] in ("pending", "staged") and any(
                active[p]["state"] in ("hold", "historical") for p in row["parents"]
            ):
                self._parent_hold(row, [active[p] for p in row["parents"]])
            if row["state"] != "staged":
                continue
            try:
                record = drafts.inspect(self.state, key, row["rev"], row["receipt"])
                row["pages"] = len(record["files"])
                lines.append(
                    f"**{row['family']} · {key[:10]}**  \n"
                    + drafts.links(key, row["rev"], record)
                )
            except (ValueError, KeyError, OSError, TypeError):
                row["state"] = "hold"
        return "\n\n".join(lines) + "\n"

    def _stable(self, provider) -> Inventory:
        start = time.monotonic()
        inv = super()._stable(provider)
        if time.monotonic() - start > 180:
            raise Held("screening window expired")
        return inv

    def _prepare(self, run, provider):
        provider.verify_selection(self.data["coverage"])
        if not run.tasks:
            self.data["attempt_counts"] = provider.counts
            self.data["attempt_metrics"] = provider.metrics
            self._commit()
            raise Held("empty screened selection")
        if self.mode == "drafts":
            self.sizing = Sizing(self.state, override=self.facts_per_batch)
            self.render_policy = fingerprint(
                [DRAFT_RENDERER, self.sizing.override, drafts.MAX_OUTPUT]
            )
        run.tasks = self._classify(provider, run.tasks)
        if self.mode == "drafts":
            for key, row in self._active().items():
                if row["state"] == "pending" and "intent" not in row:
                    try:
                        drafts.check_minimum_size(run.tasks[key])
                    except drafts.OutputTooLarge as exc:
                        self._hold(key, exc)
        self._inspect()
        active = self._active()
        run.queue = sorted(
            (k for k, r in active.items() if r["state"] == "pending"),
            key=lambda k: (bool(active[k]["parents"]), active[k]["received"], k),
        )
        self.data.update(
            checkpoint=run.version,
            phase="tracking" if self.mode == "track" else "staging",
            scanned=int(time.time()),
            counts=provider.counts,
            metrics=provider.metrics,
            direct_facts=len(provider.units),
        )
        self.dirty = True

    def _rotation(self, run) -> Rotation | None:
        if self.mode == "track":
            return None
        # A dependency can change while the exact cited evidence is stable.
        # Plan from the new selection, then consult the private receipts. Read
        # and validate the pinned bytes only after the new parents are ready.
        root = self.state / "updates"
        if self.draft_cache is None and os.path.lexists(root / "groups.json"):
            drafts.directory(root)
            self.draft_cache = GroupCache(root)
        self.reusable.clear()
        skip = set()
        recover = set()
        for key in run.queue:
            row = self._row(key)
            if "intent" in row:
                recover.add(key)
            elif row["state"] == "staged":
                skip.add(key)
            elif self.draft_cache is not None:
                pin = self.draft_cache.key(key, run.tasks[key])
                if pin in self.draft_cache.pins:
                    self.reusable[key] = pin
                    skip.add(key)
        return Rotation(
            self.state,
            run,
            sizing=self.sizing,
            screened=True,
            correction_scopes=self.correction_scopes,
            interrupt=self.interrupt,
            skip=skip,
            recover=recover,
            # Include any parent revisions in the screened identity.
            versions={k: self._row(k)["rev"] for k in run.queue},
        )

    def _expired(self, run) -> bool:
        return self.mode == "track" or time.monotonic() - run.started >= self.seconds

    def _row(self, key) -> dict[str, Any]:
        row: dict[str, Any] = self.data["history"][self.data["active"][key]]
        return row

    def _ready(self, _run, key) -> bool:
        return all(
            p in self.prepared or self._row(p)["state"] in ("frozen", "staged")
            for p in self._row(key)["parents"]
        )

    @staticmethod
    def _verified(provider, refs: tuple[Ref, ...]) -> bool:
        answer: Answer[Evidence] = provider.resolve_snapshot(refs)
        return (
            answer.status == Status.COMPLETE
            and tuple(e.ref for e in answer.items) == refs
        )

    def _stale(self):
        raise OSError("invalid screened citation")

    def _deliver(self, _run, _provider, key, payload, _expected):
        row = self._row(key)

        def pin(receipt):
            # Bind the private bytes independently before the final rename.
            # This never advances completion or makes the bundle visible.
            row["intent"] = receipt
            row["renderer"] = DRAFT_RENDERER
            self._commit()

        pages = _run.rotation.finished
        multipart = _run.rotation.revisions[key] in _run.rotation.parts
        if key in self.reusable and self.draft_cache is not None:
            pages = self.draft_cache.read(self.reusable[key])
            refs = tuple(e.ref for e in ordered(payload))
            if any(p.citations != refs or p.origin != "derived" for p in pages):
                raise Held("mismatched cached draft citations")
            # The cache binds this exact evidence to a completed render.
            multipart = True

        def render(_key, _rows) -> tuple[Page, ...]:
            if not pages:
                raise Held("incomplete synthesis")
            return self.link_pages(pages)

        def retain():
            # Never pin a render that failed the complete Markdown size check.
            cache = self.draft_cache
            if multipart and cache is None:
                # Retain the completed analysis for a future sync, even
                # before this handoff has an approved destination.
                root = self.state / "updates"
                drafts.directory(root, create=True)
                cache = GroupCache(root)
            if cache is not None and key not in self.reusable:
                cache_key = cache.key(key, payload)
                if cache_key not in cache.pins:
                    cache.save(cache_key, pages)
                if cache.read(cache_key) != pages:
                    raise Held("conflicting completed batch")

        self.prepared[key] = drafts.stage(
            self.state,
            self.scope,
            key,
            row["rev"],
            payload,
            render,
            multipart=multipart,
            expected=row.get("intent"),
            pin=pin,
            retain=retain,
        )

    def _hold(self, key, exc):
        row = self._row(key)
        row["state"] = "hold"
        if isinstance(exc, drafts.OutputTooLarge):
            row.update(
                hold_reason="output_too_large",
                render_policy=self.render_policy,
                output_bytes=exc.size,
            )
        self.dirty = True

    def _finish(self, run, provider) -> dict[str, Any]:
        # Completion and links need a new *pair* of reads, even after a
        # crash with an intact bundle but no saved completion.
        if self.stop.exists() or self._version(self._stable(provider)) != run.version:
            raise Held("recheck required")
        provider.verify_selection(self.data["coverage"])
        if Handoff.read(self.p.path).identity != self.p.identity:
            raise Held("profile changed")
        for key, receipt in self.prepared.items():
            row = self._row(key)
            if row.pop("intent") != receipt:
                raise Held("draft intent changed")
            row.update(state="staged", receipt=receipt)
        index = self._inspect()
        self.data.update(index=digest(index), phase="index_pending", suspended=True)
        self._commit()
        drafts.write_index(self.state, index)
        self.data.update(phase="checked", suspended=False, verified=int(time.time()))
        self._commit()
        return dict(self.status(), processed=run.done)

    def _retry(self, err) -> dict[str, Any]:
        drafts.suspend(self.state)
        # A failed read cannot commit an in-flight positive selection.
        self.data = self.read()
        # Only fixed reason codes may leave the private workspace.
        reason = {
            "empty screened selection": "empty_selection",
            "no verified campaign intersection": "baseline_mismatch",
            "inventory changed during scan": "inventory_changed",
            "incomplete or unauthorized inventory": "inventory_unavailable",
            "screening window expired": "scan_timeout",
            "recheck required": "recheck_required",
            "profile changed": "configuration_changed",
        }.get(str(err), "validation_or_io")
        self.data.update(phase="retry", suspended=True, reason=reason)
        self._commit()
        return dict(self.status(), processed=0)

    def status(self) -> dict[str, Any]:
        d = self.data
        rows = self._active()
        states = Counter(r["state"] for r in rows.values())
        families = Counter(r["family"] for r in rows.values())
        counts = d.get("attempt_counts", d.get("counts", {}))
        totals = {
            k: sum(counts.get(k, {}).values())
            for k in ("excluded", "deferred", "blocked")
        }
        suspended = d["suspended"]
        if not suspended:
            try:
                suspended = (
                    digest(
                        drafts.private_file(
                            self.state / "Drafts.md", 128 * 1024**2
                        ).decode()
                    )
                    != d["index"]
                )
            except (OSError, ValueError):
                suspended = True
        phase = d["phase"]
        if self.stop.exists():
            phase = "paused"
        elif phase == "checked":
            phase = (
                "retry"
                if suspended
                else "pending"
                if states["pending"]
                else "held"
                if states["hold"]
                or d["missing"]
                or totals["blocked"]
                or totals["deferred"]
                else "current"
            )
        return {
            "schema": 1,
            "phase": phase,
            "mode": d.get("mode"),
            "reason": d.get("reason")
            or ("index_changed" if phase == "retry" else None),
            "current": phase == "current",
            "last_check": d.get("checked"),
            "last_scan": d.get("scanned"),
            "last_verified": d.get("verified"),
            "checkpoint_valid": True,
            "index_suspended": suspended,
            "retry_required": suspended or phase == "retry",
            "pending": states["pending"],
            "oldest": int(
                min(
                    (r["received"] for r in rows.values() if r["state"] == "pending"),
                    default=0,
                )
            ),
            "held": states["hold"],
            "output_too_large": sum(
                row.get("hold_reason") == "output_too_large" for row in rows.values()
            ),
            "output_limit_bytes": drafts.MAX_OUTPUT,
            "largest_rejected_bytes": max(
                (row.get("output_bytes", 0) for row in rows.values()), default=0
            ),
            "staged": states["staged"],
            "pages": sum(r["pages"] for r in rows.values() if r["state"] == "staged"),
            "listed": 0 if suspended else states["staged"],
            "missing": len(d["missing"]),
            "frozen": states["frozen"],
            "historical_review": states["historical"],
            "initial_matches": d["initial_matches"],
            "campaign_size": len(self.p.jobs),
            "sources": dict(families),
            "direct_facts": d.get("direct_facts", 0),
            "new": d.get("delta", {}).get("new", 0),
            "changed": d.get("delta", {}).get("changed", 0),
            "reasons": counts,
            **totals,
            **d.get("attempt_metrics", d.get("metrics", {})),
            "unverified_native": counts.get("blocked", {}).get("unverified_native", 0),
            "missing_receipts": counts.get("blocked", {}).get("missing_receipts", 0),
            "pending_writes": counts.get("deferred", {}).get("pending_write", 0),
            "failed_writes": counts.get("blocked", {}).get("failed_write", 0),
            "unverified_writes": counts.get("blocked", {}).get("unverified_write", 0),
            "missing_codex_receipts": counts.get("blocked", {}).get(
                "missing_codex_receipt", 0
            ),
            "empty_part_holds": counts.get("blocked", {}).get("empty_part", 0),
            "external_calls": 0,
            "external_spend": 0,
        }


def _anchor(path: Path) -> Path:
    return path.with_name("." + path.name + ".incremental")


def _locator(path, state, identity) -> dict[str, str]:
    return {
        "state": str(state),
        "identity": identity,
        "checksum": fingerprint(["locator-v1", str(path), str(state), identity]),
    }


def checked_handoff(path, state) -> Handoff:
    """Read both independent bindings under the private workspace lock."""
    p = Handoff.read(path)
    if p.state != state or load(_anchor(path)) != _locator(path, state, p.identity):
        raise Held("state binding changed")
    return p


def screened_reader(space: IncrementalWorkspace) -> InventoryReader:
    return space.p.provider().screened(
        space.p.settings["policy_sha256"],
        space.journal.plugin,
        space.data["coverage"],
        space.observe,
    )


def execute(args) -> dict[str, object]:
    """One locked pass. Only fixed categories and aggregates may reach stdout."""
    state = None
    try:
        path = Path(args.profile)
        # Never follow the profile itself to discover its locator. A replaced
        # final component must still allow withdrawal at the original path.
        independent(path.parent)
        anchor = _anchor(path)
        if args.initialize:
            if os.path.lexists(anchor):
                raise Held("profile already initialized")
            state = Handoff.read(path).state
            drafts.directory(state, create=True)
        else:
            # If the locator is missing, the profile can only locate state
            # for withdrawal. Both bindings must verify before any read.
            try:
                locator = load(anchor)
                state = independent(locator["state"])
                if locator != _locator(path, state, locator["identity"]):
                    raise Held("damaged locator")
            except (KeyError, ValueError, OSError, TypeError):
                state = independent(load(path)["state"])
        with exclusive(state):
            try:
                check_installation()
                p = (
                    Handoff.read(path)
                    if args.initialize
                    else checked_handoff(path, state)
                )
                if (
                    p.state != state
                    or not 1 <= args.batch <= 32
                    or not 1 <= args.seconds <= 360
                ):
                    raise Held("invalid limits or profile")
                space = IncrementalWorkspace(p, args.mode, args.seconds)
                space.facts_per_batch = getattr(args, "facts_per_batch", None)
                if args.initialize:
                    return space.initialize()
                space.data = space.read()
                if getattr(args, "recovery_preview", False):
                    from .recovery import preview

                    if space.stop.exists():
                        raise Held("stopped")
                    return preview(space)
                if args.status or space.stop.exists():
                    return {
                        **space.status(),
                        "batching": batch_status(state, space.facts_per_batch),
                    }
                return space.cycle(screened_reader(space), args.batch)
            except Exception:
                if args.mode:
                    drafts.suspend(state)
                raise
    except BlockingIOError:
        reason = "busy"
    except Exception:
        reason = "configuration_or_checkpoint"
    return {
        "schema": 1,
        "phase": "retry",
        "reason": reason,
        "retry_required": True,
        "external_calls": 0,
        "external_spend": 0,
        "current": False,
    }
