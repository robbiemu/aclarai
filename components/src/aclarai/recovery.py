"""Aggregate-only rehearsal of screened discovery. No delivery or campaign writes."""

from collections import Counter, defaultdict
from math import ceil

from . import api_policy, budget
from .sizing import Sizing
from .workflow import Held, fingerprint, work


def _estimate(sources, target, correction_scopes) -> dict[str, object]:
    """Use the paid adapter's split and prompt limits without opening a ledger.

    This is a what-if estimate before any egress authorization. Never infer
    that a historical or newly admitted group may be sent to a model.
    """
    calls = likely = reserved = omitted = documents = 0
    for records in sources:
        # A joined reading is a single correction boundary. The ordinary
        # budget planner still starts a new request at each physical source.
        by_document = defaultdict(list)
        for e in records:
            by_document[e.ref.source_id].append(e)
        documents += len(by_document)
        chunks = [
            chunk
            for rows in by_document.values()
            for chunk in budget._chunks(tuple(rows), target)
        ]
        if (
            not chunks
            or sum(map(len, chunks)) != len(records)
            or any(
                budget.SCREEN.search(field)
                for e in records
                for field in (e.text, e.conditions)
            )
            or budget.requires_correction(records, correction_scopes=correction_scopes)
        ):
            omitted += 1
            continue
        prompts = [
            prompt for chunk in chunks if (prompt := budget._keyed_prompt(chunk))
        ]
        if len(prompts) != len(chunks):
            omitted += 1
            continue
        for prompt in prompts:
            calls += 1
            likely += (
                ceil(len(prompt.encode()) / 3) + 32
            ) * api_policy.INPUT + 384 * api_policy.OUTPUT
            reserved += api_policy.reserve_cost(prompt)
    return {
        "model": api_policy.MODEL,
        "grouping": "physical_document",
        "documents": documents,
        "maximum_applies_to": "priced_requests_only",
        "facts_per_batch": target,
        "calls": calls,
        "unpriced_sources": omitted,
        "estimated_usd": f"{likely / 1e9:.9f}",
        "maximum_usd": f"{reserved / 1e9:.9f}",
        "authorized_usd": "0.00",
    }


def preview(space) -> dict[str, object]:
    """Exercise normal coverage and classification against the locked snapshot."""
    from .incremental import checked_handoff

    def observe(negative):
        # New vetoes apply to both reads of this rehearsal. The live worker
        # will run its own screening, including durable negative coverage.
        space.data["coverage"] = negative

    original = fingerprint(space.data)
    p = space.p
    provider = p.provider().screened(
        p.settings["policy_sha256"],
        space.journal.plugin,
        space.data["coverage"],
        observe,
    )
    inv = space._stable(provider)
    provider.verify_selection(space.data["coverage"])
    prior = {row["key"] for row in space.data["history"].values()}
    known = set(space.data["history"])
    current_tasks = dict(work(inv))
    if not current_tasks:
        # The live planner preserves the existing checkpoint on an empty scan.
        return {
            "schema": 1,
            "phase": "retry",
            "reason": "empty_selection",
            "current": False,
            "retry_required": True,
            "reasons": provider.counts,
            "missing": len(space.data["missing"]),
            "external_calls": 0,
            "external_spend": 0,
        }
    tasks = space._classify(provider, current_tasks)
    space._inspect()
    active = space._active()
    fresh = {key for key, rid in space.data["active"].items() if rid not in known}
    # Never propose another request for a previously seen revision or an
    # updated document. Frozen also includes attempts with unknown outcomes.
    new = {key for key in fresh if key not in prior}
    direct = [
        tasks[key]
        for key in sorted(new)
        if not active[key]["parents"]
        and active[key]["state"] in ("pending", "historical")
    ]
    current = Counter(row["state"] for row in active.values())
    selected = Counter(active[k]["state"] for k in new)
    target = Sizing(
        space.state, api_policy.MODEL, override=space.facts_per_batch, effort="none"
    ).target
    price = _estimate(direct, target, space.correction_scopes)
    if (
        space.stop.exists()
        or checked_handoff(p.path, space.state).identity != p.identity
        or fingerprint(space.read()) != original
    ):
        raise Held("changed during preview")
    return {
        "schema": 1,
        "phase": "preview",
        "current": False,
        "direct_facts": len(provider.units),
        "checkpoint_reused": len(active) - len(fresh),
        "changed_revisions": len(fresh) - len(new),
        "missing": len(space.data["missing"]),
        "groups": dict(current),
        "newly_selected": dict(selected),
        "newly_selected_sources": sum(not active[k]["parents"] for k in new),
        "newly_selected_comparisons": sum(bool(active[k]["parents"]) for k in new),
        "newly_selected_facts": sum(
            len(tasks[k]) for k in new if not active[k]["parents"]
        ),
        "review_sources": len(direct),
        "review_facts": sum(map(len, direct)),
        "duplicate_copies": provider.counts["excluded"]["duplicate_copy"],
        "reasons": provider.counts,
        "source_cost_scenario": price,
        "external_calls": 0,
        "external_spend": 0,
    }
