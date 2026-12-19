"""A reviewed succession records lineage without authorizing publication or edits."""

from dataclasses import replace

import pytest
from aclarai.workflow import Held, Workspace
from aclarai_contracts import to_dict
from test_independent_workflow import GATE, MONITOR, Reader, profile, snapshot
from test_reextraction import native

SOURCE = MONITOR.ref.source_id
OLD = native(MONITOR, "old")
CORRECTED = native(replace(MONITOR, conditions="Only in the staging trial."), "new")


def decide(ws, reader, relation, removed, added):
    draft = ws.lineage(SOURCE)
    before = [item.ref.unit_id for item in removed]
    after = [item.ref.unit_id for item in added]
    assert set(draft["pending"]) == set(before)
    assert ws.status()["lineage_for_review"] == {SOURCE: len(before)}

    result = ws.relate(reader, SOURCE, draft["head"], relation, before, after)
    view = ws.lineage(SOURCE)
    assert view["head"] == result["head"] != draft["head"]
    assert not view["pending"] and not ws.status()["lineage_for_review"]
    assert view["history"][:-1] == draft["history"]
    assert view["current"] == draft["current"]
    (link,) = view["history"][-1]["relations"]
    assert link["relation"] == relation

    # Corrections, splits, merges and withdrawals must never redirect an old ID.
    previous = draft["history"][-2]["facts"]
    for side, items, facts in (
        ("predecessors", removed, previous),
        ("successors", added, view["current"]),
    ):
        endpoints = {entry["ref"]["unit_id"]: entry for entry in link[side]}
        assert set(endpoints) == {item.ref.unit_id for item in items}
        for item in items:
            (fact,) = (row for row in facts if row["evidence"] == to_dict(item))
            endpoint = endpoints[item.ref.unit_id]
            assert endpoint["ref"] == to_dict(item.ref)
            assert endpoint["identity"]["id"] == fact["id"]
            if side == "predecessors":
                with pytest.raises(Held):
                    ws.resolve_identity(reader, SOURCE, fact["id"])
            else:
                assert ws.resolve_identity(reader, SOURCE, fact["id"]) == fact


@pytest.mark.parametrize("relation", ["merge", "split"])
def test_one_to_many_and_many_to_one_require_explicit_review(tmp_path, relation):
    whole = (
        native(replace(MONITOR, text="The console stores results and logs."), "both"),
    )
    parts = tuple(
        native(replace(MONITOR, text=f"The console stores {name}."), name)
        for name in ("results", "logs")
    )
    old, new = (parts, whole) if relation == "merge" else (whole, parts)
    current = Reader(*new)
    with Workspace(profile(tmp_path)) as ws:
        assert ws.cycle(Reader(*old), 5)["phase"] == "settled"
        assert ws.cycle(current, 5)["phase"] == "settled"
        draft = ws.lineage(SOURCE)
        assert not draft["history"][-1]["relations"]
        with pytest.raises(ValueError):
            ws.relate(
                current,
                SOURCE,
                draft["head"],
                "correction",
                [e.ref.unit_id for e in old],
                [e.ref.unit_id for e in new],
            )
        assert ws.lineage(SOURCE) == draft
        decide(ws, current, relation, old, new)


def test_changed_context_needs_correction_even_with_occurrence_confirmation(tmp_path):
    current = Reader(CORRECTED)
    with Workspace(profile(tmp_path)) as ws:
        ws.cycle(Reader(OLD), 5)
        ws.cycle(current, 5)
        draft = ws.lineage(SOURCE)
        (proposal,) = draft["history"][-1]["relations"]
        assert proposal["relation"] == "candidate"
        with pytest.raises(ValueError):
            ws.relate(
                current,
                SOURCE,
                draft["head"],
                "same",
                ["old"],
                ["new"],
                confirm_occurrence=True,
            )
        assert ws.lineage(SOURCE) == draft
        decide(ws, current, "correction", (OLD,), (CORRECTED,))


def test_last_fact_withdrawal_keeps_last_good_output_and_deletion_hold(tmp_path):
    empty = Reader()
    with Workspace(profile(tmp_path)) as ws:
        ws.cycle(Reader(OLD), 5)
        pages = snapshot(ws)
        assert pages
        held = ws.cycle(empty, 5)
        assert "source/" + SOURCE in held["holds"]
        assert not ws.lineage(SOURCE)["current"]
        decide(ws, empty, "withdrawn", (OLD,), ())
        assert ws.status()["holds"] == held["holds"]
        assert ws.cycle(empty, 5)["holds"] == held["holds"]
        assert snapshot(ws) == pages


@pytest.mark.parametrize("block", ["partial", "applied"])
def test_correction_cannot_release_publication_or_applied_edit_holds(tmp_path, block):
    survivor = native(replace(MONITOR, text="The outage lasted five minutes."), "kept")
    kept = (survivor,) if block == "partial" else ()
    initial, current = Reader(OLD, *kept), Reader(CORRECTED, *kept)
    config = profile(tmp_path, {"gate": GATE})
    note = config.vault / "gate.md"
    with Workspace(config) as ws:
        ws.cycle(initial, 5)
        if block == "applied":
            (review,) = ws.review()
            assert ws.apply(initial, review["approval"]) == "applied"
        pages, original = snapshot(ws), note.read_bytes()
        held = ws.cycle(current, 5)
        assert "source/" + SOURCE in held["holds"]
        if block == "applied":
            assert "edit/" + review["approval"] in held["holds"]
        else:
            with pytest.raises(ValueError):
                ws.relate(
                    current,
                    SOURCE,
                    ws.lineage(SOURCE)["head"],
                    "correction",
                    ["old"],
                    ["kept"],
                )
        decide(ws, current, "correction", (OLD,), (CORRECTED,))
        assert ws.status()["holds"] == held["holds"]
        assert ws.cycle(current, 5)["holds"] == held["holds"]
        assert snapshot(ws) == pages
        assert note.read_bytes() == original
        if block == "applied":
            ((_, group),) = ws.pub.history()
            assert group.edits[0].citations == (OLD.ref,)
