from dataclasses import replace

import pytest
from aclarai.workflow import Workspace
from aclarai_contracts import Hold, Inventory
from test_independent_workflow import (
    GATE,
    MONITOR,
    SCOPE,
    TRIAL,
    Reader,
    profile,
    snapshot,
)


def native(item, unit):
    return replace(
        item,
        ref=replace(item.ref, unit_id=unit),
        metadata={"hindsight": {"type": "world"}},
    )


@pytest.mark.parametrize("block", ["invalidation", "partial", "applied", None])
def test_whole_document_reextraction(tmp_path, block):
    old = native(MONITOR, "old")
    old2 = native(MONITOR, "also-old")
    new = native(
        replace(MONITOR, text=MONITOR.text + " The outage lasted five minutes."), "new"
    )
    config = profile(tmp_path, {"gate": GATE})
    with Workspace(config) as ws:
        initial = Reader(old, old2, TRIAL)
        ws.cycle(initial, 10)
        before = snapshot(ws)
        (review,) = ws.review()
        if block == "applied":
            ws.apply(initial, review["approval"])
        current = Reader(new, TRIAL)
        if block == "partial":
            current.current = Inventory(SCOPE, (new, TRIAL, old2))
        if block == "invalidation":
            current.current = replace(
                current.current, holds=(Hold("old", "inactive citation"),)
            )
        result = ws.cycle(current, 10)
        if block:
            assert result["holds"] and snapshot(ws) == before
            return
        assert result["phase"] == "settled" and result["processed"] == 1
        assert result["superseded_for_review"]
        archived = {
            p.name: p.read_bytes() for p in (config.state / "superseded").glob("*/*.md")
        }
        assert archived and all(
            before[name][0] == data for name, data in archived.items()
        )
        (refreshed,) = ws.review()
        assert refreshed["approval"] != review["approval"]
        assert {e["ref"]["unit_id"] for e in refreshed["evidence"]} == {"new"}
        assert ws.cycle(current, 10)["processed"] == 0
        assert before.keys() == snapshot(ws).keys()
