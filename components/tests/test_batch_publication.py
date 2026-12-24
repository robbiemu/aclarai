"""Exercise whole-library results, including consolidation and actual vault swaps."""

import json
import os
import stat
from dataclasses import replace

import pytest
from aclarai.workflow import Workspace
from aclarai_contracts import Inventory
from test_batches import document
from test_incremental import private
from test_independent_workflow import SCOPE, TRIAL, record
from test_sync import Demo


def test_interleaving_through_publish_and_next_refresh(tmp_path, monkeypatch):
    demo = Demo(tmp_path, monkeypatch, screened=True)
    demo.enable()
    demo.bank.rows.extend(document(500, 100))
    private(demo.state / "batch-policy.json", {"models": {"local": 24}})
    assert demo.run(batch=2, cycles=1)["phase"] == "catching_up"
    demo.bank.rows.extend(document(700, 60, 41))
    for _ in range(5):
        assert demo.run(batch=1, cycles=1)["phase"] == "catching_up"
    result = demo.run(batch=1, cycles=1)
    assert result["phase"] == "current" and result["pending"] == 0
    assert "suspended" not in demo.text()
    assert demo.run()["phase"] == "current"
    assert demo.run()["processed"] == 0


def test_batch_size_preserves_complete_published_evidence(tmp_path, monkeypatch):
    facts = tuple(
        replace(TRIAL, ref=replace(TRIAL.ref, unit_id=f"a{i:02}")) for i in range(25)
    )
    inventory = Inventory(
        SCOPE,
        (
            *facts,
            record(
                "second",
                "b",
                "Adaptive retries improved continuity during sustained failures.",
            ),
        ),
    )
    for size in (25, 24, 1, "auto"):
        root = tmp_path / str(size)
        root.mkdir()
        demo = Demo(root, monkeypatch)
        demo.reader.current = inventory
        first = demo.once(facts_per_batch=size, batch=1)
        assert first["phase"] == "catching_up"
        if size != 25:
            # The first source sorts before the single related measurement.
            assert first["batching"]["unfinished"] == 1
        result = demo.enable(facts_per_batch=size)
        assert result["kinds"]["concept"] == 1
        assert result["kinds"]["synthesis"] == 3
        for title in ("Adaptive retries", "Adaptive retries across sources"):
            (page,) = [
                b.decode()
                for b in demo.files().values()
                if f'title: "{title}"\n' in b.decode()
            ]
            refs = json.loads(page.split("\ncitations: ", 1)[1].splitlines()[0])
            assert len(refs) == 26 and {r["source_id"] for r in refs} == {
                "outages",
                "second",
            }
        if size == 25:
            baseline = demo.files()
        else:
            assert demo.files() == baseline


def test_workspace_lock_is_private_even_with_normal_umask(tmp_path, monkeypatch):
    demo = Demo(tmp_path, monkeypatch)
    prior = os.umask(0o022)
    try:
        with Workspace(demo.profile):
            assert stat.S_IMODE((demo.state / "lock").stat().st_mode) == 0o600
    finally:
        os.umask(prior)
    demo.enable()


def test_ordinary_reader_only_resolves_each_new_slice_before_delivery(
    tmp_path, monkeypatch
):
    demo = Demo(tmp_path, monkeypatch)
    demo.reader.current = Inventory(
        SCOPE,
        tuple(
            replace(TRIAL, ref=replace(TRIAL.ref, unit_id=f"a{i:03}"))
            for i in range(100)
        ),
    )
    calls = []
    resolve = demo.reader.resolve_evidence

    def count(refs):
        calls.append(len(refs))
        return resolve(refs)

    monkeypatch.setattr(demo.reader, "resolve_evidence", count)
    assert demo.once(facts_per_batch=24, batch=4)["phase"] == "catching_up"
    assert calls == [24, 24, 24, 24]
    assert demo.once(facts_per_batch=24, batch=1)["phase"] == "preview"
    assert calls[4] == 4 and calls[5:] == [100]


def test_later_correction_qualifies_the_whole_source_after_restart(
    tmp_path, monkeypatch
):
    demo = Demo(tmp_path, monkeypatch)
    demo.reader.current = Inventory(
        SCOPE,
        (
            record(
                "survey",
                "1",
                "The survey looked unanimous because missing ballots were omitted.",
            ),
            record(
                "survey", "2", "An audit found that the missing ballots were counted."
            ),
        ),
    )
    assert demo.once(batch=1, facts_per_batch=1)["phase"] == "catching_up"
    assert demo.enable(facts_per_batch="auto")["groups"] == 1
    text = demo.text()
    assert "An omission has not been established." in text
    assert "The missing inputs never enter" not in text


def test_availability_distinguishes_staging_and_publication(tmp_path, monkeypatch):
    demo = Demo(tmp_path, monkeypatch, screened=True)
    demo.bank.links = []
    first = demo.enable()
    assert first["published"] == first["staged"] == 1 and first["last_refresh"]
    demo.bank.rows.extend(document(500, 100) + document(700, 1, 41))
    waiting = demo.run(facts_per_batch=24, batch=2, cycles=1)
    offline = demo.once(status=True)
    for result in (waiting, offline):
        assert result["staged"] == result["awaiting_publication"] == 2
        assert result["suspended"] and result["published"] == 0
        assert result["last_refresh"] == first["last_refresh"]
    assert "suspended" in demo.text()
    live = demo.run()
    assert live["published"] == live["staged"] == 3
    assert (
        live["awaiting_publication"] == 0
        and live["last_refresh"] >= first["last_refresh"]
    )


@pytest.mark.parametrize("preflight", [True, False])
def test_size_hold_has_reason_and_only_retries_after_policy_change(
    tmp_path, monkeypatch, preflight
):
    from aclarai import drafts

    demo = Demo(tmp_path, monkeypatch, screened=True)
    demo.bank.links = []
    demo.bank.rows = demo.bank.rows[:1] + document(500, 3)
    # Exercise both the lower bound and the exact post-render byte check.
    with monkeypatch.context() as patch:
        patch.setattr(drafts, "MAX_OUTPUT", 100 if preflight else 4100)
        held = demo.once(facts_per_batch=2)
        assert held["output_too_large"] == held["held"] == 1
        assert held["largest_rejected_bytes"] > held["output_limit_bytes"]
        assert held["batching"]["turns"] == (0 if preflight else 2)
        assert held["staged"] == 0 and held["frozen"] == 1
        assert demo.once(facts_per_batch=2)["batching"]["turns"] == 0
        retried = demo.once(facts_per_batch=3)
        assert retried["held"] == 1 and retried["output_too_large"] == 1
        if not preflight:
            assert retried["batching"]["turns"] == 1
    ready = demo.enable(facts_per_batch=3)
    assert ready["staged"] == ready["published"] == 1 and not ready["held"]


@pytest.mark.parametrize(("size", "expected_turns"), [(12, 86), (128, 8)])
def test_long_source_stays_under_the_same_publication_limit(
    tmp_path, monkeypatch, size, expected_turns
):
    demo = Demo(tmp_path, monkeypatch, screened=True)
    demo.bank.links = []
    demo.bank.rows = demo.bank.rows[:1] + document(500, 1024)
    turns = 0
    for _ in range(5):
        result = demo.once(facts_per_batch=size)
        turns += result["batching"]["turns"]
        if result["phase"] != "catching_up":
            break
    assert turns == expected_turns
    assert result["phase"] == "preview"
    assert result["staged"] == 1 and not result["held"]
    size_bytes = sum(
        path.stat().st_size for path in (demo.state / "drafts").glob("*/*.md")
    )
    assert 1_000_000 < size_bytes <= 1_048_576
    approved = demo.once(facts_per_batch=size, approve=result["approval"])
    assert approved["published"] == 1
