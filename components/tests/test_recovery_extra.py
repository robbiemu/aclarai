"""Exercise the host, editor and publisher against a changing read-only authority."""

from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest
from aclarai import cli
from aclarai.profile import Profile
from aclarai.workflow import Workspace
from aclarai_contracts import Answer, Hold, Inventory, Page, Status, to_dict
from aclarai_obsidian import Conflict, basename
from test_independent_workflow import (
    COMPARISON,
    GATE,
    MONITOR,
    SCOPE,
    TRIAL,
    Reader,
    profile,
    record,
    snapshot,
)


def contents(ws):
    return {name: raw for name, (raw, _) in snapshot(ws).items()}


@pytest.mark.parametrize("when", ["scanning", "publishing"])
def test_late_correction_caught_before_settlement_and_after_restart(
    tmp_path, monkeypatch, when
):
    notes = {"gate": GATE}
    config = profile(tmp_path / "live", notes)
    reader = Reader(MONITOR, TRIAL)
    interim = replace(MONITOR, ref=replace(MONITOR.ref, revision="r2"))
    corrected = replace(
        MONITOR,
        ref=replace(MONITOR.ref, revision="r3"),
        text=MONITOR.text + " Only reporting devices were counted.",
    )
    late = replace(
        record("beacons", "late", "The outage lasted only two seconds."),
        observed_at="1999-03-12T11:00:00Z",
    )
    final = Inventory(SCOPE, (late, TRIAL, corrected), cursor="1")
    with Workspace(config) as ws:
        initial = ws.cycle(reader, 1)
        assert initial["phase"] == "catching_up"
        settled = ws.cycle(reader, 1)
        assert settled["phase"] == "settled"
        (original,) = ws.review()
        before = snapshot(ws)
        independent = {k: v for k, v in before.items() if b'"outages"' in v[0]}
        assert independent
        reader.current = Inventory(SCOPE, (interim, TRIAL), cursor="99")

        # A late extractor can fill in a much older observation after a read
        # or between the last file replacement and the settlement check.
        owner, name = (reader, "inventory") if when == "scanning" else (ws, "_emit")
        read_or_publish = getattr(owner, name)

        def advance(*args):
            value = read_or_publish(*args)
            reader.current = final
            return value

        monkeypatch.setattr(owner, name, advance)
        interrupted = ws.cycle(reader, 1)
        assert interrupted["phase"] == "retry"
        assert interrupted["checkpoint"] == settled["checkpoint"]
        assert not ws.review()
        if when == "scanning":
            assert snapshot(ws) == before

    with Workspace(config) as restarted:
        result = restarted.cycle(Reader(*final.evidence), 1)
        assert result["phase"] == "settled"
        assert result["checkpoint"] != settled["checkpoint"]
        assert independent.items() <= snapshot(restarted).items()
        (review,) = restarted.review()
        assert review["approval"] != original["approval"]
        assert review["group"]["edits"][0]["citations"] == [to_dict(corrected.ref)]
        pages = contents(restarted)
        assert any(late.text.encode() in raw for raw in pages.values())
        assert restarted.cycle(Reader(*final.evidence), 1)["processed"] == 0

    with Workspace(profile(tmp_path / "fresh", notes)) as fresh:
        assert fresh.cycle(Reader(*final.evidence), 5)["phase"] == "settled"
        assert contents(fresh) == pages
        assert fresh.review() == [review]


def test_batch_counts_failed_attempts_and_resumes_fairly(tmp_path, monkeypatch):
    blocked = [record(f"bad-{i}", f"unknown-{i}", "placeholder") for i in range(4)]
    reader = Reader(*blocked, TRIAL)
    config = profile(tmp_path)
    attempts = []
    emit = Workspace._emit

    def observed(ws, key, payload):
        attempts.append(key)
        return emit(ws, key, payload)

    monkeypatch.setattr(Workspace, "_emit", observed)
    for index in range(5):
        with Workspace(config) as restarted:
            result = restarted.cycle(reader, 1)
            assert len(attempts) == index + 1
            assert result["phase"] == ("held" if index == 4 else "catching_up")
            assert len(result["holds"]) == min(index + 1, 4)
    assert attempts == [f"source/bad-{i}" for i in range(4)] + ["source/outages"]
    assert result["processed"] == 1 and result["remaining"] == 4
    with Workspace(config) as ws:
        assert ws.cycle(reader, 2)["phase"] == "catching_up"
        assert len(attempts) == 7
        assert ws.cycle(reader, 2)["phase"] == "held"
        assert len(attempts) == 9
        assert ws.cycle(reader, 1)["phase"] == "catching_up"
        # A new inventory invalidates the previous round of held attempts.
        fixed = [
            replace(e, text=TRIAL.text, ref=replace(e.ref, revision="r2"))
            for e in blocked
        ]
        fresh = ws.cycle(Reader(*fixed, TRIAL), 4)
        assert fresh["phase"] == "settled" and fresh["processed"] == 4
        assert fresh["holds"] == {}


def test_verification_hold_survives_a_batch_boundary(tmp_path):
    reader = Reader(MONITOR, TRIAL)
    original = reader.resolve_evidence
    reader.resolve_evidence = lambda _refs: Answer(Status.INCOMPLETE)
    config = profile(tmp_path)
    with Workspace(config) as ws:
        first = ws.cycle(reader, 1)
        assert first["phase"] == "catching_up" and first["processed"] == 0
    reader.resolve_evidence = original
    with Workspace(config) as ws:
        held = ws.cycle(reader, 1)
        assert held["phase"] == "held" and held["lineage_checkpoint"] is None
        assert held["holds"] == {"source/beacons": "changed before publication"}
        verified = ws.cycle(reader, 1)
        assert verified["phase"] == "settled"
        assert verified["lineage_checkpoint"] == verified["checkpoint"]


@pytest.mark.parametrize("operation", ["inventory", "resolve_evidence"])
def test_backfill_backs_off_on_pressure_then_finishes(tmp_path, monkeypatch, operation):
    profile(tmp_path, {"gate": GATE})
    reader = Reader(MONITOR, TRIAL)
    read = getattr(reader, operation)
    attempts = []
    reports = []
    elapsed = 0

    def throttled(*args):
        attempts.append(elapsed)
        if len(attempts) <= 2:
            if operation == "inventory":
                return Inventory(
                    SCOPE, (), complete=False, holds=(Hold("inventory", "throttled"),)
                )
            return Answer(Status.FAILED, reason="service throttled")
        return read(*args)

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds

    monkeypatch.setattr(reader, operation, throttled)
    monkeypatch.setattr(Profile, "connect", lambda _: nullcontext(reader))
    monkeypatch.setattr(
        cli, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep)
    )
    monkeypatch.setattr(cli, "emit", reports.append)
    monkeypatch.setattr(cli.signal, "signal", lambda *_: None)
    result = cli.run(
        SimpleNamespace(
            profile=tmp_path / "profile.json",
            command="backfill",
            batch=5,
            cycles=4,
            interval=1,
            follow=False,
        )
    )
    assert result["phase"] == "settled"
    assert result["completed"] == 2 and len(result["pending"]) == 1
    assert len(reports) >= 2
    assert all(r["phase"] == "retry" and not r["checkpoint"] for r in reports[:2])
    assert 0 < attempts[1] - attempts[0] < attempts[2] - attempts[1]


@pytest.mark.parametrize("status", [Status.STALE, Status.INCOMPLETE, Status.COMPLETE])
def test_approval_requires_exact_citation_resolution(tmp_path, status):
    reader = Reader(MONITOR, TRIAL)
    config = profile(tmp_path, {"gate": GATE})
    with Workspace(config) as ws:
        ws.cycle(reader, 5)
        (review,) = ws.review()
        # The listing still has the old revision. A direct read no longer
        # confirms it, including the case of a nominally complete empty result.
        reader.resolve_evidence = lambda _: Answer(status)
        with pytest.raises(Conflict):
            ws.apply(reader, review["approval"])
        assert (config.vault / "gate.md").read_text() == GATE
        assert not ws.status()["applied"]


def test_existing_conflict_blocks_entire_linked_publication(tmp_path):
    config = profile(tmp_path, {"gate": GATE})
    with Workspace(config) as ws:
        assert ws.cycle(Reader(MONITOR), 5)["phase"] == "settled"
        old = contents(ws)
        (topic,) = [
            ws.pub.generated / name
            for name, raw in old.items()
            if b'kind: "topic"' in raw
        ]
        topic.write_bytes(old[topic.name] + b"\n\nManual correction in progress.")
        before = snapshot(ws)
        revised = replace(
            MONITOR,
            ref=replace(MONITOR.ref, revision="r2"),
            text=MONITOR.text + " Only reporting devices were counted.",
        )
        reader = Reader(revised)
        assert ws.cycle(reader, 5)["holds"]
        assert not ws.review()
        assert snapshot(ws) == before

    with Workspace(config) as restarted:
        topic.write_bytes(old[topic.name])
        assert restarted.cycle(reader, 5)["phase"] == "settled"
        after = contents(restarted)
        assert after.keys() == old.keys()
        assert all(after[name] != old[name] for name in old)
        assert restarted.cycle(reader, 5)["processed"] == 0


def test_reflowed_annotation_excluded_without_hiding_other_paragraphs(tmp_path):
    reader = Reader(MONITOR)
    config = profile(tmp_path, {"gate": GATE})
    with Workspace(config) as ws:
        ws.cycle(reader, 5)
        (review,) = ws.review()
        assert ws.apply(reader, review["approval"]) == "applied"
        note = config.vault / "gate.md"
        applied = note.read_text()
        assert "<!-- aclarai:review" in applied
        independent = "Recheck the build duration next week."
        note.write_text(applied.replace(" <!--", "\n<!--") + "\n\n" + independent)
        assert [p.text for p in ws.pub.passages()] == [independent]


def test_rollback_after_independent_edit_does_not_resubmit_same_group(tmp_path):
    config = profile(tmp_path, {"gate": GATE})
    reader = Reader(MONITOR)
    note = config.vault / "gate.md"
    preface = "Build duration is tracked separately.\n\n"
    with Workspace(config) as ws:
        ws.cycle(reader, 5)
        (review,) = ws.review()
        assert ws.apply(reader, review["approval"]) == "applied"
        note.write_text(preface + note.read_text())
        assert ws.rollback(review["approval"]) == "rolled_back"
    with Workspace(config) as restarted:
        assert restarted.cycle(reader, 5)["phase"] == "settled"
        assert note.read_text() == preface + GATE
        assert not restarted.review()
        revised = replace(MONITOR, ref=replace(MONITOR.ref, revision="r2"))
        restarted.cycle(Reader(revised), 5)
        (updated,) = restarted.review()
        assert updated["approval"] != review["approval"]


def test_renamed_human_target_flags_links_without_rewriting_other_notes(tmp_path):
    config = profile(tmp_path, COMPARISON)
    reader = Reader(TRIAL)
    with Workspace(config) as ws:
        ws.cycle(reader, 5)
        (review,) = ws.review()
        approval = review["approval"]
        assert ws.apply(reader, approval) == "applied"
        original = config.vault / "Vary.md"
        moved = original.rename(config.vault / "Vary slowly.md")
        after = {p: p.read_bytes() for p in config.vault.glob("*.md")}
        assert any(b"[[Vary|" in raw for raw in after.values())
        assert "edit/" + approval in ws.cycle(reader, 5)["holds"]
        with pytest.raises(Conflict):
            ws.rollback(approval)
        assert all(p.read_bytes() == raw for p, raw in after.items())
        moved.rename(original)
        assert ws.cycle(reader, 5)["phase"] == "settled"
        assert ws.rollback(approval) == "rolled_back"


@pytest.mark.parametrize(
    "copied",
    [
        replace(MONITOR, tags=(*SCOPE.tags, "hindsight-generated")),
        replace(MONITOR, tags=(*SCOPE.tags, "aclarai-generated")),
        replace(MONITOR, text=MONITOR.text + " <!-- aclarai-generated -->"),
        replace(MONITOR, text=MONITOR.text + " <!-- aclarai:review 1234567890abcd -->"),
    ],
    ids=["generated-tag", "chat-tag", "chat-marker", "review-annotation"],
)
def test_copied_output_cannot_become_new_evidence(tmp_path, copied):
    with Workspace(profile(tmp_path, {"gate": GATE})) as ws:
        reader = Reader(TRIAL)
        ws.cycle(reader, 5)
        clean = snapshot(ws)
        assert clean
        summary = replace(
            record("summary", "overview", "Only devices that responded were counted."),
            kind="observation",
            sources=(TRIAL.ref, copied.ref),
        )
        reader.current = Inventory(SCOPE, (TRIAL, copied, summary), pages=(STOCK,))
        assert ws.cycle(reader, 5)["holds"]
        assert not ws.review()
        assert snapshot(ws) == clean


STOCK = Page(
    "display",
    "Display audit",
    "The aggregate excluded beacons that stopped transmitting.",
    "synthesis",
    (MONITOR.ref,),
    (*SCOPE.tags, "type:synthesis", "instrumentation"),
    "stock",
    "r1",
)


@pytest.mark.parametrize("prior", ["completed", "interrupted", "ambiguous"])
def test_legacy_observation_files_keep_exact_support_or_hold(tmp_path, prior):
    """Private 1.x groups used the provider's observation ID for the filename."""
    config = profile(tmp_path)
    observation = replace(
        record("summary", "new-id", "The two results invite a comparison."),
        kind="observation",
        sources=(TRIAL.ref, MONITOR.ref),
    )
    reader = Reader(MONITOR, TRIAL, observation)
    with Workspace(config) as ws:
        assert ws.cycle(Reader(MONITOR, TRIAL), 10)["phase"] == "settled"
        keys = ["observation/old-id"]
        if prior == "ambiguous":
            keys.append("observation/other")
        for key in keys:
            entry = ws._emit(key, (MONITOR, TRIAL))
            pairs = [[e.ref.source_id, e.ref.unit_id] for e in (MONITOR, TRIAL)]
            if prior == "interrupted":
                ws.data["intents"][key] = pairs
            else:
                ws.data["completed"][key] = dict(entry, dependencies=pairs)
        ws.save()
        original = snapshot(ws)
    with Workspace(config) as restarted:
        result = restarted.cycle(reader, 10)
        assert snapshot(restarted) == original
        assert not any(
            k.startswith("observation-set/") for k in restarted.data["completed"]
        )
        if prior == "ambiguous":
            assert result["phase"] == "held"
            assert set(result["holds"]) == set(keys)
            assert set(result["holds"].values()) == {
                "ambiguous legacy observation links"
            }
        else:
            assert result["phase"] == "settled" and not result["holds"]
            assert not restarted.data["intents"]
            assert restarted.cycle(reader, 10)["processed"] == 0
        assert snapshot(restarted) == original


def test_stock_rename_holds_withdrawal_and_verified_recovery(tmp_path):
    reader = Reader(MONITOR)
    reader.current = replace(reader.current, pages=(STOCK,))
    config = profile(tmp_path, {"gate": GATE})
    with Workspace(config) as ws:
        initial = ws.cycle(reader, 5)
        assert initial["phase"] == "settled"
        (review,) = ws.review()
        before = snapshot(ws)
        name = basename(SCOPE, STOCK) + ".md"
        raw = before[name][0]
        assert all(t.encode() in raw for t in (*STOCK.tags, "hindsight-generated"))
        assert sha256(STOCK.body.encode()).hexdigest().encode() in raw
        renamed = replace(STOCK, title="Telemetry", revision="r2")
        reader.current = replace(reader.current, pages=(renamed,), cursor="renamed")
        cosmetic = ws.cycle(reader, 5)
        assert cosmetic["phase"] == "settled" and not cosmetic["holds"]
        assert cosmetic["processed"] == 0
        assert cosmetic["checkpoint"] == initial["checkpoint"]
        assert ws.review() == [review]
        assert snapshot(ws) == before
        for reason in ("stale", "failed refresh", "history unavailable"):
            reader.current = Inventory(
                SCOPE, (MONITOR,), holds=(Hold(STOCK.id, reason),)
            )
            assert ws.cycle(reader, 5)["holds"]["page/" + STOCK.id] == reason
            assert snapshot(ws) == before
            assert all(name[:-3] not in entry["diff"] for entry in ws.review())

    with Workspace(config) as restarted:
        reader.current = Inventory(SCOPE, ())
        withdrawn = restarted.cycle(reader, 5)
        assert "deletion" in withdrawn["holds"]["page/" + STOCK.id]
        assert not restarted.review()
        assert snapshot(restarted) == before
        restored = replace(
            renamed,
            revision="r3",
            body="The tally included only beacons that responded during the outage.",
        )
        reader.current = Inventory(SCOPE, (MONITOR,), pages=(restored,))
        recovered = restarted.cycle(reader, 5)
        assert recovered["phase"] == "settled" and not recovered["holds"]
        after = snapshot(restarted)
        assert after.keys() == before.keys()
        assert {key for key in before if before[key] != after[key]} == {name}
        assert restored.body.encode() in after[name][0]
        assert restarted.review() == [review]
        assert restarted.cycle(reader, 5)["processed"] == 0
        assert snapshot(restarted) == after


def test_stock_going_stale_during_resolution_cannot_replace_good_bytes(tmp_path):
    config = profile(tmp_path)
    reader = Reader(MONITOR)
    reader.current = replace(reader.current, pages=(STOCK,))
    with Workspace(config) as ws:
        assert ws.cycle(reader, 5)["phase"] == "settled"
        old = contents(ws)
        assert any(STOCK.body.encode() in raw for raw in old.values())
        newer = replace(STOCK, body="A provisional interpretation.", revision="r2")
        reader.current = replace(reader.current, pages=(newer,))
        resolve = reader.resolve_evidence

        def invalidate(refs):
            # All citations remain valid, but the backing model goes stale
            # after the inventory reads and before any output replacement.
            reader.current = Inventory(
                SCOPE, (MONITOR,), holds=(Hold(STOCK.id, "stale"),)
            )
            return resolve(refs)

        reader.resolve_evidence = invalidate
        assert ws.cycle(reader, 5)["phase"] in {"retry", "held"}
    with Workspace(config) as restarted:
        assert restarted.cycle(reader, 5)["holds"]["page/" + STOCK.id] == "stale"
        assert contents(restarted) == old


def test_refresh_omitting_one_withdrawn_citation_is_held(tmp_path):
    reader = Reader(MONITOR, TRIAL)
    original = replace(
        STOCK,
        body=STOCK.body + " " + TRIAL.text,
        citations=(MONITOR.ref, TRIAL.ref),
    )
    reader.current = replace(reader.current, pages=(original,))
    with Workspace(profile(tmp_path, {"gate": GATE})) as ws:
        assert ws.cycle(reader, 5)["phase"] == "settled"
        before = snapshot(ws)
        # The surviving citation resolves, so checking the new Page alone
        # would silently discard the dependency that was retracted.
        shorter = replace(
            original, body=TRIAL.text, citations=(TRIAL.ref,), revision="r2"
        )
        reader.current = Inventory(SCOPE, (TRIAL,), pages=(shorter,))
        assert "page/" + STOCK.id in ws.cycle(reader, 5)["holds"]
        assert snapshot(ws) == before
        assert not ws.review()


def test_stock_refresh_cannot_silently_redirect_an_approved_link(tmp_path):
    reader = Reader(MONITOR, TRIAL)
    reader.current = replace(reader.current, pages=(STOCK,))
    config = profile(tmp_path, {"gate": GATE})
    with Workspace(config) as ws:
        ws.cycle(reader, 5)
        (review,) = ws.review()
        approval = review["approval"]
        assert ws.apply(reader, approval) == "applied"
        gate = (config.vault / "gate.md").read_text()
        (target,) = [p for p in ws.pub.generated.glob("*.md") if p.stem in gate]
        assert MONITOR.ref.unit_id in target.read_text()
        # The old fact remains valid. Only the Page's grounding changed.
        unrelated = replace(
            STOCK, body=TRIAL.text, citations=(TRIAL.ref,), revision="r2"
        )
        reader.current = replace(reader.current, pages=(unrelated,))
        result = ws.cycle(reader, 5)
        assert (config.vault / "gate.md").read_text() == gate
        assert (
            MONITOR.ref.unit_id in target.read_text()
            or "edit/" + approval in result["holds"]
        )
