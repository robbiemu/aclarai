"""Continuity must never be usable as an alternative authority for a citation."""

import json
from contextlib import nullcontext
from dataclasses import replace

import pytest
from aclarai import cli
from aclarai.profile import Profile
from aclarai.workflow import Held, Workspace
from aclarai_contracts import Answer, Hold, Inventory, Status, to_dict
from aclarai_obsidian import Conflict
from test_independent_workflow import (
    GATE,
    MONITOR,
    SCOPE,
    TRIAL,
    Reader,
    profile,
    snapshot,
)
from test_reextraction import native

DOC = MONITOR.ref.source_id
FIRST = native(MONITOR, "A")
SECOND = native(MONITOR, "B")
THIRD = native(MONITOR, "C")


class Attested(Reader):
    def __init__(self, *items, proof="trusted-occurrence"):
        super().__init__(*items)
        self.proof = proof

    def verified_occurrences(self, inventory):
        return {item.ref: self.proof for item in inventory.evidence}


def advance(ws, reader):
    result = ws.cycle(reader, 10)
    assert result["phase"] == "settled", result
    return ws.lineage(DOC)


def logical(view):
    return view["current"][0]["id"]


def test_automatic_continuity_only_with_independent_attestation(tmp_path):
    config = profile(tmp_path, {"gate": GATE})
    with Workspace(config) as ws:
        first = advance(ws, Attested(FIRST))
        (original,) = ws.review()
        logical_id = logical(first)
        for item in (SECOND, THIRD):
            current = Attested(item)
            view = advance(ws, current)
            assert logical(view) == logical_id and not view["pending"]
            assert view["history"][-1]["relations"][0]["relation"] == "same"
            assert "trusted-occurrence" not in str(view)
            assert ws.resolve_identity(current, DOC, logical_id)["evidence"] == to_dict(
                item
            )
            (review,) = ws.review()
            assert review["approval"] != original["approval"]
            assert review["evidence"][0]["ref"] == to_dict(item.ref)
            with pytest.raises(Conflict):
                ws.apply(current, original["approval"])
        assert len(view["history"]) == 3
        assert (config.vault / "gate.md").read_text() == GATE
    with Workspace(config) as ws:
        assert advance(ws, current) == view
        with pytest.raises(ValueError):
            ws.resolve_identity(Attested(THIRD, proof="different"), DOC, logical_id)


def test_pending_survives_append_and_manual_review_cannot_transfer_approval(tmp_path):
    config = profile(tmp_path, {"gate": GATE})
    with Workspace(config) as ws:
        first = advance(ws, Reader(FIRST))
        (original,) = ws.review()
        second = advance(ws, Reader(SECOND))
        assert second["pending"] == ["A"]
        assert logical(second) != logical(first)
        new_item = native(replace(MONITOR, text="The lab opens on Tuesday."), "D")
        reader = Reader(SECOND, new_item)
        third = advance(ws, reader)
        assert third["pending"] == ["A"]
        assert third["history"][-1]["relations"][0]["relation"] == "candidate"
        with pytest.raises(Held):
            ws.relate(reader, DOC, second["head"], "same", ["A"], ["B"], True)
        with pytest.raises(ValueError):
            ws.relate(reader, DOC, third["head"], "same", ["A"], ["B"])
        with pytest.raises(ValueError):
            ws.relate(reader, DOC, third["head"], "correction", ["A"], ["D"])
        saved = snapshot(ws)
        pending = ws.review()
        result = ws.relate(reader, DOC, third["head"], "same", ["A"], ["B"], True)
        assert result["pending"] == 0
        assert ws.review() == pending and snapshot(ws) == saved
        assert ws.resolve_identity(reader, DOC, logical(first))["evidence"] == to_dict(
            SECOND
        )
        with pytest.raises(Held):
            ws.resolve_identity(reader, DOC, logical(second))
        with pytest.raises(Conflict):
            ws.apply(reader, original["approval"])
        with pytest.raises(Held):
            ws.relate(reader, DOC, third["head"], "same", ["A"], ["B"], True)
    with Workspace(config) as ws:
        current = advance(ws, reader)
        assert current["history"][:-1] == third["history"]
        assert current["head"] == result["head"]
        assert logical(current) == logical(first)
        assert current["history"][-1]["origin"] == "review"
        assert not current["pending"]


def test_same_uuid_correction_and_distinct_outstanding_revisions(tmp_path):
    edited = replace(
        FIRST,
        ref=replace(FIRST.ref, revision="r2"),
        text=FIRST.text + " Only in one test.",
    )
    next_item = native(edited, "B")
    with Workspace(profile(tmp_path)) as ws:
        first = advance(ws, Reader(FIRST))
        changed = advance(ws, Reader(edited))
        assert logical(changed) != logical(first)
        reader = Reader(next_item)
        final = advance(ws, reader)
        assert final["pending"] == ["A", "A"]
        with pytest.raises(ValueError):
            ws.relate(reader, DOC, final["head"], "withdrawn", ["A"], [])
        ws.relate(
            reader, DOC, final["head"], "withdrawn", ["A"], [], base=first["head"]
        )
        view = ws.lineage(DOC)
        assert view["pending"] == ["A"]
        assert any(
            r["relation"] == "candidate" for r in view["history"][-1]["relations"]
        )
        ws.relate(reader, DOC, view["head"], "same", ["A"], ["B"], True)
        assert logical(ws.lineage(DOC)) == logical(changed)


def test_missing_or_disputed_proof_does_not_rebind(tmp_path):
    with Workspace(profile(tmp_path)) as ws:
        advance(ws, Attested(FIRST))
        disputed = Attested(SECOND, proof="different")
        draft = advance(ws, disputed)
        for reader in (disputed, Attested(SECOND), Reader(SECOND)):
            with pytest.raises(ValueError):
                ws.relate(reader, DOC, draft["head"], "same", ["A"], ["B"], True)
            assert draft == ws.lineage(DOC)


def test_late_change_during_review_cannot_commit(tmp_path, monkeypatch):
    reader = Reader(SECOND)
    with Workspace(profile(tmp_path)) as ws:
        advance(ws, Reader(FIRST))
        draft = advance(ws, reader)
        resolve = reader.resolve_evidence

        def changed(refs):
            answer = resolve(refs)
            reader.current = Inventory(SCOPE, (THIRD,))
            return answer

        monkeypatch.setattr(reader, "resolve_evidence", changed)
        with pytest.raises(Held):
            ws.relate(reader, DOC, draft["head"], "same", ["A"], ["B"], True)
        assert draft == ws.lineage(DOC)


def test_proof_gap_cannot_erase_an_earlier_attestation(tmp_path):
    with Workspace(profile(tmp_path)) as ws:
        first = advance(ws, Attested(FIRST, proof="occurrence-1"))
        unproven = Reader(SECOND)
        draft = advance(ws, unproven)
        ws.relate(unproven, DOC, draft["head"], "same", ["A"], ["B"], True)
        reviewed = ws.lineage(DOC)
        assert logical(reviewed) == logical(first)
        assert ws.cycle(Attested(SECOND, proof="occurrence-2"), 10)["phase"] == "retry"
        assert ws.lineage(DOC) == reviewed
        later = Attested(THIRD, proof="occurrence-2")
        candidate = advance(ws, later)
        assert logical(candidate) != logical(first)
        with pytest.raises(ValueError, match="conflicting occurrence"):
            ws.relate(later, DOC, candidate["head"], "same", ["B"], ["C"], True)


def test_disappearing_candidate_never_skips_over_an_extraction(tmp_path):
    with Workspace(profile(tmp_path)) as ws:
        advance(ws, Reader(FIRST))
        advance(ws, Reader(SECOND))
        reader = Reader(THIRD)
        draft = advance(ws, reader)
        assert draft["pending"] == ["A", "B"]
        assert ws.status()["lineage_without_target"] == {DOC: 1}
        with pytest.raises(ValueError):
            ws.relate(reader, DOC, draft["head"], "same", ["A"], ["C"], True)
        assert ws.lineage(DOC) == draft


def test_cold_restore_check_reads_every_history_revision(tmp_path):
    config = profile(tmp_path)
    with Workspace(config) as ws:
        old = advance(ws, Reader(FIRST))
        current = advance(ws, Reader(SECOND))
    assert old["head"] != current["head"]
    restored = Workspace(config)
    summary = restored.status(verify_history=True)
    assert summary["history_sources_verified"] == 1
    assert "history" not in summary
    previous = config.state / "lineage-v1" / (old["head"] + ".json")
    saved = tmp_path / "saved"
    previous.replace(saved)
    with pytest.raises(FileNotFoundError):
        restored.status(verify_history=True)
    saved.replace(previous)
    assert restored.status(verify_history=True) == summary


@pytest.mark.parametrize("unsafe", ["link", "hardlink", "public", "foreign"])
def test_unsafe_journal_objects_block_resolution(tmp_path, unsafe):
    config = profile(tmp_path)
    with Workspace(config) as ws:
        reader = Reader(FIRST)
        initial = advance(ws, reader)
        path = config.state / "lineage-v1" / (initial["head"] + ".json")
        copy = tmp_path / "copy"
        if unsafe == "link":
            path.replace(copy)
            path.symlink_to(copy)
        elif unsafe == "hardlink":
            copy.hardlink_to(path)
        elif unsafe == "public":
            path.chmod(0o644)
        else:
            entry = json.loads(path.read_bytes())
            entry["scope"]["workspace"] = "foreign"
            path.write_text(json.dumps(entry))
        with pytest.raises(ValueError):
            ws.resolve_identity(reader, DOC, logical(initial))


@pytest.mark.parametrize("mode", ["partial", "invalidated", "denied", "conflicting"])
def test_bad_read_preserves_last_good_history(tmp_path, mode):
    with Workspace(profile(tmp_path)) as ws:
        first = advance(ws, Reader(FIRST))
        fresh = Reader(SECOND)
        if mode == "partial":
            fresh.current = replace(fresh.current, complete=False)
        elif mode == "invalidated":
            fresh.current = replace(fresh.current, holds=(Hold("A", "withdrawn"),))
        elif mode == "denied":
            fresh.resolve_evidence = lambda _: Answer(Status.DENIED)
        else:
            fresh = Reader(replace(FIRST, text="A contradictory account."))
        assert ws.cycle(fresh, 10)["phase"] in ("retry", "held")
        assert ws.lineage(DOC) == first
        with pytest.raises(Held):
            ws.resolve_identity(fresh, DOC, logical(first))


def test_uncommitted_blob_after_interruption_is_reused(tmp_path, monkeypatch):
    config = profile(tmp_path)
    with Workspace(config) as ws:
        before = advance(ws, Reader(FIRST))
        original = ws.journal.write

    with Workspace(config) as ws:

        def interrupted(key, data):
            original(key, data)
            raise SystemExit

        monkeypatch.setattr(ws.journal, "write", interrupted)
        with pytest.raises(SystemExit):
            ws.cycle(Reader(SECOND), 10)
    objects = set((config.state / "lineage-v1").glob("*.json"))
    assert len(objects) == 2
    with Workspace(config) as ws:
        assert ws.lineage(DOC) == before
        after = advance(ws, Reader(SECOND))
        assert after["pending"] == ["A"]
        assert len(after["history"]) == 2
        assert objects == set((config.state / "lineage-v1").glob("*.json"))
        assert all(p.stat().st_mode & 0o077 == 0 for p in objects)


def test_migrate_previous_progress_without_republishing(tmp_path):
    config = profile(tmp_path)
    reader = Reader(FIRST, TRIAL)
    with Workspace(config) as ws:
        advance(ws, reader)
        generated = snapshot(ws)
        for key in ("lineage", "lineage_checkpoint", "lineage_root"):
            ws.data.pop(key)
        ws.save()
    with Workspace(config) as ws:
        assert ws.cycle(reader, 10)["processed"] == 0
        assert snapshot(ws) == generated
        assert len(ws.lineage(DOC)["current"]) == 1


def test_history_and_root_tampering_block_use(tmp_path):
    config = profile(tmp_path)
    with Workspace(config) as ws:
        first = advance(ws, Reader(FIRST))
        second = advance(ws, Reader(SECOND))
        path = config.state / "lineage-v1" / (second["head"] + ".json")
        raw = path.read_bytes()
        path.write_bytes(b"{}")
        with pytest.raises(ValueError):
            ws.lineage(DOC)
        with pytest.raises(ValueError):
            ws.resolve_identity(Reader(SECOND), DOC, logical(second))
        path.write_bytes(raw)
    progress = config.state / "progress.json"
    data = json.loads(progress.read_bytes())
    data["lineage"][DOC]["head"] = first["head"]
    progress.write_text(json.dumps(data))
    with pytest.raises(Held), Workspace(config):
        pytest.fail("stale lineage head accepted")


def test_cli_end_to_end(tmp_path, monkeypatch, capsys):
    config = profile(tmp_path)
    with Workspace(config) as ws:
        first = advance(ws, Reader(FIRST))
        draft = advance(ws, Reader(SECOND))

    def invoke(*cmd):
        monkeypatch.setattr(
            "sys.argv", ["aclarai", "--profile", str(tmp_path / "profile.json"), *cmd]
        )
        assert cli.main() == 0
        return json.loads(capsys.readouterr().out)

    assert invoke("lineage", DOC) == draft
    monkeypatch.setattr(Profile, "connect", lambda _self: nullcontext(Reader(SECOND)))
    assert not invoke(
        "relate",
        DOC,
        "--head",
        draft["head"],
        "--relation",
        "same",
        "--before",
        "A",
        "--after",
        "B",
        "--confirm-occurrence",
    )["pending"]
    assert invoke("lineage", DOC, "--resolve", logical(first))["evidence"] == to_dict(
        SECOND
    )
