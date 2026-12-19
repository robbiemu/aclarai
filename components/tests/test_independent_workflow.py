"""Cross-package negative tests in disposable workspaces with no network."""

import json
from dataclasses import replace

import aclarai_obsidian
import pytest
from aclarai.profile import Profile
from aclarai.workflow import Held, Workspace
from aclarai_contracts import (
    Answer,
    Evidence,
    Hold,
    Inventory,
    Ref,
    Scope,
    Status,
    to_dict,
)
from aclarai_hindsight import HindsightProvider
from aclarai_hindsight.transport import Transport
from aclarai_obsidian import Conflict

SCOPE = Scope("hindsight", "lab", ("trial",))
SENTINEL = "private-cornflower"
GATE = "The release gate counts only completed checks."
INCIDENT = "The display stayed green because the aggregate omitted silent beacons."
RESULT = "Adaptive retries improved continuity during brief injected failures."


COMPARISON = {
    "Vary": "Adaptive retries might preserve continuity during failures.",
    "Constant": "A fixed schedule might sustain continuity during failures.",
    SENTINEL: "At a constant interval the workers cleared more requests per second. "
    "We kept all servers healthy throughout the trial.",
}


def record(session, unit, text):
    return Evidence(Ref(SCOPE, session, unit, "r1"), text, tags=SCOPE.tags)


MONITOR = record("beacons", "monitor", INCIDENT)
TRIAL = record("outages", "first", RESULT)


class Reader:
    """Return the requested full source revisions and no other capabilities."""

    def __init__(self, *records):
        self.current = Inventory(SCOPE, records)

    def inventory(self):
        return self.current

    def resolve_evidence(self, refs):
        records = {e.ref: e for e in self.current.evidence}
        return Answer(Status.COMPLETE, tuple(records[r] for r in refs if r in records))


def profile(root, notes=None):
    vault = root / "vault"
    vault.mkdir(parents=True)
    (vault / ".aclarai-scratch").touch()
    for name, text in (notes or {}).items():
        (vault / (name + ".md")).write_text(text)
    path = root / "profile.json"
    path.write_text(
        json.dumps(
            {
                "scope": to_dict(SCOPE),
                "vault": str(vault),
                "state": str(root / "state"),
                "connection": {},
            }
        )
    )
    return Profile.load(path)


def snapshot(ws):
    return {
        f.name: (f.read_bytes(), f.stat().st_mtime_ns)
        for f in ws.pub.generated.glob("*.md")
    }


def test_transport_observes_same_reads_for_disjoint_local_matches(
    monkeypatch, tmp_path
):
    """The set of individual remote verification reads can leak a local comparison."""
    rows = {
        e.ref.unit_id: {
            "id": e.ref.unit_id,
            "document_id": e.ref.source_id,
            "bank_id": SCOPE.workspace,
            "type": "world",
            "fact_type": "world",
            "state": "valid",
            "tags": list(SCOPE.tags),
            "text": e.text,
        }
        for e in (MONITOR, TRIAL)
    }
    calls = []

    def capture(_transport, path, params=None, *, body=None, extension=False):
        calls.append((path, params, body, extension))
        assert body is None and not extension
        if path == "memories/list":
            return {**params, "items": list(rows.values()), "total": len(rows)}
        assert path.startswith("memories/")
        return rows[path.removeprefix("memories/")]

    monkeypatch.setattr(Transport, "request", capture)

    def trial(name, notes):
        calls.clear()
        p = profile(tmp_path / name, notes)
        reader = HindsightProvider(
            SCOPE, base_url="http://127.0.0.1:1", token_file="unused", pages=False
        )
        with Workspace(p) as ws:
            assert ws.cycle(reader, 5)["phase"] == "settled"
            (review,) = ws.review()
            assert SENTINEL in review["diff"]
            (support,) = review["evidence"]
            assert support["text"] == (RESULT if name == "trials" else INCIDENT)
            assert support["span"] == [0, len(support["text"])]
            for edit in review["group"]["edits"]:
                assert edit["citations"] == [support["ref"]]
                target = edit["target"]
                paragraph = (p.vault / target["path"]).read_text()
                assert paragraph[target["start"] : target["end"]] == target["text"]
            assert ws.apply(reader, review["approval"]) == "applied"
            assert all(SENTINEL.encode() not in b for b, _ in snapshot(ws).values())
        assert SENTINEL not in repr(calls)
        return list(calls)

    compare = trial("trials", COMPARISON)
    assess = trial("checks", {SENTINEL: GATE})
    assert assess == compare


def test_reordered_duplicates_and_interrupted_checkpoint(monkeypatch, tmp_path):
    p = profile(tmp_path, {"gate": GATE})
    reader = Reader(MONITOR, TRIAL)
    with Workspace(p) as ws:
        # A process stopped after durable publication but before marking this source done.
        emit = ws._emit

        def interrupt(*args):
            emit(*args)
            raise SystemExit

        monkeypatch.setattr(ws, "_emit", interrupt)
        with pytest.raises(SystemExit):
            ws.cycle(reader, 1)
        installed = snapshot(ws)
        assert installed

    with Workspace(p) as restarted:
        reader.current = Inventory(SCOPE, (TRIAL, MONITOR, MONITOR))
        assert restarted.cycle(reader, 5)["phase"] == "settled"
        settled = snapshot(restarted)
        assert installed.items() <= settled.items()
        (review,) = restarted.review()
        reader.current = Inventory(SCOPE, (MONITOR, TRIAL))
        result = restarted.cycle(reader, 5)
        assert result["processed"] == 0
        assert restarted.review() == [review]
        assert snapshot(restarted) == settled
        restarted.reject(review["group"]["id"])
        restarted.cycle(reader, 5)
        assert not restarted.review()
        assert snapshot(restarted) == settled


def test_interrupted_then_withdrawn_source_is_held(monkeypatch, tmp_path):
    p = profile(tmp_path, {"gate": GATE})
    with Workspace(p) as ws:
        emit = ws._emit

        def interrupt(*args):
            emit(*args)
            raise SystemExit

        monkeypatch.setattr(ws, "_emit", interrupt)
        with pytest.raises(SystemExit):
            ws.cycle(Reader(MONITOR), 5)
        installed = snapshot(ws)
        assert installed

    with Workspace(p) as restarted:
        result = restarted.cycle(Reader(), 5)
        assert result["holds"]
        assert snapshot(restarted) == installed
        assert not restarted.review()


def test_unverified_result_cannot_redirect_a_link(tmp_path):
    # Unit IDs alone are not unique in the v1 reference contract.
    duplicate = record("second", MONITOR.ref.unit_id, "The deployment window changed.")
    with Workspace(profile(tmp_path, {"gate": GATE})) as ws:
        result = ws.cycle(Reader(MONITOR, duplicate), 5)
        reviews = ws.review()
        if not reviews:
            assert result["holds"]
            return
        (review,) = reviews
        (edit,) = review["group"]["edits"]
        assert edit["citations"] == [to_dict(MONITOR.ref)]
        matches = [
            p for p in ws.pub.generated.glob("*.md") if p.stem in edit["replacement"]
        ]
        (link,) = matches
        assert MONITOR.text in link.read_text()


def test_partial_inventory_and_late_guard_block_approval(tmp_path):
    p = profile(tmp_path, {"gate": GATE})
    reader = Reader(MONITOR)
    with Workspace(p) as ws:
        ws.cycle(reader, 5)
        (review,) = ws.review()
        installed = snapshot(ws)
        reader.current = Inventory(SCOPE, (), complete=False)
        assert ws.cycle(reader, 5)["phase"] == "retry"
        assert not ws.review()
        with pytest.raises(Conflict):
            ws.apply(reader, review["approval"])
        assert snapshot(ws) == installed
        reader.current = Inventory(SCOPE, (MONITOR,))
        ws.cycle(reader, 5)
        assert ws.review() == [review]
        (p.vault / "new.md").write_text(
            "Deployment is refused unless every required job has sent a verdict."
        )
        with pytest.raises(Conflict):
            ws.apply(reader, review["approval"])
        assert (p.vault / "gate.md").read_text() == GATE


def test_retraction_of_one_fact_cannot_replace_an_affected_synthesis(tmp_path):
    with Workspace(profile(tmp_path, {"gate": GATE})) as ws:
        other = record(
            MONITOR.ref.source_id, "other", "The console stores samples daily."
        )
        reader = Reader(MONITOR, other)
        ws.cycle(reader, 5)
        before = snapshot(ws)
        assert before
        (review,) = ws.review()
        assert ws.apply(reader, review["approval"]) == "applied"
        reader.current = Inventory(
            SCOPE, (other,), holds=(Hold(MONITOR.ref.unit_id, "inactive citation"),)
        )
        result = ws.cycle(reader, 5)
        assert result["holds"]
        assert not ws.review()
        assert "edit/" + review["approval"] in result["holds"]
        assert snapshot(ws) == before


def test_exact_diff_when_file_lacks_final_newline(tmp_path):
    with Workspace(profile(tmp_path, {"gate": GATE})) as ws:
        reader = Reader(MONITOR)
        ws.cycle(reader, 5)
        (review,) = ws.review()
        lines = review["diff"].splitlines()
        assert "-" + GATE in lines
        assert ws.apply(reader, review["approval"]) == "applied"
        assert "+" + (ws.p.vault / "gate.md").read_text() in lines


def test_rolled_back_approval_is_never_offered_again(tmp_path):
    p = profile(tmp_path, {"gate": GATE})
    reader = Reader(MONITOR)
    with Workspace(p) as ws:
        ws.cycle(reader, 5)
        (review,) = ws.review()
        token = review["approval"]
        assert ws.apply(reader, token) == "applied"
        assert ws.rollback(token) == "rolled_back"
        assert ws.rollback(token) == "rolled_back"
    with Workspace(p) as ws:
        ws.cycle(reader, 5)
        assert (p.vault / "gate.md").read_text() == GATE
        assert all(entry["approval"] != token for entry in ws.review())


@pytest.mark.parametrize("writes", [1, 3])
def test_interruption_before_group_receipt(monkeypatch, tmp_path, writes):
    p = profile(tmp_path, COMPARISON)
    reader = Reader(TRIAL)
    with Workspace(p) as ws:
        ws.cycle(reader, 5)
        (review,) = ws.review()
        token = review["approval"]
        notes = {path: path.read_bytes() for path in p.vault.glob("*.md")}
        assert len(notes) == 3
        # Simulate loss of the process just after the Nth atomic note write.
        write = aclarai_obsidian.atomic_file
        count = 0

        def interrupt(state, path, text, expected):
            nonlocal count
            write(state, path, text, expected)
            if path in notes:
                count += 1
                if count == writes:
                    raise SystemExit

        with monkeypatch.context() as simulation:
            simulation.setattr(aclarai_obsidian, "atomic_file", interrupt)
            simulation.setattr(ws.pub, "recover", lambda: None)
            with pytest.raises(SystemExit):
                ws.apply(reader, token)
        assert (
            sum(path.read_bytes() != original for path, original in notes.items())
            == writes
        )
    with Workspace(p) as recovered:
        if writes == 1:
            assert all(
                path.read_bytes() == original for path, original in notes.items()
            )
            assert recovered.review() == [review]
        else:
            assert not recovered.review()
            assert token in recovered.status()["applied"]
        assert recovered.apply(reader, token) == "applied"
        assert all(path.read_text().count("<!-- aclarai:review") == 1 for path in notes)
        assert recovered.rollback(token) == "rolled_back"
        assert all(path.read_bytes() == original for path, original in notes.items())


def test_human_changes_survive_and_overlapping_rollback_is_held(tmp_path):
    p = profile(tmp_path, COMPARISON)
    with Workspace(p) as ws:
        reader = Reader(TRIAL)
        ws.cycle(reader, 5)
        (review,) = ws.review()
        token = review["approval"]
        vary = p.vault / "Vary.md"
        vary.write_text("Independent preface.\n\n" + vary.read_text())
        assert ws.apply(reader, token) == "applied"
        after = vary.read_text()
        vary.write_text(after.replace("Adaptive", "Abandoned"))
        overlap = {path: path.read_bytes() for path in p.vault.glob("*.md")}
        with pytest.raises(Conflict):
            ws.rollback(token)
        assert all(path.read_bytes() == text for path, text in overlap.items())
        vary.write_text(after + "\n\nIndependent afterword.")
        assert ws.rollback(token) == "rolled_back"
        assert vary.read_text() == (
            "Independent preface.\n\n"
            + COMPARISON["Vary"]
            + "\n\nIndependent afterword."
        )


def test_changing_state_cannot_silently_change_authority(tmp_path):
    p = profile(tmp_path, {"gate": GATE})
    with Workspace(p) as ws:
        ws.cycle(Reader(MONITOR), 5)
        old = snapshot(ws)
    other = replace(p, state=tmp_path / "elsewhere", scope=Scope("neo4j", "elsewhere"))
    with pytest.raises(Held), Workspace(other):
        pytest.fail("A populated workspace accepted an unapproved authority swap.")
    with Workspace(p) as ws:
        assert snapshot(ws) == old
