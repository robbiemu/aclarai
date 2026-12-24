"""Interrupted comparison recovery through a campaign conflict on a joined turn."""

import json
import shutil

import pytest
from aclarai import drafts, events
from aclarai.event_queue import inbox
from aclarai.incremental import IncrementalWorkspace
from test_event_sync import session_for
from test_incremental import uid
from test_recovery_063_review import _before_baseline, _join_turns, _preview
from test_source_recovery import IMPORTED, LIVE, copies


def _interrupt_via_inbox(demo, monkeypatch, arrive):
    """Queue a notification between private delivery and the next turn."""
    session = session_for(demo, cycles=2)
    reports = []
    with inbox(session.root) as queue, monkeypatch.context() as patch:
        original_stage = drafts.stage

        def notify_after_stage(*args, **kwargs):
            receipt = original_stage(*args, **kwargs)
            arrive()
            assert queue.accept("ab" * 32)
            return receipt

        patch.setattr(drafts, "stage", notify_after_stage)
        second = events.consume(session, queue, reports.append)
        assert second["phase"] == "partial" and second["events"] == 1
        assert queue.snapshot() == (0, 0)
    (first,) = reports
    return first, second


def _simulate_prior_writer(patch, case, left, right):
    if case in {"earlier_hold", "other_hold"}:
        # Model a checkpoint written without the original cause or with a
        # different denial. Subsequent scans must not relabel either one.
        hold = IncrementalWorkspace._parent_hold

        def previous_hold(self, row, parents):
            hold(self, row, parents)
            if "intent" in row:
                row.pop("hold_reason", None)
                if case == "other_hold":
                    row["hold_reason"] = "joined_parent"

        patch.setattr(IncrementalWorkspace, "_parent_hold", previous_hold)
    if case in {"missing_digest", "wrong_digest"}:
        commit = IncrementalWorkspace._commit

        def previous_commit(self):
            for record in self._active().values():
                if record["state"] == "pending" and "intent" in record:
                    if case == "missing_digest":
                        record.pop("joined_evidence", None)
                    else:
                        record["joined_evidence"] = "0" * 64
            commit(self)

        patch.setattr(IncrementalWorkspace, "_commit", previous_commit)
    if case == "other_citations":
        # A valid intent and receipt cannot attest to the wrong citations.
        markdown = drafts._markdown

        def wrong_refs(scope, pages):
            return {
                name: (kind, text.replace(left, right))
                for name, (kind, text) in markdown(scope, pages).items()
            }

        patch.setattr(drafts, "_markdown", wrong_refs)


@pytest.mark.parametrize(
    "campaign_live", [True, False], ids=["live-history", "import-history"]
)
@pytest.mark.parametrize("correction", ["audit", "retraction"])
@pytest.mark.parametrize(
    "case",
    [
        "normal",
        "interrupt",
        "campaign",
        "both",
        "stage",
        "inbox",
        "edited_bundle",
        "missing_bundle",
        "duplicate_bundle",
        "earlier_hold",
        "other_hold",
        "missing_digest",
        "wrong_digest",
        "other_citations",
    ],
)
def test_interrupted_comparison_crosses_campaign_hold(
    tmp_path, monkeypatch, correction, case, campaign_live
):
    _join_turns(monkeypatch)
    demo = _before_baseline(tmp_path, monkeypatch)
    bank = demo.bank

    campaign, current = (LIVE, IMPORTED) if campaign_live else (IMPORTED, LIVE)
    old_ids = {uid(11), uid(12)} if campaign_live else {uid(21), uid(22)}
    left, right = (uid(21), uid(22)) if campaign_live else (uid(11), uid(12))

    def select(modes):
        copies(bank, modes)
        for row in bank.rows[2:]:
            if row["id"] in old_ids:
                row["created_at"] = row["updated_at"] = 10

    if correction == "audit":
        claim = "The survey looked unanimous because missing ballots were omitted."
        update = "An audit found that the missing ballots were counted."
        expected = "An omission has not been established."
    else:
        claim = "Adaptive retries improved continuity by 18% during brief failures."
        update = "The reported improvement was retracted after calibration."
        expected = "A correction changes"

    bank.texts[uid(11)] = bank.texts[uid(21)] = claim
    bank.texts[uid(12)] = bank.texts[uid(22)] = "The study lasted ten days."
    bank.texts[uid(2)] = "The study reached several different towns."
    select(campaign)
    ids = bank.identities()
    bank.baseline([ids[0], ids[3]])  # Anchor and historical part 2 only.
    select(current)
    bank.initialize()
    demo.enable()

    # The first comparison cites part 1. The second keeps work waiting.
    bank.links.extend([(uid(44), [left, uid(2)], 42), (uid(45), [right, uid(2)], 43)])
    interrupt = case not in {"normal", "campaign"}
    invalid = case in {
        "edited_bundle",
        "missing_bundle",
        "duplicate_bundle",
        "earlier_hold",
        "other_hold",
        "missing_digest",
        "wrong_digest",
        "other_citations",
    }
    with monkeypatch.context() as writer:
        _simulate_prior_writer(writer, case, left, right)
        if case == "inbox":
            first, overlap = _interrupt_via_inbox(
                demo, monkeypatch, lambda: select(current + [campaign[1]])
            )
        else:
            first = demo.once(run=True, incoming=lambda: interrupt)
        if interrupt:
            assert first["phase"] == "catching_up" and first["processed"] == 1
            history = json.loads(bank.progress.read_text())["history"]
            (prior,) = (r for r in history.values() if "intent" in r)
            key, rev = prior["key"], prior["rev"]
            receipt = drafts.inspect(bank.state, key, rev, prior["intent"])
            bundle = drafts._folder(bank.state, key, rev)
            page = bundle / next(iter(receipt["files"]))
            body = page.read_text()
            if case == "other_citations":
                assert right in body and left not in body
            else:
                assert left in body and uid(2) in body and right not in body

            stage = drafts._folder(bank.state / "stage", key, rev)
            if case == "stage":
                # Reproduce a crash just before the atomic rename.
                bundle.rename(stage)

        if case not in {"normal", "interrupt"}:
            # Part 2 matches the campaign. The imports win the overlap.
            if case != "inbox":
                select(current + [campaign[1]])
                overlap = demo.run(cycles=1)
            assert overlap["held"] == 3
            assert left not in demo.text() and right not in demo.text()
            if not campaign_live:
                # The imported copy won, so restore the original live identifiers
                # while the exact matched revision of part 2 is still protected.
                select(current)
                assert demo.run(cycles=1)["held"] == 3
                assert left not in demo.text() and right not in demo.text()
            if interrupt:
                location, _ = drafts.inspect_intent(
                    bank.state, key, rev, prior["intent"]
                )
                assert location == (
                    bank.state / "stage" if case == "stage" else bank.state
                )
                if case == "edited_bundle":
                    page.write_text("Manual revision")
                elif case == "missing_bundle":
                    bundle.rename(tmp_path / "removed")
                elif case == "duplicate_bundle":
                    shutil.copytree(bundle, stage)

    if case in {"earlier_hold", "other_hold"}:
        # Repeat with the current writer. Merely seeing the conflict again
        # cannot establish why the earlier writer withheld the intent.
        assert demo.run(cycles=1)["held"] == 3
    # The previously protected part itself now has a genuine new revision.
    # Part 1 and the first comparison's cited inputs have stayed identical.
    select(current)
    bank.texts[right] = update
    report = _preview(bank)
    runs = [demo.run(cycles=1) for _ in range(3)]
    results = [(r["phase"], r["held"], r["processed"]) for r in runs]
    pages = [
        p.decode()
        for p in demo.files().values()
        if b'kind: "synthesis"' in p and left.encode() in p and uid(2).encode() in p
    ]
    assert all(not r["missing"] for r in runs)
    assert all("The evidence favors adaptive retries" not in p for p in pages)
    if invalid:
        assert report["groups"].get("hold") == 1
        assert not pages and runs[-1]["held"] == 1
    else:
        assert results[-1] == ("current", 0, 0), (results, len(pages))
        assert not report["groups"].get("hold")
        (comparison,) = pages
        assert right in comparison and expected in comparison
        if case in {"campaign", "both", "stage", "inbox"}:
            # Returning to the protected revision must withdraw it again.
            bank.texts[right] = "The study lasted ten days."
            assert demo.run(cycles=1)["held"] == 3
            assert left not in demo.text() and right not in demo.text()


@pytest.mark.parametrize(
    "other",
    [
        {"state": "historical"},
        {"state": "hold"},
        {"state": "hold", "hold_reason": "turn_route"},
        {"state": "hold", "hold_reason": "output_too_large"},
        {"state": "hold", "hold_reason": "turn_campaign", "campaign_members": []},
        {"state": "hold", "hold_reason": "turn_conflict", "campaign_members": [["b"]]},
    ],
)
def test_campaign_cannot_override_another_parent_block(other):
    campaign = {
        "state": "hold",
        "hold_reason": "turn_campaign",
        "campaign_members": [["a"]],
    }
    row = {"state": "pending", "intent": "digest", "joined_evidence": "evidence"}
    workspace = object.__new__(IncrementalWorkspace)
    workspace._parent_hold(row, [campaign, other])
    assert row == {"state": "hold", "intent": "digest", "joined_evidence": "evidence"}
