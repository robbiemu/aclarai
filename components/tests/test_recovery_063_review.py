"""End-to-end recovery regressions from the independent 0.6.3 review."""

from dataclasses import replace

import pytest
import test_incremental as fixture
from aclarai import budget
from aclarai.handoff import Handoff
from aclarai_contracts import Inventory
from aclarai_hindsight import EvidenceJournal
from aclarai_hindsight.grouping import DEFAULTS
from aclarai_hindsight.sources import Policy
from test_incremental import Bank, codex, receipt, row, uid
from test_source_recovery import IMPORTED, LIVE, copies, preview, snapshot, turn
from test_sync import Demo


def _join_turns(monkeypatch):
    rules = [
        {
            "name": r.name,
            "match": {"source": r.source, "delivery": r.delivery},
            "completeness": r.completeness,
            "synthesis": "document" if r.completeness == "document" else "turn",
        }
        for r in DEFAULTS
    ]
    policy = Policy.load(
        {
            "schema": 1,
            "bank": "lab",
            "projects": {"lab": ["trial"]},
            "profiles": [
                {
                    "machine": "lab",
                    "user": "sample",
                    "profile": "default",
                    "import": "allowed",
                }
            ],
            "sources": rules,
        }
    )
    monkeypatch.setattr(fixture, "POLICY", policy)


def _before_baseline(root, monkeypatch):
    with monkeypatch.context() as setup:
        setup.setattr(Bank, "initialize", lambda _bank: None)
        return Demo(root, monkeypatch, screened=True)


def _preview(bank):
    before = snapshot(bank)
    report = preview(bank)
    assert report["phase"] == "preview"
    assert report["external_calls"] == report["external_spend"] == 0
    assert report["source_cost_scenario"]["authorized_usd"] == "0.00"
    assert snapshot(bank) == before
    return report


@pytest.mark.parametrize("alternate", [False, True])
def test_staged_copy_respects_later_frozen_match(tmp_path, monkeypatch, alternate):
    demo = _before_baseline(tmp_path, monkeypatch)
    bank = demo.bank
    status = "failed" if alternate else "completed"
    original = codex(2, "import", status=status, received=10)
    live = codex(3, "wrapped", status=status, received=10)
    prior_link = (uid(41), [uid(1), uid(2)], 11)
    bank.rows = [row(1, 10), original]
    bank.links = [prior_link]
    bank.baseline(bank.identities())

    bank.rows = [row(1, 10), live, row(99, 45)]
    bank.links = [(uid(40), [uid(1), uid(3)], 11)]
    bank.attempts = receipt(live, 8)
    bank.initialize()
    assert demo.enable()["staged"] == 3 and uid(3) in demo.text()

    bank.rows.append(original)
    if alternate:
        # The delivered copy wins, so only an alternate matches the manifest.
        bank.rows.append(codex(4, "delivered", status=status, received=10))
    bank.links.append(prior_link)
    assert demo.run(cycles=1)["frozen"] == 3 and uid(3) not in demo.text()

    del bank.rows[3:]
    bank.links.pop()
    report = _preview(bank)
    result = demo.run(cycles=1)
    assert uid(3) not in demo.text() and uid(99) in demo.text()
    assert report["groups"]["frozen"] == result["frozen"] == 3
    assert result["processed"] == 0 and not result["changed"]
    assert not demo.run(cycles=1)["changed"]

    # A genuinely new revision of the protected fact can still be considered.
    bank.texts[uid(3)] = "A third filter increased resistance at lower temperatures."
    edited = demo.run(cycles=1)
    assert edited["staged"] == 3 and "resistance" in demo.text()


@pytest.mark.parametrize("edit_second", [False, True])
def test_protected_part_survives_loss_of_import(tmp_path, monkeypatch, edit_second):
    _join_turns(monkeypatch)
    demo = _before_baseline(tmp_path, monkeypatch)
    bank = demo.bank
    copies(bank, IMPORTED, old=True)
    ids = bank.identities()
    bank.baseline([ids[0], ids[2]])  # The campaign includes part 1.
    copies(bank, LIVE)
    bank.links.append((uid(41), [uid(1), uid(11)], 41))
    bank.initialize()
    assert demo.enable()["staged"] == 4 and uid(11) in demo.text()

    copies(bank, IMPORTED + LIVE, old=True)
    assert demo.run(cycles=1)["held"] == 2 and uid(11) not in demo.text()
    copies(bank, LIVE)
    if edit_second:
        bank.texts[uid(12)] = (
            "A third filter increased resistance at lower temperatures."
        )
    report = _preview(bank)
    result = demo.run(cycles=1)
    assert uid(11) not in demo.text() and uid(2) in demo.text()
    assert report["groups"].get("hold") == result["held"] == 2
    assert result["processed"] == 0
    assert not demo.run(cycles=1)["changed"]


def _turn_pair(bank, producer, split):
    if producer == "hermes":
        bank.rows += [turn(3, 1, 1, 2), turn(4, 1, 2, 2)]
    else:
        copies(bank, LIVE if producer == "codex_live" else IMPORTED)
    left, right = (r["id"] for r in bank.rows[-2:])
    if not split:
        if producer == "hermes":
            first = turn(3, 1, 1, 1)
        else:
            live = producer == "codex_live"
            first = codex(
                11 if live else 21, "wrapped" if live else "import", received=40
            )
            if live:
                bank.attempts = [dict(a, unit_ids_count=2) for a in receipt(first, 1)]
        bank.rows[-2:] = first, dict(first, id=right)
    return left, right


@pytest.mark.parametrize("producer", ["hermes", "codex_import", "codex_live"])
@pytest.mark.parametrize("batch", [1, 24])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("case", ["retraction", "ballots", "unrelated"])
def test_corrections_across_parts(tmp_path, monkeypatch, producer, batch, split, case):
    _join_turns(monkeypatch)
    demo = Demo(tmp_path, monkeypatch, screened=True)
    bank = demo.bank
    left, right = _turn_pair(bank, producer, split)
    bank.links = [(uid(44), [left, uid(2)], 42)]
    if case == "retraction":
        bank.texts[uid(2)] = "The trial ran for 30 minutes."
        bank.texts[left] = (
            "Adaptive retries improved continuity by 18% during brief injected failures."
        )
        bank.texts[right] = "The reported improvement was retracted after calibration."
    else:
        bank.texts[uid(2)] = "The survey closed after ten days."
        bank.texts[left] = (
            "The survey looked unanimous because missing ballots were omitted."
        )
        bank.texts[right] = (
            "An audit found that the missing ballots were counted."
            if case == "ballots"
            else "A systems audit found that the silent beacons were counted."
        )
    _preview(bank)
    if batch == 1:
        demo.once(facts_per_batch=batch)
    assert demo.enable(facts_per_batch=batch)["phase"] == "current"
    again = demo.run(cycles=1)
    assert not again["changed"] and again["processed"] == 0
    pages = [
        text
        for text in (b.decode() for b in demo.files().values())
        if 'kind: "synthesis"' in text and left in text
    ]
    (direct,) = (p for p in pages if uid(2) not in p)
    (comparison,) = (p for p in pages if uid(2) in p)
    assert right in direct
    if case == "retraction":
        assert "The evidence favors adaptive retries" not in comparison
        assert right in comparison and "A correction changes" in comparison
    elif case == "ballots":
        for page in (direct, comparison):
            assert "An omission has not been established." in page
            assert "The missing inputs never enter" not in page
            assert right in page
    else:
        assert right not in comparison
        assert all("An omission has not been established." not in p for p in pages)


def test_preview_prices_physical_requests_in_a_joined_turn(tmp_path, monkeypatch):
    _join_turns(monkeypatch)
    bank = Bank(tmp_path, monkeypatch)
    copies(bank, LIVE)
    bank.rows.pop(1)  # only the frozen anchor and the two unreviewed parts
    bank.links = []
    bank.initialize()
    scenario = _preview(bank)["source_cost_scenario"]
    handoff = Handoff.read(bank.path)
    src = handoff.provider().screened(
        fixture.POLICY.sha256,
        EvidenceJournal(handoff.scope, None, None),
        {},
        lambda _: None,
    )
    records = tuple(
        replace(e, tags=(*e.tags, "synthetic"))
        for e in src.inventory().evidence
        if e.ref.unit_id in (uid(11), uid(12))
    )
    manifest, _ = budget.prepare(
        Inventory(handoff.scope, records),
        budget.SAMPLE,
        simulation=True,
        target=scenario["facts_per_batch"],
    )
    assert scenario["grouping"] == "physical_document"
    assert scenario["calls"] == manifest["eligible_calls"] == 2
    assert scenario["documents"] == 2
    assert [scenario["estimated_usd"], scenario["maximum_usd"]] == manifest[
        "estimated_usd_range"
    ]

    bank.texts[uid(11)] = (
        "The survey looked unanimous because missing ballots were omitted."
    )
    bank.texts[uid(12)] = "An audit found that the missing ballots were counted."
    scenario = _preview(bank)["source_cost_scenario"]
    assert scenario["calls"] == 0 and scenario["unpriced_sources"] == 1


def test_campaign_does_not_freeze_new_evidence_or_unrelated_turns(
    tmp_path, monkeypatch
):
    _join_turns(monkeypatch)
    demo = _before_baseline(tmp_path, monkeypatch)
    bank = demo.bank
    copies(bank, IMPORTED, old=True)
    ids = bank.identities()
    bank.baseline([ids[0], ids[2]])
    copies(bank, LIVE)
    bank.initialize()
    assert demo.enable()["staged"] == 3
    copies(bank, IMPORTED + LIVE, old=True)
    assert demo.run(cycles=1)["held"] == 1
    copies(bank, LIVE)
    bank.rows.append(row(90, 47))
    assert demo.run(cycles=1)["processed"] == 1
    assert uid(11) not in demo.text() and uid(90) in demo.text()
    bank.texts[uid(11)] = "A third filter increased resistance at lower temperatures."
    assert demo.run(cycles=1)["processed"] == 1
    assert uid(11) in demo.text() and "resistance" in demo.text()
    del bank.texts[uid(11)]
    assert demo.run(cycles=1)["held"] == 1 and uid(11) not in demo.text()


def test_mixed_route_hold_clears_on_restore(tmp_path, monkeypatch):
    _join_turns(monkeypatch)
    demo = Demo(tmp_path, monkeypatch, screened=True)
    bank = demo.bank
    copies(bank, LIVE)
    assert demo.enable()["staged"] == 3
    copies(bank, [IMPORTED[0], LIVE[1]])
    assert demo.run(cycles=1)["held"] == 1
    copies(bank, LIVE)
    assert demo.run(cycles=1)["staged"] == 3 and uid(11) in demo.text()


@pytest.mark.parametrize("standalone", [True, False])
def test_refresh_legacy_turn_without_touching_receipts(
    tmp_path, monkeypatch, standalone
):
    from aclarai.incremental import IncrementalWorkspace

    _join_turns(monkeypatch)
    demo = Demo(tmp_path, monkeypatch, screened=True)
    bank = demo.bank
    left, right = _turn_pair(bank, "hermes", True)
    bank.texts[uid(2)] = "The survey closed after ten days."
    bank.texts[left] = (
        "The survey looked unanimous because missing ballots were omitted."
    )
    bank.texts[right] = "An audit found that the missing ballots were counted."
    bank.links = [(uid(44), [left, uid(2)], 42)]
    classify = IncrementalWorkspace._classify

    def before_scopes(self, provider, tasks):
        result = classify(self, provider, tasks)
        self.correction_scopes.clear()
        return result

    with monkeypatch.context() as old:
        old.setattr(IncrementalWorkspace, "_classify", before_scopes)
        if standalone:
            assert bank.command("drafts")["staged"] == 3
        else:
            demo.enable()
            assert "The missing inputs never enter" in demo.text()
    private = {
        p: p.read_bytes() for p in (demo.state / "drafts").rglob("*") if p.is_file()
    }
    assert private
    if standalone:
        demo.enable()
    else:
        assert demo.run(cycles=1)["processed"] == 0
    text = demo.text()
    assert "An omission has not been established" in text
    assert "The missing inputs never enter" not in text
    assert not demo.run(cycles=1)["changed"]
    assert all(p.read_bytes() == before for p, before in private.items())
