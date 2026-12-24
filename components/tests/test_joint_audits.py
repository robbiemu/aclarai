"""Read the published Markdown after a same-source audit of an omission claim."""

import json
from dataclasses import replace

import aclarai_reasoning.references as references
import pytest
from aclarai import group_cache, publication, sync_library
from aclarai.workflow import Held, Workspace
from aclarai_contracts import Inventory
from test_batches import document
from test_incremental import Bank, uid
from test_independent_workflow import SCOPE, Reader, profile, record
from test_sync import Demo

CLAIM = "The survey looked unanimous because missing ballots were omitted."
AUDIT = "An audit found that the missing ballots were counted."
CLOSED = "The survey closed after ten days."
FILLER = "The survey ran for 30 minutes."
WRONG = "The missing inputs never enter"
WARNING = "An omission has not been established."


def _rows(count):
    texts = [CLAIM, *([FILLER] * (count - 2)), AUDIT]
    survey = tuple(record("survey", uid(500 + i), text) for i, text in enumerate(texts))
    other = record("log", uid(700), CLOSED)
    observation = replace(
        record("obs", uid(800), "Joint observation."),
        kind="observation",
        sources=(survey[0].ref, other.ref),
    )
    return (*survey, other, observation)


def _check_pages(folder, count):
    affected = []
    for file in folder.glob("*.md"):
        text = file.read_text()
        assert WRONG not in text
        if "\ncitations: " not in text:
            continue
        refs = json.loads(text.split("\ncitations: ", 1)[1].splitlines()[0])
        ids = {ref["unit_id"] for ref in refs}
        if not {uid(500), uid(700)} <= ids:
            continue
        assert ids == {uid(500), uid(500 + count - 1), uid(700)}
        assert len(refs) == 3 and WARNING in text
        affected.append(json.loads(text.split("\nkind: ", 1)[1].splitlines()[0]))
    assert sorted(affected) == ["concept", "subject", "synthesis", "topic"]


def _screened(root, monkeypatch, count, frozen):
    with monkeypatch.context() as setup:
        setup.setattr(Bank, "initialize", lambda _bank: None)
        demo = Demo(root, monkeypatch, screened=True)
    bank = demo.bank
    bank.rows = (
        ([] if frozen else bank.rows[:1])
        + document(500, count, 10 if frozen else 40)
        + document(700, 1, 41)
    )
    bank.texts.update({row.ref.unit_id: row.text for row in _rows(count)[:-1]})
    bank.links = [(uid(800), [uid(500), uid(700)], 42)]
    if frozen:
        bank.baseline([bank.identities()[0]])
    bank.initialize()
    return demo


@pytest.mark.parametrize("mode", ["ordinary", "screened", "frozen"])
@pytest.mark.parametrize("count", [2, 25])
@pytest.mark.parametrize("size", [1, 24, 25])
def test_omitted_audit_qualifies_every_joint_page_after_restart(
    tmp_path, monkeypatch, mode, count, size
):
    if mode == "ordinary":
        demo = Demo(tmp_path, monkeypatch)
        demo.reader.current = Inventory(SCOPE, _rows(count))
    else:
        demo = _screened(tmp_path, monkeypatch, count, mode == "frozen")
    if mode == "screened" and size < count:
        assert demo.once(facts_per_batch=size)["phase"] == "catching_up"
    result = demo.enable(facts_per_batch=size)
    assert result["groups"] == (2 if mode == "frozen" else 3)
    if mode == "frozen":
        assert result["frozen"] == 1 and FILLER not in demo.text()
    _check_pages(demo.folder, count)
    again = demo.run(cycles=1)
    assert again["phase"] == "current" and again["processed"] == 0
    _check_pages(demo.folder, count)


def test_late_audit_revises_existing_observation(tmp_path, monkeypatch):
    demo = Demo(tmp_path, monkeypatch)
    claim, audit, other, observation = _rows(2)
    demo.reader.current = Inventory(SCOPE, (claim, other, observation))
    demo.enable(facts_per_batch=1)
    assert WRONG in demo.text()
    demo.reader.current = Inventory(SCOPE, (claim, audit, other, observation))
    assert demo.run(facts_per_batch=1)["phase"] == "current"
    assert demo.run(cycles=1)["processed"] == 0
    _check_pages(demo.folder, 2)


def test_existing_combined_view_is_refreshed_without_rebuilding_groups(
    tmp_path, monkeypatch
):
    demo = Demo(tmp_path, monkeypatch)
    demo.reader.current = Inventory(SCOPE, _rows(2))
    with monkeypatch.context() as old:
        old.setattr(group_cache, "COMBINED_VERSION", "combined-v3")
        old.setattr(references, "correction_support", lambda _items: {})
        demo.enable()
        assert WRONG in demo.text()
    receipts = demo.state / "updates" / "groups.json"
    before = receipts.read_bytes()
    result = demo.run(cycles=1)
    assert result["phase"] == "current" and result["changed"]
    assert result["processed"] == 0 and receipts.read_bytes() == before
    _check_pages(demo.folder, 2)


def test_cached_frozen_audit_must_still_resolve(tmp_path, monkeypatch):
    demo = _screened(tmp_path, monkeypatch, 2, True)
    demo.enable()
    original = sync_library.ScreenedUpdates._verified

    def stale(provider, refs):
        return all(ref.unit_id != uid(501) for ref in refs) and original(provider, refs)

    monkeypatch.setattr(sync_library.ScreenedUpdates, "_verified", staticmethod(stale))
    with pytest.raises(Held):
        demo.once(run=True)


def test_audit_reaches_one_time_delivery(tmp_path):
    p = replace(profile(tmp_path), incorporation=False)
    reader = Reader(*_rows(2))
    target = tmp_path / "delivery"
    target.mkdir()
    (target / ".obsidian").mkdir()
    with Workspace(p) as space:
        assert space.cycle(reader, 10)["phase"] == "settled"
        plan = publication.publish(space, reader, target, "notes")
        approval = plan["approval"]
        _check_pages(space.state / "previews" / approval, 2)
        result = publication.publish(space, reader, target, "notes", approve=approval)
        assert result["status"] == "applied"
        _check_pages(target / "notes", 2)


@pytest.mark.parametrize("mode", ["ordinary", "screened", "frozen"])
@pytest.mark.parametrize("cite_audit", [False, True])
def test_audit_does_not_qualify_another_sources_beacon_claim(
    tmp_path, monkeypatch, mode, cite_audit
):
    beacon = (
        "The display stayed green because silent beacons were omitted from the total."
    )
    detail, audit = uid(502), uid(501)
    cited = audit if cite_audit else detail
    if mode == "ordinary":
        demo = Demo(tmp_path, monkeypatch)
        claim, counted, other, obs = _rows(2)
        date = record("survey", detail, CLOSED)
        obs = replace(obs, sources=((counted if cite_audit else date).ref, other.ref))
        demo.reader.current = Inventory(
            SCOPE, (claim, counted, date, replace(other, text=beacon), obs)
        )
    else:
        with monkeypatch.context() as setup:
            setup.setattr(Bank, "initialize", lambda _bank: None)
            demo = Demo(tmp_path, monkeypatch, screened=True)
        bank = demo.bank
        frozen = mode == "frozen"
        bank.rows = (
            ([] if frozen else bank.rows[:1])
            + document(500, 3, 10 if frozen else 40)
            + document(700, 1, 41)
        )
        bank.texts.update(
            {uid(500): CLAIM, audit: AUDIT, detail: CLOSED, uid(700): beacon}
        )
        bank.links = [(uid(800), [cited, uid(700)], 42)]
        if frozen:
            bank.baseline([bank.identities()[0]])
        bank.initialize()
    demo.enable()
    assert demo.run(cycles=1)["processed"] == 0
    joint = [
        b.decode()
        for b in demo.files().values()
        if cited.encode() in b and uid(700).encode() in b
    ]
    assert len(joint) == 4
    for text in joint:
        assert WARNING not in text and "A correction changes" not in text
        assert (audit in text) == cite_audit
