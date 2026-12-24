"""Upgrade an unmodified four-fact observation recorded by the 0.6.1 offline kit."""

from dataclasses import replace
from hashlib import sha256

import aclarai_reasoning
import pytest
from aclarai import publication
from aclarai.workflow import Held, Workspace
from test_batches import document
from test_incremental import Bank, uid
from test_independent_workflow import Reader, profile, record
from test_sync import Demo

CLAIM = "The survey likely looked unanimous because missing ballots were omitted."
BALLOTS = "An audit found that the missing ballots were counted."
FAILURE = "Three backup beacons failed to report."
BEACONS = "A systems audit found that the silent beacons were counted."
HISTORICAL = f"“{BALLOTS}” “{BEACONS}”"
CURRENT = f"“{BALLOTS}” “{FAILURE}”"


@pytest.fixture
def released_renderer():
    # Only the joint synthesis changed. Recreate its original excerpts and
    # check the full Markdown hashes captured with 0.6.1 below. Never use
    # the compatibility renderer to generate its own expected bytes.
    current = aclarai_reasoning.synthesize

    def render(items, **kwargs):
        pages = current(items, **kwargs)
        if len(items) != 4:
            return pages
        first, *others = pages
        assert first.kind == "synthesis" and CURRENT in first.body
        return (
            replace(first, body=first.body.replace(CURRENT, HISTORICAL), revision=""),
            *others,
        )

    return render


def test_one_time_upgrade_verifies_the_released_examples(
    tmp_path, monkeypatch, released_renderer
):
    facts = (
        record("survey", "1", CLAIM),
        record("survey", "2", BALLOTS),
        record("display", "3", FAILURE),
        record("display", "4", BEACONS),
    )
    obs = replace(
        record("obs", "5", "Joint observation."),
        kind="observation",
        sources=tuple(e.ref for e in facts),
    )
    reader = Reader(*facts, obs)
    p = replace(profile(tmp_path), incorporation=False)
    with monkeypatch.context() as old, Workspace(p) as space:
        old.setattr(aclarai_reasoning, "synthesize", released_renderer)
        assert space.cycle(reader, 32)["phase"] == "settled"
    files = {f: f.read_bytes() for f in (p.state / "references").glob("*.md")}
    assert len(files) == 11
    (joint,) = (f for f, b in files.items() if HISTORICAL.encode() in b)
    assert (
        sha256(files[joint]).hexdigest()
        == "7af481c8bbbea87110a11c489663ff45bb79245b41d4a73ec6619606d473f154"
    )
    with Workspace(p) as space:
        result = space.cycle(reader, 32)
        assert result["phase"] == "settled" and result["processed"] == 0
        target = tmp_path / "delivery"
        (target / ".obsidian").mkdir(parents=True)
        plan = publication.publish(space, reader, target, "notes")
        preview = space.state / "previews" / plan["approval"]
        assert CURRENT in (preview / joint.name).read_text()
        assert all(f.read_bytes() == data for f, data in files.items())
        joint.write_bytes(files[joint] + b"edited")
        with pytest.raises(Held):
            publication.publish(
                space, reader, target, "notes", approve=plan["approval"]
            )
        assert not (target / "notes").exists()


def test_screened_upgrade_verifies_the_released_draft(
    tmp_path, monkeypatch, released_renderer
):
    with monkeypatch.context() as setup:
        setup.setattr(Bank, "initialize", lambda _bank: None)
        demo = Demo(tmp_path, monkeypatch, screened=True)
    bank = demo.bank
    bank.rows = bank.rows[:1] + document(500, 2, 40) + document(700, 2, 41)
    bank.texts.update(
        {uid(500): CLAIM, uid(501): BALLOTS, uid(700): FAILURE, uid(701): BEACONS}
    )
    bank.links = [(uid(800), [uid(k) for k in (500, 501, 700, 701)], 42)]
    bank.initialize()
    with monkeypatch.context() as old:
        old.setattr(aclarai_reasoning, "synthesize", released_renderer)
        assert bank.command("drafts")["staged"] == 3
    assert not (demo.state / "updates" / "groups.json").exists()
    files = {f: f.read_bytes() for f in (demo.state / "drafts").glob("*/*")}
    assert len(files) == 14
    (joint,) = (data for data in files.values() if HISTORICAL.encode() in data)
    assert (
        sha256(joint).hexdigest()
        == "93062bab76baab3e87bcaa4b2857ac0d130e39875ea05949ef1d2395875580c5"
    )
    result = demo.enable()
    assert result["phase"] == "current" and result["processed"] == 0
    assert CURRENT in demo.text()
    again = demo.run(cycles=1)
    assert not again["changed"] and again["processed"] == 0
    assert all(f.read_bytes() == data for f, data in files.items())
