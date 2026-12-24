"""Real client, ephemeral metadata gate, private files and no network."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import test_incremental as fixture
from aclarai import budget, cli, incremental
from aclarai_hindsight.grouping import DEFAULTS
from aclarai_hindsight.sources import sha
from test_incremental import Bank, row, uid


def turn(n, ordinal, part, total, *, received=40):
    item = row(n, received)
    item["document_id"] = item["document_id"].split(":")[0] + ":" + sha(f"chunk-{n}")
    item["tags"][-1] = "session:backfill"
    item["parent_tags"] = item["tags"].copy()
    item["metadata"] = {
        "source": "hermes:system.lab",
        "session_id": "backfill",
        "turn_index": str(ordinal),
        "backfill_part": str(part),
        "backfill_parts": str(total),
        "backfill_sha256": sha(f"content-{n}"),
    }
    item["parent_metadata"] = item["metadata"].copy()
    return item


def add_parts(bank, when=40):
    bank.rows.extend(
        [
            turn(3, 1, 1, 3, received=when),
            turn(4, 1, 2, 3, received=when),
            turn(5, 2, 3, 3, received=when),
        ]
    )
    bank.links.extend(
        [(uid(41), [uid(3), uid(4)], when), (uid(42), [uid(3), uid(5)], when)]
    )


def custom_bank(tmp_path, patch):
    policy = replace(
        fixture.POLICY,
        sources=tuple(
            replace(r, synthesis="turn") if r.delivery == "backfill" else r
            for r in DEFAULTS
        ),
    )
    patch.setattr(fixture, "POLICY", policy)
    return Bank(tmp_path, patch)


def snapshot(bank):
    return {
        p.relative_to(bank.root): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in bank.root.rglob("*")
        if p.is_file()
    }


def preview(bank):
    return incremental.execute(
        SimpleNamespace(
            profile=bank.path,
            mode=None,
            status=False,
            initialize=False,
            batch=32,
            seconds=360,
            recovery_preview=True,
        )
    )


def test_preview_reuses_verified_work_and_never_dispatches(
    tmp_path, monkeypatch, capsys
):
    bank = Bank(tmp_path, monkeypatch)
    bank.initialize()
    before = bank.command("drafts")
    add_parts(bank, when=10)
    files = snapshot(bank)
    monkeypatch.setattr(
        budget, "_request", lambda *_a, **_kw: pytest.fail("paid request")
    )
    monkeypatch.setattr(budget, "bind", lambda *_a, **_kw: pytest.fail("ledger write"))
    monkeypatch.setattr(
        "sys.argv",
        ["aclarai", "--profile", str(bank.path), "incremental", "--recovery-preview"],
    )
    assert cli.main() == 0
    raw = capsys.readouterr().out
    report = json.loads(raw)
    assert report["phase"] == "preview"
    assert report["checkpoint_reused"] == before["staged"] + before["frozen"]
    assert report["newly_selected_sources"] == report["review_sources"] == 3
    assert report["newly_selected_comparisons"] == 2
    assert report["newly_selected"] == {"historical": 5}
    money = report["source_cost_scenario"]
    assert money["calls"] == 3 and money["authorized_usd"] == "0.00"
    assert 0 < float(money["estimated_usd"]) < float(money["maximum_usd"])
    assert not report["external_calls"] and not report["external_spend"]
    for private in (fixture.TEXT, uid(3), bank.rows[2]["document_id"], str(bank.path)):
        assert private not in raw
    assert snapshot(bank) == files and preview(bank) == report
    status = bank.command("drafts")
    assert status["processed"] == 0 and status["historical_review"] == 5
    assert preview(bank)["source_cost_scenario"]["calls"] == 0


def test_incomplete_then_recovered_with_frozen_member(tmp_path, monkeypatch):
    bank = Bank(tmp_path, monkeypatch)
    add_parts(bank)
    ids = bank.identities()
    bank.baseline([ids[0], ids[2]])
    last = bank.rows.pop()
    bank.initialize()
    a = bank.command("drafts")
    assert a["frozen"] == 1 and a["deferred"] == 2
    old = {p: p.read_bytes() for p in bank.bundles()}
    bank.rows.append(last)
    report = preview(bank)
    assert report["newly_selected"]["frozen"] == 1
    assert report["review_sources"] == 2 and report["newly_selected_facts"] == 3
    b = bank.command("drafts")
    assert b["frozen"] == 2 and b["deferred"] == 0 and b["staged"] == a["staged"] + 4
    assert all(p.read_bytes() == v for p, v in old.items())
    assert bank.command("drafts")["processed"] == 0


def test_turn_synthesis_keeps_real_citations_and_external_dependencies(
    tmp_path, monkeypatch
):
    bank = custom_bank(tmp_path, monkeypatch)
    bank.initialize()
    bank.command("drafts")
    add_parts(bank)
    # The first turn already has evidence from both documents. Only the
    # observation spanning different turns should become a separate group.
    report = preview(bank)
    assert (
        report["newly_selected_sources"] == 2
        and report["newly_selected_comparisons"] == 1
    )
    assert report["review_facts"] == 3
    result = bank.command("drafts")
    assert result["processed"] == 3 and result["held"] == 0
    assert bank.command("drafts")["processed"] == 0
    d = json.loads(bank.progress.read_bytes())
    active = {k: d["history"][i] for k, i in d["active"].items()}
    assert sum(r["family"] == "cross" for r in active.values()) == 2
    assert all(parent in active for row in active.values() for parent in row["parents"])
    pages = [p.read_text() for p in (bank.state / "drafts").rglob("*.md")]
    assert any(
        uid(3) in page and uid(4) in page and uid(5) not in page for page in pages
    )
    bank.rows[-1]["tags"].append("#private")
    assert bank.command("drafts")["missing"] == 3


def test_turn_never_absorbs_frozen_campaign_part(tmp_path, monkeypatch):
    bank = custom_bank(tmp_path, monkeypatch)
    add_parts(bank)
    ids = bank.identities()
    bank.baseline([ids[0], ids[2]])
    bank.initialize()
    report = preview(bank)
    assert report["groups"]["frozen"] == 2 and report["newly_selected_sources"] == 5
    assert bank.command("drafts")["frozen"] == 2


def test_failed_preview_never_suspends_or_rewrites_state(tmp_path, monkeypatch):
    bank = Bank(tmp_path, monkeypatch)
    bank.initialize()
    bank.command("drafts")
    before = snapshot(bank)
    bank.callbacks[bank.scans + 2] = lambda: bank.rows.append(row(99, 40))
    assert preview(bank)["phase"] == "retry"
    assert before == snapshot(bank)
    (bank.state / "STOP").touch()
    reads = bank.scans
    assert preview(bank)["phase"] == "retry" and reads == bank.scans
