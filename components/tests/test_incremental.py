"""End-to-end incremental command with synthetic projections and real local synthesis."""

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import aclarai_reasoning
import pytest
from aclarai import cli, drafts
from aclarai.handoff import Handoff
from aclarai.incremental import exclusive, execute
from aclarai.workflow import work
from aclarai_hindsight import EvidenceJournal
from aclarai_hindsight.screening import Policy, Snapshot
from aclarai_hindsight.sources import fingerprint, sha
from aclarai_hindsight.transport import Transport

POLICY = Policy.load(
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
    }
)
STAMP = "2025-01-01T00:00:00.000000+00:00"
TEXT = "A larger filter reduced the pressure drop in the second run."


def uid(n):
    return str(UUID(int=n))


def row(n, received):
    session = f"example-{n}"
    tags = ["bot:system.lab", "machine:lab", "session:" + session]
    return {
        "id": uid(n),
        "document_id": "hermes-" + sha("lab/sample/default")[:32] + ":" + sha(session),
        "type": "world",
        "parents": 0,
        "tags": tags,
        "parent_tags": tags.copy(),
        "metadata": {},
        "parent_metadata": {},
        "created_at": received,
        "updated_at": received,
        "failed": False,
        "settled": True,
        "date": STAMP,
        "mentioned_at": STAMP,
        "occurred_start": None,
        "occurred_end": None,
        "edited_at": None,
        "document_updated_at": STAMP,
        "chunk_id": None,
    }


def receipt(row, n, failed=False):
    base = {
        "document_id": row["document_id"],
        "items_count": 1,
        "unit_ids_count": 1,
        "extraction_errors_count": 0,
    }
    return [
        dict(
            base,
            id=uid(100 + 2 * n),
            kind="batch_retain",
            is_parent=True,
            num_sub_batches=1,
            status="completed",
        ),
        dict(
            base,
            id=uid(101 + 2 * n),
            kind="retain",
            parent_operation_id=uid(100 + 2 * n),
            sub_batch_index=1,
            total_sub_batches=1,
            status="failed" if failed else "completed",
        ),
    ]


def private(path, data):
    path.write_text(json.dumps(data))
    path.chmod(0o600)


class Bank:
    def __init__(self, root, patch):
        self.root = root.resolve()
        self.path = self.root / "profile.json"
        self.state = self.root / "state"
        self.index = self.state / "Drafts.md"
        self.progress = self.state / "progress.json"
        self.rows = [row(1, 10), row(2, 20)]
        self.links = [(uid(40), [uid(1), uid(2)], 21)]
        self.attempts = []
        self.reads = []
        self.texts = {}
        self.callbacks = {}
        self.scans = 0

        def request(_transport, path, *, body, extension):
            assert extension and body["policy"] == POLICY.sha256
            if path == "screening_inventory":
                self.scans += 1
                if self.scans in self.callbacks:
                    self.callbacks[self.scans]()
            shot = Snapshot(POLICY, self.rows, [], self.attempts, self.links)
            if path == "screening_inventory":
                return shot.metadata()
            assert path == "screened_facts"
            ids = shot.requested(body["token"], body["documents"])
            self.reads.append(set(ids))
            return shot.facts(ids, {i: (self.texts.get(i, TEXT), None) for i in ids})

        patch.setattr(Transport, "request", request)
        self.profile = {
            "schema": 1,
            "state": str(self.state),
            "bank": "lab",
            "base_url": "http://127.0.0.1:1",
            "token_file": str(self.root / "unused"),
            "manifest": str(self.root / "manifest"),
            "binding": str(self.root / "binding"),
            "policy_sha256": POLICY.sha256,
        }
        self.baseline([sha("unrelated")])
        self.baseline([self.identities()[0]])
        self.reads.clear()
        self.scans = 0

    def identities(self):
        p = Handoff.read(self.path)
        src = p.provider().screened(
            POLICY.sha256, EvidenceJournal(p.scope, None, None), {}, lambda _: None
        )
        inv = src.inventory()
        assert inv.complete
        return [
            src.proof(payload).historical_id
            for _, payload in sorted(
                work(inv),
                key=lambda kv: (kv[0].startswith("observation"), kv[1][0].ref.unit_id),
            )
        ]

    def baseline(self, ids):
        manifest = {
            "version": "named-groups.v1",
            "bank": fingerprint(["both", "lab"]),
            "mode": "both",
            "counts": {"requests": len(ids)},
            "jobs": [[i, "source", 100, 1024] for i in ids],
        }
        private(Path(self.profile["manifest"]), manifest)
        private(Path(self.profile["binding"]), {"manifest": fingerprint(manifest)})
        self.profile["campaign"] = {
            "sha256": fingerprint(manifest),
            "count": len(ids),
            "cutoff": 15,
        }
        private(self.path, self.profile)

    def command(self, action="track", batch=32, seconds=360):
        return execute(
            SimpleNamespace(
                profile=self.path,
                mode=action if action in ("track", "drafts") else None,
                initialize=action == "init",
                status=action == "status",
                batch=batch,
                seconds=seconds,
            )
        )

    def initialize(self):
        assert self.command("init")["phase"] == "initialized"

    def bundles(self):
        return list((self.state / "drafts").glob("*/receipt.json"))


@pytest.fixture
def bank(tmp_path, monkeypatch):
    return Bank(tmp_path, monkeypatch)


def test_full_cli_tracking_never_renders_or_contacts_a_service_for_local_actions(
    bank, monkeypatch, capsys
):
    monkeypatch.setattr(
        aclarai_reasoning,
        "synthesize",
        lambda *_a, **_k: pytest.fail("rendered in track"),
    )
    for action in (["--initialize"], ["--status"], ["--mode", "track"]):
        monkeypatch.setattr(
            "sys.argv", ["aclarai", "--profile", str(bank.path), "incremental", *action]
        )
        assert cli.main() == 0
        status = json.loads(capsys.readouterr().out)
        if action[0] != "--mode":
            assert not bank.reads
    assert status["pending"] == 2 and status["frozen"] == 1 and status["staged"] == 0
    assert status["external_calls"] == status["external_spend"] == 0
    assert len(bank.reads) == 4 and not bank.bundles()
    for raw in (json.dumps(status), bank.progress.read_text()):
        for value in (TEXT, uid(1), "example-1", bank.rows[0]["document_id"]):
            assert value not in raw


def test_restart_batch_limits_and_no_duplicate_staging(bank, monkeypatch):
    bank.initialize()
    assert bank.command()["pending"] == 2
    a = bank.command("drafts", batch=1)
    assert (a["pending"], a["staged"], a["processed"]) == (1, 1, 1)
    assert a["oldest"] == 21 and 1 <= a["pages"] <= 4 and a["reason"] is None
    assert len(bank.bundles()) == 1
    b = bank.command("drafts")
    assert (b["staged"], b["processed"], b["listed"]) == (2, 1, 2)
    files = {f: f.stat().st_mtime_ns for f in (bank.state / "drafts").glob("*/*")}
    assert len(bank.bundles()) == 2 and "drafts/" in bank.index.read_text()
    monkeypatch.setattr(
        aclarai_reasoning,
        "synthesize",
        lambda *_a, **_k: pytest.fail("duplicate render"),
    )
    assert bank.command("drafts")["processed"] == 0
    bank.index.unlink()
    assert bank.command("status")["index_suspended"]
    assert bank.command()["listed"] == 2
    assert all(f.stat().st_mtime_ns == ts for f, ts in files.items())


def test_restricted_append_failure_expiry_recovery_across_real_checkpoint(bank):
    a = bank.rows[1]
    old = receipt(a, 1)
    failed = receipt(a, 2, True)
    bank.attempts = old
    bank.initialize()
    assert bank.command("drafts")["listed"] == 2
    a["tags"].append("#private")
    bank.attempts = old + failed
    bank.reads.clear()
    assert bank.command()["missing"] == 2
    assert "drafts/" not in bank.index.read_text()
    bank.attempts = old
    bank.command()
    a["tags"].pop()
    held = bank.command("drafts")
    assert held["listed"] == 0 and held["reasons"]["blocked"]["missing_receipts"] == 1
    bank.attempts += receipt(a, 3)
    assert bank.command("drafts")["listed"] == 0
    assert all(uid(2) not in seen for seen in bank.reads)
    bank.attempts += receipt(a, 2)
    restored = bank.command("drafts")
    assert (restored["listed"], restored["processed"], restored["missing"]) == (2, 0, 0)
    assert len(bank.bundles()) == 2


def test_manifest_pins_and_nonempty_intersection(bank):
    frozen = bank.identities()
    bank.baseline(frozen + [sha(f"old-job-{i}") for i in range(3130)])
    bank.initialize()
    result = bank.command("drafts")
    assert (
        result["campaign_size"] == 3133 and result["frozen"] == 3 and not bank.bundles()
    )
    bank.rows[0]["document_updated_at"] = "2026-01-01T00:00:00.000000+00:00"
    assert bank.command("drafts")["frozen"] == 3
    bank.texts[uid(1)] = "A new filter reduced the pressure only after warming."
    revised = bank.command()
    assert revised["pending"] == 2 and revised["changed"] == 2
    bank.command("drafts")
    before = bank.progress.read_bytes()
    private(Path(bank.profile["binding"]), {"manifest": sha("wrong")})
    assert bank.command()["phase"] == "retry"
    assert (
        bank.progress.read_bytes() == before
        and bank.index.read_text() == drafts.SUSPENDED
    )


def test_first_discovery_needs_a_match_and_no_implicit_reinitialization(bank):
    bank.baseline([sha("absent")])
    assert bank.command()["phase"] == "retry" and not bank.state.exists()
    bank.initialize()
    assert bank.command()["reason"] == "baseline_mismatch"
    assert bank.command("status")["reason"] == "baseline_mismatch"
    assert not json.loads(bank.progress.read_text())["active"]
    assert bank.command("init")["phase"] == "retry"
    bank.progress.unlink()
    assert bank.command("init")["phase"] == "retry" and not bank.progress.exists()


@pytest.mark.parametrize(
    "invalid", ["count", "digest", "duplicate", "bank", "wrong_policy"]
)
def test_manifest_input_and_scope_mismatch(bank, invalid):
    if invalid == "duplicate":
        bank.baseline([sha("repeated")] * 2)
    elif invalid == "bank":
        bank.profile["bank"] = "elsewhere"
    elif invalid == "wrong_policy":
        bank.profile["policy_sha256"] = "not a digest"
    else:
        bank.profile["campaign"]["count" if invalid == "count" else "sha256"] = (
            2 if invalid == "count" else sha("wrong")
        )
    private(bank.path, bank.profile)
    assert bank.command("init")["phase"] == "retry"
    assert not bank.reads and not bank.progress.exists()


def test_old_unmatched_is_never_replayed_and_unrelated_work_continues(bank):
    bank.rows.append(row(3, 5))
    bank.links.append((uid(41), [uid(1), uid(3)], 11))
    bank.initialize()
    result = bank.command("drafts")
    assert result["historical_review"] == 2 and result["listed"] == 2
    assert bank.command("drafts")["processed"] == 0
    bank.rows[2]["date"] = "2025-01-04T00:00:00.000000+00:00"
    assert bank.command()["pending"] == 2


def test_support_change_survives_temporary_malformed_relationship(bank):
    bank.rows.append(row(3, 7))
    bank.links.append((uid(41), [uid(1), uid(3)], 11))
    bank.baseline(bank.identities()[:3])
    bank.initialize()
    old = bank.command("drafts")
    assert old["frozen"] == 3 and old["historical_review"] == 1 and old["listed"] == 1
    bank.links[0] = (uid(40), [], 0)
    assert bank.command()["missing"] == 1
    bank.links[0] = (uid(40), [uid(1), uid(3)], 8)
    updated = bank.command("drafts")
    assert (
        updated["processed"] == 1
        and updated["missing"] == 0
        and updated["historical_review"] == 0
    )
    assert bank.command("drafts")["processed"] == 0


@pytest.mark.parametrize("mutation", ["remove", "edit", "add", "receipt"])
def test_withdraw_links_for_edited_parent_and_dependent_group(bank, mutation):
    bank.initialize()
    bank.command("drafts", batch=1)
    (receipt_file,) = bank.bundles()
    parent = receipt_file.parent
    assert bank.command("drafts")["listed"] == 2
    page = next(parent.glob("*.md"))
    if mutation == "remove":
        page.unlink()
    elif mutation == "edit":
        page.write_text("personal changes")
    elif mutation == "receipt":
        receipt_file.unlink()
    else:
        (parent / "extra").write_text("manual file")
    result = bank.command()
    assert result["held"] == 2 and result["listed"] == 0
    assert "drafts/" not in bank.index.read_text()
    assert bank.command("drafts")["processed"] == 0
    if mutation == "edit":
        assert page.read_text() == "personal changes"


def test_empty_snapshot_and_restrictions_suspend_until_verified_recovery(bank):
    bank.initialize()
    assert bank.command("drafts")["listed"] == 2
    previous = json.loads(bank.progress.read_text())["active"]
    rows = bank.rows
    bank.rows = []
    assert bank.command()["reason"] == "inventory_unavailable"
    assert bank.index.read_text() == drafts.SUSPENDED
    bank.rows = rows
    for item in rows:
        item["tags"].append("#private")
    result = bank.command()
    assert result["phase"] == "retry" and result["index_suspended"]
    assert result["reason"] == "empty_selection"
    assert previous == json.loads(bank.progress.read_text())["active"]
    for item in rows:
        item["tags"].pop()
    assert bank.command()["listed"] == 2


def test_first_pair_instability_and_corrupt_checkpoint_suspend_links(bank):
    bank.initialize()
    assert bank.command("drafts")["listed"] == 2
    bank.callbacks[bank.scans + 2] = lambda: bank.texts.update(
        {uid(2): "The humid trial used repeated measurements."}
    )
    assert (
        bank.command()["phase"] == "retry"
        and bank.index.read_text() == drafts.SUSPENDED
    )
    bank.texts.clear()
    assert bank.command()["listed"] == 2
    data = json.loads(bank.progress.read_text())
    data["coverage"]["bindings"] = {}
    private(bank.progress, data)
    size = bank.scans
    assert bank.command()["phase"] == "retry" and bank.scans == size
    assert (
        bank.index.read_text() == drafts.SUSPENDED
        and json.loads(bank.progress.read_text()) == data
    )


def test_restriction_during_render_remembers_unavailable_receipts_without_completion(
    bank, monkeypatch
):
    original = aclarai_reasoning.synthesize
    a = bank.rows[1]
    bank.attempts = receipt(a, 1)
    bank.initialize()

    def render(*args, **kwargs):
        a["tags"].append("#private")
        bank.attempts.extend(receipt(a, 2, True))
        return original(*args, **kwargs)

    monkeypatch.setattr(aclarai_reasoning, "synthesize", render)
    failed = bank.command("drafts", batch=1)
    assert (
        failed["phase"] == "retry" and failed["listed"] == 0 and failed["staged"] == 0
    )
    assert len(bank.bundles()) == 1
    a["tags"].pop()
    bank.attempts = receipt(a, 1)
    assert bank.command()["blocked"] == 1
    bank.attempts += receipt(a, 2)
    monkeypatch.setattr(
        aclarai_reasoning,
        "synthesize",
        lambda *_a, **_k: pytest.fail("rendered existing bundle"),
    )
    assert bank.command("drafts", batch=1)["listed"] == 1


def test_interrupted_index_is_repaired_only_after_fresh_reads(bank, monkeypatch):
    bank.initialize()
    original = drafts.write_index

    def crash(root, text):
        if text != drafts.SUSPENDED:
            raise OSError("simulated interrupted rename")
        original(root, text)

    monkeypatch.setattr(drafts, "write_index", crash)
    assert bank.command("drafts")["phase"] == "retry"
    assert len(bank.bundles()) == 2
    monkeypatch.setattr(drafts, "write_index", original)
    start = bank.scans
    bank.rows[1]["failed"] = True
    assert bank.command()["listed"] == 0 and bank.scans >= start + 2
    bank.rows[1]["failed"] = False
    assert bank.command()["listed"] == 2


def test_overlap_stop_and_unmanaged_index(bank):
    bank.initialize()
    with exclusive(bank.state):
        assert bank.command()["reason"] == "busy"
    stop = bank.state / "STOP"
    stop.touch(mode=0o600)
    assert bank.command()["phase"] == "paused" and not bank.reads
    stop.unlink()
    bank.index.write_text("manual notes")
    bank.index.chmod(0o600)
    assert bank.command()["phase"] == "retry"
    assert bank.index.read_text() == "manual notes"


def test_renderer_failure_is_retryable_and_no_external_fallback(bank, monkeypatch):
    bank.initialize()

    def unavailable(*_, **kwargs):
        assert kwargs.get("model") is None
        raise OSError("not available")

    monkeypatch.setattr(aclarai_reasoning, "synthesize", unavailable)
    result = bank.command("drafts")
    assert result["phase"] == "retry" and result["pending"] == 2 and not bank.bundles()


def test_permanent_render_failure_does_not_starve_other_sources(bank, monkeypatch):
    bank.rows.append(row(3, 30))
    bank.initialize()
    render = aclarai_reasoning.synthesize

    def selective(items, **kwargs):
        if any(e.ref.unit_id == uid(2) for e in items):
            raise ValueError("reject this evidence")
        return render(items, **kwargs)

    monkeypatch.setattr(aclarai_reasoning, "synthesize", selective)
    status = bank.command("drafts")
    assert status["held"] == 2 and status["listed"] == 1 and status["pending"] == 0


def test_payload_limit_includes_tags_before_renderer(bank, monkeypatch):
    bank.rows[1]["tags"].extend(
        "tag-" + str(i) + "-" + ("m" * 1000) for i in range(124)
    )
    # A second fact keeps each fact under the tag limit but makes the full job too large.
    bank.rows.append(dict(bank.rows[1], id=uid(3)))
    bank.initialize()
    monkeypatch.setattr(
        aclarai_reasoning,
        "synthesize",
        lambda *_a, **_k: pytest.fail("rendered oversized request"),
    )
    status = bank.command("drafts")
    assert status["held"] == 2 and not bank.bundles()


@pytest.mark.parametrize(
    "damage", ["malformed", "missing", "state", "permissions", "bad_limit", "no_anchor"]
)
def test_configuration_failure_suspends_only_managed_links(bank, damage):
    bank.initialize()
    assert bank.command("drafts")["listed"] == 2
    before = bank.progress.read_bytes()
    old = bank.path.read_bytes()
    batch = 32
    if damage == "malformed":
        bank.path.write_text("{")
    elif damage == "missing":
        bank.path.unlink()
    elif damage == "state":
        private(bank.path, dict(bank.profile, state=str(bank.root / "other")))
    elif damage == "permissions":
        bank.path.chmod(0o644)
    elif damage == "no_anchor":
        (bank.root / ".profile.json.incremental").unlink()
    else:
        batch = 33
    checks = bank.scans
    assert bank.command(batch=batch)["phase"] == "retry"
    assert bank.scans == checks and bank.progress.read_bytes() == before
    assert bank.index.read_text() == drafts.SUSPENDED
    if damage != "no_anchor":
        bank.path.write_bytes(old)
        bank.path.chmod(0o600)
        assert bank.command()["listed"] == 2 and bank.scans >= checks + 2


def test_failed_receipt_without_any_eligible_source_survives_restart(bank):
    a = bank.rows[1]
    bank.attempts = receipt(a, 1)
    bank.initialize()
    assert bank.command("drafts")["listed"] == 2
    for r in bank.rows:
        r["parent_tags"].append("#private")
    bank.attempts += receipt(a, 2, True)
    denied = bank.command()
    assert (
        denied["phase"] == "retry" and denied["excluded"] == 2 and not denied["listed"]
    )
    for r in bank.rows:
        r["parent_tags"].pop()
    bank.attempts = receipt(a, 1)
    assert bank.command()["missing_receipts"] == 1
    assert "drafts/" not in bank.index.read_text()


def test_replaced_child_same_total_does_not_resurrect_group(bank):
    a = bank.rows[1]
    bank.attempts = receipt(a, 1)
    bank.initialize()
    assert bank.command("drafts")["listed"] == 2
    previous = bank.attempts[1]["id"]
    bank.attempts[1]["id"] = uid(987)
    attempt = bank.command()
    assert not attempt["listed"] and attempt["missing"] == 2
    bank.attempts[1]["id"] = previous
    # Both child IDs were observed. Neither substituted set proves recovery.
    assert bank.command()["missing_receipts"] == 1


def test_draft_readonly_budget_blocks_at_next_start(bank, monkeypatch):
    from aclarai import incremental, workflow

    ticks = [0.0]
    timer = SimpleNamespace(
        monotonic=lambda: ticks[0], time=lambda: 1000, time_ns=lambda: 1
    )
    monkeypatch.setattr(workflow, "time", timer)
    monkeypatch.setattr(incremental, "time", timer)
    render = aclarai_reasoning.synthesize

    def slow(*args, **kwargs):
        assert "model" in kwargs and kwargs["model"] is None
        ticks[0] += 2
        return render(*args, **kwargs)

    monkeypatch.setattr(aclarai_reasoning, "synthesize", slow)
    bank.initialize()
    assert bank.command("drafts", seconds=1)["processed"] == 1
    assert bank.command("drafts", seconds=1)["processed"] == 1
    assert bank.command("drafts", seconds=1)["processed"] == 0


def test_unchanged_body_with_distinct_occurrences_never_transfers_a_staged_receipt(
    bank,
):
    bank.initialize()
    assert bank.command("drafts")["listed"] == 2
    bank.rows[1]["id"] = uid(91)
    bank.links[0] = (uid(40), [uid(1), uid(91)], 21)
    result = bank.command("drafts")
    assert result["held"] == 2 and result["processed"] == 0 and result["listed"] == 0
    assert len(bank.bundles()) == 2


def codex(n, mode, *, status="completed", received=20):
    record = row(n, received)
    turn, session = sha("trial"), sha("lab")
    segment = "/delivered/" if mode == "delivered" else "/"
    doc = "codex-" + sha(turn + segment + "1")
    labels = ["machine:lab", "source:codex", "workspace:trial", "session:" + session]
    attrs = {
        "turn": turn,
        "session_id": session,
        "source": "codex:lab",
        "workspace": "trial",
        "sha256": sha("original"),
        "part": "1",
        "parts": "1",
    }
    if mode == "delivered":
        attrs.update(slice=mode, turn_status=status)
    elif mode == "wrapped":
        doc = "hermes-" + sha("codex-lab")[:32] + ":" + sha(doc)
        attrs.update(kind=status)
    elif status != "completed":
        attrs.update(turn_status=status)
    record.update(
        document_id=doc,
        tags=labels,
        parent_tags=labels.copy(),
        metadata=attrs,
        parent_metadata=attrs.copy(),
    )
    return record


def replace_source(bank, source):
    bank.rows[1:] = [source]
    bank.links = [(uid(40), [uid(1), source["id"]], 10)]
    bank.attempts = receipt(source, 8) if "kind" in source["metadata"] else []


@pytest.mark.parametrize("both", [True, False])
def test_frozen_copy_and_group_need_verified_equivalence_before_edits(bank, both):
    imported, live = codex(2, "import"), codex(3, "wrapped")
    replace_source(bank, imported)
    bank.baseline(bank.identities())
    if both:
        bank.rows.append(live)
        bank.attempts = receipt(live, 8)
    bank.initialize()
    assert bank.command()["frozen"] == 3
    replace_source(bank, live)
    if not both:
        live["settled"] = False
        assert bank.command()["missing"] == 2
        live["settled"] = True
        bank.texts[uid(3)] = "Another filter increased resistance in cold weather."
        unverified = bank.command("drafts")
        assert unverified["held"] == 2 and not unverified["listed"]
        bank.texts.clear()
        same = bank.command()
        assert same["frozen"] == 3 and not same["missing"]
    bank.texts[uid(3)] = "A third filter increased resistance at lower temperatures."
    updated = bank.command()
    assert (updated["frozen"], updated["changed"], updated["pending"]) == (1, 2, 2)
    assert bank.command("drafts")["listed"] == 2
    assert not bank.command("drafts")["processed"]


def test_pre_cutover_live_catch_up_and_earlier_answers_withdraw_every_link(bank):
    early = codex(2, "delivered", received=11)
    live = codex(3, "wrapped", received=11)
    replace_source(bank, early)
    bank.baseline(bank.identities())
    replace_source(bank, live)
    bank.initialize()
    assert bank.command("drafts")["listed"] == 2
    replace_source(bank, early)
    frozen = bank.command()
    assert frozen["frozen"] == 3 and frozen["listed"] == 0
    replace_source(bank, live)
    bank.reads.clear()
    checked = bank.command("drafts")
    assert checked["reasons"]["blocked"]["earlier_answers"] == 1
    assert checked["listed"] == checked["processed"] == 0
    assert bank.reads and all(read == {uid(1)} for read in bank.reads)
    assert "drafts/" not in bank.index.read_text()


def test_pending_copy_can_never_replay_an_already_staged_alternate(bank):
    imported, live = codex(2, "import"), codex(3, "wrapped")
    replace_source(bank, imported)
    bank.initialize()
    assert bank.command()["pending"] == 2
    replace_source(bank, live)
    assert bank.command("drafts")["listed"] == 2
    replace_source(bank, imported)
    checked = bank.command("drafts")
    assert checked["held"] == 2 and checked["listed"] == checked["processed"] == 0
    assert len(bank.bundles()) == 2
    replace_source(bank, live)
    recovered = bank.command("drafts")
    assert recovered["listed"] == 2 and recovered["processed"] == 0


@pytest.mark.parametrize("reverse", [True, False])
def test_duplicate_native_ordinal_revokes_staged_group_across_restarts(bank, reverse):
    def part(n):
        record = row(2, 20)
        data = {
            "backfill_part": "1",
            "backfill_parts": "1",
            "backfill_sha256": sha(str(n)),
            "source": "hermes:system.lab",
            "session_id": "example-2",
            "turn_index": "4",
        }
        record.update(
            id=uid(n),
            document_id="hermes-"
            + sha("lab/sample/default")[:32]
            + ":"
            + sha("import-" + str(n)),
            metadata=data,
            parent_metadata=data.copy(),
        )
        return record

    one, two = part(2), part(3)
    replace_source(bank, one)
    bank.initialize()
    assert bank.command("drafts")["listed"] == 2
    bank.reads.clear()
    bank.rows[1:] = [two, one] if reverse else [one, two]
    assert not bank.command()["listed"]
    for remaining in (one, two):
        replace_source(bank, remaining)
        assert not bank.command("drafts")["listed"]
    assert bank.reads and all(read == {uid(1)} for read in bank.reads)
    assert "drafts/" not in bank.index.read_text()


def test_symlink_profile_still_suspends_managed_links_without_using_target(bank):
    bank.initialize()
    assert bank.command("drafts")["listed"] == 2
    before = bank.scans
    backup = bank.root / "other"
    bank.path.rename(backup)
    bank.path.symlink_to(backup)
    assert bank.command()["phase"] == "retry" and bank.scans == before
    assert bank.index.read_text() == drafts.SUSPENDED
    bank.path.unlink()
    backup.rename(bank.path)
    assert bank.command()["listed"] == 2


def test_damaged_locator_does_not_write_into_another_directory(bank):
    bank.initialize()
    assert bank.command("drafts")["listed"] == 2
    other = bank.root / "other"
    other.mkdir(mode=0o700)
    locator = bank.root / ".profile.json.incremental"
    data = json.loads(locator.read_bytes())
    data["state"] = str(other)
    private(locator, data)
    assert bank.command()["phase"] == "retry"
    assert not list(other.iterdir())
    assert bank.index.read_text() == drafts.SUSPENDED


def interrupt_delivery(bank, monkeypatch):
    from aclarai.incremental import IncrementalWorkspace

    def interrupt(*_args):
        raise OSError("simulated restart before recheck")

    with monkeypatch.context() as changes:
        changes.setattr(IncrementalWorkspace, "_finish", interrupt)
        status = bank.command("drafts", batch=1)
        assert status["phase"] == "retry" and status["listed"] == status["staged"] == 0
    assert len(bank.bundles()) == 1


def test_interrupted_bundle_and_rewritten_receipt_cannot_authorize_a_link(
    bank, monkeypatch
):
    bank.initialize()
    interrupt_delivery(bank, monkeypatch)
    (receipt_path,) = bank.bundles()
    receipt_data = json.loads(receipt_path.read_bytes())
    name, details = next(iter(receipt_data["files"].items()))
    target = receipt_path.parent / name
    target.write_text("Edited while stopped.")
    details[1] = drafts.digest(target.read_text())
    private(receipt_path, receipt_data)
    monkeypatch.setattr(
        aclarai_reasoning,
        "synthesize",
        lambda *_a, **_k: pytest.fail("rerendered edited bundle"),
    )
    status = bank.command("drafts")
    assert status["held"] == 2 and not status["listed"] and not status["processed"]
    assert target.read_text() == "Edited while stopped."


def test_interrupted_alternate_cannot_be_staged_twice(bank, monkeypatch):
    imported, live = codex(2, "import"), codex(3, "wrapped")
    replace_source(bank, imported)
    bank.initialize()
    interrupt_delivery(bank, monkeypatch)
    replace_source(bank, live)
    checked = bank.command("drafts")
    assert checked["held"] == 2 and not checked["listed"]
    assert len(bank.bundles()) == 1
    replace_source(bank, imported)
    monkeypatch.setattr(
        aclarai_reasoning,
        "synthesize",
        lambda *_a, **_k: pytest.fail("duplicate render"),
    )
    assert bank.command("drafts", batch=1)["listed"] == 1


def test_restart_before_final_bundle_rename_uses_the_pinned_bytes(bank, monkeypatch):
    bank.initialize()
    rename = Path.rename

    def interrupted(path, destination):
        if destination.parent == bank.state / "drafts":
            raise OSError("interrupted bundle publication")
        return rename(path, destination)

    with monkeypatch.context() as changes:
        changes.setattr(Path, "rename", interrupted)
        assert bank.command("drafts", batch=1)["phase"] == "retry"
    assert not bank.bundles()
    monkeypatch.setattr(
        aclarai_reasoning,
        "synthesize",
        lambda *_a, **_k: pytest.fail("duplicate render"),
    )
    assert bank.command("drafts", batch=1)["listed"] == 1


def test_synthetic_frozen_campaign_scale_and_verified_resume(bank):
    """Exercise a large synthetic historical campaign and a bounded update."""
    bank.rows.extend(row(i, 10) for i in range(10_000, 13_197))
    jobs = bank.identities()
    assert len(set(jobs)) == len(jobs) == 3200
    bank.baseline(jobs)
    bank.initialize()

    def verify(mode, *, processed, pending, listed, missing=0):
        result = bank.command(mode)
        assert result["phase"] != "retry" and result["frozen"] == 3200
        assert result["external_spend"] == result["external_calls"] == 0
        assert result["processed"] == processed and result["pending"] == pending
        assert result["listed"] == listed and result["missing"] == missing
        return result

    verify("drafts", processed=0, pending=0, listed=0)
    assert not bank.bundles()
    additions = [row(i, i) for i in range(20_000, 20_034)]
    session = additions[0]
    bank.rows.extend(additions)
    bank.attempts = receipt(session, 1)
    bank.links.append((uid(41), [uid(1), session["id"]], 21_000))
    verify("track", processed=0, pending=35, listed=0)
    verify("drafts", processed=32, pending=3, listed=32)
    verify("drafts", processed=3, pending=0, listed=35)
    before = {f: f.stat().st_mtime_ns for f in bank.bundles()}
    assert len(before) == 35

    bank.reads.clear()
    session["tags"].append("#private")
    bank.attempts += receipt(session, 2, True)
    verify("track", processed=0, pending=0, listed=33, missing=2)
    session["tags"].pop()
    bank.attempts = receipt(session, 1)
    held = verify("drafts", processed=0, pending=0, listed=33, missing=2)
    assert held["missing_receipts"] == 1
    assert all(session["id"] not in read for read in bank.reads)
    bank.attempts += receipt(session, 2)
    verify("drafts", processed=0, pending=0, listed=35)
    assert before == {f: f.stat().st_mtime_ns for f in bank.bundles()}
