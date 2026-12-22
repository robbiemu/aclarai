"""Exercise local accounting with synthetic inputs and no API transport."""

import shutil
import sqlite3
from contextlib import closing

import pytest
from aclarai.api_policy import MODEL, input_bound, request_settings, reserve_cost
from aclarai.profile import Profile
from aclarai.spending import Ledger, bind
from aclarai.workflow import Held, fingerprint
from aclarai_contracts import Scope


@pytest.fixture
def profile(tmp_path):
    return Profile(
        Scope("hindsight", "synthetic"), tmp_path / "unused", tmp_path / "state", {}
    )


def plan(*, mode="simulation", ceiling="1.00", **changes):
    fields = {
        "policy": {"ceiling_usd": ceiling, "max_requests_per_minute": 6},
        "transport": mode,
        "requests": ["a", "b"],
        "model": MODEL,
        "request_settings": request_settings(),
        **changes,
    }
    if mode == "openai":
        prompts = {"a": "payload", "b": "more"}
        fields["prompt_hashes"] = {
            j: fingerprint(prompts[j]) for j in fields["requests"]
        }
        fields["input_bounds"] = {
            j: input_bound(prompts[j]) for j in fields["requests"]
        }
    return dict(fields, digest=fingerprint(fields))


def success(_):
    return 200, {
        "model": MODEL,
        "service_tier": "default",
        "status": "completed",
        "usage": {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10},
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "draft"}]}
        ],
    }


def test_reestimate_revokes_stale_handles_and_approvals(profile):
    before = bind(profile, plan(), initialize=True)
    assert before == bind(profile, plan(), initialize=True)
    with closing(Ledger.for_run(profile, plan())) as old:
        bind(profile, plan(ceiling="0.05"), initialize=True)
        after = bind(profile, plan(), initialize=True)
        assert after["digest"] != before["digest"]
        with pytest.raises(Held):
            old.reserve("a", "payload", 0)
        assert old.total() == 0
    with pytest.raises(Held):
        Ledger(profile.state / "spending.sqlite", before)


@pytest.mark.parametrize(
    "changes",
    [
        {"mode": "openai"},
        {"model": "retired"},
        {"ceiling": "1.01"},
        {"request_settings": {}},
        {"price_usd_per_million": {"input": 1}},
    ],
)
def test_first_reservation_locks_policy_and_preserves_unknown(profile, changes):
    bind(profile, plan(), initialize=True)
    with closing(Ledger.for_run(profile, plan())) as first:
        first.reserve("a", "payload", 0)
        with closing(Ledger.for_run(profile, plan())) as other, pytest.raises(Held):
            other.reserve("b", "other", 10)
    with pytest.raises(Held):
        bind(profile, plan(**changes), initialize=True)
    with closing(Ledger.for_run(profile, plan())) as restarted:
        assert restarted.total() == reserve_cost("payload")
        with pytest.raises(Held):
            restarted.reserve("a", "payload", 15)


@pytest.mark.parametrize(
    "damage",
    [
        "DROP TABLE jobs",
        "DELETE FROM jobs",
        "DELETE FROM campaign",
        "UPDATE identity SET nonce='broken'",
        "ALTER TABLE jobs ADD COLUMN extra TEXT",
    ],
)
def test_damage_never_reinitializes_existing_ledger(profile, damage):
    bind(profile, plan(), initialize=True)
    with closing(Ledger.for_run(profile, plan())) as ledger:
        ledger.reserve("a", "payload", 0)
        ledger.db.execute(damage)
    path = profile.state / "spending.sqlite"
    prior = path.read_bytes()
    with pytest.raises(Held):
        bind(profile, plan(), initialize=True)
    with pytest.raises(Held):
        Ledger.for_run(profile, plan())
    assert path.read_bytes() == prior


def test_missing_and_legacy_ledgers_never_start_a_run(profile):
    profile.state.mkdir(mode=0o700)
    path = profile.state / "spending.sqlite"
    with pytest.raises(Held):
        Ledger.for_run(profile, plan())
    with pytest.raises(Held):
        Ledger(path, plan(mode="openai"))
    assert not path.exists()
    path.touch(mode=0o600)
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE identity(id INTEGER PRIMARY KEY CHECK (id=1), nonce TEXT)"
        )
    prior = path.read_bytes()
    with pytest.raises(Held):
        bind(profile, plan(), initialize=True)
    assert path.read_bytes() == prior


def test_replaced_ledger_stops_open_and_new_handles(profile):
    bind(profile, plan(), initialize=True)
    path = profile.state / "spending.sqlite"
    with closing(Ledger.for_run(profile, plan())) as ledger:
        saved = path.rename(profile.state / "saved")
        shutil.copy2(saved, path)
        with pytest.raises(Held):
            ledger.reserve("a", "payload", 0)
        with pytest.raises(Held):
            Ledger.for_run(profile, plan())


def test_live_throttle_is_never_refunded_or_retried(profile):
    bind(profile, plan(mode="openai"), initialize=True)
    calls = []

    def refusal(text):
        calls.append(text)
        return 429, {"error": {"code": "rate_limit_exceeded"}}

    for _ in range(2):
        with closing(Ledger.for_run(profile, plan(mode="openai"))) as ledger:
            with pytest.raises(Held):
                ledger.invoke("a", "payload", refusal, profile.state / "STOP")
            assert ledger.total() == reserve_cost("payload")
            assert not ledger.canary_ready("a")
    assert calls == ["payload"]


def test_rate_survives_slow_dispatch_restart_and_stop(profile):
    bind(profile, plan(), initialize=True)
    stop = profile.state / "STOP"
    now = 0

    def slow(text):
        nonlocal now
        now += 30
        return success(text)

    with closing(Ledger.for_run(profile, plan())) as ledger:
        assert ledger.invoke("a", "payload", slow, stop, lambda: now) == "draft"
        assert not ledger.canary_ready("a")
    with closing(Ledger.for_run(profile, plan())) as ledger:
        assert ledger.invoke("a", "payload", pytest.fail, stop, lambda: now) == "draft"
        ledger.validated("a")
        assert ledger.canary_ready("a")
        assert ledger.reserve("b", "more", now) == (None, 10)
        with pytest.raises(Held, match="stopped"):
            ledger.invoke(
                "b", "more", pytest.fail, stop, lambda: now, lambda _: stop.touch()
            )
        assert ledger.reserve("b", "more", now + 10) == (None, 0)


def test_one_cent_ceiling_exact_fit_and_overflow(profile):
    bind(profile, plan(ceiling="0.01"), initialize=True)
    with closing(Ledger.for_run(profile, plan(ceiling="0.01"))) as ledger:
        exact = "a" * 3856
        assert reserve_cost(exact) == 10_000_000
        with pytest.raises(Held, match="ceiling"):
            ledger.reserve("a", exact + "x", 0)
        assert ledger.total() == 0
        ledger.reserve("a", exact, 0)
        assert ledger.total() == ledger.limit


@pytest.mark.parametrize(
    "field", ["charge=1", "result='rewritten'", "provider_receipt='edited'"]
)
def test_changed_billing_and_results_block_restart(profile, field):
    bind(profile, plan(), initialize=True)
    with closing(Ledger.for_run(profile, plan())) as ledger:
        ledger.invoke("a", "payload", success, profile.state / "STOP")
        ledger.db.execute("UPDATE jobs SET " + field)
    with pytest.raises(Held):
        Ledger.for_run(profile, plan())


@pytest.fixture
def live_policy(profile):
    # Exercise production accounting with fake callbacks and no actual network.
    return bind(profile, plan(mode="openai"), initialize=True)


def paid_reply(text):
    status, body = success(text)
    return status, dict(body, id="resp_synthetic")


@pytest.mark.parametrize("outcome", ["completed", "ambiguous", "refused"])
def test_sqlite_only_rewind_never_permits_resend(profile, live_policy, outcome):
    path = profile.state / "spending.sqlite"
    prior, physical = path.read_bytes(), path.stat().st_ino
    calls = []

    def dispatch(prompt):
        calls.append(prompt)
        if outcome == "ambiguous":
            raise TimeoutError
        if outcome == "refused":
            return 429, {"error": {"code": "rate_limit_exceeded"}}
        return paid_reply(prompt)

    with closing(Ledger.for_run(profile, live_policy)) as ledger:
        if outcome == "completed":
            ledger.invoke("a", "payload", dispatch, profile.state / "STOP")
            (profile.state / "a.draft.json").write_text("[]")
            ledger.validated("a")
        else:
            with pytest.raises(Held):
                ledger.invoke("a", "payload", dispatch, profile.state / "STOP")
    path.write_bytes(prior)
    assert path.stat().st_ino == physical
    with pytest.raises(Held, match="witness"):
        Ledger.for_run(profile, plan(mode="openai"))
    with pytest.raises(Held):
        bind(profile, plan(), initialize=True)
    path.rename(profile.state / "stale")
    with pytest.raises(Held, match="witness"):
        bind(profile, plan(mode="openai"), initialize=True)
    assert calls == ["payload"] and not path.exists()


def test_orphan_draft_blocks_before_another_live_job(profile, live_policy):
    with closing(Ledger.for_run(profile, live_policy)) as ledger:
        (profile.state / "b.draft.json").write_text("[]")
        with pytest.raises(Held, match="orphan"):
            ledger.invoke("a", "payload", pytest.fail, profile.state / "STOP")
        assert ledger.total() == 0


def test_crash_between_witness_and_sql_commit_cannot_send(
    profile, live_policy, monkeypatch
):
    with closing(Ledger.for_run(profile, live_policy)) as ledger:
        record = ledger._record

        def crash(marker):
            record(marker)
            raise SystemExit

        monkeypatch.setattr(ledger, "_record", crash)
        with pytest.raises(SystemExit):
            ledger.invoke("a", "payload", pytest.fail, profile.state / "STOP")
        assert ledger.total() == 0
    (marker,) = (profile.state / "spending-witnesses").iterdir()
    assert marker.stat().st_size == 0 and marker.stat().st_mode & 0o777 == 0o400
    with pytest.raises(Held, match="witness"):
        Ledger.for_run(profile, live_policy)


@pytest.mark.parametrize("change", ["missing", "extra", "link", "public"])
def test_live_witness_set_must_match_before_replay(profile, live_policy, change):
    with closing(Ledger.for_run(profile, live_policy)) as ledger:
        ledger.invoke("a", "payload", paid_reply, profile.state / "STOP")
        folder = profile.state / "spending-witnesses"
        marker = next(folder.iterdir())
        if change == "extra":
            (folder / "extra").touch()
        elif change == "public":
            marker.chmod(0o644)
        else:
            target = marker.rename(profile.state / "old")
            if change == "link":
                marker.symlink_to(target)
        with pytest.raises(Held, match="witness"):
            ledger.invoke("a", "payload", pytest.fail, profile.state / "STOP")


@pytest.mark.parametrize(
    "src,out,charge",
    [
        (8, 2, 1),
        (8.5, 2, 18_500),
        (8, 2.5, 20_500),
        (1032, 2, 1_042_000),
        (8, 1025, 5_133_000),
    ],
)
def test_recomputed_digest_does_not_excuse_bad_usage(
    profile, live_policy, src, out, charge
):
    with closing(Ledger.for_run(profile, live_policy)) as ledger:
        ledger.invoke("a", "payload", paid_reply, profile.state / "STOP")
        ledger.validated("a")
        forged = fingerprint(
            [
                ledger.digest,
                "a",
                charge,
                src,
                out,
                fingerprint("resp_synthetic"),
                "draft",
            ]
        )
        ledger.db.execute(
            "UPDATE jobs SET input_tokens=?,output_tokens=?,charge=?,result_digest=?",
            (src, out, charge, forged),
        )
        for job, prompt in [("a", "payload"), ("b", "more")]:
            with pytest.raises(Held, match="receipt"):
                ledger.reserve(job, prompt, 1e12)
        with pytest.raises(Held, match="receipt"):
            ledger.reviewed_results()
    with pytest.raises(Held, match="receipt"):
        Ledger.for_run(profile, live_policy)


def test_canary_requires_exact_prompt_and_validated_campaign_receipt(
    profile, live_policy
):
    stop = profile.state / "STOP"
    with closing(Ledger.for_run(profile, live_policy)) as ledger:
        with pytest.raises(Held, match="prompt"):
            ledger.invoke("a", "PAYLOAD", pytest.fail, stop)
        ledger.invoke("a", "payload", paid_reply, stop)
        with pytest.raises(Held):
            ledger.canary_receipt("a")
        ledger.validated("a")
        receipt = ledger.canary_receipt("a")
        result = ledger.db.execute("SELECT result_digest FROM jobs").fetchone()[0]
        assert receipt == fingerprint([ledger.digest, result])
    with closing(Ledger.for_run(profile, live_policy)) as ledger:
        assert ledger.canary_receipt("a") == receipt
        with pytest.raises(Held, match="prompt"):
            ledger.invoke("a", "PAYLOAD", pytest.fail, stop)


def test_simulated_receipt_cannot_move_to_live_ledger(profile, live_policy):
    with closing(Ledger(profile.state / "fixture", plan())) as simulated:
        simulated.invoke("a", "payload", paid_reply, profile.state / "STOP")
        simulated.validated("a")
        row = simulated.db.execute("SELECT * FROM jobs").fetchone()
        ready = simulated.db.execute("SELECT next FROM campaign").fetchone()
    with closing(Ledger.for_run(profile, live_policy)) as live:
        live.db.execute(
            "INSERT INTO jobs VALUES(" + ",".join("?" for _ in row) + ")", row
        )
        live.db.execute("UPDATE campaign SET next=?,job_count=1", ready)
        with pytest.raises(Held, match="receipt"):
            live.canary_receipt("a")


def test_lost_reservation_cannot_settle(profile, live_policy):
    with closing(Ledger.for_run(profile, live_policy)) as ledger:

        def lost(text):
            ledger.db.execute("UPDATE jobs SET flight=?", ("0" * 32,))
            return paid_reply(text)

        with pytest.raises(Held):
            ledger.invoke("a", "payload", lost, profile.state / "STOP")
        assert ledger.db.execute("SELECT state FROM jobs").fetchone() == ("unknown",)
        assert ledger.total() == reserve_cost("payload")


def test_dangling_stop_stops_before_any_reservation(profile, live_policy):
    stop = profile.state / "STOP"
    stop.symlink_to(profile.state / "absent")
    with closing(Ledger.for_run(profile, live_policy)) as ledger:
        with pytest.raises(Held, match="stopped"):
            ledger.invoke("a", "payload", pytest.fail, stop)
        assert ledger.total() == 0


@pytest.mark.parametrize(
    "update",
    [
        "UPDATE campaign SET next=0",
        "UPDATE jobs SET ready=1",
        "UPDATE jobs SET input_cap=input_cap+1",
    ],
)
def test_pacing_and_prompt_limits_checked_on_open_handles(profile, live_policy, update):
    with closing(Ledger.for_run(profile, live_policy)) as ledger:
        ledger.invoke("a", "payload", paid_reply, profile.state / "STOP")
        with closing(sqlite3.connect(ledger.path, isolation_level=None)) as other:
            other.execute(update)
        with pytest.raises(Held):
            ledger.reserve("b", "more", 1e12)
        with pytest.raises(Held):
            ledger.reserve("a", "payload", 1e12)
    with pytest.raises(Held):
        Ledger.for_run(profile, live_policy)
