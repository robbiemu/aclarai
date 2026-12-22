"""Signed live refreshes using disposable workspaces and synthetic sources."""

import hmac
import json
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from uuid import uuid4

import aclarai_reasoning
import pytest
from aclarai import budget, cli, events, sync, webhook
from aclarai.event_queue import inbox
from aclarai.onboarding import SetupError
from aclarai.profile import Profile
from aclarai.workflow import Held
from aclarai_contracts import Inventory
from aclarai_obsidian.updates import INDEX
from test_sync import SCOPE, A, B, C, Demo, forbidden

SECRET = b"standalone-synthetic-example-key-42"
PRIVATE = "test payload must never reach disk"


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.setattr(budget, "_request", forbidden)
    monkeypatch.setattr(budget, "_read_key", forbidden)
    d = Demo(tmp_path, monkeypatch)
    d.enable()
    yield d
    assert d.legacy.read_bytes() == b"frozen import"
    assert (d.vault / "Personal.md").read_text() == "Leave this alone."


def controls(demo, **updates):
    path = demo.root / "hook.key"
    path.write_bytes(SECRET + b"\n")
    path.chmod(0o600)
    return demo.args(
        **{
            "webhook_port": 18240,
            "webhook_secret_file": str(path),
            "run": True,
            "interval": None,
            "on_retain": False,
            **updates,
        }
    )


def session_for(demo, **updates):
    session = sync.Session(controls(demo, **updates), demo.path, demo.state)
    session.prepare()
    return session


def envelope(**changes):
    return json.dumps(
        {
            "event": "consolidation.completed",
            "event_id": str(uuid4()),
            "operation_id": "shared-operation",
            "status": "completed",
            "bank_id": SCOPE.workspace,
            "timestamp": "2000-01-01T00:00:01Z",
            "data": {"document_id": PRIVATE},
            **changes,
        }
    ).encode()


def signature(body):
    now = int(time.time())
    mac = hmac.digest(SECRET, str(now).encode() + b"." + body, "sha256")
    return f"t={now},v1={mac.hex()}"


def test_inbox_serializes_workers_and_survives_retries(demo):
    root = demo.state / "updates"
    with inbox(root) as queue:
        with pytest.raises(BlockingIOError), inbox(root):
            pytest.fail("two active listeners")
        assert queue.accept("01" * 32)
        start, count = queue.snapshot()
        assert count == 1 and not queue.wake.is_set()
        assert not queue.accept("01" * 32) and not queue.wake.is_set()
        assert queue.accept("02" * 32) and queue.wake.is_set()
        queue.complete(start)
    with inbox(root) as queue:
        assert not queue.accept("01" * 32)
        end, count = queue.snapshot()
        assert count == 1 and end > start
        queue.complete(end)
        assert queue.snapshot() == (0, 0)
        assert not queue.accept("02" * 32)


def test_live_overlapping_events_do_not_duplicate_publication(
    demo, monkeypatch, capsys
):
    # The sender connects over loopback while the foreground publisher is
    # still inside step(). Waiting for publication here would deadlock.
    port = None

    @contextmanager
    def ephemeral(_port, deliver):
        nonlocal port
        with webhook.listen(0, deliver) as port:
            yield port

    def post(body):
        connection = HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            connection.request(
                "POST",
                "/hindsight",
                body,
                {
                    "Content-Type": "application/json",
                    "X-Hindsight-Signature-V2": signature(body),
                },
            )
            response = connection.getresponse()
            assert response.status == 204 and response.read() == b""
        finally:
            connection.close()

    first, second, third = envelope(), envelope(), envelope()
    processed = []
    combined = []
    scans = []
    normal = events.step
    synthesize = aclarai_reasoning.synthesize
    combine = aclarai_reasoning.consolidate_references

    def source(payload, **kw):
        processed.append(payload)
        assert kw["model"] is None
        return synthesize(payload, **kw)

    def library(evidence, groups):
        combined.append(evidence)
        return combine(evidence, groups)

    def scan(*args):
        result = normal(*args)
        scans.append((result["action"], result["processed"]))
        if len(scans) == 2:
            assert "12%" in demo.text() and "18%" in demo.text()
            post(first)
            demo.reader.current = Inventory(SCOPE, (B, C))
            for event in (second, third, second, first):
                post(event)
        return result

    monkeypatch.setattr(events, "listen", ephemeral)
    monkeypatch.setattr(events, "step", scan)
    monkeypatch.setattr(events, "COALESCE", 0.01)
    monkeypatch.setattr(events, "DAY", 4)
    monkeypatch.setattr(aclarai_reasoning, "synthesize", source)
    monkeypatch.setattr(aclarai_reasoning, "consolidate_references", library)
    reports = []

    def emit(result):
        reports.append(result.copy())
        if len(reports) == 1:
            demo.reader.current = Inventory(SCOPE, (A, B))
            post(envelope(bank_id="elsewhere"))
            post(envelope(status="failed"))
            post(envelope(event="retain.completed"))
            post(first)
            post(first)

    reports.append(sync.execute(controls(demo, cycles=3), emit))
    assert [s["trigger"] for s in reports] == ["startup", "event", "event"]
    assert [s["events"] for s in reports] == [0, 1, 2]
    assert all(s["phase"] == "current" and s["external_calls"] == 0 for s in reports)
    assert [n for _, n in scans] == [0, 1, 1]
    assert processed == [(B,), (C,)] and len(combined) == 2
    assert reports[-1]["kinds"] == {
        "subject": 1,
        "topic": 1,
        "concept": 1,
        "synthesis": 3,
    }
    assert "7%" in demo.text() and "12%" in demo.text() and "18%" not in demo.text()
    with inbox(demo.state / "updates") as queue:
        assert queue.snapshot() == (0, 0)
    assert capsys.readouterr() == ("", "")
    for file in demo.state.rglob("*"):
        if file.is_file():
            assert PRIVATE.encode() not in file.read_bytes()
            assert SECRET not in file.read_bytes()
    assert PRIVATE not in demo.text()


def test_restart_between_publication_and_ack_is_a_verified_noop(demo, monkeypatch):
    session = session_for(demo, cycles=1)
    demo.reader.current = Inventory(SCOPE, (A, B))
    with inbox(session.root) as queue:
        queue.accept("ab" * 32)
        with monkeypatch.context() as patch:

            def crash(_seq):
                raise OSError("power loss")

            patch.setattr(queue, "complete", crash)
            with pytest.raises(OSError, match="power loss"):
                events.consume(session, queue, forbidden)
    files = demo.files()
    identity = demo.folder.stat().st_ino
    assert "12%" in demo.text()
    monkeypatch.setattr(aclarai_reasoning, "synthesize", forbidden)
    monkeypatch.setattr(aclarai_reasoning, "consolidate_references", forbidden)
    with inbox(session.root) as queue:
        assert not queue.accept("ab" * 32)
        result = events.consume(session_for(demo, cycles=1), queue, forbidden)
        assert result["events"] == 1 and result["processed"] == 0
        assert result["action"] == "unchanged" and result["current"]
        assert demo.files() == files and identity == demo.folder.stat().st_ino
        assert queue.snapshot() == (0, 0)


def test_source_retry_catchup_and_conflict_do_not_drop_work(demo, monkeypatch):
    demo.reader.current = Inventory(SCOPE, (B, C))
    session = session_for(demo, cycles=1, batch=1)
    with inbox(session.root) as queue:
        queue.accept("ee" * 32)
        with sync.exclusive(demo.state):
            assert events.consume(session, queue, forbidden)["reason"] == "busy"
        assert events.consume(session, queue, forbidden)["phase"] == "catching_up"
        assert queue.snapshot()[1] == 1
        demo.reader.current = Inventory(SCOPE, (), complete=False)
        assert events.consume(session, queue, forbidden)["phase"] == "retry"
        assert queue.snapshot()[1] == 1
        demo.reader.current = Inventory(SCOPE, (B, C))
        assert events.consume(session, queue, forbidden)["current"]
        assert queue.snapshot()[1] == 0
        (demo.folder / INDEX).write_text("my hand edit")
        queue.accept("ff" * 32)
        assert events.consume(session, queue, forbidden)["phase"] == "held"
        assert queue.snapshot()[1] == 1
        assert (demo.folder / INDEX).read_text() == "my hand edit"
        monkeypatch.setattr(Profile, "connect", forbidden)
        session.stop.touch()
        assert events.consume(session, queue, forbidden)["phase"] == "paused"
        assert queue.snapshot()[1] == 1


def test_missed_withdrawal_repaired_daily_without_idle_reads(demo, monkeypatch):
    session = session_for(demo, cycles=2)
    assert events.DAY == 86400
    now = [1234.0]
    monkeypatch.setattr(events, "monotonic", lambda: now[0])
    reports = []

    def once(status):
        reports.append(status)
        assert len(reports) == 1 and status["trigger"] == "startup"
        demo.reader.current = Inventory(SCOPE, ())

    with inbox(session.root) as queue:

        def wait(seconds):
            assert 0 < seconds <= 1
            now[0] += 3600
            return False

        monkeypatch.setattr(queue.wake, "wait", wait)
        result = events.consume(session, queue, once)
    assert now[0] == 1234 + 86400
    assert result["current"] and result["trigger"] == "daily"
    assert "18%" not in demo.text() and set(demo.files()) == {INDEX}


def test_daily_deadline_survives_bursts_and_retry_backoff(demo, monkeypatch):
    session = session_for(demo, cycles=5)
    start = 15.0
    now = [start]
    delays = []
    monkeypatch.setattr(events, "monotonic", lambda: now[0])

    def advance(seconds):
        now[0] += seconds

    monkeypatch.setattr(events, "sleep", advance)
    with inbox(session.root) as queue:
        queue.wake.set()
        for value in (2, 4):
            assert events._wait(session, queue, start + 86400, value) == "retry"
            delays.append(now[0] - start)
        assert delays == [2, 6]
        assert events._wait(session, queue, start + 86400, 0) == "event"
        assert now[0] == start + 7
        queue.wake.clear()
        now[0] = start + 86400
        assert events._wait(session, queue, start + 86400, 0) == "daily"
        demo.once(revoke=True)
        with pytest.raises(SetupError):
            events._wait(session, queue, start + 86400, 0)


def test_changed_combined_cache_cannot_replace_live_content(demo):
    path = demo.state / "updates/combined.json"
    data = json.loads(path.read_bytes())
    data["pages"][0]["title"] = "forged"
    path.write_text(json.dumps(data))
    assert demo.run()["phase"] == "retry"
    assert set(demo.files()) == {INDEX}
    assert "forged" not in demo.text()


def test_screened_events_respect_frozen_review_and_withdrawal(tmp_path, monkeypatch):
    from test_incremental import row

    demo = Demo(tmp_path, monkeypatch, screened=True)
    demo.enable()
    session = session_for(demo, cycles=1)
    with inbox(session.root) as queue:
        demo.bank.rows.append(row(5, 54))
        queue.accept("ae" * 32)
        new = events.consume(session, queue, forbidden)
        assert new["frozen"] == 1 and new["processed"] == 1
        demo.bank.rows[1]["tags"].append("#private")
        queue.accept("af" * 32)
        changed = events.consume(session, queue, forbidden)
        assert changed["phase"] == "partial" and changed["enabled"]
        assert changed["missing"] and queue.snapshot() == (0, 0)
        assert demo.bank.rows[1]["document_id"] not in demo.text()
        assert demo.bank.rows[2]["document_id"] in demo.text()
        assert demo.once(status=True)["enabled"]


def test_event_modes_filter_before_scheduling(demo, monkeypatch):
    @contextmanager
    def check(_port, deliver):
        for kind in (
            "retain.completed",
            "consolidation.completed",
            "mental_model.refreshed",
        ):
            data = envelope(event=kind)
            deliver(data, signature(data))
            deliver(data, signature(data))
        yield 18240

    monkeypatch.setattr(events, "listen", check)
    for trigger in (False, True):
        answer = sync.execute(controls(demo, cycles=1, on_retain=trigger), forbidden)
        # Pages enabled, plus the selected completion type.
        assert answer["current"] and answer["events"] == 2


@pytest.mark.parametrize(
    "change",
    [
        {"run": False},
        {"follow": True},
        {"interval": 5},
        {"webhook_port": 0},
        {"webhook_port": 65536},
        {"webhook_port": None},
        {"webhook_secret_file": None},
        {"on_retain": True, "webhook_port": None, "webhook_secret_file": None},
    ],
)
def test_requires_explicit_event_mode_and_approval(demo, monkeypatch, change):
    monkeypatch.setattr(events, "listen", forbidden)
    monkeypatch.setattr(Profile, "connect", forbidden)
    with pytest.raises(SetupError):
        sync.execute(controls(demo, **change), forbidden)


def test_cannot_receive_without_original_approval(tmp_path, monkeypatch):
    demo = Demo(tmp_path, monkeypatch)
    args = controls(demo, cycles=1)
    monkeypatch.setattr(events, "listen", forbidden)
    with pytest.raises(SetupError):
        sync.execute(args, forbidden)
    demo.enable()
    (demo.state / "STOP").touch()
    assert sync.execute(args, forbidden)["phase"] == "paused"
    (demo.state / "STOP").unlink()
    profile = json.loads(demo.path.read_text())
    profile["scope"]["workspace"] = "different"
    demo.path.write_text(json.dumps(profile))
    with pytest.raises(Held):
        sync.execute(args, forbidden)
    assert not (demo.state / "updates/events").exists()


@pytest.mark.parametrize(
    "condition", ["short", "open", "linked", "reader", "notes", "state", "relative"]
)
def test_use_dedicated_private_signing_file(demo, monkeypatch, condition):
    args = controls(demo)
    path = Path(args.webhook_secret_file)
    if condition == "short":
        path.write_bytes(b"short")
    elif condition == "open":
        path.chmod(0o644)
    elif condition == "linked":
        (demo.root / "linked").symlink_to(path)
        args.webhook_secret_file = str(demo.root / "linked")
    elif condition == "reader":
        alias = demo.root / "unused"
        path.rename(alias)
        args.webhook_secret_file = str(alias)
    elif condition in ("notes", "state"):
        alias = (demo.vault if condition == "notes" else demo.state) / "key"
        path.rename(alias)
        args.webhook_secret_file = str(alias)
    else:
        args.webhook_secret_file = "relative"
    monkeypatch.setattr(events, "listen", forbidden)
    monkeypatch.setattr(Profile, "connect", forbidden)
    with pytest.raises((Held, ValueError, SetupError)):
        sync.execute(args, forbidden)


def test_signed_delivery_rejected_if_not_durable(demo, monkeypatch, capsys):
    session = session_for(demo)
    with inbox(session.root) as queue:

        def store(_body, header):
            if header == "bad":
                raise PermissionError
            queue.accept("33" * 32)

        def full(_receipt):
            raise OSError(PRIVATE)

        monkeypatch.setattr(queue, "accept", full)
        with webhook.listen(0, store) as port:

            def send(headers, path="/hindsight", method="POST"):
                conn = HTTPConnection("127.0.0.1", port, timeout=3)
                try:
                    conn.putrequest(method, path)
                    for k, v in headers:
                        conn.putheader(k, v)
                    conn.endheaders(b"x")
                    response = conn.getresponse()
                    assert not response.read()
                    return response.status
                finally:
                    conn.close()

            length = [("Content-Length", "1")]
            sig = [("X-Hindsight-Signature-V2", signature(b"x"))]
            assert send(length) == 401
            assert send(length + [("X-Hindsight-Signature-V2", "bad")]) == 401
            assert send(length + sig + sig) == 401
            assert send(length * 2 + sig) == 400
            assert send(length + sig + [("Transfer-Encoding", "chunked")]) == 400
            assert send([("Content-Length", "65537")] + sig) == 400
            assert send(length + sig, path="/hindsight?unexpected=1") == 404
            assert send(length + sig, method="GET") == 501
            assert send(length + sig) == 503
            assert queue.snapshot() == (0, 0)
        assert capsys.readouterr() == ("", "")


def test_cli_redacts_secret_and_helps_with_controls(demo, monkeypatch, capsys):
    prefix = [
        "aclarai",
        "--profile",
        str(demo.path),
        "sync",
        "--vault",
        str(demo.vault),
        "--run",
    ]
    monkeypatch.setattr(
        "sys.argv",
        prefix + ["--webhook-port", "1", "--webhook-secret-file", SECRET.decode()],
    )
    assert cli.main() == 2
    output = capsys.readouterr()
    assert (
        not output.out
        and SECRET.decode() not in output.err
        and str(demo.path) not in output.err
    )
    monkeypatch.setattr("sys.argv", prefix + ["--webhook-port", "1", "--follow"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "Invalid arguments" in capsys.readouterr().err


def test_offline_receipt_counts_are_distinct_and_never_consume(demo, monkeypatch):
    monkeypatch.setattr(Profile, "connect", forbidden)
    root = demo.state / "updates"
    assert "events_pending" not in demo.once(status=True)
    assert not (root / "events").exists()
    with inbox(root) as queue:
        assert queue.accept("11" * 32)
        through, _ = queue.snapshot()
        assert not queue.accept("11" * 32)
        assert queue.accept("22" * 32)
        status = demo.once(status=True)
        assert status["events_received"] == status["events_pending"] == 2
        assert queue.snapshot()[1] == 2
        queue.complete(through)
        assert demo.once(status=True)["events_pending"] == 1
    status = demo.once(status=True)
    assert status["events_received"] == 2 and status["events_pending"] == 1
    assert status["current"] is False


def test_one_listener_per_workspace_even_on_different_ports(demo, monkeypatch):
    monkeypatch.setattr(events, "listen", forbidden)
    monkeypatch.setattr(Profile, "connect", forbidden)
    with inbox(demo.state / "updates"), pytest.raises(SetupError, match="busy"):
        sync.execute(controls(demo), forbidden)


def test_event_receipts_stay_private(demo):
    root = demo.state / "updates"
    with inbox(root) as queue:
        assert queue.accept("11" * 32)
    path = root / "events/receipts.sqlite3"
    path.chmod(0o644)
    with pytest.raises(Held, match="unsafe"), inbox(root):
        pytest.fail("opened unsafe receipts")
    assert sync.execute(demo.args(status=True), forbidden)["phase"] == "retry"
    # Receipt trouble cannot prevent local revocation.
    assert demo.once(revoke=True)["phase"] == "revoked"
