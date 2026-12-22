"""End-to-end updates using only disposable profiles, vaults and synthetic sources."""

import json
import re
import socket
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import aclarai_reasoning
import pytest
from aclarai import budget, cli, sync
from aclarai.profile import Profile
from aclarai.workflow import Workspace
from aclarai_contracts import Answer, Hold, Inventory, Status, to_dict
from aclarai_obsidian import chat_publication
from aclarai_obsidian.updates import FOLDER, INDEX
from test_incremental import Bank, row
from test_independent_workflow import MONITOR, SCOPE, TRIAL, Reader, profile, record
from test_reviewed_delivery import _campaign

A = record(
    "garden",
    "a",
    "Adaptive retries improved continuity by 18% during brief injected failures.",
)
B = record(
    "terrace",
    "b",
    "Adaptive retries improved continuity by 12% during sustained failures.",
)
C = record(
    "garden",
    "a",
    "Adaptive retries improved continuity by 7% during brief injected failures.",
)


def forbidden(*_args, **_kwargs):
    pytest.fail("unexpected external access")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(budget, "_request", forbidden)
    monkeypatch.setattr(budget, "_read_key", forbidden)


class Demo:
    def __init__(self, tmp_path, patch, *, screened=False):
        self.root = tmp_path.resolve()
        self.vault = self.root / "notes"
        (self.vault / ".obsidian").mkdir(parents=True)
        (self.vault / "Personal.md").write_text("Leave this alone.")
        self.legacy = self.vault / "aclarai" / "Generated" / "original.md"
        self.legacy.parent.mkdir(parents=True)
        self.legacy.write_bytes(b"frozen import")
        self.folder = self.vault / FOLDER
        self.path = self.root / "profile.json"
        self.screened = screened
        if screened:
            self.bank = Bank(self.root, patch)
            self.bank.initialize()
            self.state = self.bank.state
        else:
            self.profile = replace(
                profile(self.root),
                incorporation=False,
                connection={
                    "base_url": "http://127.0.0.1:1",
                    "token_file": str(self.root / "unused"),
                },
            )
            self.state = self.profile.state
            self.path.write_text(
                json.dumps(
                    to_dict(
                        replace(
                            self.profile,
                            vault=str(self.profile.vault),
                            state=str(self.state),
                        )
                    )
                )
            )
            self.reader = Reader(A)
            patch.setattr(Profile, "connect", lambda _p: nullcontext(self.reader))
        self.path.chmod(0o600)

    def args(self, **kwargs):
        params = {
            "profile": str(self.path),
            "vault": str(self.vault),
            "batch": 32,
            "cycles": 0,
            "seconds": 360,
            "interval": 1,
            "follow": False,
            "run": False,
            "approve": None,
            "revoke": False,
            "status": False,
            "screened": self.screened,
            "reviewed_campaign": None,
        }
        return SimpleNamespace(**{**params, **kwargs})

    def once(self, **kwargs):
        args = self.args(**kwargs)
        return sync._pass(args, self.path, sync._locate(self.path, args))

    def run(self, **kwargs):
        return sync.execute(self.args(run=True, **kwargs), lambda _: None)

    def enable(self, **kwargs):
        plan = self.once(**kwargs)
        assert plan["phase"] == "preview" and not self.folder.exists()
        private = self.state / "updates" / "previews" / plan["approval"]
        result = self.once(approve=plan["approval"], **kwargs)
        assert result["phase"] == "current" and result["changed"]
        assert self.files() == {p.name: p.read_bytes() for p in private.iterdir()}
        return result

    def files(self):
        return {p.name: p.read_bytes() for p in self.folder.iterdir()}

    def text(self):
        output = self.files()
        data = "\n".join(b.decode() for b in output.values())
        assert "[[generated:" not in data and "[[ref-" not in data
        for link in re.findall(r"\[\[([^|]+)\|", data):
            assert link + ".md" in output
        return data


@pytest.fixture
def demo(tmp_path, monkeypatch):
    d = Demo(tmp_path, monkeypatch)
    yield d
    assert d.legacy.read_bytes() == b"frozen import"
    assert (d.vault / "Personal.md").read_text() == "Leave this alone."


def test_add_correct_withdraw_and_noop_reuse_verified_groups(demo, monkeypatch):
    original = aclarai_reasoning.synthesize
    calls = []

    def count(payload, **kw):
        calls.append(payload)
        assert kw["model"] is None
        return original(payload, **kw)

    monkeypatch.setattr(aclarai_reasoning, "synthesize", count)
    summary = demo.enable()
    assert {"subject", "topic", "synthesis", "concept"} <= summary["kinds"].keys()
    assert len(calls) == 1 and "18%" in demo.text()
    identity = demo.folder.stat().st_ino
    assert demo.run()["action"] == "unchanged"
    assert demo.folder.stat().st_ino == identity and len(calls) == 1
    demo.reader.current = Inventory(SCOPE, (A, B))
    result = demo.run()
    assert result["processed"] == 1 and result["groups"] == 2
    assert result["kinds"] == {"subject": 1, "topic": 1, "concept": 1, "synthesis": 3}
    assert "18%" in demo.text() and "12%" in demo.text()
    assert len(calls) == 2 and calls[-1] == (B,)
    demo.reader.current = Inventory(SCOPE, (B, C))
    result = demo.run()
    assert result["processed"] == 1 and calls[-1] == (C,)
    assert "18%" not in demo.text() and "7%" in demo.text()
    demo.reader.current = Inventory(SCOPE, (B,))
    assert demo.run()["processed"] == 0
    assert "7%" not in demo.text() and "12%" in demo.text()
    demo.reader.current = Inventory(SCOPE, ())
    assert demo.run()["groups"] == 0 and "No eligible" in demo.text()
    assert set(demo.files()) == {INDEX}
    assert len(calls) == 3


def test_a_lone_observation_does_not_force_a_concept(demo):
    demo.reader.current = Inventory(
        SCOPE,
        (
            record(
                "sample",
                "a",
                "The rain garden reduced runoff by 18% after a short storm.",
            ),
        ),
    )
    assert demo.enable()["kinds"] == {"subject": 1, "topic": 1, "synthesis": 1}
    assert "18%" in demo.text()


def test_screened_campaign_frozen_staged_and_filtered(tmp_path, monkeypatch):
    demo = Demo(tmp_path, monkeypatch, screened=True)
    result = demo.enable()
    assert result["frozen"] == 1 and result["staged"] == 2
    assert {"synthesis", "topic", "subject"} <= result["kinds"].keys()
    assert demo.run()["action"] == "unchanged"
    demo.bank.rows.append(row(5, 54))
    assert demo.run()["processed"] == 1
    demo.bank.rows[1]["tags"].append("#private")
    result = demo.run()
    assert result["missing"] and result["staged"] == 1
    assert demo.bank.rows[1]["document_id"] not in demo.text()
    assert demo.bank.rows[2]["document_id"] in demo.text()
    demo.bank.rows.clear()
    assert demo.run()["phase"] == "retry"
    assert set(demo.files()) == {INDEX} and "suspended" in demo.text()


@pytest.mark.parametrize("limit", ["batch", "seconds"])
def test_screened_existing_drafts_use_the_bounded_queue(tmp_path, monkeypatch, limit):
    from aclarai import incremental

    demo = Demo(tmp_path, monkeypatch, screened=True)
    assert demo.bank.command("drafts")["staged"] == 2
    before = {f: f.read_bytes() for f in (demo.state / "drafts").glob("*/*")}
    synthesize = aclarai_reasoning.synthesize
    calls = []

    def count(payload, **kwargs):
        calls.append(payload)
        return synthesize(payload, **kwargs)

    monkeypatch.setattr(aclarai_reasoning, "synthesize", count)
    with monkeypatch.context() as patch:
        if limit == "seconds":
            clock = incremental.time
            patch.setattr(
                incremental,
                "time",
                SimpleNamespace(
                    time=clock.time,
                    monotonic=lambda: clock.monotonic() + 2 * len(calls),
                ),
            )
        partial = demo.once(**{limit: 1}, cycles=1)
    assert partial["phase"] == "catching_up" and partial["pending"] == 1
    assert partial["processed"] == len(calls) == 1
    assert partial["staged"] == 2 and not demo.folder.exists()
    plan = demo.once(batch=1)
    assert plan["phase"] == "preview" and plan["pending"] == 0
    assert plan["processed"] == 1 and len(calls) == 2 and calls[0] != calls[1]
    assert demo.once(approve=plan["approval"])["current"]
    assert demo.run()["processed"] == 0 and len(calls) == 2
    assert {f: f.read_bytes() for f in (demo.state / "drafts").glob("*/*")} == before


def test_screened_newest_scan_and_local_draft_gate_visibility(tmp_path, monkeypatch):
    demo = Demo(tmp_path, monkeypatch, screened=True)
    demo.enable()
    monkeypatch.setattr(aclarai_reasoning, "synthesize", forbidden)
    assert demo.run()["action"] == "unchanged"
    demo.bank.callbacks[demo.bank.scans + 5] = lambda: demo.bank.rows[1]["tags"].append(
        "#private"
    )
    assert demo.run()["phase"] == "retry"
    assert "suspended" in demo.text()
    demo.bank.rows[1]["tags"].pop()
    assert demo.run()["current"]
    next((demo.state / "drafts").glob("*/*.md")).write_text("manual annotation")
    result = demo.run()
    assert result["phase"] == "partial" and result["held"] >= 1
    assert "manual annotation" not in demo.text()


def test_screened_partial_approval_is_active_and_vault_stays_bound(
    tmp_path, monkeypatch, capsys
):
    demo = Demo(tmp_path, monkeypatch, screened=True)
    demo.bank.rows[1]["settled"] = False

    def command(*args, code=0):
        monkeypatch.setattr(
            "sys.argv",
            [
                "aclarai",
                "--profile",
                str(demo.path),
                "sync",
                "--screened",
                "--vault",
                str(demo.vault),
                *args,
            ],
        )
        assert cli.main() == code
        captured = capsys.readouterr()
        return json.loads(captured.out or captured.err)

    plan = command()
    assert plan["phase"] == "preview" and plan["deferred"] == 1
    assert command("--status", code=2)["held"] == "no_sync_approval"
    result = command("--approve", plan["approval"], code=2)
    assert result["phase"] == "partial" and result["changed"] and result["enabled"]
    scans = demo.bank.scans
    assert command("--status")["enabled"]
    assert not command("--revoke")["enabled"] and not command("--status")["enabled"]
    demo.vault = tmp_path / "another"
    assert command(code=2)["held"] == "use_the_original_sync_profile_and_vault"
    assert demo.bank.scans == scans


def test_prior_handoff_keeps_its_evidence_keys_and_pinned_rendering(
    tmp_path, monkeypatch
):
    from aclarai import drafts, incremental
    from aclarai_obsidian import canonical

    demo = Demo(tmp_path, monkeypatch, screened=True)
    current = drafts._markdown

    def prior_render(*args):
        return {
            n: (kind, text + "\nEarlier rendering\n")
            for n, (kind, text) in current(*args).items()
        }

    # The development handoff used v1.0.1 evidence keys and did not record
    # a renderer version. Keep a separate, immutable copy of those old bytes.
    with monkeypatch.context() as patch:
        patch.setattr(incremental, "HANDOFF_WIRE", "v1.0.1")
        patch.setattr(drafts, "_markdown", prior_render)
        assert demo.bank.command("drafts")["staged"] == 2
    data = json.loads(demo.bank.progress.read_bytes())
    data.pop("checksum")
    for row_ in data["history"].values():
        row_.pop("renderer", None)
    demo.bank.progress.write_text(
        canonical(dict(data, checksum=sync.fingerprint(data)))
    )
    before = {f: f.read_bytes() for f in (demo.state / "drafts").glob("*/*")}
    status = demo.bank.command("drafts")
    assert status["listed"] == 2 and not status["processed"] and not status["held"]
    result = demo.enable()
    assert result["groups"] == 2 and result["frozen"] == 1
    assert "Earlier rendering" not in demo.text()
    assert {f: f.read_bytes() for f in (demo.state / "drafts").glob("*/*")} == before


def test_reviewed_matches_survive_change_without_a_second_campaign(
    demo, tmp_path, monkeypatch
):
    demo.reader.current = Inventory(SCOPE, (TRIAL, MONITOR))
    with Workspace(demo.profile) as space:
        plan, calls, submit = _campaign(
            space, demo.reader, tmp_path, monkeypatch, simulated=False
        )
        submit("bulk")
        manifest = budget.estimate(demo.profile, demo.reader, plan)
    count = len(calls)
    saved = tmp_path / "reviewed.json"
    saved.write_text(json.dumps(manifest))
    saved.chmod(0o600)
    monkeypatch.setattr(budget.Ledger, "invoke", forbidden)
    monkeypatch.setattr(budget, "_request", forbidden)
    result = demo.enable(reviewed_campaign=str(saved))
    assert result["assisted_groups"] == 2
    assert "limited sample" in demo.text()
    demo.reader.current = Inventory(SCOPE, (A, MONITOR))
    assert demo.run()["assisted_groups"] == 1
    assert "limited sample" in demo.text()
    demo.reader.current = Inventory(SCOPE, (A,))
    assert demo.run()["assisted_groups"] == 0
    assert "limited sample" not in demo.text() and len(calls) == count
    demo.reader.current = Inventory(SCOPE, (TRIAL, MONITOR))
    next(demo.state.glob("*.draft.json")).write_text("[]")
    assert demo.run()["phase"] == "retry" and "suspended" in demo.text()


@pytest.mark.parametrize(
    "damage", ["profile", "cache", "incomplete", "held", "citations", "scope", "markup"]
)
def test_uncertain_authority_suspends_without_touching_prior_import(
    demo, damage, monkeypatch
):
    demo.enable()
    if damage == "profile":
        demo.path.write_text("{")
    elif damage == "cache":
        next((demo.state / "updates/groups").glob("*.json")).write_text("[]")
    elif damage == "incomplete":
        demo.reader.current = Inventory(SCOPE, (), complete=False)
    elif damage == "held":
        demo.reader.current = Inventory(SCOPE, (A,), holds=(Hold("a", "restricted"),))
    elif damage == "citations":
        monkeypatch.setattr(
            demo.reader, "resolve_evidence", lambda _refs: Answer(Status.FAILED)
        )
    elif damage == "scope":
        data = json.loads(demo.path.read_bytes())
        data["scope"]["workspace"] = "different"
        demo.path.write_text(json.dumps(data))
    else:
        demo.reader.current = Inventory(
            SCOPE, (replace(A, tags=(*A.tags, "<script>")),)
        )
    result = demo.run()
    assert result["phase"] in {"retry", "held"} and not result["current"]
    assert "suspended" in demo.text() and set(demo.files()) == {INDEX}
    assert demo.once(status=True)["suspended"]


def test_confirmation_binds_current_preview_and_target(demo, tmp_path):
    with pytest.raises(sync.SetupError):
        demo.run()
    plan = demo.once()["approval"]
    demo.reader.current = Inventory(SCOPE, (B,))
    with pytest.raises(sync.SetupError):
        demo.once(approve=plan)
    assert not demo.folder.exists()
    plan = demo.once()["approval"]
    (demo.state / "updates/previews" / plan / INDEX).write_text("edited")
    with pytest.raises(sync.Held):
        demo.once(approve=plan)
    assert not demo.folder.exists()
    other = tmp_path / "other"
    (other / ".obsidian").mkdir(parents=True)
    with pytest.raises(sync.SetupError):
        demo.once(approve=plan, vault=str(other))


def test_stop_lock_and_withdrawal_work_without_contacting_the_reader(demo, monkeypatch):
    demo.enable()
    monkeypatch.setattr(Profile, "connect", forbidden)
    with sync.exclusive(demo.state):
        assert demo.run()["reason"] == "busy"
    (demo.state / "STOP").touch()
    assert demo.run()["phase"] == "paused"
    assert demo.once(status=True)["enabled"]
    assert demo.once(revoke=True)["phase"] == "revoked"
    assert "suspended" in demo.text()
    with pytest.raises(sync.SetupError):
        demo.run()


def test_bounded_initial_pass_and_edited_destination(demo):
    demo.reader.current = Inventory(SCOPE, (A, B))
    assert demo.once(batch=1)["phase"] == "catching_up"
    assert not demo.folder.exists()
    demo.enable(batch=1)
    (demo.folder / INDEX).write_text("hand edit")
    demo.reader.current = Inventory(SCOPE, (B,))
    assert demo.run()["phase"] == "held"
    assert (demo.folder / INDEX).read_text() == "hand edit"
    assert demo.run()["current"] is False


@pytest.mark.parametrize("problem", ["extra", "marker", "interruption"])
def test_revoke_persists_before_attempting_withdrawal(demo, monkeypatch, problem):
    demo.enable()
    added = demo.folder / "manual.md"
    if problem == "extra":
        added.write_text("personal")
    elif problem == "marker":
        (demo.vault / ".obsidian").rename(demo.vault / ".away")
    else:

        def interrupt(*_args, **_kwargs):
            raise KeyboardInterrupt

        with monkeypatch.context() as patch:
            patch.setattr(chat_publication, "_move", interrupt)
            with pytest.raises(KeyboardInterrupt):
                demo.once(revoke=True)
    if problem != "interruption":
        result = demo.once(revoke=True)
        assert not result["enabled"] and result["held"]
    if problem == "extra":
        assert added.read_text() == "personal"
        added.rename(demo.vault / added.name)
    elif problem == "marker":
        (demo.vault / ".away").rename(demo.vault / ".obsidian")
    demo.reader.current = Inventory(SCOPE, (B,))
    with pytest.raises(sync.SetupError):
        demo.run()
    assert "12%" not in demo.text()
    assert demo.once(revoke=True)["suspended"]


@pytest.mark.parametrize("failure", ["stop", "stop-during-suspension"])
def test_stop_during_staging_does_not_swap_or_trigger_a_fallback(
    demo, monkeypatch, failure
):
    demo.enable()
    before = demo.files()
    stage = chat_publication._prepare

    def stop(*args):
        manifest = stage(*args)
        (demo.state / "STOP").touch()
        return manifest

    monkeypatch.setattr(chat_publication, "_prepare", stop)
    demo.reader.current = Inventory(SCOPE, (B,), complete=failure == "stop")
    assert demo.run()["phase"] == "paused"
    assert demo.files() == before


def test_changed_after_staging_and_crash_recovery(demo, monkeypatch):
    demo.enable()
    demo.reader.current = Inventory(SCOPE, (B,))
    stage = chat_publication._prepare

    def change(*args):
        manifest = stage(*args)
        demo.reader.current = Inventory(SCOPE, (C,))
        return manifest

    with monkeypatch.context() as patch:
        patch.setattr(chat_publication, "_prepare", change)
        assert demo.run()["phase"] == "retry"
    assert "suspended" in demo.text()
    assert demo.run()["current"] and "7%" in demo.text()
    move = chat_publication._move

    def interrupted(*a, **kw):
        move(*a, **kw)
        raise KeyboardInterrupt

    demo.reader.current = Inventory(SCOPE, (B,))
    with monkeypatch.context() as patch:
        patch.setattr(chat_publication, "_move", interrupted)
        assert demo.run()["phase"] == "paused"
    assert demo.run()["action"] == "unchanged"
    assert "12%" in demo.text() and "7%" not in demo.text()


def test_follow_retries_source_change_during_swap(demo, monkeypatch):
    demo.enable()
    demo.reader.current = Inventory(SCOPE, (B,))
    stage = chat_publication._prepare
    events = []
    waited = []

    def change(*args):
        manifest = stage(*args)
        demo.reader.current = Inventory(SCOPE, (C,))
        return manifest

    def wait(_):
        assert "suspended" in demo.text()
        waited.append(1)

    monkeypatch.setattr(chat_publication, "_prepare", change)
    timer = SimpleNamespace(monotonic=lambda: 2 * len(waited), sleep=wait)
    monkeypatch.setattr(sync, "time", timer)
    result = sync.execute(demo.args(run=True, follow=True, cycles=2), events.append)
    assert [e["phase"] for e in events] == ["retry"] and len(waited) == 1
    assert result["current"] and "7%" in demo.text() and "12%" not in demo.text()


def test_real_cli_preview_approval_and_foreground_polls(demo, monkeypatch, capsys):
    def command(*args):
        monkeypatch.setattr(
            "sys.argv",
            [
                "aclarai",
                "--profile",
                str(demo.path),
                "sync",
                "--vault",
                str(demo.vault),
                *args,
            ],
        )
        assert cli.main() == 0
        captured = capsys.readouterr()
        assert not captured.err and "garden" not in captured.out
        return [json.loads(v) for v in captured.out.splitlines()]

    preview = command()[0]
    command("--approve", preview["approval"])
    slept = []

    def advance(_):
        slept.append(1)
        demo.reader.current = Inventory(SCOPE, (B,))

    timer = SimpleNamespace(monotonic=lambda: 2 * len(slept), sleep=advance)
    monkeypatch.setattr(sync, "time", timer)
    output = command("--run", "--follow", "--cycles", "2", "--interval", "1")
    assert len(output) == 2 and len(slept) == 1
    assert output[0]["action"] == "unchanged" and output[1]["action"] == "refresh"
    assert "12%" in demo.text()


@pytest.mark.parametrize("relative", ["updates/stage", "updates/groups/stage"])
def test_private_preview_staging_cannot_be_redirected_to_a_vault(demo, relative):
    demo.state.mkdir(mode=0o700)
    (demo.state / "updates").mkdir(mode=0o700)
    (demo.state / "updates/groups").mkdir(mode=0o700)
    (demo.state / relative).symlink_to(demo.vault, target_is_directory=True)
    before = demo.vault.stat().st_mtime_ns
    with pytest.raises(sync.Conflict):
        demo.once()
    assert not demo.folder.exists()
    assert demo.vault.stat().st_mtime_ns == before
