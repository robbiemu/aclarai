"""Integration boundaries for generated-only delivery. No real bank, vault or API."""

import json
import socket
from contextlib import nullcontext
from dataclasses import replace

import pytest
from aclarai import budget, cli, publication
from aclarai.profile import Profile
from aclarai.workflow import Held, Workspace
from aclarai_contracts import Hold, Inventory, Page
from aclarai_obsidian import Conflict
from test_independent_workflow import MONITOR, SCOPE, TRIAL, Reader, profile

FOLDER = "aclarai/Generated"


def forbidden(*_args, **_kwargs):
    pytest.fail("unexpected access outside the isolated workflow")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(budget, "_read_key", forbidden)
    monkeypatch.setattr(budget, "_request", forbidden)


@pytest.fixture
def case(tmp_path):
    p = replace(profile(tmp_path), incorporation=False)
    reader = Reader(MONITOR, TRIAL)
    vault = tmp_path / "destination"
    vault.mkdir()
    (vault / ".obsidian").mkdir()
    (vault / "private.md").write_bytes(b"private-sentinel\n")
    with Workspace(p) as space:
        assert space.cycle(reader, 30)["phase"] == "settled"
        yield space, reader, vault
    assert (vault / "private.md").read_bytes() == b"private-sentinel\n"
    assert not any((vault / ".obsidian").iterdir())


def test_plan_and_apply_exact_reviewed_pages_only(case, monkeypatch):
    space, reader, vault = case
    original_open = type(vault).open

    def guard(path, *args, **kwargs):
        if path.name == "private.md":
            forbidden()
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(type(vault), "open", guard)
    result = publication.publish(space, reader, vault, FOLDER)
    assert result["status"] == "planned" and not (vault / "aclarai").exists()
    assert result["assisted_groups"] == 0 and result["local_groups"] == 2
    assert result["kinds"] == {"synthesis": 2, "subject": 2, "topic": 2, "concept": 2}
    sha = result["approval"]
    previews = space.state / "previews" / sha
    assert len(list(previews.glob("*.md"))) == result["pages"] == 8
    assert "private-sentinel" not in repr(result)
    assert "beacons" not in repr(result)
    assert "trial" not in repr(result)
    assert publication.publish(space, reader, vault, FOLDER) == result
    with pytest.raises(Held):
        publication.publish(space, reader, vault, FOLDER, approve="f" * 64)
    assert not (vault / "aclarai").exists()
    installed = publication.publish(space, reader, vault, FOLDER, approve=sha)
    assert installed["status"] == "applied" and installed["changed"]
    for file in previews.iterdir():
        text = file.read_text()
        assert "private-sentinel" not in text and "[[generated:" not in text
        assert "[[ref-" in text and "hindsight-generated" in text
        assert (vault / FOLDER / file.name).read_text() == text
    assert not publication.publish(space, reader, vault, FOLDER, approve=sha)["changed"]
    monkeypatch.setattr(reader, "inventory", forbidden)
    assert publication.withdraw(space, vault, FOLDER, sha)["status"] == "rolled_back"
    assert not (vault / "aclarai").exists()
    assert not publication.withdraw(space, vault, FOLDER, sha)["changed"]
    monkeypatch.undo()


@pytest.mark.parametrize(
    "breakage",
    [
        "held",
        "stopped",
        "scratch",
        "extra",
        "changed",
        "review",
        "pending",
        "profile",
        "after",
    ],
)
def test_rejects_drift(case, breakage, monkeypatch):
    space, reader, vault = case
    result = publication.publish(space, reader, vault, FOLDER)
    sha = result["approval"]
    if breakage == "held":
        reader.current = replace(reader.current, holds=(Hold("lost", "missing"),))
    elif breakage == "stopped":
        space.stop.touch()
    elif breakage == "scratch":
        next(space.pub.generated.iterdir()).write_text("manual change")
    elif breakage == "extra":
        (space.pub.generated / "extra.md").write_text("not a generated page")
    elif breakage == "changed":
        reader.current = Inventory(SCOPE, (MONITOR,))
    elif breakage == "review":
        next((space.state / "previews" / sha).iterdir()).write_text("manual change")
    elif breakage == "pending":
        space.data["lineage"]["beacons"]["pending"] = 1
    elif breakage == "profile":
        space.p = replace(space.p, incorporation=True)
    elif breakage == "after":
        readings = iter([reader.current, reader.current, Inventory(SCOPE, (TRIAL,))])
        monkeypatch.setattr(reader, "inventory", lambda: next(readings))
    with pytest.raises((Held, Conflict)):
        publication.publish(space, reader, vault, FOLDER, approve=sha)
    assert not (vault / "aclarai").exists()


@pytest.mark.parametrize(
    "content",
    [
        "![[private]]",
        "![image](https://example.invalid)",
        "[[ref-" + "4" * 32 + "|foreign]]",
        "[[secret]]",
        "<script>run</script>",
        "~~~dataviewjs\nalert(1)\n~~~",
        "![[" + "ref-" + "2" * 32 + "|test]]",
        "Click [here](obsidian://open)",
        "{{unsafe}}",
    ],
)
def test_link_check_including_stock(content):
    page = Page(
        "id", "Record", content, "topic", (TRIAL.ref,), SCOPE.tags, origin="stock"
    )
    with pytest.raises(Held):
        publication._links(page, {"ref-" + "2" * 32 + ".md"})


def _policy(tmp_path):
    plan = tmp_path / "policy.json"
    plan.write_text(json.dumps(dict(budget.SAMPLE, required_tag="trial")))
    return plan


def test_cli_local_summary_without_campaign(tmp_path, monkeypatch, capsys):
    p = replace(profile(tmp_path), incorporation=False)
    plan = _policy(tmp_path)
    reader = Reader(TRIAL)
    monkeypatch.setattr(cli, "check_installation", lambda: None)
    monkeypatch.setattr(Profile, "load", lambda _: p)
    monkeypatch.setattr(Profile, "connect", lambda _: nullcontext(reader))
    monkeypatch.setattr(
        "sys.argv", ["aclarai", "estimate", "--summary", "--plan", str(plan)]
    )
    assert cli.main() == 0
    raw = capsys.readouterr()
    report = json.loads(raw.out)
    assert not raw.err and not p.state.exists()
    assert report["eligible_calls"] == report["source_groups"] == report["facts"] == 1
    assert report["held_records"] == 0 and report["authorized_usd"] == "0.00"
    for secret in (
        "trial",
        "outages",
        "first",
        "lab",
        "retries",
        "campaign",
        "requests",
    ):
        assert secret not in raw.out
    readings = iter([reader.current, Inventory(SCOPE, (MONITOR,))])
    monkeypatch.setattr(reader, "inventory", lambda: next(readings))
    assert cli.main() == 2 and not p.state.exists()
    assert "inventory changed" in capsys.readouterr().err


def _campaign(space, reader, tmp_path, monkeypatch, *, simulated):
    plan = _policy(tmp_path)
    (tmp_path / "no-key").write_text("fake")
    (tmp_path / "no-key").chmod(0o600)
    manifest = budget.estimate(space.p, reader, plan, simulation=simulated)
    approval = {
        "manifest": manifest["digest"],
        "fields": manifest["fields"],
        "scope": manifest["scope"],
        "model": manifest["model"],
        "ceiling_usd": manifest["ceiling_usd"],
        "screened": True,
    }
    calls = []

    def mock(prompt, *_):
        result = {
            "evidence": [0],
            "interpretation": "The limited sample could distort the reported outcome.",
            "uncertainty": "The sampling rules could have changed.",
            "test": "Compare results before and after varying the sampling rule.",
        }
        calls.append(prompt)
        return 200, {
            "model": manifest["model"],
            "id": f"resp_{len(calls)}",
            "service_tier": "default",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": json.dumps(result)}],
                }
            ],
            "usage": {"input_tokens": 210, "output_tokens": 75, "total_tokens": 285},
        }

    monkeypatch.setattr(budget, "_request", mock)
    monkeypatch.setattr(budget, "_read_key", lambda *_: "fabricated")
    monkeypatch.setattr(budget.Ledger, "invoke", _fast_invoke())

    def run(stage):
        return budget.run_approved(
            space.p,
            reader,
            json.loads(plan.read_bytes()),
            dict(approval, stage=stage),
            tmp_path / "no-key",
            stage,
            transport=mock if simulated else None,
        )

    receipt = run("canary")
    if not simulated:
        approval["canary_receipt"] = receipt["canary_receipt"]
    return plan, calls, run


def _fast_invoke():
    from itertools import count

    invoke = budget.Ledger.invoke
    clock = count(0, 60).__next__
    return lambda self, *a: invoke(self, *a, clock=clock)


@pytest.mark.parametrize("mode", ["complete", "missing", "edited", "simulated"])
def test_use_only_exact_previously_validated_readings(
    case, tmp_path, monkeypatch, mode
):
    space, reader, vault = case
    plan, calls, run = _campaign(
        space, reader, tmp_path, monkeypatch, simulated=mode == "simulated"
    )
    if mode != "missing":
        run("bulk")
    if mode == "edited":
        next(space.state.glob("*.draft.json")).write_text("[]")
    count = len(calls)
    monkeypatch.setattr(budget, "_request", forbidden)
    if mode != "complete":
        with pytest.raises(Held):
            publication.publish(space, reader, vault, FOLDER, policy=plan)
        assert not (vault / "aclarai").exists()
    else:
        local = publication.publish(space, reader, vault, FOLDER)
        assisted = publication.publish(space, reader, vault, FOLDER, policy=plan)
        assert assisted["assisted_groups"] == 2 and assisted["local_groups"] == 0
        assert assisted["approval"] != local["approval"]
        with pytest.raises(Held):
            publication.publish(
                space, reader, vault, FOLDER, policy=plan, approve=local["approval"]
            )
        installed = publication.publish(
            space, reader, vault, FOLDER, policy=plan, approve=assisted["approval"]
        )
        assert installed["status"] == "applied"
        assert any(
            "limited sample" in path.read_text() for path in (vault / FOLDER).iterdir()
        )
    assert len(calls) == count


def test_delivery_command_never_runs_interrupted_edits(tmp_path, monkeypatch, capsys):
    p = replace(profile(tmp_path), incorporation=False)
    p.state.mkdir(mode=0o700)
    (p.state / "lock").touch()
    nested = p.vault / "nested"
    (nested / ".obsidian").mkdir(parents=True)
    human = nested / "private.md"
    human.write_text("saved")
    (p.vault / "other.md").write_text("prior")
    journal = p.state / "edit-hold.json"
    journal.write_text(
        json.dumps(
            {
                "operation": "apply",
                "state": "writing",
                "files": {
                    "nested/private.md": {"before": "wrong", "after": "saved"},
                    "other.md": {"before": "prior", "after": "changed"},
                },
            }
        )
    )
    before = journal.read_bytes()
    separate = tmp_path / "separate"
    (separate / ".obsidian").mkdir(parents=True)
    monkeypatch.setattr(cli, "check_installation", lambda: None)
    monkeypatch.setattr(Profile, "load", lambda _: p)
    monkeypatch.setattr(Profile, "connect", forbidden)
    for destination in (nested, separate):
        for cmd in ("delivery-plan", "deliver", "withdraw"):
            args = ["aclarai", cmd, "--vault", str(destination)]
            if cmd != "delivery-plan":
                args.extend(["--approve", "0" * 64])
            monkeypatch.setattr("sys.argv", args)
            assert cli.main() == 2
            assert "saved" not in capsys.readouterr().err
            assert journal.read_bytes() == before
            assert human.read_text() == "saved"
