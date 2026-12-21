"""The optional model path must fail closed. All dispatches are in-memory."""

import json
from dataclasses import replace
from itertools import count

import pytest
from aclarai import budget
from aclarai.profile import Profile
from aclarai.workflow import Held
from aclarai_contracts import Evidence, Inventory, Ref, Scope

SCOPE = Scope("hindsight", "demo", ("synthetic",))
FACT = Evidence(
    Ref(SCOPE, "sample", "observation-1", "r3"),
    "The display stayed green because silent beacons were omitted from the total.",
    tags=SCOPE.tags,
)


class Reader:
    def inventory(self):
        return Inventory(SCOPE, (FACT,))


def complete():
    text = json.dumps(
        {
            "evidence": [0],
            "interpretation": "Excluding silent devices can make the reported rate misleading.",
            "uncertainty": "An independent guard may catch omitted data.",
            "test": "Withhold one signal and compare against the expected population.",
        }
    )
    return {
        "model": "gpt-6.1-terra",
        "service_tier": "default",
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": text}]}
        ],
        "usage": {"input_tokens": 183, "output_tokens": 65, "total_tokens": 248},
    }


@pytest.mark.parametrize("tag", ["aclarai-generated", "hindsight-generated"])
def test_generated_tag_excludes_an_entire_mixed_source(tag):
    copied = replace(
        FACT,
        ref=replace(FACT.ref, unit_id="observation-2"),
        tags=(*FACT.tags, tag),
        text="Copied content without an inline provenance label.",
    )
    manifest, tasks = budget.prepare(Inventory(SCOPE, (FACT, copied)), budget.SAMPLE)
    assert not tasks
    assert manifest["eligible_calls"] == 0


def test_ambiguous_throttle_cannot_release_a_reservation(tmp_path):
    manifest, tasks = budget.prepare(
        Reader().inventory(), budget.SAMPLE, simulation=True
    )
    (job,) = tasks
    prompt = tasks[job][2]
    ledger = budget.Ledger(tmp_path / "billing.sqlite", manifest)
    calls = []

    def conflict(text):
        calls.append(text)
        return 429, {
            "error": {"code": "rate_limit_exceeded"},
            "usage": {"input_tokens": 120, "output_tokens": 1, "total_tokens": 121},
        }

    try:
        with pytest.raises(Held):
            ledger.invoke(
                job, prompt, conflict, tmp_path / "stop", clock=count(0, 60).__next__
            )
        assert calls == [prompt]
        assert ledger.total() > 0
    finally:
        ledger.close()


def test_mismatched_token_totals_are_not_settled(tmp_path):
    manifest, tasks = budget.prepare(
        Reader().inventory(), budget.SAMPLE, simulation=True
    )
    (job,) = tasks
    prompt = tasks[job][2]
    ledger = budget.Ledger(tmp_path / "billing.sqlite", manifest)
    reply = complete()
    reply["usage"]["total_tokens"] += 9
    try:
        with pytest.raises(Held):
            ledger.invoke(job, prompt, lambda _: (200, reply), tmp_path / "stop")
        assert ledger.total() > 0
    finally:
        ledger.close()


@pytest.fixture
def campaign(monkeypatch, tmp_path):
    def forbidden(*_):
        pytest.fail("An offline audit must never reach the network")

    monkeypatch.setattr(budget, "_request", forbidden)
    vault = tmp_path / "scratch"
    vault.mkdir()
    (vault / ".aclarai-scratch").touch()
    profile = Profile(SCOPE, vault, tmp_path / "state", {})
    reader = Reader()
    plan = tmp_path / "policy.json"
    plan.write_text(json.dumps(budget.SAMPLE))
    manifest = budget.estimate(profile, reader, plan, simulation=True)
    approval = {
        "manifest": manifest["digest"],
        "stage": "canary",
        "fields": manifest["fields"],
        "scope": manifest["scope"],
        "model": manifest["model"],
        "ceiling_usd": budget.SAMPLE["ceiling_usd"],
        "screened": True,
    }
    return profile, reader, approval


def test_same_approval_cannot_replay_on_an_empty_ledger(campaign, tmp_path):
    profile, reader, approval = campaign
    calls = []

    def synthetic(prompt):
        calls.append(prompt)
        return 200, complete()

    def run(current):
        return budget.run_approved(
            current,
            reader,
            budget.SAMPLE,
            approval,
            tmp_path / "unused",
            "canary",
            transport=synthetic,
        )

    assert run(profile) == run(profile)
    assert len(calls) == 1
    with pytest.raises(Held):
        run(replace(profile, state=tmp_path / "new-state"))
    ledger = profile.state / "spending.sqlite"
    ledger.rename(profile.state / "saved.sqlite")
    with pytest.raises(Held):
        run(profile)
    replacement = budget.estimate(
        profile, reader, tmp_path / "policy.json", simulation=True
    )
    assert replacement["digest"] != approval["manifest"]
    with pytest.raises(Held):
        run(profile)
    assert len(calls) == 1


def test_explicit_test_transport_cannot_fall_back_to_live(campaign, tmp_path):
    profile, reader, approval = campaign
    calls = []

    class Synthetic:
        def __bool__(self):
            return False

        def __call__(self, prompt):
            calls.append(prompt)
            return 200, complete()

    budget.run_approved(
        profile,
        reader,
        budget.SAMPLE,
        approval,
        tmp_path / "unused",
        "canary",
        transport=Synthetic(),
    )
    assert len(calls) == 1


@pytest.mark.parametrize("origin", ["vault", "state", "hardlink"])
def test_private_content_can_never_be_a_transport_reference(campaign, tmp_path, origin):
    profile, reader, approval = campaign
    note = (profile.state if origin == "state" else profile.vault) / "private-note.md"
    note.write_text("private-synthetic-sentinel")
    note.chmod(0o600)
    if origin == "hardlink":
        alias = tmp_path / "external-file"
        alias.hardlink_to(note)
        note = alias
    options = {"base_url": "http://127.0.0.1:1", "token_file": str(note)}
    with (
        pytest.raises((Held, ValueError)),
        replace(profile, connection=options).connect(),
    ):
        pytest.fail("Provider accepted material from the vault or state directory.")
    with pytest.raises((Held, ValueError)):
        budget.run_approved(profile, reader, budget.SAMPLE, approval, note, "canary")


def test_retry_rechecks_permission_after_throttle(monkeypatch, campaign, tmp_path):
    profile, reader, approval = campaign
    invoke = budget.Ledger.invoke
    calls = []

    def fast_forward(self, job, prompt, send, stop):
        return invoke(self, job, prompt, send, stop, clock=count(0, 60).__next__)

    def revoke(prompt):
        calls.append(prompt)
        reader.inventory = lambda: Inventory(SCOPE, ())
        return 429, {"error": {"code": "rate_limit_exceeded"}}

    monkeypatch.setattr(budget.Ledger, "invoke", fast_forward)
    with pytest.raises(Held):
        budget.run_approved(
            profile,
            reader,
            budget.SAMPLE,
            approval,
            tmp_path / "unused",
            "canary",
            transport=revoke,
        )
    assert len(calls) == 1
