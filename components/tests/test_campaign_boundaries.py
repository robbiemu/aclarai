"""Offline campaign boundaries. Even the OpenAI branch ends at a fake connection."""

import json
import socket
from itertools import count
from types import SimpleNamespace

import pytest
from aclarai import budget
from aclarai.profile import Profile
from aclarai.workflow import Held
from aclarai_contracts import Evidence, Inventory, Ref, Scope

READING = {
    "evidence": [0],
    "interpretation": "Closing the vent could trap air and raise chamber pressure.",
    "uncertainty": "Room temperature may also have changed.",
    "test": "Compare pressure with the vent open and shut at fixed temperature.",
}


def forbidden(*_args, **_kwargs):
    pytest.fail("unexpected access outside the synthetic fixture")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(budget.http.client, "HTTPSConnection", forbidden)


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    scope = Scope("hindsight", "private-bank", ("synthetic",))
    records = tuple(
        Evidence(
            Ref(scope, f"private-doc-{i}", f"private-unit-{i}", "private-revision"),
            "Pressure rose when the vent closed.",
            conditions=f"Trial {i} at room temperature.",
            observed_at="private-time",
            tags=(*scope.tags, "private-tag"),
            metadata={"link": "[[private-target]]", "query": "private-query"},
        )
        for i in (1, 2)
    )
    reader = SimpleNamespace(inventory=lambda: Inventory(scope, records))
    profile = Profile(scope, tmp_path / "scratch", tmp_path / "state", {})
    profile.vault.mkdir()
    (profile.vault / "private-note.md").write_text("private-sentinel")
    key = tmp_path / "ref"
    key.write_text("sk-proj-" + "fabricated" * 4 + "\n")
    key.chmod(0o600)
    plan = dict(budget.SAMPLE)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(plan))
    calls = []
    body = {
        "status": "completed",
        "model": "gpt-6.1-terra",
        "service_tier": "default",
        "usage": {"input_tokens": 208, "output_tokens": 84, "total_tokens": 292},
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": json.dumps(READING)}],
            }
        ],
    }

    response = SimpleNamespace(
        status=200,
        read=lambda _: json.dumps(
            {"id": f"resp_synthetic_{len(calls)}", **body}
        ).encode(),
    )

    def simulate(prompt):
        calls.append(("simulation", prompt))
        return 200, body

    class Connection:
        def __init__(self, host, timeout):
            assert host == "api.openai.com" and timeout == 60

        def request(self, method, path, data, headers):
            calls.append(("openai", method, path, data, headers))

        def getresponse(self):
            return response

        def close(self):
            pass

    monkeypatch.setattr(budget.http.client, "HTTPSConnection", Connection)
    clock = count(0, 60).__next__
    invoke = budget.Ledger.invoke
    monkeypatch.setattr(
        budget.Ledger, "invoke", lambda self, *a: invoke(self, *a, clock=clock)
    )

    def estimate(simulation=False):
        manifest = budget.estimate(profile, reader, path, simulation=simulation)
        assert manifest["eligible_calls"] == 2
        return {
            "manifest": manifest["digest"],
            "scope": manifest["scope"],
            "fields": manifest["fields"],
            "model": manifest["model"],
            "ceiling_usd": plan["ceiling_usd"],
            "screened": True,
        }

    receipt = {}

    def run(approval, stage="canary", *, simulation=False, ref=key):
        terms = dict(approval, stage=stage)
        if stage == "bulk" and not simulation:
            terms.setdefault("canary_receipt", receipt.get("canary_receipt"))
        result = budget.run_approved(
            profile,
            reader,
            plan,
            terms,
            ref,
            stage,
            transport=simulate if simulation else None,
        )

        if stage == "canary":
            receipt.update(result)
        return result

    return SimpleNamespace(
        estimate=estimate,
        run=run,
        calls=calls,
        profile=profile,
        plan=plan,
        body=body,
        response=response,
    )


@pytest.mark.parametrize("simulation", [True, False])
def test_transport_cannot_change_before_or_after_canary(campaign, simulation):
    approval = campaign.estimate(simulation)
    with pytest.raises(Held):
        campaign.run(approval, simulation=not simulation)
    assert not campaign.calls
    campaign.run(approval, simulation=simulation)
    with pytest.raises(Held):
        campaign.run(approval, "bulk", simulation=not simulation)
    with pytest.raises(Held):
        campaign.estimate(not simulation)
    assert [c[0] for c in campaign.calls] == ["simulation" if simulation else "openai"]


def test_wire_excludes_note_content_and_provider_metadata(campaign):
    campaign.run(campaign.estimate())
    (call,) = campaign.calls
    assert "private-" not in repr(call)
    data = json.loads(call[3])
    prompt = data.pop("input")
    assert data == budget.request_settings()
    (item,) = json.loads(prompt.splitlines()[-1])
    assert item.pop("conditions") in (
        "Trial 1 at room temperature.",
        "Trial 2 at room temperature.",
    )
    assert item == {"index": 0, "text": "Pressure rose when the vent closed."}


@pytest.mark.parametrize(
    "change", ["prompt", "rate", "estimate", "settings", "screened"]
)
def test_changed_terms_hold_before_key_access(campaign, monkeypatch, change):
    monkeypatch.setattr(budget, "_read_key", forbidden)
    approval = campaign.estimate()
    if change == "prompt":
        original = budget._keyed_prompt
        monkeypatch.setattr(budget, "_keyed_prompt", lambda rows: original(rows) + " ")
    elif change == "rate":
        campaign.plan["max_requests_per_minute"] += 1
    elif change == "estimate":
        # Change only the displayed estimate, preserving jobs and reservations.
        ceil = budget.math.ceil
        monkeypatch.setattr(budget, "math", SimpleNamespace(ceil=lambda n: ceil(n) + 1))
    elif change == "settings":
        settings = budget.request_settings()
        monkeypatch.setattr(
            budget, "request_settings", lambda *_: dict(settings, store=True)
        )
    else:
        approval["screened"] = 1
    with pytest.raises(Held):
        campaign.run(approval)
    assert not campaign.calls


@pytest.mark.parametrize("kind", ["duplicate", "oversized"])
def test_ambiguous_wire_response_holds_without_retry(campaign, kind):
    approval = campaign.estimate()
    raw = json.dumps(campaign.body).encode()
    if kind == "duplicate":
        raw = b'{"status":"incomplete",' + raw[1:]
    else:
        raw = raw.ljust(1_000_001)
    campaign.response.read = lambda n: raw[:n]
    for stage in ("canary", "canary", "bulk"):
        with pytest.raises(Held):
            campaign.run(approval, stage)
    assert len(campaign.calls) == 1


def test_manual_draft_change_blocks_bulk_until_restored(campaign):
    approval = campaign.estimate()
    receipt = campaign.run(approval)
    (target,) = campaign.profile.state.glob("*.draft.json")
    original = target.read_bytes()
    target.write_bytes(b"[]")
    with pytest.raises(Held):
        campaign.run(approval, "bulk")
    assert target.read_bytes() == b"[]" and len(campaign.calls) == 1
    target.write_bytes(original)
    result = campaign.run(approval, "bulk")
    assert result["completed"] == 2 and len(campaign.calls) == 2
    assert result["accounted_nanodollars"] == receipt["accounted_nanodollars"] * 2


@pytest.mark.parametrize(
    "answer",
    [
        "{}",
        json.dumps(dict(READING, evidence=[1])),
        json.dumps(dict(READING, test="The vent has been closed.")),
        json.dumps(dict(READING, uncertainty=READING["interpretation"])),
        '{"evidence":[1],' + json.dumps(READING)[1:],
    ],
    ids=["abstain", "citation", "inactionable", "repeated", "duplicate-key"],
)
def test_invalid_semantics_hold_bulk_and_replay_without_resending(campaign, answer):
    approval = campaign.estimate()
    campaign.body["output"][0]["content"][0]["text"] = answer
    for stage in ("canary", "bulk", "canary"):
        with pytest.raises(ValueError):
            campaign.run(approval, stage)
    assert len(campaign.calls) == 1
    assert not list(campaign.profile.state.glob("*.draft.json"))


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_draft_screen_rejects_non_json_constants(constant):
    answer = json.dumps(READING).replace("[0]", f"[{constant}]")
    with pytest.raises(ValueError):
        budget.check_draft(answer)


@pytest.mark.parametrize("kind", ["vault", "state", "alias", "hardlink"])
def test_unsafe_reference_rejected_before_key_reader(
    campaign, tmp_path, monkeypatch, kind
):
    approval = campaign.estimate()
    note = campaign.profile.vault / "private-note.md"
    note.chmod(0o600)
    ref = tmp_path / "alias"
    if kind == "vault":
        ref = note
    elif kind == "state":
        ref = campaign.profile.state / "spending.sqlite"
    elif kind == "alias":
        ref.symlink_to(note)
    else:
        ref.hardlink_to(note)
    monkeypatch.setattr(budget, "_read_key", forbidden)
    with pytest.raises(Held):
        campaign.run(approval, ref=ref)
    assert not campaign.calls


@pytest.mark.parametrize(
    "data,mode",
    [
        (b"", 0o600),
        (b"local-reader-secret", 0o600),
        (b"x" * 8193, 0o600),
        (b"fabricated\r\nX-Extra: injected", 0o600),
        (b"fabricated\x00", 0o600),
        (b"fabricated", 0o640),
    ],
)
def test_malformed_reference_never_opens_connection(tmp_path, data, mode):
    ref = tmp_path / "ref"
    ref.write_bytes(data)
    ref.chmod(mode)
    with pytest.raises(Held):
        budget._request("synthetic observation", ref)


@pytest.mark.parametrize("provider_id", [None, "", "  ", 123, "resp_duplicate"])
def test_missing_and_repeated_receipts_block_fresh_attempts(campaign, provider_id):
    approval = campaign.estimate()
    campaign.body["id"] = provider_id
    repeated = provider_id == "resp_duplicate"
    if repeated:
        campaign.run(approval)
    for _ in range(2):
        with pytest.raises(Held):
            campaign.run(approval, "bulk" if repeated else "canary")
    assert len(campaign.calls) == 1 + repeated


def test_reader_token_cannot_be_a_payment_key(campaign, tmp_path, monkeypatch):
    approval = campaign.estimate()
    campaign.profile.connection["token_file"] = str(tmp_path / "ref")
    monkeypatch.setattr(budget, "_read_key", forbidden)
    with pytest.raises(Held):
        campaign.run(approval)
    assert not campaign.calls


@pytest.mark.parametrize("target", ["state", "scratch"])
def test_rejects_parent_case_alias_on_folded_filesystems(campaign, tmp_path, target):
    approval = campaign.estimate()
    candidate = tmp_path / target / "item"
    candidate.write_text("sk-proj-" + "synthetic" * 3)
    candidate.chmod(0o600)
    alias = tmp_path / target.upper() / "item"
    if not alias.exists():
        pytest.skip("case-sensitive filesystem")
    with pytest.raises(Held):
        campaign.run(approval, ref=alias)
    assert not campaign.calls


def test_changed_credential_metadata_must_be_reconciled(campaign, tmp_path):
    approval = campaign.estimate()
    campaign.run(approval)
    alternate = tmp_path / "alternate"
    alternate.write_text("sk-proj-" + "different" * 4)
    alternate.chmod(0o600)
    with pytest.raises(Held):
        campaign.run(approval, "bulk", ref=alternate)
    assert len(campaign.calls) == 1


def test_disappearing_reviewed_draft_holds_bulk(campaign):
    approval = campaign.estimate()
    campaign.run(approval)
    (target,) = campaign.profile.state.glob("*.draft.json")
    target.unlink()
    with pytest.raises(Held):
        campaign.run(approval, "bulk")
    assert not target.exists() and len(campaign.calls) == 1


def test_any_stop_entry_blocks_dispatch(campaign):
    approval = campaign.estimate()
    (campaign.profile.state / "STOP").symlink_to("missing")
    with pytest.raises(Held):
        campaign.run(approval)
    assert not campaign.calls


def test_bulk_approval_must_bind_reviewed_canary(campaign):
    approval = campaign.estimate()
    canary = campaign.run(approval)
    assert len(canary["canary_receipt"]) == 64
    with pytest.raises(Held):
        campaign.run(dict(approval, canary_receipt="wrong"), "bulk")
    assert len(campaign.calls) == 1


def test_bad_credential_does_not_bind_or_reserve(campaign, tmp_path):
    approval = campaign.estimate()
    other = tmp_path / "bad-ref"
    other.write_text("wrong")
    other.chmod(0o600)
    with pytest.raises(Held):
        campaign.run(approval, ref=other)
    assert not (campaign.profile.state / "spending-reference").exists()
    assert not campaign.calls
    assert campaign.run(approval)["completed"] == 1


def test_runtime_reference_and_explicit_low_effort(campaign, tmp_path):
    campaign.plan["reasoning_effort"] = "low"
    (tmp_path / "policy.json").write_text(json.dumps(campaign.plan))
    campaign.body["reasoning"] = {"effort": "low"}
    campaign.body["output"].insert(
        0, {"type": "reasoning", "encrypted_content": "synthetic-opaque"}
    )
    counter = []

    def lookup():
        counter.append(1)
        return "sk-proj-" + "fabricated" * 3

    ref = budget.ProjectKey("dedicated-synthetic", lookup)
    approval = campaign.estimate()
    assert not counter
    assert campaign.run(approval, ref=ref)["completed"] == 1
    assert json.loads(campaign.calls[0][3])["reasoning"] == {"effort": "low"}
    assert (
        counter
        and "synthetic-opaque"
        not in next(campaign.profile.state.glob("*.draft.json")).read_text()
    )
    with pytest.raises(Held):
        campaign.run(approval, "bulk", ref=budget.ProjectKey("other", lookup))
    assert len(campaign.calls) == 1


@pytest.mark.parametrize("value", ["sk-admin-" + "invalid" * 5, "not-a-key", None])
def test_runtime_lookup_never_exports_invalid_secrets(campaign, value):
    ref = budget.ProjectKey("test", lambda: value)
    with pytest.raises(Held):
        campaign.run(campaign.estimate(), ref=ref)
    assert not campaign.calls
    assert not (campaign.profile.state / "spending-reference").exists()


def test_authentication_cannot_switch_effort(campaign):
    approval = campaign.estimate()
    campaign.plan["reasoning_effort"] = "low"
    with pytest.raises(Held):
        campaign.run(approval)
    assert not campaign.calls


def test_mismatched_effort_in_response_stays_reserved(campaign):
    approval = campaign.estimate()
    campaign.body["reasoning"] = {"effort": "low"}
    with pytest.raises(Held):
        campaign.run(approval)
    with pytest.raises(Held):
        campaign.run(approval)
    assert len(campaign.calls) == 1
