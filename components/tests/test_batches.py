"""Local, synthetic source groups. No service, model, or real vault."""

import json

import aclarai_reasoning
import pytest
from aclarai.sizing import MAX_PROFILES, Sizing
from aclarai.workflow import Held
from test_incremental import Bank, private, row, uid
from test_sync import Demo


def document(start, size, received=40):
    return [dict(row(start, received), id=uid(start + i)) for i in range(size)]


@pytest.fixture
def bank(tmp_path, monkeypatch):
    data = Bank(tmp_path, monkeypatch)
    data.rows = data.rows[:1]
    data.links = []
    data.initialize()
    return data


@pytest.fixture
def calls(monkeypatch):
    calls = []
    actual = aclarai_reasoning.synthesize

    def capture(items, **kw):
        assert kw.get("model") is None
        calls.append([e.ref.unit_id for e in items])
        return actual(items, **kw)

    classify = aclarai_reasoning.analyze_batch

    def track_batch(items):
        calls.append([e.ref.unit_id for e in items])
        return classify(items)

    monkeypatch.setattr(aclarai_reasoning, "analyze_batch", track_batch)
    monkeypatch.setattr(aclarai_reasoning, "synthesize", capture)
    return calls


def test_arrival_during_second_turn_then_restart_each_turn(bank, calls):
    private(bank.state / "batch-policy.json", {"models": {"local": 24}})
    bank.rows.extend(document(500, 100))
    first = bank.command("drafts", batch=2)
    assert first["pending"] == 1 and first["listed"] == 0 and not bank.bundles()
    assert first["batching"]["facts_checkpointed"] == 48
    bank.rows.extend(document(700, 60, 41))
    for listed in (0, 0, 0, 0, 1, 2):
        status = bank.command("drafts", batch=1)
        assert status["listed"] == listed
        assert len(bank.bundles()) == listed
    assert status["frozen"] == 1 and status["pending"] == 0
    assert [len(ids) for ids in calls] == [24, 24, 24, 24, 24, 24, 12, 4]
    assert [ids[0] for ids in calls] == [
        uid(n) for n in (500, 524, 700, 548, 724, 572, 748, 596)
    ]
    assert len({i for ids in calls for i in ids}) == 160
    assert not json.loads((bank.state / "batches.json").read_bytes())["data"]["parts"]
    assert bank.command("drafts")["processed"] == 0 and len(calls) == 8


def test_long_document_stages_privately_then_sync_reuses_it(
    tmp_path, monkeypatch, calls
):
    demo = Demo(tmp_path, monkeypatch, screened=True)
    demo.bank.rows = demo.bank.rows[:1] + document(500, 48)
    demo.bank.links = []
    assert demo.bank.command("drafts", batch=1)["listed"] == 0
    assert demo.bank.command("drafts", batch=1)["listed"] == 1
    demo.enable()
    assert len(calls) == 2
    assert all(uid(i) in demo.text() for i in range(500, 548))
    assert demo.run()["processed"] == 0 and len(calls) == 2


def test_change_invalidates_partial_and_withdrawal_prunes_it(bank, calls):
    bank.rows.extend(document(500, 48))
    assert bank.command("drafts", batch=1)["pending"] == 1
    bank.texts[uid(500)] = "The heater temperature increased as pressure rose."
    bank.rows[1]["updated_at"] = 55
    assert bank.command("drafts", batch=1)["listed"] == 0
    assert len(calls) == 2 and calls[0] == calls[1]
    bank.rows[-1]["tags"].append("#private")
    assert bank.command("drafts")["listed"] == 0
    assert len(calls) == 2 and not bank.bundles()
    assert not json.loads((bank.state / "batches.json").read_bytes())["data"]["parts"]


def test_checkpoint_integrity(bank, calls):
    bank.rows.extend(document(500, 48))
    assert bank.command("drafts", batch=1)["pending"] == 1
    path = bank.state / "batches.json"
    checkpoint = json.loads(path.read_text())
    next(iter(checkpoint["data"]["parts"].values()))[0]["count"] += 1
    private(path, checkpoint)
    assert bank.command("drafts")["phase"] == "retry"
    assert not bank.bundles() and len(calls) == 1


def test_auto_size_override_and_bounded_profiles(tmp_path):
    s = Sizing(tmp_path)
    for _ in range(5):
        s.observe(24, 0.5)
    assert Sizing(tmp_path).target == 30
    s.observe(30, 50)
    assert s.target < 30
    private(tmp_path / "batch-policy.json", {"models": {"local": 7}})
    configured = Sizing(tmp_path)
    assert configured.target == 7 and configured.report()["recommended"] == s.target
    assert Sizing(tmp_path, override="auto").target == s.target
    assert Sizing(tmp_path, override=3).target == 3
    for n in range(2 * MAX_PROFILES):
        Sizing(tmp_path, "test-model-" + str(n)).observe(5, 0.25)
    assert len(Sizing(tmp_path, "test-model").profiles) == MAX_PROFILES
    for bad in (0, -1, 129, True, "4", 1.2, {}):
        with pytest.raises(Held):
            Sizing(tmp_path, override=bad)


def test_event_interrupt_yields_after_the_running_turn(tmp_path, monkeypatch):
    demo = Demo(tmp_path, monkeypatch, screened=True)
    demo.bank.rows = demo.bank.rows[:1] + document(500, 72)
    demo.bank.links = []
    calls = []
    original = aclarai_reasoning.analyze_batch

    def arrive(items, **kw):
        calls.append(items[0].ref.unit_id)
        if len(calls) == 2:
            demo.bank.rows.extend(document(700, 10, 41))
        return original(items, **kw)

    single = aclarai_reasoning.synthesize

    def short(items, **kw):
        calls.append(items[0].ref.unit_id)
        return single(items, **kw)

    monkeypatch.setattr(aclarai_reasoning, "synthesize", short)
    monkeypatch.setattr(aclarai_reasoning, "analyze_batch", arrive)
    first = demo.once(incoming=lambda: len(calls) == 2)
    assert first["phase"] == "catching_up" and not demo.bank.bundles()
    assert demo.once()["phase"] == "preview"
    assert calls == [uid(i) for i in (500, 524, 700, 548)]


def test_fixed_override_survives_advice_changes_and_stop(bank, calls):
    bank.rows.extend(document(500, 10))
    private(bank.state / "batch-policy.json", {"models": {"local": 2}})
    assert bank.command("drafts", batch=1)["batching"]["facts_checkpointed"] == 2
    stop = bank.state / "STOP"
    stop.touch()
    assert bank.command("drafts")["phase"] == "paused"
    stop.unlink()
    private(bank.state / "batch-policy.json", {"models": {"local": 3}})
    assert bank.command("drafts")["listed"] == 1
    assert [len(i) for i in calls] == [2, 3, 3, 2]
    assert bank.command("status")["batching"]["samples"] == 4


def test_budget_split_order_privacy_and_input_limits():
    from dataclasses import replace

    from aclarai import budget
    from aclarai_contracts import Inventory
    from test_independent_budget import FACT, SCOPE

    facts = tuple(
        replace(FACT, ref=replace(FACT.ref, source_id=doc, unit_id=f"{i:03}"))
        for doc, n in [("A", 100), ("B", 60)]
        for i in range(n)
    )
    plan, tasks = budget.prepare(Inventory(SCOPE, facts), budget.SAMPLE)
    sequence = [(tasks[j][0], len(tasks[j][1])) for j in plan["requests"]]
    assert sequence == [
        ("source/" + doc, n)
        for doc, n in zip("ABABABAA", [24, 24, 24, 24, 24, 12, 24, 4], strict=True)
    ]
    assert len(set(plan["requests"])) == 8 and plan["canary"] == plan["requests"][:1]
    assert all("observation-1" not in prompt for _, _, prompt in tasks.values())
    for bad in (True, 0, 25, "slow", None):
        with pytest.raises(Held):
            budget.prepare(
                Inventory(SCOPE, facts), dict(budget.SAMPLE, facts_per_batch=bad)
            )
    huge = tuple(replace(e, conditions="北" * 2300) for e in facts[:2])
    p, tasks = budget.prepare(Inventory(SCOPE, huge), budget.SAMPLE)
    assert p["eligible_calls"] == len(tasks) == 2
    for change in (
        {"tags": ()},
        {"text": "example@example.org"},
        {"conditions": "北" * 5000},
        {"text": "TODO"},
    ):
        rejected = (*facts[:49], replace(facts[49], **change))
        _, tasks = budget.prepare(Inventory(SCOPE, rejected), budget.SAMPLE)
        assert not tasks


def test_multibatch_review_is_frozen_and_reused_only_as_a_whole(tmp_path, monkeypatch):
    from dataclasses import replace

    from aclarai import budget
    from aclarai.workflow import Workspace
    from aclarai_contracts import Inventory
    from test_independent_workflow import SCOPE, TRIAL, record
    from test_reviewed_delivery import _campaign

    demo = Demo(tmp_path, monkeypatch)
    facts = tuple(record("outages", str(i), TRIAL.text) for i in range(3))
    demo.reader.current = Inventory(SCOPE, facts)
    with Workspace(demo.profile) as space:
        private(demo.state / "batch-policy.json", {"models": {budget.MODEL: 1}})
        plan, calls, submit = _campaign(
            space, demo.reader, tmp_path, monkeypatch, simulated=False
        )
        assert len(calls) == 1
        with pytest.raises(Held):
            budget.validated_readings(demo.profile, demo.reader.current, plan)
        private(demo.state / "batch-policy.json", {"models": {budget.MODEL: 12}})
        manifest = budget.estimate(demo.profile, demo.reader, plan)
        assert manifest["facts_per_batch"] == 1 and manifest["eligible_calls"] == 3
        assert submit("bulk") == submit("bulk")
        assert (
            len(calls) == 3
            and len(budget.validated_readings(demo.profile, demo.reader.current, plan))
            == 1
        )
        advice = budget.summary(demo.profile, demo.reader, plan)["batching"]
        assert advice["samples"] == 3 and advice["input_tokens_per_fact"] == 210
        assert (
            Sizing(demo.state, budget.MODEL, simulation=True).report()["samples"] == 0
        )
        assert Sizing(demo.state, budget.MODEL, effort="low").report()["samples"] == 0
    saved = tmp_path / "reviewed.json"
    private(saved, manifest)
    assert demo.enable(reviewed_campaign=str(saved))["assisted_groups"] == 1
    assert demo.text().count("limited sample") == 3
    changed = replace(
        facts[-1], text="A much larger sample was needed to explain the result."
    )
    demo.reader.current = Inventory(SCOPE, (*facts[:2], changed))
    assert demo.run()["assisted_groups"] == 0 and len(calls) == 3
    assert "limited sample" not in demo.text()


def test_pre_batch_estimate_reopens_with_identical_digest(tmp_path, monkeypatch):
    from aclarai import budget
    from aclarai_contracts import Inventory
    from test_independent_workflow import SCOPE, TRIAL, record

    demo = Demo(tmp_path, monkeypatch)
    demo.reader.current = Inventory(
        SCOPE, tuple(record("outages", str(i), TRIAL.text) for i in range(25))
    )
    policy = dict(budget.SAMPLE, required_tag="trial")
    plan = tmp_path / "estimate.json"
    private(plan, policy)
    before, _ = budget.prepare(budget.scan(demo.reader, SCOPE), policy, legacy=True)
    budget.bind(demo.profile, before, initialize=True)
    assert before["eligible_calls"] == 0 and "facts_per_batch" not in before
    assert budget.estimate(demo.profile, demo.reader, plan) == before


def test_cross_batch_correction_suppresses_the_disputed_interpretation(bank):
    private(bank.state / "batch-policy.json", {"models": {"local": 1}})
    bank.rows.extend(document(500, 2))
    bank.texts[uid(500)] = (
        "The survey looked unanimous because missing ballots were omitted."
    )
    bank.texts[uid(501)] = "An audit found that the missing ballots were counted."
    assert bank.command("drafts")["listed"] == 1
    text = " ".join(f.read_text() for f in bank.bundles()[0].parent.glob("*.md"))
    assert (
        "Conflicting accounts" in text
        and "An omission has not been established" in text
    )


def test_serialized_size_shortens_turn_without_losing_facts(bank, calls):
    bank.rows.extend(document(500, 24))
    for i in range(500, 524):
        bank.texts[uid(i)] = "The filter reduced the pressure drop. " * 190
    assert bank.command("drafts")["listed"] == 1
    assert len(calls) > 1 and sum(map(len, calls)) == 24
