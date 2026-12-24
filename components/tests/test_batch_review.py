"""External review cases adapted for the classified batch API and full-source pages."""

import json
import multiprocessing
import os
import socket
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import aclarai_reasoning
import aclarai_reasoning.references as references
import aclarai_reasoning.synthesis as synthesis
import pytest
from aclarai import budget, group_cache, sync_library, workflow
from aclarai.workflow import Held, Workspace
from aclarai_contracts import Inventory
from test_batches import document
from test_incremental import Bank, Snapshot, private, uid
from test_independent_budget import complete
from test_independent_workflow import SCOPE, TRIAL, Reader, record
from test_reviewed_delivery import _campaign
from test_sync import A, B, Demo, forbidden


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(budget, "_request", forbidden)
    monkeypatch.setattr(budget, "_read_key", forbidden)


def _screened(tmp_path, monkeypatch) -> Demo:
    demo = Demo(tmp_path, monkeypatch, screened=True)
    demo.bank.rows = demo.bank.rows[:1]
    demo.bank.links = []
    return demo


def _facts(count) -> tuple:
    return tuple(record("outages", f"{i:03}", TRIAL.text) for i in range(count))


def test_interleaved_documents_publish_together(tmp_path, monkeypatch):
    """Continue the 100/60 example through the final combined vault refresh."""
    demo = _screened(tmp_path, monkeypatch)
    demo.enable(facts_per_batch=24)
    demo.bank.rows.extend(document(500, 100))
    calls = []
    original = aclarai_reasoning.analyze_batch

    def capture(items, **kw) -> tuple:
        calls.append((items[0].ref.unit_id, len(items)))
        if len(calls) == 2:
            demo.bank.rows.extend(document(700, 60, 41))
        return original(items, **kw)

    monkeypatch.setattr(aclarai_reasoning, "analyze_batch", capture)
    first = demo.once(run=True, incoming=lambda: len(calls) == 2, facts_per_batch=24)
    assert first["batching"]["facts_checkpointed"] == 48
    for _ in range(5):
        step = demo.once(run=True, batch=1, facts_per_batch=24)
        assert step["phase"] == "catching_up"
    assert calls == [
        (uid(500), 24),
        (uid(524), 24),
        (uid(700), 24),
        (uid(548), 24),
        (uid(724), 24),
        (uid(572), 24),
        (uid(748), 12),
    ]
    final = demo.once(run=True, batch=1, facts_per_batch=24)
    assert calls[-1] == (uid(596), 4) and len(calls) == 8
    assert final["phase"] == "current" and final["groups"] == 2
    text = demo.text()
    assert all(uid(i) in text for i in (*range(500, 600), *range(700, 760)))
    assert demo.run()["phase"] == "current"


def test_tail_can_use_context_from_preceding_batch(tmp_path, monkeypatch):
    """The short measurement is meaningful in context and passes screening."""
    demo = _screened(tmp_path, monkeypatch)
    demo.enable(facts_per_batch=24)
    demo.bank.rows.extend(document(500, 25))
    demo.bank.texts[uid(524)] = "27°C."
    first = demo.run(facts_per_batch=24, cycles=2)
    # Permit an explicit size change to recover a rejected split.
    retry = demo.run(facts_per_batch=32, cycles=2)
    assert (retry["phase"], retry["groups"]) == ("current", 1), (first, retry)


def test_interruptions_do_not_starve_second_ready_group(tmp_path, monkeypatch):
    demo = _screened(tmp_path, monkeypatch)
    demo.enable()
    demo.bank.rows.extend(document(500, 1, 40) + document(700, 1, 41))
    seen = []
    original = aclarai_reasoning.synthesize

    def capture(items, **kw) -> tuple:
        seen.extend(e.ref.unit_id for e in items)
        return original(items, **kw)

    monkeypatch.setattr(aclarai_reasoning, "synthesize", capture)
    # Simulate a fresh wake-up by the first turn boundary of each pass.
    for _ in range(5):
        demo.once(run=True, incoming=lambda: True)
    assert seen == [uid(500), uid(700)]
    assert demo.once(run=True)["phase"] == "current"


def test_unchanged_observation_survives_parent_change(tmp_path, monkeypatch):
    """An added parent fact changes its revision but is outside the observation."""
    demo = Demo(tmp_path, monkeypatch, screened=True)
    assert demo.enable(facts_per_batch=24)["groups"] == 2
    demo.bank.rows.append(dict(demo.bank.rows[1], id=uid(5)))
    demo.bank.texts[uid(5)] = (
        "An additional filter increased the pressure drop in the third run."
    )
    analyzed = []
    classify = aclarai_reasoning.analyze_batch

    def observe(items):
        analyzed.extend(e.ref.unit_id for e in items)
        return classify(items)

    monkeypatch.setattr(aclarai_reasoning, "analyze_batch", observe)
    result = demo.run(facts_per_batch=1, cycles=3)
    # Only the direct document changed. The frozen fact is not re-analyzed.
    assert analyzed == [uid(2), uid(5)]
    assert (result["held"], result["groups"]) == (0, 2), result


@pytest.mark.parametrize("count", [2, 25])
def test_replacement_plan_does_not_inherit_legacy_split(tmp_path, monkeypatch, count):
    """Keep a 0.6.1 digest on reopen, but respect a new plan before reservation."""
    demo = Demo(tmp_path, monkeypatch)
    demo.reader.current = Inventory(SCOPE, _facts(count))
    policy = dict(budget.SAMPLE, required_tag="trial")
    plan = tmp_path / "plan.json"
    private(plan, policy)
    inventory = budget.scan(demo.reader, SCOPE)
    old, _ = budget.prepare(inventory, policy, legacy=True)
    budget.bind(demo.profile, old, initialize=True)
    assert budget.estimate(demo.profile, demo.reader, plan) == old

    private(plan, dict(policy, facts_per_batch=1))
    summary = budget.summary(demo.profile, demo.reader, plan)
    assert summary["eligible_calls"] == count
    new = budget.estimate(demo.profile, demo.reader, plan)
    assert new["digest"] != old["digest"]
    assert new["eligible_calls"] == count and new.get("facts_per_batch") == 1, (
        new["eligible_calls"],
        new.get("facts_per_batch"),
    )


def test_reviewed_group_obeys_local_render_limit(tmp_path, monkeypatch):
    """Replay reviewed text without an extra unbounded local generation."""
    demo = Demo(tmp_path, monkeypatch)
    demo.reader.current = Inventory(SCOPE, _facts(25))
    with Workspace(demo.profile) as space:
        private(demo.state / "batch-policy.json", {"models": {budget.MODEL: 1}})
        plan, calls, submit = _campaign(
            space, demo.reader, tmp_path, monkeypatch, simulated=False
        )
        submit("bulk")
        assert len(calls) == 25
        manifest = budget.estimate(demo.profile, demo.reader, plan)
    saved = tmp_path / "reviewed.json"
    private(saved, manifest)
    sizes = []
    original = aclarai_reasoning.synthesize

    def capture(items, **kw) -> tuple:
        if kw.get("model") is None:
            sizes.append(len(items))
        return original(items, **kw)

    monkeypatch.setattr(aclarai_reasoning, "synthesize", capture)
    first = demo.once(reviewed_campaign=str(saved), batch=1, facts_per_batch=1)
    assert (
        first["phase"] == "catching_up" and first["batching"]["facts_checkpointed"] == 1
    )
    assert sum(sizes) <= 1, sizes
    result = demo.enable(reviewed_campaign=str(saved), facts_per_batch=1)
    assert result["assisted_groups"] == 1 and len(calls) == 25
    assert "citations 25–25" in demo.text()
    assert not sizes


def test_one_pass_does_not_reread_all_facts_per_turn(tmp_path, monkeypatch):
    """Measure direct resolution requests separately from the inventory scans."""
    demo = Demo(tmp_path, monkeypatch)
    demo.reader.current = Inventory(SCOPE, _facts(25))
    resolve = demo.reader.resolve_evidence
    sizes = []

    def count(refs) -> object:
        sizes.append(len(refs))
        return resolve(refs)

    monkeypatch.setattr(demo.reader, "resolve_evidence", count)
    assert demo.once(facts_per_batch=1, batch=32)["phase"] == "preview"
    # Leave room for several complete verification passes, including the final one.
    assert sum(sizes) <= 5 * 25, sizes


def test_workspace_lock_permits_subsequent_sync(tmp_path, monkeypatch):
    """Reproduce the installed-client test failure with an ordinary user umask."""
    demo = Demo(tmp_path, monkeypatch)
    previous = os.umask(0o022)
    try:
        with Workspace(demo.profile):
            pass
        assert demo.once()["phase"] == "preview"
    finally:
        os.umask(previous)


def test_slow_queue_setup_cannot_loop_with_zero_turns(tmp_path, monkeypatch):
    """Use a deterministic clock instead of a hardware-dependent large inventory."""
    demo = Demo(tmp_path, monkeypatch)
    now = 0.0
    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(workflow, "time", clock)
    monkeypatch.setattr(sync_library, "time", clock)
    setup = sync_library.ReaderUpdates._rotation

    def slow_setup(self, run) -> object:
        nonlocal now
        result = setup(self, run)
        now += 2.0
        return result

    monkeypatch.setattr(sync_library.ReaderUpdates, "_rotation", slow_setup)
    results = [demo.once(seconds=1, batch=1) for _ in range(2)]
    assert all(r["phase"] == "preview" for r in results)
    assert results[0]["batching"]["turns"] == 1


@pytest.mark.parametrize("reserve_first", [True, False])
def test_legacy_replacement_never_transfers_an_approval_or_reservation(
    tmp_path, monkeypatch, reserve_first
):
    from test_independent_budget import complete

    demo = Demo(tmp_path, monkeypatch)
    demo.reader.current = Inventory(SCOPE, _facts(2))
    policy = dict(budget.SAMPLE, required_tag="trial")
    plan = tmp_path / "plan.json"
    inventory = budget.scan(demo.reader, SCOPE)
    old, tasks = budget.prepare(inventory, policy, legacy=True, simulation=True)
    budget.bind(demo.profile, old, initialize=True)
    changed = dict(policy, facts_per_batch=1)
    private(plan, changed)
    if reserve_first:
        with closing(budget.Ledger.for_run(demo.profile, old.copy())) as ledger:
            job = old["canary"][0]
            ledger.reserve(job, tasks[job][2], 12345)
            reserved = ledger.total()
        with pytest.raises(Held):
            budget.estimate(demo.profile, demo.reader, plan, simulation=True)
        assert not (demo.state / "campaign-batch.json").exists()
        with closing(budget.Ledger.for_run(demo.profile, old.copy())) as ledger:
            assert ledger.total() == reserved > 0
        return
    new = budget.estimate(demo.profile, demo.reader, plan, simulation=True)
    calls = []

    def dispatch(prompt):
        calls.append(prompt)
        return 200, complete()

    def canary(digest):
        approval = {
            "manifest": digest,
            "scope": old["scope"],
            "stage": "canary",
            "fields": budget.FIELDS,
            "model": budget.MODEL,
            "ceiling_usd": policy["ceiling_usd"],
            "screened": True,
        }
        return budget.run_approved(
            demo.profile,
            demo.reader,
            changed,
            approval,
            tmp_path / "simulated-provider",
            "canary",
            transport=dispatch,
        )

    with pytest.raises(Held):
        canary(old["digest"])
    assert not calls
    assert canary(new["digest"])["completed"] == 1
    assert len(calls) == 1 and calls[0].count(TRIAL.text) == 1


def test_new_estimate_uses_current_advice_after_replacing_an_unused_plan(
    tmp_path, monkeypatch
):
    demo = Demo(tmp_path, monkeypatch)
    demo.reader.current = Inventory(SCOPE, _facts(8))
    policy = dict(budget.SAMPLE, required_tag="trial")
    plan = tmp_path / "plan.json"
    private(plan, dict(policy, facts_per_batch=1))
    original = budget.estimate(demo.profile, demo.reader, plan)
    assert original["eligible_calls"] == 8
    private(demo.state / "batch-policy.json", {"models": {budget.MODEL: 4}})
    private(plan, policy)
    changed = budget.estimate(demo.profile, demo.reader, plan)
    assert changed["eligible_calls"] == 2 and changed["facts_per_batch"] == 4
    private(demo.state / "batch-policy.json", {"models": {budget.MODEL: 2}})
    assert budget.estimate(demo.profile, demo.reader, plan) == changed


@pytest.mark.parametrize("boundary", ["turns", "seconds"])
def test_arriving_singletons_cannot_overtake_an_unserved_document(
    tmp_path, monkeypatch, boundary
):
    demo = Demo(tmp_path, monkeypatch)
    waiting = record("z", "z", TRIAL.text)
    arrivals = []
    seen = []
    original = aclarai_reasoning.synthesize

    def capture(items, **kw) -> tuple:
        seen.extend(e.ref.source_id for e in items)
        return original(items, **kw)

    monkeypatch.setattr(aclarai_reasoning, "synthesize", capture)
    if boundary == "seconds":
        monkeypatch.setattr(
            sync_library.ReaderUpdates, "_expired", lambda _self, run: run.done >= 1
        )
    for i in range(4):
        name = f"a{i}"
        arrivals.append(record(name, name, TRIAL.text))
        demo.reader.current = Inventory(SCOPE, (*arrivals, waiting))
        result = demo.once(batch=1 if boundary == "turns" else 8)
        assert result["pending"] == 1
    assert seen == ["a0", "z", "a1", "a2"]


def test_ordinary_sync_accepts_oversized_native_metadata(tmp_path, monkeypatch):
    demo = Demo(tmp_path, monkeypatch)
    demo.enable()
    data = {"hindsight": {"metadata": {"context": "q" * 131072}}}
    demo.reader.current = Inventory(SCOPE, (A, replace(B, metadata=data)))
    assert demo.run(cycles=1)["phase"] == "current"
    assert "suspended" not in demo.text()


@pytest.mark.parametrize("entry", ["workspace", "sync"])
def test_existing_empty_legacy_lock_is_made_private(tmp_path, monkeypatch, entry):
    demo = Demo(tmp_path, monkeypatch)
    demo.state.mkdir(mode=0o700, exist_ok=True)
    path = demo.state / "lock"
    path.touch()
    path.chmod(0o644)
    if entry == "workspace":
        with Workspace(demo.profile):
            assert path.stat().st_mode & 0o777 == 0o600
    demo.enable()
    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("problem", ["hardlink", "nonempty", "writable"])
def test_do_not_adopt_other_lock_files(tmp_path, monkeypatch, problem):
    demo = Demo(tmp_path, monkeypatch)
    demo.state.mkdir(mode=0o700, exist_ok=True)
    path = demo.state / "lock"
    path.touch()
    if problem == "hardlink":
        (tmp_path / "other").hardlink_to(path)
    elif problem == "nonempty":
        path.write_bytes(b"unrelated")
    mode = 0o666 if problem == "writable" else 0o644
    path.chmod(mode)
    with pytest.raises(Held), Workspace(demo.profile):
        pytest.fail("invalid lock accepted")
    assert path.stat().st_mode & 0o777 == mode


@pytest.mark.parametrize("sizes", [(1, 2), (2, 1)])
def test_screened_tag_limit_is_independent_of_turn_size(tmp_path, monkeypatch, sizes):
    demo = Demo(tmp_path, monkeypatch, screened=True)
    demo.bank.rows[1]["tags"].extend(f"tag-{i}-" + ("m" * 1000) for i in range(124))
    demo.bank.rows.append(dict(demo.bank.rows[1], id=uid(3)))
    for size in sizes:
        result = demo.once(facts_per_batch=size)
        assert result["staged"] == 0 and result["held"] == 2
        assert not demo.bank.bundles()


def test_matching_skips_new_and_revised_facts_before_classification(
    tmp_path, monkeypatch
):
    demo = Demo(tmp_path, monkeypatch)
    with Workspace(demo.profile) as space:
        path, calls, submit = _campaign(
            space, demo.reader, tmp_path, monkeypatch, simulated=False
        )
        submit("bulk")
        manifest = budget.estimate(demo.profile, demo.reader, path)
    saved = tmp_path / "original.json"
    private(saved, manifest)
    demo.enable(reviewed_campaign=str(saved))
    monkeypatch.setattr(budget, "_request", forbidden)
    monkeypatch.setattr(budget, "_read_key", forbidden)
    seen = []
    original = synthesis._classify

    def track(fact):
        seen.append(fact.ref)
        return original(fact)

    monkeypatch.setattr(synthesis, "_classify", track)
    revised = replace(A, ref=replace(A.ref, revision="r2"))
    assert not budget.matching_readings(
        demo.profile, Inventory(SCOPE, (revised,)), manifest
    )
    assert not seen
    facts = _facts(100)
    demo.reader.current = Inventory(SCOPE, (A, *facts))
    for fact in facts:
        state = demo.once(run=True, facts_per_batch=1, batch=1)
        assert state["batching"]["turns"] == 1
        assert [ref for ref in seen if ref.source_id == "outages"] == [fact.ref]
        seen.clear()
    assert state["phase"] == "current" and state["assisted_groups"] == 1
    unchanged = demo.once(run=True, facts_per_batch=1, batch=1)
    assert unchanged["batching"]["turns"] == 0
    assert all(ref == A.ref for ref in seen)
    assert len(calls) == 1


def _paused_estimate(profile, path, bound, resume):
    original = budget.bind

    def paused(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("initialize"):
            bound.set()
            assert resume.wait(30)
        return result

    budget.bind = paused
    assert (
        budget.estimate(profile, Reader(TRIAL), path, simulation=True)[
            "facts_per_batch"
        ]
        == 1
    )


def test_overlapping_estimates_cannot_replace_a_newer_split(tmp_path, monkeypatch):
    profile = Demo(tmp_path, monkeypatch).profile
    reader = Reader(TRIAL)
    a, b = tmp_path / "fixed.json", tmp_path / "auto.json"
    policy = dict(budget.SAMPLE, required_tag="trial")
    private(a, dict(policy, facts_per_batch=1))
    private(b, policy)
    ctx = multiprocessing.get_context("spawn")
    bound, resume = ctx.Event(), ctx.Event()
    first = ctx.Process(target=_paused_estimate, args=(profile, a, bound, resume))
    first.start()
    try:
        assert bound.wait(20)
        with pytest.raises(Held, match="another estimate"):
            budget.estimate(profile, reader, b, simulation=True)
    finally:
        resume.set()
        first.join(15)
    assert first.exitcode == 0
    assert (profile.state / "estimate.lock").stat().st_mode & 0o777 == 0o600
    second = budget.estimate(profile, reader, b, simulation=True)
    assert second["facts_per_batch"] == 24
    calls = []

    def dispatch(prompt):
        calls.append(prompt)
        return 200, complete()

    def run(stage):
        approval = {
            "manifest": second["digest"],
            "scope": second["scope"],
            "stage": stage,
            "fields": budget.FIELDS,
            "model": budget.MODEL,
            "ceiling_usd": policy["ceiling_usd"],
            "screened": True,
        }
        return budget.run_approved(
            profile,
            reader,
            policy,
            approval,
            tmp_path / "simulated",
            stage,
            transport=dispatch,
        )

    assert run("canary")["completed"] == 1
    with pytest.raises(Held):
        budget.estimate(profile, reader, a, simulation=True)
    assert budget.estimate(profile, reader, b, simulation=True) == second
    run("bulk")
    assert len(calls) == 1
    assert json.loads((profile.state / "campaign-batch.json").read_bytes()) == {
        "facts_per_batch": 24
    }


def _retraction(demo, monkeypatch, count, *, with_observation=False):
    reason = "The reported improvement was retracted after calibration."
    tail = "The trial ran for 30 minutes."
    rows = tuple(
        record(
            "trial",
            f"{i:03}",
            f"Adaptive retries improved continuity by {i}% during brief injected failures.",
        )
        for i in range(1, count)
    )
    rows += (replace(record("trial", f"{count:03}", tail), conditions=reason),)
    if with_observation:
        other = (
            "Fixed retries improved continuity by 15% during brief injected failures."
        )
        rows = (*rows[:-2], replace(rows[-2], text=other), rows[-1])
    if not demo.screened:
        if with_observation:
            observation = replace(
                record("obs", "q", "Joint observation."),
                kind="observation",
                sources=(rows[0].ref, B.ref),
            )
            rows = (*rows, B, observation)
        demo.reader.current = Inventory(SCOPE, rows)
        return
    demo.bank.rows = demo.bank.rows[:1] + document(500, count)
    demo.bank.links = []
    if with_observation:
        demo.bank.rows.extend(document(700, 1, 41))
        demo.bank.texts[uid(700)] = B.text
        demo.bank.links.append((uid(800), [uid(500), uid(700)], 42))
    for i, row in enumerate(rows):
        demo.bank.texts[uid(500 + i)] = row.text
    original = Snapshot.facts

    def with_context(self, selected, values):
        return original(
            self,
            selected,
            {k: (v[0], reason if v[0] == tail else v[1]) for k, v in values.items()},
        )

    monkeypatch.setattr(Snapshot, "facts", with_context)


def _check_retraction(demo, count):
    assert "premature" in demo.text()
    assert "describes a benefit" not in demo.text()
    overviews = [
        b.decode() for b in demo.files().values() if b"A correction changes" in b
    ]
    assert len(overviews) == 2
    for text in overviews:
        assert (
            len(json.loads(text.split("\ncitations: ", 1)[1].splitlines()[0])) == count
        )


@pytest.mark.parametrize("screened", [False, True])
@pytest.mark.parametrize("count", [2, 25])
@pytest.mark.parametrize("size", [1, 24, 25])
def test_retraction_survives_publication_and_restart(
    tmp_path, monkeypatch, screened, count, size
):
    demo = Demo(tmp_path, monkeypatch, screened=screened)
    _retraction(demo, monkeypatch, count)
    if size < count:
        assert demo.once(batch=1, facts_per_batch=size)["phase"] == "catching_up"
    result = demo.enable(facts_per_batch=size)
    assert result["kinds"]["subject"] == result["kinds"]["concept"] == 1
    _check_retraction(demo, count)
    assert demo.run(cycles=1)["processed"] == 0
    _check_retraction(demo, count)


def test_upgrade_replaces_only_the_combined_view(tmp_path, monkeypatch):
    demo = Demo(tmp_path, monkeypatch)
    _retraction(demo, monkeypatch, 2)
    original = references.point

    def old_point(record):
        return original(replace(record, conditions=""))

    with monkeypatch.context() as old:
        old.setattr(group_cache.GroupCache, "key", _original_pin)
        old.setattr(group_cache, "COMBINED_VERSION", "combined-v1")
        old.setattr(references, "point", old_point)
        demo.enable()
        assert "describes a benefit" in demo.text()
    receipts = demo.state / "updates" / "groups.json"
    before = receipts.read_bytes()
    result = demo.run(cycles=1)
    assert result["phase"] == "current" and result["changed"]
    assert result["processed"] == 0 and receipts.read_bytes() == before
    _check_retraction(demo, 2)


def _original_pin(_cache, key, payload, reading=None, **_kwargs):
    return workflow.fingerprint(
        ["groups-v1", workflow.PROCESSING, key, payload, reading]
    )


@pytest.mark.parametrize("screened", [False, True])
def test_only_sectioned_preview_groups_reenter_the_rotation(
    tmp_path, monkeypatch, screened
):
    demo = Demo(tmp_path, monkeypatch, screened=screened)
    if screened:
        demo.bank.rows = demo.bank.rows[:1] + document(500, 25) + document(700, 1, 41)
        demo.bank.links = []
        for i in (*range(500, 525), 700):
            demo.bank.texts[uid(i)] = TRIAL.text
    else:
        demo.reader.current = Inventory(SCOPE, (*_facts(25), A))
    finish = aclarai_reasoning.finish_batches

    def sectioned(items, batches, **kw):
        source, topic, subject, _ = finish(items, batches, **kw)
        basis = f"[[generated:{source.id}|source readings]]"
        reference = f"[[generated:{subject.id}|{subject.title}]]"
        return (
            replace(
                source,
                body=f"### Interpretation\n\nCompare the conditions in each section.\n\n{reference}",
            ),
            replace(
                topic,
                title=f"Which findings about {subject.title} apply across these records?",
                body=f"Check the {basis} for conflicting results and differences in conditions. See {reference}.",
            ),
            replace(subject, body=f"See the {basis}."),
        )

    with monkeypatch.context() as old:
        old.setattr(group_cache.GroupCache, "key", _original_pin)
        old.setattr(aclarai_reasoning, "finish_batches", sectioned)
        demo.enable(facts_per_batch=24)
    root = demo.state / "updates" / "groups"
    before = {path: path.read_bytes() for path in root.glob("*.json")}
    assert len(before) == 2
    first = demo.once(run=True, batch=1, facts_per_batch=24)
    assert (
        first["phase"] == "catching_up"
        and first["batching"]["facts_checkpointed"] == 24
    )
    result = demo.once(run=True, batch=1, facts_per_batch=24)
    assert result["phase"] == "current" and result["processed"] == 1
    concept = next(
        b.decode() for b in demo.files().values() if b'title: "Adaptive retries"' in b
    )
    assert len(json.loads(concept.split("\ncitations: ", 1)[1].splitlines()[0])) == 26
    assert all(path.read_bytes() == content for path, content in before.items())
    assert demo.run(cycles=1)["processed"] == 0


@pytest.mark.parametrize("screened", [False, True])
@pytest.mark.parametrize("size", [1, 24, 25])
def test_joint_observation_cannot_restore_a_retracted_benefit(
    tmp_path, monkeypatch, screened, size
):
    demo = Demo(tmp_path, monkeypatch, screened=screened)
    _retraction(demo, monkeypatch, 25, with_observation=True)
    if screened and size < 25:
        # The observation waits for the draft of its last parent to be staged.
        assert demo.once(facts_per_batch=size)["phase"] == "catching_up"
    assert demo.enable(facts_per_batch=size)["groups"] == 3
    assert demo.run(cycles=1)["processed"] == 0
    assert "The reported benefit of adaptive retries" not in demo.text()
    for title in ("Adaptive retries", "Retry strategies"):
        page = next(
            b.decode()
            for b in demo.files().values()
            if f'title: "{title}"'.encode() in b
        )
        assert "A correction changes" in page
    joint = [
        b.decode()
        for b in demo.files().values()
        if b'kind: "synthesis"' in b and "A correction changes" in b.decode()
    ]
    assert len(joint) == 1
    assert "The evidence favors" not in joint[0]
    assert len(json.loads(joint[0].split("\ncitations: ", 1)[1].splitlines()[0])) == 3


@pytest.mark.parametrize("size", [1, 24])
def test_frozen_correction_qualifies_only_its_staged_comparison(
    tmp_path, monkeypatch, size
):
    # Enroll the complete first source as historical before the initial scan.
    with monkeypatch.context() as setup:
        setup.setattr(Bank, "initialize", lambda _bank: None)
        demo = Demo(tmp_path, monkeypatch, screened=True)
    _retraction(demo, monkeypatch, 3, with_observation=True)
    bank = demo.bank
    bank.rows = document(500, 3, 10) + document(700, 1, 41)
    bank.baseline([bank.identities()[0]])
    bank.initialize()
    state = demo.enable(facts_per_batch=size)
    assert state["frozen"] == 1 and state["groups"] == 2
    assert demo.run(cycles=1)["processed"] == 0
    text = demo.text()
    assert "The reported benefit of adaptive retries" not in text
    assert "A correction changes" in text
    assert uid(502) in text and uid(501) not in text
    assert "Fixed retries" not in text

    # Even if the combined view is cached, the extra citation must resolve again.
    original = sync_library.ScreenedUpdates._verified

    def stale(provider, refs):
        return all(ref.unit_id != uid(502) for ref in refs) and original(provider, refs)

    monkeypatch.setattr(sync_library.ScreenedUpdates, "_verified", staticmethod(stale))
    with pytest.raises(Held):
        demo.once(run=True)
