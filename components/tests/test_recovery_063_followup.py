"""Offline regressions for Aclarai #192, using the existing synthetic fixtures.

Place in components/tests next to test_recovery_063_review.py and run
python -m pytest -q components/tests/test_recovery_063_followup.py
with the coordinated client, Hindsight, Reasoning and Editor packages.
"""

import json

import pytest
from aclarai import drafts
from aclarai.incremental import IncrementalWorkspace
from test_incremental import uid
from test_recovery_063_review import _before_baseline, _join_turns, _preview, _turn_pair
from test_source_recovery import IMPORTED, LIVE, copies
from test_sync import Demo


@pytest.mark.parametrize("older", [False, True], ids=["current", "earlier-candidate"])
@pytest.mark.parametrize(
    "initial,visible",
    [((0,), 1), ((1,), 0), ((0, 1), 1)],
    ids=["first-to-second", "second-to-first", "both-to-second"],
)
def test_partial_overlap_after_upgrade(tmp_path, monkeypatch, older, initial, visible):
    _join_turns(monkeypatch)
    demo = _before_baseline(tmp_path, monkeypatch)
    bank = demo.bank

    def select(modes):
        copies(bank, modes)
        for row in bank.rows[2:]:
            if row["id"] in {uid(11), uid(12)}:
                row["created_at"] = row["updated_at"] = 10

    # Distinct facts, with matching import and live copies for each part.
    bank.texts[uid(11)] = bank.texts[uid(21)] = "The trial ran for 30 minutes."
    select(LIVE)
    ids = bank.identities()
    bank.baseline([ids[0], ids[2], ids[3]])
    select(IMPORTED)
    bank.initialize()
    assert demo.enable()["staged"] == 3
    protected = uid(21 + (1 - visible))
    assert protected in demo.text()

    # Model only the old writer's omission at the original conflict.
    # Subsequent decisions, recovery preview and sync use the candidate unchanged.
    classify = IncrementalWorkspace._classify

    def previous_writer(self, provider, tasks):
        result = classify(self, provider, tasks)
        for record in self.data["history"].values():
            if record.pop("campaign_members", None):
                record["hold_reason"] = "turn_conflict"
        return result

    with monkeypatch.context() as prior:
        if older:
            prior.setattr(IncrementalWorkspace, "_classify", previous_writer)
        select(IMPORTED + [LIVE[i] for i in initial])
        assert demo.run(cycles=1)["held"] == 1
        assert protected not in demo.text()

    # The same imports win. Only the other part's live copy is now visible.
    select(IMPORTED + [LIVE[visible]])
    assert demo.run(cycles=1)["held"] == 1
    assert protected not in demo.text()
    select(IMPORTED)
    bank.texts[uid(21 + visible)] = (
        "A third filter increased resistance at lower temperatures."
    )
    report = _preview(bank)
    first = demo.run(cycles=1)
    published = protected in demo.text()
    again = demo.run(cycles=1)
    observed = (
        report["groups"].get("hold", 0),
        first["held"],
        first["processed"],
        published,
    )
    assert observed == (1, 1, 0, False), observed
    assert again["held"] == 1 and not again["changed"]
    assert protected not in demo.text() and uid(2) in demo.text()


@pytest.mark.parametrize("producer", ["hermes", "codex_live", "codex_import"])
@pytest.mark.parametrize("interrupt", [False, True], ids=["uninterrupted", "event"])
@pytest.mark.parametrize("correction", ["count", "retract"])
def test_correction_after_interrupted_comparison(
    tmp_path, monkeypatch, producer, interrupt, correction
):
    _join_turns(monkeypatch)
    demo = Demo(tmp_path, monkeypatch, screened=True)
    bank = demo.bank
    left, right = _turn_pair(bank, producer, True)
    if correction == "count":
        bank.texts[uid(2)] = "The survey closed after ten days."
        bank.texts[left] = (
            "The survey looked unanimous because missing ballots were omitted."
        )
        update = "An audit found that the missing ballots were counted."
        expected = "An omission has not been established."
    else:
        bank.texts[uid(2)] = "The trial ran for 30 minutes."
        bank.texts[left] = (
            "Adaptive retries improved continuity by 18% during brief injected failures."
        )
        update = "The reported improvement was retracted after calibration."
        expected = "A correction changes"
    bank.texts[right] = "The first survey ran for thirty minutes."
    demo.enable()

    # Keep work waiting at the first comparison's turn boundary.
    bank.links.extend([(uid(44), [left, uid(2)], 42), (uid(45), [right, uid(2)], 43)])
    first = demo.once(run=True, incoming=lambda: interrupt)
    if interrupt:
        assert first["phase"] == "catching_up" and first["processed"] == 1
        history = json.loads(bank.progress.read_text())["history"]
        (prior,) = (r for r in history.values() if "intent" in r)
        receipt = drafts.inspect(
            bank.state, prior["key"], prior["rev"], prior["intent"]
        )
        folder = drafts._folder(bank.state, prior["key"], prior["rev"])
        text = (folder / next(iter(receipt["files"]))).read_text()
        assert left in text and uid(2) in text and right not in text
    else:
        assert first["phase"] == "current"

    # The first comparison's original citations are unchanged.
    bank.texts[right] = update
    passes = [demo.once(run=True) for _ in range(3)]
    summaries = [(r["phase"], r["held"], r["processed"]) for r in passes]
    pages = [
        p.decode()
        for p in demo.files().values()
        if b'kind: "synthesis"' in p and left.encode() in p and uid(2).encode() in p
    ]
    assert summaries[-1] == ("current", 0, 0), (summaries, len(pages))
    (page,) = pages
    assert right in page and expected in page
    assert "The evidence favors adaptive retries" not in page


@pytest.mark.parametrize(
    "case",
    [
        "final",
        "stage",
        "missing",
        "duplicate",
        "edit",
        "receipt",
        "citations",
        "wrong_digest",
        "parents",
        "multiple_holds",
        "resumed",
        "resumed_new",
        "resumed_edit",
        "resumed_duplicate",
        "resumed_missing",
        "resumed_moved",
    ],
)
def test_completed_intent_must_prove_original_inputs(tmp_path, monkeypatch, case):
    import shutil

    _join_turns(monkeypatch)
    demo = Demo(tmp_path, monkeypatch, screened=True)
    bank = demo.bank
    left, right = _turn_pair(bank, "hermes", True)
    bank.texts[uid(2)] = "The survey closed after ten days."
    bank.texts[left] = (
        "The survey looked unanimous because missing ballots were omitted."
    )
    bank.texts[right] = "The first survey ran for thirty minutes."
    demo.enable()
    bank.links.extend([(uid(44), [left, uid(2)], 42), (uid(45), [right, uid(2)], 43)])

    with monkeypatch.context() as old:
        if case == "citations":
            # Pin a valid receipt over files citing a different original.
            markdown = drafts._markdown

            def wrong_refs(scope, pages):
                return {
                    name: (kind, text.replace(left, right))
                    for name, (kind, text) in markdown(scope, pages).items()
                }

            old.setattr(drafts, "_markdown", wrong_refs)
        if case in ("wrong_digest", "parents"):
            classify = IncrementalWorkspace._classify

            def wrong_binding(self, provider, tasks):
                result = classify(self, provider, tasks)
                for row in self._active().values():
                    if row["parents"] and row["state"] == "pending":
                        if case == "wrong_digest":
                            row["joined_evidence"] = "0" * 64
                        else:
                            row["parents"] = list(reversed(row["parents"]))
                return result

            old.setattr(IncrementalWorkspace, "_classify", wrong_binding)
        assert demo.once(run=True, incoming=lambda: True)["processed"] == 1
    history = json.loads(bank.progress.read_text())["history"]
    (prior,) = (r for r in history.values() if "intent" in r)
    key, rev = prior["key"], prior["rev"]
    bundle = drafts._folder(bank.state, key, rev)
    pending = drafts._folder(bank.state / "stage", key, rev)
    if case == "stage":
        bundle.rename(pending)
        bundle = pending
    elif case == "missing":
        bundle.rename(tmp_path / "removed")
    elif case == "duplicate":
        shutil.copytree(bundle, pending)
    elif case == "edit":
        next(bundle.glob("*.md")).write_text("Manual revision")
    elif case == "receipt":
        (bundle / "receipt.json").write_text("{}")
    elif case == "multiple_holds":
        with monkeypatch.context() as old:
            old.setattr(IncrementalWorkspace, "_verified_comparison", lambda *_: False)
            for text in [
                "The survey lasted a month.",
                "An audit found that the missing ballots were counted.",
            ]:
                bank.texts[right] = text
                assert demo.run(cycles=1)["held"] == 1
    elif case.startswith("resumed"):
        # A withheld correction, a temporary return to the original, then
        # either the same correction or a further edit to the sibling.
        original = bank.texts[right]
        aside = tmp_path / "aside"
        bundle.rename(aside)
        bank.texts[right] = (
            "The survey lasted a month."
            if case == "resumed_new"
            else "An audit found that the missing ballots were counted."
        )
        assert demo.run(cycles=1)["held"] == 1
        aside.rename(bundle)
        bank.texts[right] = original
        assert demo.run(cycles=1)["held"] == 0
        if case == "resumed_edit":
            next(bundle.glob("*.md")).write_text("Manual revision")
        elif case == "resumed_duplicate":
            shutil.copytree(bundle, pending)
        elif case == "resumed_missing":
            bundle.rename(aside)
        elif case == "resumed_moved":
            bundle.rename(pending)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in bundle.glob("*")}
    bank.texts[right] = "An audit found that the missing ballots were counted."
    allowed = case in ("final", "stage", "multiple_holds", "resumed", "resumed_new")
    assert _preview(bank)["groups"].get("hold", 0) == int(not allowed)
    for _ in range(2):
        result = demo.run(cycles=1)
        assert result["held"] == int(not allowed)
        comparisons = [
            page.decode()
            for page in demo.files().values()
            if b'kind: "synthesis"' in page
            and left.encode() in page
            and uid(2).encode() in page
        ]
        assert len(comparisons) == int(allowed)
        if allowed:
            assert (
                right in comparisons[0]
                and "An omission has not been established." in comparisons[0]
            )
    assert result["processed"] == 0
    assert before == {
        p: (p.read_bytes(), p.stat().st_mtime_ns) for p in bundle.glob("*")
    }
