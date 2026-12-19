"""One-way editorial trials with unseen prose, independent of package examples."""

from hashlib import sha256

import pytest
from aclarai_contracts import Evidence, Passage, Ref, Scope, Status
from aclarai_editor import plan_edits


def source(unit, statement):
    ref = Ref(Scope("hindsight", "lab"), "session", unit, "r7", 0, len(statement))
    return Evidence(ref, statement)


def passage(title, paragraph):
    digest = sha256(paragraph.encode()).hexdigest()
    return Passage(f"{title}.md", digest, paragraph, 0, len(paragraph), title)


TRIAL = source(
    "breadboard",
    "Adaptive retries improved continuity during "
    "brief injected failures. We have only tried short outages.",
)
ADAPTIVE = passage(
    "Vary the delay", "Adaptive retries might preserve continuity during failures."
)
FIXED = passage(
    "Regular cadence", "A fixed schedule might sustain continuity during failures."
)
RATE = (
    "At a constant interval the workers cleared more requests per second. "
    "We kept all servers healthy throughout the trial."
)
RATE_LITERAL = (
    "The fixed schedule won on throughput in the first experiment. "
    "We injected no failures."
)
RATE_DISTRACTOR = passage(
    "Capacity forecast",
    "Set up the throughput graph on a fixed schedule. The dashboard has no failures to show.",
)
DISPLAY = source(
    "monitor",
    "The display stayed green because the aggregate omitted silent beacons. "
    "Only reporting devices were in the denominator.",
)
ALT_DISPLAY = source(
    "monitor",
    "Sensors that stopped transmitting dropped out of the calculation, "
    "so the status board still showed all clear.",
)
GATE = "The release gate counts only completed checks."
ALT_GATE = (
    "We ship if every job that sends a verdict says yes. "
    "Jobs that never report do not enter the tally."
)
GUARD = (
    "Deployment is refused unless every required job has sent a verdict. "
    "The runner enforces this for every release."
)
STYLE = passage(
    "Swatch",
    "Make the green icon on the release gate darker and align it with the completed checks.",
)


def delays(earlier=RATE_LITERAL, *extra, distractors=()):
    return plan_edits(
        (TRIAL, *extra),
        (FIXED, passage("Old load run", earlier), ADAPTIVE, *distractors),
        {
            "breadboard": "Generated/Trials",
            **{e.ref.unit_id: "Generated/Other" for e in extra},
        },
    )


def gates(rule=GATE, display=DISPLAY, *other_notes):
    return plan_edits(
        (display,),
        (STYLE, passage("Publish policy", rule), *other_notes),
        {"monitor": "Generated/Telemetry"},
    )


@pytest.mark.parametrize("earlier", [RATE_LITERAL, RATE])
def test_two_measures(earlier):
    result = delays(earlier)
    assert result.status == Status.COMPLETE
    (group,) = result.items
    assert len(group.edits) == 3
    assert group.status == "pending"
    for edit in group.edits:
        assert edit.replacement.startswith(edit.target.text)
        assert "[[" in edit.replacement
        assert edit.citations == (TRIAL.ref,)
        assert {e.target for e in group.edits} == {*edit.supporting, edit.target}
        assert edit.rationale and edit.limits
    combined = " ".join(edit.replacement for edit in group.edits).lower()
    assert "throughput" in combined and "continuity" in combined
    assert "open" in combined and "rerun" in combined
    assert {edit.target.title for edit in group.edits} == {
        "Vary the delay",
        "Regular cadence",
        "Old load run",
    }


def test_dashboard_reminder_does_not_mask_an_experiment():
    assert delays(distractors=(RATE_DISTRACTOR,)) == delays()


@pytest.mark.parametrize(
    "earlier",
    [
        "We withdrew our claim that a fixed schedule improved throughput in healthy conditions.",
        "The fixed schedule delivered higher throughput. No failure rate was recorded.",
        "A fixed schedule lost on throughput. We injected no failures.",
        "The fixed schedule won on throughput. The fault log was lost.",
        "We never measured throughput for the fixed schedule. There were no failures.",
        "We expect a fixed schedule to improve throughput when no failures occur.",
    ],
)
def test_no_invented_win(earlier):
    assert not delays(earlier).items


def test_counterevidence():
    reversal = source(
        "recheck",
        "Replication contradicted our first trial. Adaptive retries reduced "
        "continuity during brief injected failures relative to a fixed schedule.",
    )
    assert not delays(RATE_LITERAL, reversal).items


@pytest.mark.parametrize(
    "rule, display", [(GATE, DISPLAY), (ALT_GATE, DISPLAY), (GATE, ALT_DISPLAY)]
)
def test_missing_expected_reports(rule, display):
    result = gates(rule, display)
    assert result.status == Status.COMPLETE
    (group,) = result.items
    (edit,) = group.edits
    assert edit.citations == (display.ref,)
    assert edit.limits and edit.rationale
    assert edit.replacement.startswith(rule)
    assert "[[Generated/Telemetry|" in edit.replacement
    assert "test" in edit.replacement.lower()
    assert edit.target.title == "Publish policy"


@pytest.mark.parametrize(
    "rule",
    [
        "The release gate tracks completed checks. Its policy has yet to be decided.",
        "The release gate does not count only completed checks. It also checks omissions.",
        GATE + " " + GUARD,
        "Use the shade of green only on completed checks in the release gate.",
        "The release gate uses green labels only for completed checks.",
        "We discussed whether the release gate counts only completed checks.",
        GATE
        + " A second control makes a release impossible until the last required verdict arrives.",
    ],
)
def test_gate_without_known_gap(rule):
    assert not gates(rule).items


def test_independent_guard():
    assert not gates(GATE, DISPLAY, passage("Mandatory prerequisites", GUARD)).items


@pytest.mark.parametrize(
    "observation",
    [
        "The display stayed green. We never determined whether any beacons were silent.",
        "The display did not stay green. It raised an alarm for silent beacons.",
        "The display stayed green because silent beacons were simulated by healthy standbys.",
    ],
)
def test_no_established_omission(observation):
    assert not gates(GATE, source("monitor", observation)).items


def test_a_correction_undermines_the_explanation_for_a_green_display():
    correction = source(
        "audit",
        "Correction to the display incident. Silent beacons were included in the count. "
        "We traced the green display to a stuck LED.",
    )
    result = plan_edits(
        (DISPLAY, correction),
        (passage("Publish policy", GATE),),
        {"monitor": "Generated/Telemetry", "audit": "Generated/Audit"},
    )
    assert not result.items
