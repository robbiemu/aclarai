"""Cross-provider examples. Only the approved relationship test seeds both trials."""

from aclarai_contracts import Assertion, Evidence, Ref, Status

TRIALS = (
    (
        "E1",
        "Adaptive retries maintained continuity during brief injected failures. Longer outages and fixed schedules were not tested.",
        "brief injected failures",
    ),
    (
        "E2",
        "A fixed schedule delivered higher throughput without injected failures.",
        "throughput without failures",
    ),
)

NOTES = {
    "E2.md": "With faults disabled, periodic retries moved more requests per second.",
    "H2.md": "A fixed schedule may preserve continuity during failures.",
    "H1.md": "Adaptive retries may preserve continuity during failures.",
    "Icon.md": "Make the green status icon round.",
}
BEACONS = "The display stayed green because silent beacons were omitted from its tally."
GATE = "The release gate counts only completed checks."
GUARD = "A mandatory guard blocks release if any required check is missing."


def approved(scope):
    e1, e2 = items = tuple(
        Evidence(Ref(scope, key, key, "1"), text, conditions, tags=scope.tags)
        for key, text, conditions in TRIALS
    )
    return items, judgments(e1, e2)


def judgments(e1, e2):
    return (
        Assertion(
            "limited",
            "E1",
            "favors",
            "H1",
            "G",
            (e1.ref,),
            "Continuity held only for short interruptions. G remains open.",
            conditions="brief injected failures",
        ),
        Assertion(
            "rate",
            "E2",
            "favors",
            "H2",
            "throughput",
            (e2.ref,),
            "Higher throughput in the absence of faults.",
        ),
        Assertion(
            "near",
            "E1",
            "related_to",
            "G",
            "G",
            (e1.ref,),
            "Measured the target under brief faults.",
        ),
        Assertion(
            "far",
            "E2",
            "related_to",
            "G",
            "G",
            (e2.ref,),
            "A comparator for a new test.",
        ),
        Assertion(
            "rerun",
            "E2",
            "proposed_test",
            "G",
            "G",
            (e2.ref,),
            "Adapt E2 to inject failures and measure continuity.",
            "pending",
        ),
    )


def verify(provider, expected):
    for result, indices in (
        (provider.related_to("G"), (2, 3)),
        (provider.evidence_for("H1", "G"), (0,)),
        (provider.evidence_for("H2", "throughput"), (1,)),
        (provider.evidence_for("H2", "G"), ()),
        (provider.proposed_tests("G"), (4,)),
    ):
        assert result.status == Status.COMPLETE, result.status
        assert sorted(result.items, key=lambda a: a.id) == sorted(
            (expected[i] for i in indices), key=lambda a: a.id
        )
        for a in result.items:
            resolved = provider.resolve_evidence(a.citations)
            assert resolved.status == Status.COMPLETE
            assert tuple(e.ref for e in resolved.items) == a.citations
