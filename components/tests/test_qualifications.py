"""A limitation cannot make a withdrawn result usable."""

from dataclasses import replace

import pytest
from aclarai_editor import plan_edits
from aclarai_reasoning import synthesize
from test_independent_editorial import ADAPTIVE, FIXED, RATE, passage, source

CLAIM = "Adaptive retries preserved continuity during short outages."


@pytest.mark.parametrize(
    "qualification",
    [
        "Long outages were untested and the data invalid. The trial lasted ten seconds.",
        "Longer outages were not tested, but the original result was cancelled.",
        "The accuracy of this trial is disputed.",
        "The original finding was withdrawn.",
    ],
)
@pytest.mark.parametrize("location", ["inline", "companion", "conditions"])
def test_reversal_overrides_limitation(qualification, location):
    trial = source("trial", CLAIM)
    if location == "inline":
        items = (source("trial", CLAIM + " " + qualification),)
    elif location == "conditions":
        items = (replace(trial, conditions=qualification),)
    else:
        items = (trial, source("correction", qualification))
    links = {e.ref.unit_id: "Generated/Trials" for e in items}
    result = plan_edits(items, (FIXED, ADAPTIVE, passage("Rate", RATE)), links)
    assert not result.items
    assert all("favors adaptive" not in p.body.lower() for p in synthesize(items))
