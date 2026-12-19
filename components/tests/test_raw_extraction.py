"""Raw extraction through the optional completion engine, entirely offline."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from aclarai.raw import import_source
from aclarai.workflow import Held, validated
from aclarai_contracts import Answer, Document, Inventory, Scope, Status


def test_independent_sources_with_identical_claims_keep_distinct_citations():
    pytest.importorskip("aclarai_import")
    pytest.importorskip("aclarai_claimify")

    scope = Scope("neo4j", "lab")
    text = "The sensor recorded a failure."
    records = []
    for source in ("one", "two"):
        document = import_source(scope, source, text, "paper")
        assert isinstance(document, Document)
        model = Mock()
        model.complete.side_effect = [
            '{"selected":true,"confidence":0.9}',
            '{"disambiguated_text":"The sensor recorded a failure."}',
            '{"claim_candidates":[{"text":"The sensor recorded a failure.",'
            '"is_atomic":true,"is_self_contained":true,'
            '"is_verifiable":true,"confidence":0.9}]}',
        ]
        answer = import_source(
            scope,
            source,
            text,
            "paper",
            extraction={
                "engine": "completion",
                "selection_llm": model,
                "disambiguation_llm": model,
                "decomposition_llm": model,
            },
        )
        assert model.complete.call_count == 3
        assert isinstance(answer, Answer)
        assert answer.status == Status.COMPLETE
        (item,) = answer.items
        assert item.kind == "candidate" and item.text == text
        assert item.ref.source_id == source
        assert item.ref.unit_id == f"{document.ref.unit_id}/0/0"
        assert item.ref.revision == document.ref.revision
        assert (item.ref.start, item.ref.end) == (0, len(text))
        records.append(item)

    inventory = validated(Inventory(scope, tuple(records)), scope)
    assert {item.ref.source_id for item in inventory.evidence} == {"one", "two"}
    assert len({item.ref.unit_id for item in inventory.evidence}) == 2

    first, second = records
    ambiguous = replace(second, ref=replace(second.ref, unit_id=first.ref.unit_id))
    with pytest.raises(Held, match="ambiguous local citation link"):
        validated(Inventory(scope, (first, ambiguous)), scope)
