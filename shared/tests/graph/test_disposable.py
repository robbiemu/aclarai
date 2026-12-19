"""Exercise actual legacy graph calls only in an explicitly chosen scratch DB."""

import os
from types import SimpleNamespace
from urllib.parse import urlparse
from uuid import uuid4

import pytest
from aclarai_shared.graph.models import ClaimInput, SentenceInput


@pytest.fixture
def graph():
    from aclarai_shared.claim_concept_linking import ClaimConceptNeo4jManager

    uri = os.environ.get("ACLARAI_TEST_BOLT", "")
    if not uri:
        pytest.skip("requires an authenticated, disposable Neo4j instance")
    assert urlparse(uri).hostname == "127.0.0.1" and urlparse(uri).scheme == "bolt"
    config = SimpleNamespace(
        neo4j=SimpleNamespace(
            user="neo4j",
            password=os.environ["ACLARAI_TEST_PASSWORD"],
            get_neo4j_bolt_url=lambda: uri,
        ),
        processing={"retries": {"max_attempts": 1}},
    )
    store = ClaimConceptNeo4jManager(config)
    with store.neo4j_manager as manager:
        yield store, manager


@pytest.mark.integration
@pytest.mark.parametrize("path", ["writer", "references", "both"])
def test_legacy_provenance(graph, path):
    store, manager = graph
    key = str(uuid4())
    c, b, s = ("claim-" + key, "block-" + key, "sentence-" + key)
    manager.create_claims([ClaimInput("A", b, 0.8, 0.8, 0.8, c)])
    manager.create_sentences([SentenceInput("B", b, sentence_id=s)])
    with manager.session() as session:
        session.run("MATCH (b:Block {id:$b}) SET b.text='source'", b=b).consume()
        if path != "writer":
            session.run(
                """MATCH (x)-[r:ORIGINATES_FROM]->(b:Block {id:$b})
                       MERGE (x)-[:REFERENCES]->(b)""",
                b=b,
            ).consume()
        if path == "references":
            session.run(
                "MATCH ()-[r:ORIGINATES_FROM]->(:Block {id:$b}) DELETE r", b=b
            ).consume()

    assert store.get_claims_source_files([c]) == {c: b}
    assert store.get_claim_context(c)["source_block_text"] == "source"
    from aclarai_shared.tier2_summary.agent import Tier2SummaryAgent

    agent = Tier2SummaryAgent.__new__(Tier2SummaryAgent)
    agent.neo4j_manager = manager
    claims, sentences = agent._get_claims_and_sentences_for_blocks([b])
    assert [row["id"] for row in claims] == [c]
    assert [row["id"] for row in sentences] == [s]


@pytest.mark.integration
def test_real_claim_link(graph):
    from aclarai_shared.claim_concept_linking import (
        ClaimConceptLinkResult,
        RelationshipType,
    )

    store, manager = graph
    key = str(uuid4())
    manager.create_claims([ClaimInput("A", key, claim_id=key)])
    with manager.session() as session:
        session.run("CREATE (:Concept {id:$id, text:'concept'})", id=key).consume()
    assert any(r["id"] == key for r in store.fetch_unlinked_claims())
    result = ClaimConceptLinkResult(key, key, RelationshipType.MENTIONS_CONCEPT, 0.9)
    assert store.create_claim_concept_relationship(result)
    assert not any(r["id"] == key for r in store.fetch_unlinked_claims())
