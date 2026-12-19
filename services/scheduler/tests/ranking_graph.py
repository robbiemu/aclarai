"""Scratch-only graph lifecycle for legacy scheduler ranking tests."""

import os
from contextlib import contextmanager
from urllib.parse import urlparse
from uuid import uuid4

import pytest
from aclarai_shared.config import DatabaseConfig, aclaraiConfig
from aclarai_shared.graph.neo4j_manager import Neo4jGraphManager


@contextmanager
def disposable_graph(tmp_path, *, gds=False):
    uri = os.environ.get("ACLARAI_TEST_BOLT")
    if not uri:
        pytest.skip("requires an explicit disposable Neo4j database")
    if gds and os.environ.get("ACLARAI_TEST_GDS") != "1":
        pytest.skip("requires a dedicated GDS database")
    address = urlparse(uri)
    if not address.port or uri != f"bolt://127.0.0.1:{address.port}":
        pytest.fail("expected a disposable loopback Bolt address with an explicit port")
    config = aclaraiConfig(
        vault_path=str(tmp_path),
        neo4j=DatabaseConfig(
            "127.0.0.1", address.port, "neo4j", os.environ["ACLARAI_TEST_PASSWORD"]
        ),
    )
    config.processing.retries = {"max_attempts": 1}
    fixture = str(uuid4())
    with Neo4jGraphManager(config) as manager:
        if manager.execute_query("MATCH (:Concept) RETURN 1 LIMIT 1"):
            pytest.fail("ranking tests require a fresh database without concepts")
        if gds and manager.execute_query(
            "CALL gds.graph.exists('concept_graph') YIELD exists RETURN exists"
        ) != [{"exists": False}]:
            pytest.fail("ranking tests require an unused concept_graph projection")
        try:
            yield config, manager, fixture
        finally:
            # Never clear the database. Match only nodes tagged by this fixture.
            with manager.session() as session:
                session.run(
                    "MATCH (n:AclaraiRankingTest {fixture: $fixture}) DETACH DELETE n",
                    fixture=fixture,
                ).consume()
