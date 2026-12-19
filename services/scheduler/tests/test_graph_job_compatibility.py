"""Freeze legacy analytics behavior independently of configuration files or services."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from services.scheduler.aclarai_scheduler.concept_clustering_job import (
    ConceptClusteringJob,
)
from services.scheduler.aclarai_scheduler.concept_subject_linking_job import (
    ConceptSubjectLinkingJob,
)
from services.scheduler.aclarai_scheduler.top_concepts_job import TopConceptsJob
from services.scheduler.aclarai_scheduler.trending_topics_job import TrendingTopicsJob


@pytest.fixture
def config(tmp_path):
    jobs = SimpleNamespace(
        top_concepts=SimpleNamespace(
            count=None, percent=None, metric="pagerank", target_file="rank.md"
        ),
        trending_topics=SimpleNamespace(
            count=None, percent=None, window_days=7, min_mentions=3
        ),
        concept_clustering=SimpleNamespace(
            algorithm="dbscan",
            min_concepts=2,
            max_concepts=3,
            similarity_threshold=0.8,
        ),
        concept_subject_linking=SimpleNamespace(),
    )
    return SimpleNamespace(vault_path=tmp_path, scheduler=SimpleNamespace(jobs=jobs))


@pytest.mark.parametrize(
    ("count", "percent", "limit"),
    [(None, None, 25), (3, 90, 3), (None, 1, 1), (None, 25, 5)],
)
def test_ranking_limits(config, count, percent, limit):
    manager = Mock()
    job = TopConceptsJob(config, manager)
    job.job_config.count, job.job_config.percent = count, percent
    rows = [[{"name": "C", "score": 0.5}]]
    if percent is not None and count is None:
        rows.insert(0, [{"total_count": 21}])
    manager.execute_query.side_effect = rows
    assert job._get_top_concepts() == [("C", 0.5)]
    assert manager.execute_query.call_count == len(rows)
    assert manager.execute_query.call_args.args[1] == {"limit": limit}


@pytest.mark.parametrize("fail_step", ["projection", "rank"])
def test_ranking_failures_still_attempt_both_cleanups(config, fail_step):
    manager = Mock()
    calls = [[]]
    if fail_step == "rank":
        calls.append(
            [{"graphName": "concept_graph", "nodeCount": 3, "relationshipCount": 1}]
        )
    calls.extend([RuntimeError("failed"), RuntimeError("cleanup"), []])
    manager.execute_query.side_effect = calls
    job = TopConceptsJob(config, manager)
    stats = job.run_job()
    assert not stats["success"] and not stats["pagerank_executed"]
    assert not job.target_file_path.exists()
    assert stats["error_details"] == [
        "Failed to project concept graph"
        if fail_step == "projection"
        else "Failed to execute PageRank algorithm"
    ]
    remove, drop = manager.execute_query.call_args_list[-2:]
    assert "REMOVE c.pagerank_score" in remove.args[0]
    assert remove.kwargs["allow_dangerous_operations"] is True
    assert "gds.graph.drop" in drop.args[0]


def test_trending_serializes_adjacent_windows_and_selects_in_query_order(config):
    manager = Mock()
    job = TrendingTopicsJob(config, manager)
    windows = tuple(datetime(2025, 5, day, tzinfo=timezone.utc) for day in (15, 8, 1))
    job._get_time_windows = Mock(return_value=windows)
    manager.execute_query.return_value = [
        {
            "concept_name": str(n),
            "current_mentions": n,
            "previous_mentions": 0,
            "growth_rate": 1000.0,
        }
        for n in range(21, 0, -1)
    ]
    deltas = job._get_concept_mention_deltas()
    assert manager.execute_query.call_args.args[1] == {
        "current_time": "2025-05-15T00:00:00+00:00",
        "window_start": "2025-05-08T00:00:00+00:00",
        "comparison_window_start": "2025-05-01T00:00:00+00:00",
        "min_mentions": 3,
    }
    assert job._select_trending_concepts(deltas) == [
        ("21", 21, 0, 1000.0),
        ("20", 20, 0, 1000.0),
    ]
    job.job_config.percent = 2
    assert job._select_trending_concepts(deltas) == deltas[:1]
    job.job_config.count = 4
    assert job._select_trending_concepts(deltas) == deltas[:4]


def test_clustering_preserves_input_order_and_oversize_groups(config):
    store = Mock()
    vectors = {"b": [1, 0], "a": [1, 0], "c": [1, 0], "d": [1, 0], "e": [0, 1]}
    store.get_embeddings_for_concepts.return_value = vectors
    job = ConceptClusteringJob(config, Mock(), store)
    names = ["a", "missing", "b", "d", "c", "e"]
    matrix, found = job._get_concept_embeddings(names)
    store.get_embeddings_for_concepts.assert_called_once_with(names)
    assert found == ["a", "b", "d", "c", "e"]
    assert matrix.dtype.name == "float32"
    assert matrix.tolist() == [vectors[name] for name in found]
    assignment = job._perform_clustering(matrix, found)
    assert assignment.get_clusters() == {0: ["a", "b", "d", "c"]}
    assert assignment.outliers == {"e"}


def test_subject_lookup_and_link_failures(config):
    manager = Mock()
    job = ConceptSubjectLinkingJob(config, manager, Mock())
    manager.execute_query.side_effect = [RuntimeError(), RuntimeError(), []]
    assert job._get_subject_name_by_cluster_id(7) is None
    assert job._create_neo4j_edge("C", "S") is False
    assert job._create_neo4j_edge("C", "S") is False


def test_ranking_fixture_rejects_ambient_and_non_loopback_settings(
    tmp_path, monkeypatch
):
    from services.scheduler.tests import ranking_graph

    manager = Mock()
    monkeypatch.setattr(ranking_graph, "Neo4jGraphManager", manager)
    monkeypatch.setenv("NEO4J_HOST", "ambient.invalid")
    monkeypatch.delenv("ACLARAI_TEST_BOLT", raising=False)
    with pytest.raises(pytest.skip.Exception), ranking_graph.disposable_graph(tmp_path):
        pytest.fail("missing test address")
    for uri in (
        "bolt://ambient.invalid:9678",
        "neo4j://127.0.0.1:9678",
        "bolt://127.0.0.1",
    ):
        monkeypatch.setenv("ACLARAI_TEST_BOLT", uri)
        with (
            pytest.raises(pytest.fail.Exception, match="loopback"),
            ranking_graph.disposable_graph(tmp_path),
        ):
            pytest.fail("unexpected graph connection")
    manager.assert_not_called()


def test_ranking_fixture_refuses_existing_data_and_scopes_cleanup(
    tmp_path, monkeypatch
):
    from unittest.mock import MagicMock

    from services.scheduler.tests import ranking_graph

    factory = MagicMock()
    manager = factory.return_value.__enter__.return_value
    monkeypatch.setattr(ranking_graph, "Neo4jGraphManager", factory)
    monkeypatch.setenv("ACLARAI_TEST_BOLT", "bolt://127.0.0.1:9678")
    monkeypatch.setenv("ACLARAI_TEST_PASSWORD", "synthetic")
    monkeypatch.setenv("ACLARAI_TEST_GDS", "1")
    manager.execute_query.side_effect = [[{"1": 1}], [], [{"exists": True}], []]
    with (
        pytest.raises(pytest.fail.Exception, match="without concepts"),
        ranking_graph.disposable_graph(tmp_path),
    ):
        pytest.fail("existing concepts")
    with (
        pytest.raises(pytest.fail.Exception, match="unused"),
        ranking_graph.disposable_graph(tmp_path, gds=True),
    ):
        pytest.fail("existing projection")
    manager.session.assert_not_called()
    with (
        pytest.raises(RuntimeError, match="simulated"),
        ranking_graph.disposable_graph(tmp_path) as (config, _, fixture),
    ):
        assert config.neo4j.get_neo4j_bolt_url() == "bolt://127.0.0.1:9678"
        assert config.vault_path == str(tmp_path)
        raise RuntimeError("simulated failure after seeding")
    cleanup = manager.session.return_value.__enter__.return_value.run
    cleanup.assert_called_once_with(
        "MATCH (n:AclaraiRankingTest {fixture: $fixture}) DETACH DELETE n",
        fixture=fixture,
    )
