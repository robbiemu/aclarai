"""Legacy provider tools should still work through the original factory."""

from unittest.mock import Mock

from aclarai_shared.tools import ToolFactory


def test_claim_search_reports_anchors_and_bound_arguments():
    manager = Mock()
    manager.execute_query.return_value = [
        {"text": "Example", "aclarai_id": "A"},
        {"text": "Missing anchor", "aclarai_id": None},
    ]
    config = {"tools": {"agent_tool_mappings": {"test": [{"name": "ClaimSearchTool"}]}}}
    (tool,) = ToolFactory(config, Mock(), neo4j_manager=manager).get_tools_for_agent(
        "test"
    )
    params = {"concept_name": "It's synthetic", "limit": 3}
    result = tool(**params)
    assert result.content == "Example ^A"
    assert result.raw_input == params
    assert result.raw_output == ["Example ^A"]
    query, bindings = manager.execute_query.call_args.args
    assert bindings == params and params["concept_name"] not in query
    manager.execute_query.side_effect = RuntimeError()
    failed = tool(**params)
    assert failed.content == "" and failed.raw_output == []


def test_evidence_factory_does_not_import_legacy_providers(monkeypatch):
    """Re-import the factory without the graph, web, or embedding providers."""
    import sys
    from importlib import import_module
    from unittest.mock import patch

    import aclarai_shared

    monkeypatch.delattr(aclarai_shared, "tools")
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name == "aclarai_shared.tools" or name.startswith(
                "aclarai_shared.tools."
            ):
                del sys.modules[name]
        for name in (
            "aclarai_shared.graph.neo4j_manager",
            "aclarai_neo4j.legacy.claim_search_tool",
            "aclarai_neo4j.legacy.neo4j_tool",
            "aclarai_shared.embedding.storage",
            "tavily",
        ):
            sys.modules[name] = None
        factory = import_module("aclarai_shared.tools").ToolFactory
        config = {
            "tools": {"agent_tool_mappings": {"test": [{"name": "EvidenceTools"}]}}
        }
        tools = factory(config, Mock(), knowledge=Mock()).get_tools_for_agent("test")
        assert len(tools) == 5


def test_original_graph_tool_import_path():
    from aclarai_neo4j.legacy.neo4j_tool import Neo4jQueryTool as implementation
    from aclarai_shared.tools import Neo4jQueryTool

    assert Neo4jQueryTool is implementation
