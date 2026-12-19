from unittest.mock import Mock

from aclarai_contracts import Answer, Ref, Scope, Status, to_dict
from aclarai_shared.tools import ToolFactory


def test_typed_agent_tools_preserve_status_and_revision():
    reader = Mock()
    reader.resolve_evidence.return_value = Answer(Status.STALE)
    config = {"tools": {"agent_tool_mappings": {"test": [{"name": "EvidenceTools"}]}}}
    factory = ToolFactory(config, Mock(), knowledge=reader)
    tools = {t.metadata.name: t for t in factory.get_tools_for_agent("test")}
    assert set(tools) == {
        "resolve_evidence",
        "find_candidates",
        "related_to",
        "evidence_for",
        "proposed_tests",
    }
    ref = Ref(Scope("neo4j", "demo"), "S", "U", "r1")
    result = tools["resolve_evidence"].call(refs=[to_dict(ref)])
    assert result.raw_output["status"] == "stale"
    reader.resolve_evidence.assert_called_once_with((ref,))
