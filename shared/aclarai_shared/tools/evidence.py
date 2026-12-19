"""Opt-in read tools. Their inputs must come from the authorized provider."""

from aclarai_contracts import Knowledge, Ref, from_dict, to_dict
from llama_index.core.tools import FunctionTool


def evidence_tools(knowledge: Knowledge) -> list[FunctionTool]:
    def find_candidates(query: str, limit: int = 5) -> dict:
        """Suggest possible sources. Ranking does not establish support."""
        return dict(to_dict(knowledge.find_candidates(query, limit)))

    def resolve_evidence(refs: list[dict]) -> dict:
        """Verify exact cited revisions before relying on them."""
        return dict(
            to_dict(knowledge.resolve_evidence(from_dict(tuple[Ref, ...], refs)))
        )

    def related_to(goal: str) -> dict:
        """Find reviewed work relevant to the goal."""
        return dict(to_dict(knowledge.related_to(goal)))

    def evidence_for(target: str, scope: str) -> dict:
        """Find current evidence under the requested conditions."""
        return dict(to_dict(knowledge.evidence_for(target, scope)))

    def proposed_tests(goal: str) -> dict:
        """List pending tests separately from observations."""
        return dict(to_dict(knowledge.proposed_tests(goal)))

    return [
        FunctionTool.from_defaults(fn)
        for fn in (
            find_candidates,
            resolve_evidence,
            related_to,
            evidence_for,
            proposed_tests,
        )
    ]
