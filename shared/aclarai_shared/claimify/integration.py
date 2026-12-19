"""Bind Claimify output to the legacy graph input types and service lifecycle."""

from typing import List, Sequence, Tuple

from aclarai_claimify.integration import ClaimifyGraphIntegration as _Integration
from aclarai_claimify.integration import ExtractionResult

from ..graph.models import ClaimInput, SentenceInput
from ..graph.neo4j_manager import Neo4jGraphManager


class ClaimifyGraphIntegration(_Integration):
    claim_type = ClaimInput
    sentence_type = SentenceInput

    def __init__(self, graph_manager: Neo4jGraphManager):
        self.graph_manager = graph_manager

    def persist_claimify_results(
        self,
        results: Sequence[ExtractionResult],
        graph_manager: Neo4jGraphManager | None = None,
    ) -> Tuple[int, int, List[str]]:
        manager = self.graph_manager if graph_manager is None else graph_manager
        return super().persist_claimify_results(results, manager)


def create_graph_manager_from_config(_config: dict) -> Neo4jGraphManager:
    """
    Create a Neo4jGraphManager from configuration.
    Args:
        config: Configuration dictionary with Neo4j settings
    Returns:
        Configured Neo4jGraphManager instance
    """
    # Load aclarai config which includes Neo4j settings
    from ..config import load_config

    aclarai_config = load_config(validate=False)
    manager = Neo4jGraphManager(config=aclarai_config)
    # Apply schema if not already applied
    manager.setup_schema()
    return manager
