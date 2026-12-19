"""Legacy import path. Implementation lives in aclarai-neo4j."""

from aclarai_neo4j.legacy.link_models import (
    AgentClassificationResult,
    ClaimConceptLinkResult,
    ClaimConceptPair,
    ConceptCandidate,
    LinkingError,
    RelationshipType,
)

__all__ = [
    "RelationshipType",
    "ClaimConceptPair",
    "ClaimConceptLinkResult",
    "LinkingError",
    "AgentClassificationResult",
    "ConceptCandidate",
]
