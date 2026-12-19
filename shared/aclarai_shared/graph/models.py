"""Legacy import path. Implementation lives in aclarai-neo4j."""

from aclarai_neo4j.legacy.models import (
    Block,
    BlockInput,
    Claim,
    ClaimInput,
    Concept,
    ConceptInput,
    Sentence,
    SentenceInput,
)

__all__ = [
    "BlockInput",
    "ClaimInput",
    "SentenceInput",
    "Block",
    "Claim",
    "Sentence",
    "ConceptInput",
    "Concept",
]
