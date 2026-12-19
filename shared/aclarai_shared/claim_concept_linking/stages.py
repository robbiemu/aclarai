"""Adapt LlamaIndex search results and legacy classifier objects for reasoning."""

from __future__ import annotations

from typing import TYPE_CHECKING

from aclarai_reasoning import concept_linking
from llama_index.core.vector_stores.types import VectorStoreQuery

from .models import AgentClassificationResult, ClaimConceptPair, ConceptCandidate

if TYPE_CHECKING:
    from .agent import ClaimConceptLinkerAgent


def select_candidates(store, text: str, threshold: float) -> list[ConceptCandidate]:
    if store is None:
        return []
    results = store.query(VectorStoreQuery(query_str=text, similarity_top_k=10))
    return concept_linking.select_candidates(
        ((node.node_id, node.metadata) for node in results.nodes or ()),
        results.similarities or (),
        threshold,
        candidate=ConceptCandidate,
    )


def judge(
    agent: ClaimConceptLinkerAgent,
    pair: ClaimConceptPair,
    claim: dict,
    strength: float,
    quality: float,
) -> AgentClassificationResult | None:
    result = agent.classify_relationship(pair)
    if not result:
        return None
    relationship = result.to_relationship_type()
    if relationship is None or not concept_linking.eligible_link(
        relationship.value,
        result.strength,
        claim,
        min_strength=strength,
        min_quality=quality,
    ):
        return None
    return result
