"""Legacy ranking and classification. Neither stage writes to a graph or note."""

from llama_index.core.vector_stores.types import VectorStoreQuery

from ..evaluation_thresholds import should_allow_concept_linking
from .models import AgentClassificationResult, ClaimConceptPair, ConceptCandidate


def select_candidates(store, text: str, threshold: float) -> list[ConceptCandidate]:
    if store is None:
        return []
    results = store.query(VectorStoreQuery(query_str=text, similarity_top_k=10))
    candidates = []
    for node, score in zip(
        results.nodes or (), results.similarities or (), strict=False
    ):
        if score >= threshold:
            metadata = node.metadata
            candidates.append(
                ConceptCandidate(
                    metadata.get("concept_id", node.node_id),
                    metadata.get("normalized_text", metadata.get("text")),
                    score,
                    metadata.get("source_node_id"),
                    metadata.get("source_node_type"),
                    metadata.get("aclarai_id"),
                )
            )
    return candidates


def judge(
    agent, pair: ClaimConceptPair, claim: dict, strength: float, quality: float
) -> AgentClassificationResult | None:
    result = agent.classify_relationship(pair)
    if not result or not strength <= result.strength <= 1:
        return None
    relationship = result.to_relationship_type()
    if relationship is None or not should_allow_concept_linking(
        claim.get("entailed_score"),
        claim.get("coverage_score"),
        claim.get("decontextualization_score"),
        quality,
        relationship.value,
    ):
        return None
    return result
