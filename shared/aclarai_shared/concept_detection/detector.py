"""HNSW and pending-candidate storage adapter for legacy concept analysis."""

import logging
from typing import Any, Optional

import hnswlib
import numpy as np
from aclarai_reasoning import concept_detection
from aclarai_reasoning.noun_phrases import NounPhraseCandidate, candidate_id

from ..config import aclaraiConfig, load_config
from ..noun_phrase_extraction.concept_candidates_store import (
    ConceptCandidatesVectorStore,
)
from .models import (
    ConceptAction,
    ConceptDetectionBatch,
    ConceptDetectionResult,
    SimilarityMatch,
)

logger = logging.getLogger(__name__)


class ConceptDetector:
    def __init__(self, config: Optional[aclaraiConfig] = None):
        self.config = config or load_config()
        self.similarity_threshold = self.config.concepts.similarity_threshold
        self.candidates_store = ConceptCandidatesVectorStore(config)
        self.embedding_dim = self.candidates_store.embed_dim
        self.index: hnswlib.Index | None = None
        self.id_to_metadata: dict[int, dict[str, Any]] = {}
        self.next_id = 0

    def _initialize_index(self, max_elements: int = 10000):
        index = hnswlib.Index(space="cosine", dim=self.embedding_dim)
        index.init_index(
            max_elements=max_elements, M=16, ef_construction=200, random_seed=42
        )
        index.set_ef(50)
        self.index = index
        self.id_to_metadata = {}
        self.next_id = 0

    def build_index_from_candidates(self, force_rebuild: bool = False) -> int:
        """Rebuild the index and its labels together from pending embeddings."""
        if self.index is not None and not force_rebuild:
            return len(self.id_to_metadata)
        candidates = [
            row
            for row in self.candidates_store.get_candidates_by_status("pending")
            if row.get("embedding") is not None
        ]
        self._initialize_index(max_elements=max(len(candidates) * 2, 1000))
        if not candidates:
            return 0
        if self.index is None:
            raise RuntimeError("HNSW index is not initialized.")
        embeddings = np.array(
            [row["embedding"] for row in candidates], dtype=np.float32
        )
        self.index.add_items(embeddings, list(range(len(candidates))))
        self.id_to_metadata = dict(enumerate(candidates))
        self.next_id = len(candidates)
        return self.next_id

    def find_similar_candidates(
        self, candidate: NounPhraseCandidate, top_k: int = 10
    ) -> list[SimilarityMatch]:
        if self.index is None:
            self.build_index_from_candidates()
        if self.index is None or not self.id_to_metadata or candidate.embedding is None:
            return []
        try:
            labels, distances = self.index.knn_query(
                np.array(candidate.embedding, dtype=np.float32).reshape(1, -1),
                k=min(top_k, len(self.id_to_metadata)),
            )
            neighbors = zip(labels[0], 1.0 - distances[0], strict=False)
            return concept_detection.similarity_matches(
                candidate, neighbors, self.id_to_metadata
            )
        except Exception:
            logger.error("Failed to search the candidate index")
            return []

    def detect_concept_action(
        self, candidate: NounPhraseCandidate
    ) -> ConceptDetectionResult:
        try:
            return concept_detection.detect_action(
                candidate,
                self.find_similar_candidates(candidate),
                self.similarity_threshold,
            )
        except Exception as exc:
            # Preserve the zero-confidence fallback returned by the original API.
            return ConceptDetectionResult(
                candidate_id=candidate_id(candidate),
                candidate_text=candidate.text,
                action=ConceptAction.PROMOTED,
                confidence=0.0,
                reason=f"Error during detection: {exc}",
            )

    def process_candidates_batch(
        self, candidates: list[NounPhraseCandidate]
    ) -> ConceptDetectionBatch:
        return concept_detection.process_batch(
            candidates,
            detect=self.detect_concept_action,
            prepare=self.build_index_from_candidates if self.index is None else None,
        )
