"""Legacy graph, spaCy and vector-store bindings for noun phrase extraction."""

import logging
import time
from typing import Any, Callable, Optional, cast

import spacy
from aclarai_neo4j.legacy import queries as graph_ops
from aclarai_reasoning.noun_phrases import (
    Document,
    NounPhraseAnalyzer,
    NounPhraseCandidate,
)
from aclarai_reasoning.noun_phrases import ExtractionRun as ExtractionResult

from ..config import aclaraiConfig, load_config
from ..embedding import EmbeddingGenerator
from ..graph import Neo4jGraphManager
from .concept_candidates_store import ConceptCandidatesVectorStore

logger = logging.getLogger(__name__)


class NounPhraseExtractor(NounPhraseAnalyzer):
    """Fetch claims and summaries, analyze them and store pending candidates."""

    def __init__(
        self,
        config: Optional[aclaraiConfig] = None,
        spacy_model: str = "en_core_web_sm",
    ):
        if config is None:
            config = load_config()
        self.config = config
        self.spacy_model_name = spacy_model
        self.neo4j_manager = Neo4jGraphManager(config)
        self.embedding_generator = EmbeddingGenerator(config)
        self._initialize_spacy()
        self.concept_candidates_store = ConceptCandidatesVectorStore(config)

    def extract_from_all_nodes(self) -> ExtractionResult:
        start = time.monotonic()
        result = ExtractionResult()
        try:
            nodes = self._fetch_claim_nodes() + self._fetch_summary_nodes()
            result = self.extract_nodes(nodes)
            if result.candidates:
                self._store_candidates(result.candidates)
            result.model_used = self.spacy_model_name
        except Exception as exc:
            result.error = str(exc)
            result.is_successful = False
            logger.error("Noun phrase extraction failed")
        result.processing_time = time.monotonic() - start
        return result

    def _fetch_nodes(self, fetch) -> list[dict[str, Any]]:
        try:
            return [
                {key: row[key] for key in ("id", "text", "node_type")}
                for row in fetch(self.neo4j_manager)
            ]
        except Exception:
            logger.error("Failed to fetch nodes for noun phrase extraction")
            return []

    def _fetch_claim_nodes(self) -> list[dict[str, Any]]:
        return self._fetch_nodes(graph_ops.fetch_claim_nodes)

    def _fetch_summary_nodes(self) -> list[dict[str, Any]]:
        return self._fetch_nodes(graph_ops.fetch_summary_nodes)

    def _store_candidates(self, candidates: list[NounPhraseCandidate]):
        if candidates:
            stored = self.concept_candidates_store.store_candidates(candidates)
            logger.info("Stored %s of %d concept candidates", stored, len(candidates))

    def _initialize_spacy(self):
        if spacy is None:
            raise ImportError(
                "spaCy is not installed. Please install it with: pip install spacy"
            )
        try:
            # spaCy's extension types expose the document protocol through Cython.
            self._nlp = cast(
                Callable[[str], Document], spacy.load(self.spacy_model_name)
            )
        except OSError:
            raise ValueError(
                f"spaCy model '{self.spacy_model_name}' not found. "
                f"Please install it with: python -m spacy download {self.spacy_model_name}"
            ) from None
