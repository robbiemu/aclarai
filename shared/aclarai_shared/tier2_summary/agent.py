"""Adapt legacy graph, vector, model and write operations to Tier 2 reasoning."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aclarai_reasoning.summaries import tier2

from .._summary_support import claim_links as ClaimConceptNeo4jManager
from .._summary_support import openai_client as OpenAI
from ..config import aclaraiConfig
from ..import_system import write_file_atomically
from .data_models import SummaryBlock, SummaryInput, SummaryResult, generate_summary_id

if TYPE_CHECKING:
    from aclarai_neo4j.legacy.linking import ClaimConceptNeo4jManager as LinkManager
    from llama_index.core.llms import LLM

    from ..embedding.storage import aclaraiVectorStore
    from ..graph.neo4j_manager import Neo4jGraphManager

logger = logging.getLogger(__name__)

_COMMON_FIELDS = ("id", "text", "version", "timestamp", "source_block_id")
_CLAIM_FIELDS = (
    *_COMMON_FIELDS,
    "entailed_score",
    "coverage_score",
    "decontextualization_score",
)


class Tier2SummaryAgent:
    def __init__(
        self,
        config: aclaraiConfig | None = None,
        neo4j_manager: Neo4jGraphManager | None = None,
        embedding_storage: aclaraiVectorStore | None = None,
        llm: LLM | None = None,
    ):
        self.config = config or aclaraiConfig()
        self.neo4j_manager = neo4j_manager
        self.embedding_storage = embedding_storage
        if not self._is_enabled():
            logger.warning("Tier 2 generation is disabled in configuration")
        self.claim_concept_manager: LinkManager | None
        try:
            self.claim_concept_manager = ClaimConceptNeo4jManager(config=self.config)
        except Exception:
            logger.warning("Could not initialize claim-concept linking")
            self.claim_concept_manager = None
        self.llm = (
            llm
            if llm is not None
            else OpenAI(model=self.config.llm.model, **self.config.llm.model_params)
        )

    def _is_enabled(self) -> bool:
        return bool(self.config.features.get("tier2_generation", False))

    def _retry_with_backoff(self, func, *args, **kwargs) -> Any:
        retries = getattr(self.config, "processing", {}).get("retries", {})
        attempts = retries.get("max_attempts", 3)
        for attempt in range(attempts):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                if attempt == attempts - 1 or not self._is_transient_error(exc):
                    raise
                wait = min(
                    retries.get("backoff_factor", 2) ** attempt,
                    retries.get("max_wait_time", 60),
                )
                logger.warning("Retrying summary operation after %s seconds", wait)
                time.sleep(wait)

    def _is_transient_error(self, error: Exception) -> bool:
        patterns = (
            "timeout",
            "connection",
            "network",
            "rate limit",
            "throttle",
            "service unavailable",
            "temporary",
            "retry",
            "busy",
        )
        return any(pattern in str(error).lower() for pattern in patterns)

    def retrieve_grouped_content(
        self,
        similarity_threshold: float | None = None,
        max_groups: int = 10,
        min_group_size: int = 2,
    ) -> list[SummaryInput]:
        if not self.neo4j_manager or not self.embedding_storage:
            logger.warning("Tier 2 grouping requires both graph and vector storage")
            return []
        if similarity_threshold is None:
            similarity_threshold = self.config.threshold.summary_grouping_similarity
        try:
            seeds = self._retry_with_backoff(self._get_high_quality_claims)
            if not seeds:
                return []
            return self._build_semantic_neighborhoods(
                seeds, similarity_threshold, max_groups, min_group_size
            )
        except Exception:
            logger.error("Failed to retrieve grouped content")
            return []

    def _get_high_quality_claims(self) -> list[dict[str, Any]]:
        assert self.neo4j_manager is not None, "Neo4j manager is not initialized"
        try:
            from aclarai_neo4j.legacy import queries

            fields = (*_CLAIM_FIELDS, "source_block_text")
            records = queries.scored_claims(self.neo4j_manager)
            claims = (
                {**{key: row[key] for key in fields}, "node_type": "claim"}
                for row in records
            )
            return tier2.seed_claims(claims, self.config.threshold.claim_quality)
        except Exception:
            logger.error("Failed to retrieve scored claims")
            return []

    def _build_semantic_neighborhoods(
        self,
        seed_claims: list[dict[str, Any]],
        similarity_threshold: float,
        max_groups: int,
        min_group_size: int,
    ) -> list[SummaryInput]:
        storage = self.embedding_storage
        assert storage is not None, "Embedding storage is not initialized"

        def search(text: str) -> list[str]:
            chunks = storage.similarity_search(
                query_text=text, top_k=20, similarity_threshold=similarity_threshold
            )
            return [
                metadata["aclarai_id"]
                for metadata, _ in chunks
                if metadata.get("aclarai_id")
            ]

        return tier2.neighborhoods(
            seed_claims,
            search=search,
            resolve=self._get_claims_and_sentences_for_blocks,
            max_groups=max_groups,
            min_group_size=min_group_size,
        )

    def _get_claims_and_sentences_for_blocks(
        self, block_ids: list[str]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        assert self.neo4j_manager is not None, "Neo4j manager is not initialized"
        try:
            from aclarai_neo4j.legacy import queries

            params = {"block_ids": block_ids}
            claims = [
                {**{key: row[key] for key in _CLAIM_FIELDS}, "node_type": "claim"}
                for row in queries.claims_for_blocks(self.neo4j_manager, params)
            ]
            sentence_fields = (*_COMMON_FIELDS, "ambiguous", "verifiable")
            sentences = [
                {**{key: row[key] for key in sentence_fields}, "node_type": "sentence"}
                for row in queries.sentences_for_blocks(self.neo4j_manager, params)
            ]
            return claims, sentences
        except Exception:
            logger.error("Failed to retrieve claims and sentences for blocks")
            return [], []

    _create_summary_prompt = staticmethod(tier2.summary_prompt)

    def generate_summary(self, summary_input: SummaryInput) -> SummaryResult:
        start = time.monotonic()

        def complete(prompt: str) -> str:
            text = self._retry_with_backoff(self.llm.complete, prompt).text
            if not isinstance(text, str):
                raise ValueError("missing summary text")
            return text

        try:
            text = tier2.summarize(
                summary_input, complete, prompt=self._create_summary_prompt
            )
            block = SummaryBlock(
                summary_text=text,
                aclarai_id=generate_summary_id(),
                source_block_ids=summary_input.source_block_ids,
                linked_concepts=self._get_linked_concepts_for_summary(summary_input),
            )
            return SummaryResult(
                summary_blocks=[block],
                source_file_context=summary_input.group_context,
                processing_time=time.monotonic() - start,
                model_used=getattr(self.llm, "model", "unknown"),
            )
        except Exception as exc:
            logger.error("Failed to generate Tier 2 summary")
            return SummaryResult(
                error=str(exc), processing_time=time.monotonic() - start
            )

    def _get_linked_concepts_for_summary(
        self, summary_input: SummaryInput
    ) -> list[str]:
        if not summary_input.claims or self.claim_concept_manager is None:
            return []
        try:
            ids = [
                cid
                for claim in summary_input.claims
                if isinstance(cid := claim.get("id"), str)
            ]
            if not ids:
                return []
            return tier2.linked_concepts(
                self.claim_concept_manager.get_concepts_for_claims(ids)
            )
        except Exception:
            logger.warning("Failed to retrieve linked concepts for summary")
            return []

    def write_summary_file(
        self,
        summary_result: SummaryResult,
        output_path: str | Path,
        title: str | None = None,
    ) -> bool:
        if not summary_result.is_successful:
            return False
        try:
            write_file_atomically(
                Path(output_path), summary_result.to_markdown(title=title)
            )
            return True
        except Exception:
            logger.error("Failed to write Tier 2 summary file")
            return False

    def process_and_generate_summaries(
        self,
        output_dir: str | Path | None = None,
        file_prefix: str = "tier2_summary",
    ) -> list[Path]:
        if not self._is_enabled():
            return []
        if output_dir is None:
            output_dir = Path(self.config.paths.vault) / self.config.paths.tier2
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        written = []
        try:
            groups = self.retrieve_grouped_content()
        except Exception:
            logger.error("Failed to retrieve Tier 2 groups")
            return []
        for index, group in enumerate(groups, 1):
            try:
                result = self.generate_summary(group)
                path = directory / f"{file_prefix}_{index:03d}.md"
                if result.is_successful and self.write_summary_file(
                    result, path, f"Tier 2 Summary {index}"
                ):
                    written.append(path)
            except Exception:
                logger.error("Failed to process Tier 2 group %d", index)
        return written
