"""Legacy subject job, adapting clustering, retrieval and local publication."""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from aclarai_obsidian import summary_pages
from aclarai_reasoning.summaries import subjects

from .._summary_support import graph_manager as Neo4jGraphManager
from .._summary_support import openai_client as OpenAI
from .._summary_support import (
    page_model,
    run_pages,
    tool_settings,
)
from .._summary_support import tool_factory as ToolFactory
from .._summary_support import vector_manager as aclaraiVectorStoreManager
from ..config import aclaraiConfig
from ..import_system import write_file_atomically
from .sub_agents import CommonThreadsAgent, ConceptBlurbAgent, DefinitionWriterAgent

if TYPE_CHECKING:
    from ..graph.neo4j_manager import Neo4jGraphManager as GraphManager
    from ..tools.vector_store_manager import aclaraiVectorStoreManager as VectorManager

logger = logging.getLogger(__name__)


class ClusteringJob(Protocol):
    def get_cluster_assignments(self) -> dict[str, int] | None: ...


class SubjectSummaryAgent:
    """Turn the existing clustering job's assignments into legacy subject pages."""

    def __init__(
        self,
        config: aclaraiConfig | None = None,
        neo4j_manager: GraphManager | None = None,
        vector_store_manager: VectorManager | None = None,
        clustering_job: ClusteringJob | None = None,
    ):
        if config is None:
            from ..config import load_config

            config = load_config(validate=False)
        self.config = config
        self.neo4j_manager = neo4j_manager or Neo4jGraphManager(config)
        self.clustering_job = clustering_job
        self.vector_store_manager = vector_store_manager
        self.llm, self.model_name = page_model(
            config, config.subject_summaries.model, OpenAI
        )
        self.web_search_tool = None
        if config.subject_summaries.allow_web_search and self.llm:
            try:
                if self.vector_store_manager is None:
                    self.vector_store_manager = aclaraiVectorStoreManager(config)
                if self.vector_store_manager:
                    factory = ToolFactory(
                        tool_settings(config),
                        self.vector_store_manager,
                        self.neo4j_manager,
                    )
                    tools = factory.get_tools_for_agent("web_search")
                    if tools:
                        self.web_search_tool = tools[0]
            except Exception:
                logger.warning("Could not initialize web search tool")
        self.subjects_dir = Path(config.paths.vault) / (
            config.paths.tier3 or "concepts"
        )
        self.definition_writer_agent = (
            DefinitionWriterAgent(self.llm, config) if self.llm else None
        )
        self.concept_blurb_agent = (
            ConceptBlurbAgent(self.llm, config) if self.llm else None
        )
        self.common_threads_agent = (
            CommonThreadsAgent(self.llm, config) if self.llm else None
        )

    def get_cluster_assignments(self) -> dict[str, int] | None:
        if self.clustering_job is None:
            return None
        try:
            return self.clustering_job.get_cluster_assignments()
        except Exception:
            logger.error("Could not retrieve cluster assignments")
            return None

    def get_cluster_concepts(
        self, cluster_assignments: dict[str, int], cluster_id: int
    ) -> list[str]:
        return subjects.group_clusters(cluster_assignments).get(cluster_id, [])

    def _retrieve(self, names: list[str], *, claims: bool) -> list[dict[str, Any]]:
        if not names:
            return []
        try:
            from aclarai_neo4j.legacy import queries

            query = (
                queries.retrieve_shared_claims
                if claims
                else queries.retrieve_common_summaries
            )
            return [
                {key: row[key] for key in ("text", "aclarai_id", "related_concepts")}
                for row in query(self.neo4j_manager, {"concept_names": names})
            ]
        except Exception:
            logger.error("Failed to retrieve shared subject context")
            return []

    def retrieve_shared_claims(self, concept_names: list[str]) -> list[dict[str, Any]]:
        return self._retrieve(concept_names, claims=True)

    def retrieve_common_summaries(
        self, concept_names: list[str]
    ) -> list[dict[str, Any]]:
        return self._retrieve(concept_names, claims=False)

    def search_web_context(self, concepts: list[str]) -> str | None:
        if self.web_search_tool and concepts:
            try:
                if result := self.web_search_tool(" ".join(concepts[:3])):
                    return str(result)
            except Exception:
                logger.warning("Failed to retrieve optional web context")
        return None

    generate_subject_name = staticmethod(subjects.subject_name)
    generate_subject_slug = staticmethod(summary_pages.subject_slug)
    generate_subject_filename = staticmethod(summary_pages.subject_filename)
    _assemble_agentic_markdown = staticmethod(summary_pages.subject_page)

    def should_skip_cluster(self, concepts: list[str], context: dict[str, Any]) -> bool:
        settings = self.config.subject_summaries
        return subjects.should_skip(
            concepts,
            context,
            min_concepts=settings.min_concepts,
            max_concepts=settings.max_concepts,
            skip_if_incoherent=settings.skip_if_incoherent,
        )

    def generate_subject_content(
        self, subject_name: str, concepts: list[str], context: dict[str, Any]
    ) -> str:
        if (
            self.llm
            and self.definition_writer_agent
            and self.concept_blurb_agent
            and self.common_threads_agent
        ):
            try:
                if content := self._generate_agentic_content(
                    subject_name, concepts, context
                ):
                    return content
            except Exception:
                logger.warning("Subject generation failed, using template")
        return self._generate_template_content(subject_name, concepts, context)

    def _generate_agentic_content(
        self, subject_name: str, concepts: list[str], context: dict[str, Any]
    ) -> str | None:
        if (
            not self.definition_writer_agent
            or not self.concept_blurb_agent
            or not self.common_threads_agent
        ):
            return None
        try:
            sections = subjects.compose(
                subject_name,
                concepts,
                context,
                definition=self.definition_writer_agent.generate_definition,
                blurb=self.concept_blurb_agent.generate_blurb,
                threads=self.common_threads_agent.generate_common_threads,
            )
            return self._assemble_agentic_markdown(
                subject_name=subject_name,
                summary_paragraph=sections.definition,
                concepts=concepts,
                concept_blurbs=sections.blurbs,
                common_threads_section=sections.threads,
            )
        except Exception:
            logger.warning("Failed to compose subject sections")
            return None

    def _generate_template_content(
        self, subject_name: str, concepts: list[str], context: dict[str, Any]
    ) -> str:
        sections = subjects.template_sections(concepts, context)
        return summary_pages.subject_page(
            subject_name,
            sections.definition,
            concepts,
            sections.blurbs,
            sections.threads,
        )

    def generate_subject_page(self, cluster_id: int, concepts: list[str]) -> bool:
        try:
            name = self.generate_subject_name(concepts)
            context: dict[str, Any] = {
                "shared_claims": self.retrieve_shared_claims(concepts),
                "common_summaries": self.retrieve_common_summaries(concepts),
            }
            if self.config.subject_summaries.allow_web_search and (
                web := self.search_web_context(concepts)
            ):
                context["web_context"] = web
            if self.should_skip_cluster(concepts, context):
                return False
            content = self.generate_subject_content(name, concepts, context)
            path = self.subjects_dir / self.generate_subject_filename(name)
            self.subjects_dir.mkdir(parents=True, exist_ok=True)
            write_file_atomically(path, content)
            return True
        except Exception:
            logger.error("Failed to generate subject page for cluster %s", cluster_id)
            return False

    def run_agent(self) -> dict[str, Any]:
        def jobs():
            clusters = subjects.group_clusters(self.get_cluster_assignments() or {})
            for cluster, concepts in clusters.items():
                yield (
                    str(cluster),
                    partial(self.generate_subject_page, cluster, concepts),
                )

        return run_pages(jobs(), source="cluster", page="subject")
