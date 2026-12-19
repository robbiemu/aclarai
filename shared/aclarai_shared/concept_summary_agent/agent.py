"""Legacy concept job, adapting retrieval and model clients to summary components."""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aclarai_obsidian import summary_pages
from aclarai_reasoning.summaries import concepts

from .._summary_support import graph_manager as Neo4jGraphManager
from .._summary_support import openai_client as OpenAI
from .._summary_support import (
    page_model,
    run_pages,
    tool_settings,
)
from .._summary_support import tool_factory as ToolFactory
from .._summary_support import vector_manager as aclaraiVectorStoreManager
from ..config import ConceptSummariesConfig, aclaraiConfig
from ..import_system import write_file_atomically
from .sub_agents.retrieval_agents import create_retrieval_agent

if TYPE_CHECKING:
    from llama_index.core.agent.workflow import FunctionAgent

    from ..graph.neo4j_manager import Neo4jGraphManager as GraphManager
    from ..tools.vector_store_manager import aclaraiVectorStoreManager as VectorManager

logger = logging.getLogger(__name__)


class ConceptSummaryAgent:
    """Run legacy retrieval, generate one concept page and write it atomically."""

    def __init__(
        self,
        config: aclaraiConfig | None = None,
        neo4j_manager: GraphManager | None = None,
        vector_store_manager: VectorManager | None = None,
    ):
        if config is None:
            from ..config import load_config

            config = load_config(validate=False)
        self.config = config
        self.neo4j_manager = neo4j_manager or Neo4jGraphManager(config)
        self.llm, self.model_name = page_model(config, config.llm.model, OpenAI)
        self.vector_store_manager = vector_store_manager
        self.claim_retrieval_agent: FunctionAgent | None = None
        self.related_concepts_agent: FunctionAgent | None = None
        if self.llm:
            self._init_retrieval()

        settings = getattr(config, "concept_summaries", {})
        if isinstance(settings, ConceptSummariesConfig):
            settings = asdict(settings)
        if not isinstance(settings, dict):
            settings = {}
        self.max_examples = settings.get("max_examples", 5)
        self.skip_if_no_claims = settings.get("skip_if_no_claims", True)
        self.include_see_also = settings.get("include_see_also", True)
        self.concepts_dir = Path(config.paths.vault) / (
            config.paths.tier3 or "concepts"
        )

    def _init_retrieval(self) -> None:
        try:
            from llama_index.core.tools import BaseTool

            if self.vector_store_manager is None:
                self.vector_store_manager = aclaraiVectorStoreManager(self.config)
            llm = self.llm
            if not self.vector_store_manager or not llm:
                return
            factory = ToolFactory(
                tool_settings(self.config),
                self.vector_store_manager,
                self.neo4j_manager,
            )

            def retrieval(role: str, instructions: str) -> FunctionAgent | None:
                tools = factory.get_tools_for_agent(role)
                return create_retrieval_agent(
                    tools=[tool for tool in tools if isinstance(tool, BaseTool)],
                    llm=llm,
                    system_prompt=instructions,
                )

            self.claim_retrieval_agent = retrieval(
                "claim_retrieval", concepts.CLAIM_INSTRUCTIONS
            )
            self.related_concepts_agent = retrieval(
                "related_concepts", concepts.RELATED_INSTRUCTIONS
            )
        except Exception:
            logger.warning("Could not initialize concept retrieval agents")

    def get_canonical_concepts(self) -> list[dict[str, Any]]:
        try:
            from aclarai_neo4j.legacy import queries

            fields = ("id", "text", "aclarai_id", "version", "timestamp")
            return [
                {key: record[key] for key in fields}
                for record in queries.get_canonical_concepts(self.neo4j_manager)
            ]
        except Exception:
            logger.error("Failed to retrieve canonical concepts")
            return []

    generate_concept_slug = staticmethod(summary_pages.concept_slug)
    generate_concept_filename = staticmethod(summary_pages.concept_filename)
    _parse_agent_response = staticmethod(concepts.parse_response)

    def _identity(self, concept: dict[str, Any]) -> tuple[str, int]:
        identity = (
            concept.get("aclarai_id")
            or f"concept_{self.generate_concept_slug(concept['text'])}"
        )
        version = concept.get("version")
        return identity, 1 if version is None else version

    def generate_concept_content(
        self, concept: dict[str, Any], context: dict[str, Any]
    ) -> str:
        if self.llm:
            try:
                if content := self._generate_llm_content(concept, context):
                    return content
            except Exception:
                logger.warning("Concept generation failed, using template")
        return self._generate_template_content(concept, context)

    def _generate_llm_content(
        self, concept: dict[str, Any], context: dict[str, Any]
    ) -> str | None:
        llm = self.llm
        if llm is None:
            return None
        try:
            identity, version = self._identity(concept)
            content = concepts.generate_concept(
                concept["text"],
                context,
                concept_id=identity,
                version=version,
                complete=lambda prompt: llm.complete(prompt).text,
            )
            return summary_pages.finish_concept_page(content, identity, version)
        except Exception:
            logger.warning("Could not generate concept content, using template")
            return None

    def _generate_template_content(
        self, concept: dict[str, Any], context: dict[str, Any]
    ) -> str:
        identity, version = self._identity(concept)
        sections = concepts.concept_sections(
            concept["text"],
            context,
            max_examples=self.max_examples,
            include_see_also=self.include_see_also,
        )
        return summary_pages.concept_page(
            concept["text"],
            identity,
            version,
            sections.definition,
            sections.examples,
            sections.related_concepts,
        )

    def should_skip_concept(
        self, concept: dict[str, Any], context: dict[str, Any]
    ) -> bool:
        skip = concepts.should_skip(context, skip_if_no_claims=self.skip_if_no_claims)
        if skip:
            logger.debug(
                "Skipping concept without claims",
                extra={"concept_id": concept.get("id")},
            )
        return skip

    def _run_agent_sync(self, agent, message: str) -> str | None:
        """Run in a worker when the calling thread already has an event loop."""
        try:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return self._run_agent_in_new_loop(agent, message)
            with ThreadPoolExecutor(max_workers=1) as executor:
                return executor.submit(
                    self._run_agent_in_new_loop, agent, message
                ).result()
        except Exception:
            logger.error("Failed to run the retrieval agent synchronously")
            return None

    def _run_agent_in_new_loop(self, agent, message: str) -> str | None:
        return asyncio.run(self._run_agent_async(agent, message))

    async def _run_agent_async(self, agent, message: str) -> str | None:
        try:
            result = await agent.run(user_msg=message)
            if result and hasattr(result, "response"):
                return str(getattr(result.response, "content", result.response))
        except Exception:
            logger.error("Retrieval agent failed")
        return None

    def generate_concept_page(self, concept: dict[str, Any]) -> bool:
        try:
            if "id" not in concept:
                return False
            text = concept["text"]
            claim_query, related_query = concepts.retrieval_questions(text)
            context = {}
            for key, agent, question in (
                ("claims", self.claim_retrieval_agent, claim_query),
                ("related_concepts", self.related_concepts_agent, related_query),
            ):
                response = self._run_agent_sync(agent, question) if agent else None
                context[key] = self._parse_agent_response(response)
            if self.should_skip_concept(concept, context):
                return False
            content = self.generate_concept_content(concept, context)
            path = self.concepts_dir / self.generate_concept_filename(text)
            self.concepts_dir.mkdir(parents=True, exist_ok=True)
            write_file_atomically(path, content)
            return True
        except Exception:
            logger.error("Failed to generate concept page")
            return False

    def run_agent(self) -> dict[str, Any]:
        def jobs():
            for concept in self.get_canonical_concepts() or ():
                yield (
                    f"'{concept.get('text', 'unknown')}'",
                    partial(self.generate_concept_page, concept),
                )

        return run_pages(jobs(), source="concept", page="concept")
