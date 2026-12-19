"""Compatibility API for claim coverage evaluation."""

import logging

from aclarai_shared.config import aclaraiConfig
from aclarai_shared.tools.factory import ToolFactory
from aclarai_shared.utils.prompt_loader import load_prompt_template
from llama_index.core.agent.workflow import CodeActAgent
from llama_index.core.llms import LLM

from ._evaluation import ClaimEvaluator
from ._evaluation import DummyCodeExecutor as DummyCodeExecutor

logger = logging.getLogger(__name__)


class CoverageAgent(ClaimEvaluator):
    kind = "coverage"

    def __init__(
        self,
        llm: LLM,
        tool_factory: ToolFactory,
        config: aclaraiConfig,
        *,
        enable_workflow: bool = False,
    ):
        super().__init__(
            llm, tool_factory, config, CodeActAgent, enable_workflow=enable_workflow
        )

    def evaluate_coverage(
        self, claim_id: str, claim_text: str, source_id: str, source_text: str
    ) -> tuple[float | None, list[dict[str, str]] | None, str]:
        """Return the legacy coverage result and processing status."""
        result = self._evaluate(
            claim_id, claim_text, source_id, source_text, load_prompt_template, logger
        )
        return result.score, result.omitted_elements, result.status
