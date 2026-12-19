"""Compatibility API for claim decontextualization evaluation."""

import logging

from aclarai_shared.config import aclaraiConfig
from aclarai_shared.tools.factory import ToolFactory
from aclarai_shared.utils.prompt_loader import load_prompt_template
from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.llms import LLM

from ._evaluation import ClaimEvaluator

logger = logging.getLogger(__name__)


class DecontextualizationAgent(ClaimEvaluator):
    kind = "decontextualization"

    def __init__(
        self,
        llm: LLM,
        tool_factory: ToolFactory,
        config: aclaraiConfig,
        *,
        enable_workflow: bool = False,
    ):
        super().__init__(
            llm, tool_factory, config, ReActAgent, enable_workflow=enable_workflow
        )

    def evaluate_claim_decontextualization(
        self, claim_id: str, claim_text: str, source_id: str, source_text: str
    ) -> tuple[float | None, str]:
        """Return the legacy decontextualization result and processing status."""
        result = self._evaluate(
            claim_id, claim_text, source_id, source_text, load_prompt_template, logger
        )
        return result.score, result.status
