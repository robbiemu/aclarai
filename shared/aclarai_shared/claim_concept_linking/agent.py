"""
LLM agent for claim-concept relationship classification.
This module implements the ClaimConceptLinkerAgent that uses an LLM to classify
the relationship between claims and concepts, following the prompt structure
defined in docs/arch/on-linking_claims_to_concepts.md.
"""

import logging
from typing import Optional

from aclarai_reasoning.concept_linking import (
    classification_prompt,
    parse_classification,
)
from llama_index.llms.openai import OpenAI

from ..config import aclaraiConfig, load_config
from .models import (
    AgentClassificationResult,
    ClaimConceptPair,
)

logger = logging.getLogger(__name__)


class ClaimConceptLinkerAgent:
    """
    LLM agent for classifying relationships between claims and concepts.
    This agent analyzes claim-concept pairs and classifies their relationship
    as SUPPORTS_CONCEPT, MENTIONS_CONCEPT, or CONTRADICTS_CONCEPT.
    """

    def __init__(self, config: Optional[aclaraiConfig] = None):
        """
        Initialize the claim-concept linker agent.
        Args:
            config: aclarai configuration (loads default if None)
        """
        self.config = config or load_config()
        # Get LLM configuration
        llm_config = self.config.llm
        # Initialize LLM
        if llm_config.provider == "openai":
            self.llm = OpenAI(
                model=llm_config.model,
                api_key=llm_config.api_key,
                temperature=0.1,  # Low temperature for consistent classification
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {llm_config.provider}")
        # Store model name for metadata
        self.model_name = llm_config.model
        logger.info(
            f"Initialized ClaimConceptLinkerAgent with model: {self.model_name}",
            extra={
                "service": "aclarai",
                "filename.function_name": "claim_concept_linking.ClaimConceptLinkerAgent.__init__",
                "model": self.model_name,
            },
        )

    def classify_relationship(
        self, pair: ClaimConceptPair
    ) -> Optional[AgentClassificationResult]:
        """Call the configured model and adapt the result to the graph model."""
        try:
            response = self.llm.complete(self._build_classification_prompt(pair))
            return self._parse_agent_response(response.text)
        except Exception:
            logger.error("Failed to classify claim-concept relationship")
            return None

    def _build_classification_prompt(self, pair: ClaimConceptPair) -> str:
        return classification_prompt(
            pair.claim_text,
            pair.concept_text,
            source_sentence=pair.source_sentence,
            summary_block=pair.summary_block,
        )

    def _parse_agent_response(
        self, response_text: str
    ) -> Optional[AgentClassificationResult]:
        result = parse_classification(response_text)
        return AgentClassificationResult(**result) if result is not None else None
