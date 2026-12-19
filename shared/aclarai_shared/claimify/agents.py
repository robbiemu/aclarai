"""Bind the service's original JSON defaults and dataclasses to Claimify."""

import json
from types import SimpleNamespace

from aclarai_claimify import agents

from . import data_models

LLMInterface = agents.LLMInterface


class BaseClaimifyAgent(agents.BaseClaimifyAgent):
    models = data_models


class SelectionAgent(agents.SelectionAgent, BaseClaimifyAgent):
    @staticmethod
    def _parse_selection(
        response: str, _target: data_models.SentenceChunk
    ) -> SimpleNamespace:
        row = json.loads(response)
        return SimpleNamespace(
            selected=row.get("selected", False),
            confidence=row.get("confidence", 0.0),
            reasoning=row.get("reasoning", "No reasoning provided"),
        )


class DisambiguationAgent(agents.DisambiguationAgent, BaseClaimifyAgent):
    @staticmethod
    def _parse_disambiguation(
        response: str, sentence: data_models.SentenceChunk
    ) -> SimpleNamespace:
        row = json.loads(response)
        return SimpleNamespace(
            disambiguated_text=row.get("disambiguated_text", sentence.text),
            changes_made=row.get("changes_made", []),
            confidence=row.get("confidence", 0.8),
        )


class DecompositionAgent(agents.DecompositionAgent, BaseClaimifyAgent):
    @staticmethod
    def _parse_decomposition(response: str, _target: str) -> SimpleNamespace:
        candidates = [
            SimpleNamespace(
                text=row.get("text", ""),
                is_atomic=row.get("is_atomic", False),
                is_self_contained=row.get("is_self_contained", False),
                is_verifiable=row.get("is_verifiable", False),
                passes_criteria=row.get("passes_criteria", False),
                confidence=row.get("confidence"),
                reasoning=row.get("reasoning", "No reasoning provided"),
            )
            for row in json.loads(response).get("claim_candidates", [])
        ]
        return SimpleNamespace(claim_candidates=candidates)
