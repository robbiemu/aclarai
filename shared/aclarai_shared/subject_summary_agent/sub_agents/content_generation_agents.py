"""Adapt the original section agents to the component's plain text interface."""

from __future__ import annotations

from typing import TYPE_CHECKING

from aclarai_reasoning.summaries.subjects import SubjectWriter

from aclarai_shared.utils.prompt_loader import load_prompt_template

if TYPE_CHECKING:
    from llama_index.core.llms import LLM

    from aclarai_shared.config import aclaraiConfig


class _LegacyWriter(SubjectWriter):
    def __init__(self, llm: LLM, config: aclaraiConfig) -> None:
        self.llm = llm
        self.config = config
        super().__init__(self._complete, render=load_prompt_template)

    def _complete(self, prompt: str) -> str:
        return self.llm.complete(prompt).text


class DefinitionWriterAgent(_LegacyWriter):
    """Legacy definition writer."""


class ConceptBlurbAgent(_LegacyWriter):
    """Legacy concept blurb writer."""


class CommonThreadsAgent(_LegacyWriter):
    """Legacy common threads writer."""
