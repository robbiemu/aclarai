"""Create a retrieval agent only when the legacy LlamaIndex tools are selected."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from llama_index.core.agent.workflow import FunctionAgent
    from llama_index.core.tools import BaseTool
    from llama_index.llms.openai import OpenAI

logger = logging.getLogger(__name__)


def create_retrieval_agent(
    tools: list[BaseTool | Callable[..., Any]],
    llm: OpenAI,
    system_prompt: str,
    verbose: bool = False,
) -> FunctionAgent | None:
    # A model without any retrieval capability could invent claims or links.
    if not tools:
        return None
    try:
        from llama_index.core.agent.workflow import FunctionAgent

        return FunctionAgent(
            tools=tools, llm=llm, system_prompt=system_prompt, verbose=verbose
        )
    except Exception:
        logger.error("Failed to create retrieval agent")
        return None
