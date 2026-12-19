"""Host bindings for the claim evaluation protocol."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from enum import StrEnum
from typing import Any

from aclarai_reasoning.evaluation import Evaluation, EvaluationKind, evaluate_claim
from llama_index.core.agent.workflow import AgentOutput, BaseWorkflowAgent
from llama_index.core.prompts import PromptTemplate
from llama_index.core.tools import BaseTool
from tenacity import Retrying, stop_after_attempt, wait_exponential


class WorkflowSkipped(StrEnum):
    """Legacy status strings for evaluations that could not start."""

    DISABLED = "Workflow evaluation requires enable_workflow=True"
    RUNNING_LOOP = "Cannot run synchronous evaluation inside an event loop"


class DummyCodeExecutor:
    """Code supplied by a model is data and must never be executed."""

    def execute_code(self, code_string: str) -> tuple[str, dict]:
        del code_string
        return "Code execution not supported by this agent.", {}


class ClaimEvaluator:
    """Adapt injected LlamaIndex agents and preserve the synchronous host API."""

    kind: EvaluationKind

    def __init__(
        self,
        llm,
        tool_factory,
        config,
        agent_type,
        *,
        enable_workflow: bool,
    ):
        self.llm = llm
        self.config = config
        self.max_retries = config.processing.retries.get("max_attempts", 3)
        self.enable_workflow = enable_workflow
        self.tools = list(tool_factory.get_tools_for_agent(f"{self.kind}_agent"))
        self.tool_names = ", ".join(
            tool.metadata.name
            for tool in self.tools
            if isinstance(tool, BaseTool) and tool.metadata.name is not None
        )
        options: dict[str, Any] = {}
        if self.kind != "decontextualization":
            options["code_execute_fn"] = DummyCodeExecutor().execute_code
        # Some CodeAct versions append an internal tool to the list they receive.
        self.agent = agent_type(llm=llm, tools=list(self.tools), **options)

    def _evaluate(
        self,
        claim_id: str,
        claim_text: str,
        source_id: str,
        source_text: str,
        load_prompt: Callable[..., Any],
        logger: logging.Logger,
    ) -> Evaluation:
        workflow = isinstance(self.agent, BaseWorkflowAgent)
        if workflow:
            if not self.enable_workflow:
                return Evaluation(None, WorkflowSkipped.DISABLED)
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                return Evaluation(None, WorkflowSkipped.RUNNING_LOOP)

        def complete(prompt: str, system: str | None) -> str:
            if self.kind != "decontextualization":
                if not system:
                    logger.warning(
                        "No system_prompt found in %s_evaluation.yaml", self.kind
                    )
                elif not workflow:
                    self.agent.update_prompts({"agent_worker:system_prompt": system})

            def attempt() -> str:
                if workflow:
                    text = asyncio.run(self._run_workflow(prompt, system))
                elif self.kind == "decontextualization":
                    text = self.agent.run(input=prompt).response
                else:
                    text = self.agent.chat(prompt).response
                if not isinstance(text, str):
                    raise ValueError("LLM did not return a string response.")
                return text

            return Retrying(
                stop=stop_after_attempt(self.max_retries),
                wait=wait_exponential(multiplier=1, min=4, max=10),
                reraise=True,
            )(attempt)

        result = evaluate_claim(
            self.kind,
            claim_id,
            claim_text,
            source_text,
            complete=complete,
            load_prompt=load_prompt,
            max_attempts=self.max_retries,
        )
        # Keep prompts, model responses and transport details out of these logs.
        logger.info(
            "Claim evaluation %s",
            "failed" if result.score is None else "succeeded",
            extra={
                "aclarai_id_claim": claim_id,
                "aclarai_id_source": source_id,
                "evaluation": self.kind,
                "score": result.score,
            },
        )
        return result

    async def _run_workflow(self, prompt: str, system: str | None) -> str | None:
        """Use current workflow APIs only when the caller explicitly opted in."""
        result: AgentOutput
        if not system:
            result = await self.agent.run(user_msg=prompt)
            return result.response.content
        original = self.agent.code_act_system_prompt
        try:
            self.agent.code_act_system_prompt = PromptTemplate(system)
            result = await self.agent.run(user_msg=prompt)
            return result.response.content
        finally:
            self.agent.code_act_system_prompt = original
