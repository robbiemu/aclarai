"""Exercise the actual YAML and host override loader with synthetic completions."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from aclarai_core.agents.coverage_agent import CoverageAgent
from aclarai_core.agents.decontextualization_agent import DecontextualizationAgent
from aclarai_core.agents.entailment_agent import EntailmentAgent
from aclarai_shared.utils import prompt_loader
from llama_index.core.base.response.schema import Response

evaluations = pytest.mark.parametrize(
    "agent_type, method, reply, expected",
    [
        (
            CoverageAgent,
            "evaluate_coverage",
            '{"coverage_score":0.85}',
            (0.85, [], "success"),
        ),
        (EntailmentAgent, "evaluate_entailment", "0.75", (0.75, "success")),
        (
            DecontextualizationAgent,
            "evaluate_claim_decontextualization",
            "0.5",
            (0.5, "success"),
        ),
    ],
)


@evaluations
def test_packaged_evaluation_prompt(
    tmp_path, monkeypatch, agent_type, method, reply, expected
):
    loader = prompt_loader.PromptLoader(user_prompts_dir=tmp_path)
    monkeypatch.setattr(prompt_loader, "_default_loader", loader)
    agent = object.__new__(agent_type)
    agent.max_retries = 1
    agent.agent = Mock()
    agent.agent.run.return_value = Response(response=reply)
    agent.agent.chat.return_value = SimpleNamespace(response=reply)
    assert getattr(agent, method)("c", "Red light", "src", "Source {text}") == expected
    if agent_type is DecontextualizationAgent:
        prompt = agent.agent.run.call_args.kwargs["input"]
    else:
        prompt = agent.agent.chat.call_args.args[0]
        assert agent.agent.update_prompts.call_args.args[0][
            "agent_worker:system_prompt"
        ]
    assert "Red light" in prompt and "Source {text}" in prompt


@evaluations
def test_current_workflow_is_explicit_and_sync_only(
    tmp_path, monkeypatch, agent_type, method, reply, expected
):
    import asyncio

    from llama_index.core.llms import ChatMessage, ChatResponse, MockLLM

    calls = []

    class LocalLLM(MockLLM):
        async def astream_chat(self, messages, **kwargs):
            calls.append(messages)

            async def stream():
                yield ChatResponse(
                    message=ChatMessage(role="assistant", content=reply),
                    delta=reply,
                )

            return stream()

    monkeypatch.setattr(
        prompt_loader,
        "_default_loader",
        prompt_loader.PromptLoader(user_prompts_dir=tmp_path),
    )
    config = SimpleNamespace(processing=SimpleNamespace(retries={"max_attempts": 1}))
    factory = Mock()
    factory.get_tools_for_agent.return_value = []
    args = (LocalLLM(), factory, config)
    data = ("c", "Red light", "src", "Synthetic source")
    assert getattr(agent_type(*args), method)(*data)[0] is None
    agent = agent_type(*args, enable_workflow=True)
    evaluate = getattr(agent, method)

    async def from_loop():
        return evaluate(*data)

    assert "event loop" in asyncio.run(from_loop())[-1]
    assert not calls
    assert evaluate(*data) == expected
    assert len(calls) == 1
    assert "Synthetic source" in calls[0][-1].content
    if agent_type is not DecontextualizationAgent:
        assert "You are an expert" in calls[0][0].content


def test_execution_callback_never_executes_or_logs_model_code(caplog):
    from aclarai_core.agents.coverage_agent import DummyCodeExecutor
    from aclarai_core.agents.entailment_agent import DummyCodeExecutor as OtherExecutor

    assert DummyCodeExecutor is OtherExecutor
    marker = "SYNTHETIC_UNTRUSTED_INPUT"
    result = DummyCodeExecutor().execute_code(
        code_string=f"raise ValueError('{marker}')"
    )
    assert result == ("Code execution not supported by this agent.", {})
    assert marker not in caplog.text
