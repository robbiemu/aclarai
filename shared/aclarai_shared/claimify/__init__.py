"""Legacy service bindings for the optional aclarai-claimify pipeline."""

from typing import Any

from .agents import DecompositionAgent, DisambiguationAgent, SelectionAgent
from .config_integration import (
    get_model_config_for_stage,
    load_claimify_config_from_file,
    load_claimify_config_from_yaml,
)
from .data_models import (
    ClaimifyConfig,
    ClaimifyContext,
    ClaimifyResult,
    DecompositionResult,
    DisambiguationResult,
    NodeType,
    SelectionResult,
    SentenceChunk,
)
from .pipeline import ClaimifyPipeline

__all__ = [
    "SentenceChunk",
    "ClaimifyContext",
    "SelectionResult",
    "DisambiguationResult",
    "DecompositionResult",
    "ClaimifyResult",
    "ClaimifyConfig",
    "NodeType",
    "ClaimifyPipeline",
    "SelectionAgent",
    "DisambiguationAgent",
    "DecompositionAgent",
    "load_claimify_config_from_yaml",
    "load_claimify_config_from_file",
    "get_model_config_for_stage",
    "ClaimifyGraphIntegration",
    "create_graph_manager_from_config",
]


def __getattr__(name: str) -> Any:
    if name in {"ClaimifyGraphIntegration", "create_graph_manager_from_config"}:
        from . import integration

        return getattr(integration, name)
    raise AttributeError(name)
