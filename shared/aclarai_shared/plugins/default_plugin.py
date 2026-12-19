"""Legacy imports and opt-in wiring to the application's configured model."""

from aclarai_import.plugins.default_plugin import (
    LLM,
    ConversationExtractorAgent,
    DefaultPlugin,
)

from ..config import aclaraiConfig

__all__ = [
    "ConversationExtractorAgent",
    "DefaultPlugin",
    "LLM",
    "configured_default_plugin",
]


def _build_prompt(text: str) -> str:
    from ..utils.prompt_installer import ensure_prompt_exists
    from ..utils.prompt_loader import load_prompt_template

    ensure_prompt_exists("conversation_extraction")
    return load_prompt_template("conversation_extraction", input_text=text)


def configured_default_plugin(config: aclaraiConfig) -> DefaultPlugin:
    """Explicitly enable the legacy external fallback for permitted raw input."""
    model = config.model.fallback_plugin
    if not config.openai_api_key or not isinstance(model, str) or not model.strip():
        raise ValueError(
            "Model fallback requires a configured key and model.fallback_plugin"
        )
    try:
        from llama_index.llms.openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Model fallback requires llama-index-llms-openai") from exc
    return DefaultPlugin(
        OpenAI(api_key=config.openai_api_key, model=model), prompt_builder=_build_prompt
    )
