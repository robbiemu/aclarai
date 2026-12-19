"""Host-side capability selection and job accounting for legacy summary agents."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aclarai_neo4j.legacy.linking import ClaimConceptNeo4jManager
    from llama_index.llms.openai import OpenAI

    from .config import aclaraiConfig
    from .graph.neo4j_manager import Neo4jGraphManager
    from .tools.factory import ToolFactory
    from .tools.vector_store_manager import aclaraiVectorStoreManager

logger = logging.getLogger(__name__)


def openai_client(**kwargs: Any) -> OpenAI:
    from llama_index.llms.openai import OpenAI

    return OpenAI(**kwargs)


def graph_manager(config: aclaraiConfig) -> Neo4jGraphManager:
    from .graph.neo4j_manager import Neo4jGraphManager

    return Neo4jGraphManager(config)


def claim_links(config: aclaraiConfig) -> ClaimConceptNeo4jManager:
    from aclarai_neo4j.legacy.linking import ClaimConceptNeo4jManager

    return ClaimConceptNeo4jManager(config=config)


def vector_manager(config: aclaraiConfig) -> aclaraiVectorStoreManager:
    from .tools.vector_store_manager import aclaraiVectorStoreManager

    return aclaraiVectorStoreManager(config)


def tool_factory(
    config: dict, vectors: aclaraiVectorStoreManager, graph: Neo4jGraphManager
) -> ToolFactory:
    from .tools.factory import ToolFactory

    return ToolFactory(config, vectors, graph)


def tool_settings(config: aclaraiConfig) -> dict:
    """Use explicit tool mappings or the legacy Pydantic configuration API."""
    tools = getattr(config, "tools", None)
    if isinstance(tools, dict):
        return {"tools": tools}
    for method in ("model_dump", "dict"):
        dump = getattr(config, method, None)
        if callable(dump):
            result = dump()
            if isinstance(result, dict):
                return result
    return {}


def page_model(
    config: aclaraiConfig, model: str, client: Callable[..., OpenAI]
) -> tuple[OpenAI | None, str]:
    if config.llm.provider == "openai":
        try:
            return client(
                model=model, api_key=config.llm.api_key, temperature=0.3
            ), model
        except Exception:
            logger.warning("Could not initialize the summary model, using templates")
    return None, "template-fallback"


def run_pages(
    jobs: Iterable[tuple[str, Callable[[], bool]]],
    *,
    source: str,
    page: str,
) -> dict[str, Any]:
    """Keep the scheduler's counters and item-level error isolation."""
    processed = generated = skipped = 0
    errors = []
    try:
        for label, write in jobs:
            processed += 1
            try:
                if write():
                    generated += 1
                else:
                    skipped += 1
            except Exception as exc:
                errors.append(f"Error processing {source} {label}: {exc}")
                logger.error("Failed to process %s summary", source)
    except Exception as exc:
        return {
            "success": False,
            f"{source}s_processed": 0,
            f"{page}s_generated": 0,
            f"{page}s_skipped": 0,
            "errors": 1,
            "error_details": [str(exc)],
        }
    return {
        "success": True,
        f"{source}s_processed": processed,
        f"{page}s_generated": generated,
        f"{page}s_skipped": skipped,
        "errors": len(errors),
        "error_details": errors,
    }
