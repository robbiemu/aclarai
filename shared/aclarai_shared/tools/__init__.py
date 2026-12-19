"""Shared tools. Load optional service providers only when requested."""

from typing import TYPE_CHECKING

from .base import AclaraiBaseTool
from .factory import ToolFactory
from .implementations.vector_search_tool import VectorSearchTool
from .implementations.web_search.base import WebSearchTool

if TYPE_CHECKING:
    from .implementations.neo4j_tool import Neo4jQueryTool
    from .implementations.web_search.provider import register_provider
    from .vector_store_manager import aclaraiVectorStoreManager

__all__ = [
    "ToolFactory",
    "AclaraiBaseTool",
    "Neo4jQueryTool",
    "VectorSearchTool",
    "WebSearchTool",
    "register_provider",
    "aclaraiVectorStoreManager",
]


def __getattr__(name: str):
    # Preserve historical package-level imports for configured legacy agents.
    if name == "Neo4jQueryTool":
        from .implementations.neo4j_tool import Neo4jQueryTool

        return Neo4jQueryTool
    if name == "aclaraiVectorStoreManager":
        from .vector_store_manager import aclaraiVectorStoreManager

        return aclaraiVectorStoreManager
    if name == "register_provider":
        from .implementations.web_search.provider import register_provider

        return register_provider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
