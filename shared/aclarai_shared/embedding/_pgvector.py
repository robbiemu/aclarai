"""Common legacy LlamaIndex and pgvector bindings, used only by configured stores."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aclarai_reasoning.embeddings import filter_hits
from sqlalchemy import text

if TYPE_CHECKING:
    from llama_index.vector_stores.postgres import PGVectorStore


def ensure_extension(engine) -> None:
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()


def create_store(
    factory: type[PGVectorStore], postgres, *, table_name: str, embed_dim: int
) -> PGVectorStore:
    return factory.from_params(
        database=postgres.database,
        host=postgres.host,
        password=postgres.password,
        port=str(postgres.port),
        user=postgres.user,
        table_name=table_name,
        embed_dim=embed_dim,
        hnsw_kwargs={"hnsw_m": 16, "hnsw_ef_construction": 64, "hnsw_ef_search": 40},
    )


def search(
    index,
    query_text: str,
    top_k: int,
    threshold: float | None,
    metadata: dict[str, Any] | None = None,
) -> list[tuple[dict[str, Any], float]]:
    engine = index.as_query_engine(similarity_top_k=top_k, response_mode="no_text")
    response = engine.query(query_text)
    hits = (
        (node.node.metadata, getattr(node, "score", 0.0))
        for node in getattr(response, "source_nodes", ())
    )
    return filter_hits(hits, threshold=threshold, metadata=metadata)
