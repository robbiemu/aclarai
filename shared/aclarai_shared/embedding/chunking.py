"""Connect the legacy Tier 1 reader to the configured LlamaIndex splitter."""

import logging
from typing import Optional, cast

from aclarai_obsidian.legacy_blocks import parse_tier1_utterances
from aclarai_reasoning.chunking import (
    ChunkMetadata,
    count_tokens,
    merge_prefixes,
    numbered_chunks,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document, TextNode

from ..config import aclaraiConfig

logger = logging.getLogger(__name__)


class UtteranceChunker:
    def __init__(self, config: Optional[aclaraiConfig] = None):
        if config is None:
            from ..config import load_config

            config = load_config(validate=False)
        self.config = config
        self.splitter = SentenceSplitter(
            chunk_size=config.embedding.chunk_size,
            chunk_overlap=config.embedding.chunk_overlap,
            separator=" ",
            paragraph_separator="\n\n",
            secondary_chunking_regex="[^,.;。]+[,.;。]?",
            tokenizer=None,
        )

    _parse_tier1_blocks = staticmethod(parse_tier1_utterances)
    _count_tokens = staticmethod(count_tokens)

    def chunk_tier1_blocks(self, tier1_content: str) -> list[ChunkMetadata]:
        return [
            chunk
            for block in self._parse_tier1_blocks(tier1_content)
            for chunk in self.chunk_utterance_block(block["text"], block["aclarai_id"])
        ]

    def chunk_utterance_block(
        self, text: str, aclarai_block_id: str
    ) -> list[ChunkMetadata]:
        if not text or not text.strip():
            return []
        document = Document(text=text, metadata={"source_block_id": aclarai_block_id})
        nodes = self.splitter.get_nodes_from_documents([document])
        chunks = self._apply_postprocessing_rules(cast(list[TextNode], nodes))
        return numbered_chunks(
            aclarai_block_id, text, (node.get_content() for node in chunks)
        )

    def _apply_postprocessing_rules(
        self, base_chunks: list[TextNode]
    ) -> list[TextNode]:
        settings = self.config.embedding
        return merge_prefixes(
            base_chunks,
            text=lambda node: node.text,
            merge=lambda node, text: TextNode(text=text, metadata=node.metadata),
            merge_colon_endings=settings.merge_colon_endings,
            merge_short_prefixes=settings.merge_short_prefixes,
            min_chunk_tokens=settings.min_chunk_tokens,
        )
