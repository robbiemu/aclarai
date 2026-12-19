"""Host configuration, device selection and Hugging Face model binding."""

import logging
from typing import Any, Dict, List, Optional, cast

from aclarai_reasoning import embeddings
from aclarai_reasoning.embeddings import EmbeddedChunk
from llama_index.core.embeddings import BaseEmbedding

from ..config import aclaraiConfig, load_config
from .chunking import ChunkMetadata

logger = logging.getLogger(__name__)


def HuggingFaceEmbedding(**options: Any) -> BaseEmbedding:
    """Defer the native ML stack until a legacy host requests a model."""
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding as provider

    return provider(**options)


class EmbeddingGenerator:
    """
    Generator for utterance chunk embeddings using configurable models.
    This class handles embedding generation following the architecture patterns
    from docs/arch/idea-sketch_how_to_use_a_BERT_model_with_llamaindex.md
    """

    def __init__(
        self, config: Optional[aclaraiConfig] = None, model_name: Optional[str] = None
    ):
        """
        Initialize the embedding generator.
        Args:
            config: aclarai configuration (loads default if None)
            model_name: Override model name (uses config default if None)
        """
        if config is None:
            config = load_config(validate=False)
        self.config = config
        self.model_name = model_name or config.embedding.utterance or ""
        # Initialize embedding model
        self.embedding_model = self._initialize_embedding_model()
        logger.info(
            f"Initialized EmbeddingGenerator with model: {self.model_name}, "
            f"device: {config.embedding.device}, "
            f"batch_size: {config.embedding.batch_size}"
        )

    def embed_chunks(self, chunks: List[ChunkMetadata]) -> List[EmbeddedChunk]:
        return embeddings.embed_chunks(
            chunks, model_name=self.model_name, embed_batch=self._embed_texts_batch
        )

    def embed_single_chunk(self, chunk: ChunkMetadata) -> Optional[EmbeddedChunk]:
        """
        Generate embedding for a single chunk.
        Args:
            chunk: ChunkMetadata object to embed
        Returns:
            EmbeddedChunk object with embedding, or None if no embedding is generated
        """
        embedded_chunks = self.embed_chunks([chunk])
        return embedded_chunks[0] if embedded_chunks else None

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for raw text.
        Args:
            text: Text to embed
        Returns:
            Embedding vector as list of floats
        """
        try:
            embedding = self.embedding_model.get_text_embedding(text)
            logger.debug(f"Generated embedding for text (dim: {len(embedding)})")
            return cast(List[float], embedding)
        except Exception as e:
            logger.error(f"Failed to embed text: {e}")
            raise

    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings produced by this model.
        Returns:
            Embedding dimension
        """
        # Test with a simple phrase to get dimension
        try:
            test_embedding = self.embed_text("test")
            return len(test_embedding)
        except Exception:
            # Fallback to configured dimension
            return self.config.embedding.embed_dim

    def _initialize_embedding_model(self) -> BaseEmbedding:
        """
        Initialize the embedding model based on configuration.
        Returns:
            Initialized embedding model
        """
        if not self.model_name:
            logger.error("No model name specified for embedding initialization")
            raise ValueError("Model name must be specified in configuration")
        try:
            # Determine device
            device = self._get_device()
            # Initialize HuggingFace embedding model
            embedding_model = HuggingFaceEmbedding(
                model_name=self.model_name,
                device=device,
                max_length=512,  # Standard max length for most sentence transformers
            )
            logger.info(
                f"Successfully initialized embedding model: {self.model_name} on {device}"
            )
            return embedding_model
        except Exception as e:
            logger.error(f"Failed to initialize embedding model {self.model_name}: {e}")
            raise

    def _get_device(self) -> str:
        """
        Determine the appropriate device for the embedding model.
        Returns:
            Device string ("cpu", "cuda", "mps")
        """
        device_config = self.config.embedding.device
        if device_config == "auto":
            # Auto-detect best available device
            try:
                import torch

                if torch.cuda.is_available():
                    device = "cuda"
                elif (
                    hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                ):
                    device = "mps"  # Apple Silicon
                else:
                    device = "cpu"
            except ImportError:
                device = "cpu"
        else:
            device = device_config
        logger.info(f"Using device: {device}")
        return device

    def _embed_texts_batch(self, texts: List[str]) -> List[List[float]]:
        return embeddings.embed_texts(
            texts, embed=self.embed_text, batch_size=self.config.embedding.batch_size
        )

    def validate_embeddings(
        self, embedded_chunks: List[EmbeddedChunk]
    ) -> Dict[str, Any]:
        return embeddings.validate_embeddings(
            embedded_chunks,
            model_name=self.model_name,
            expected_dim=self.config.embedding.embed_dim,
        )
