"""Sentence Transformers embedding service for document chunks and queries."""

from __future__ import annotations

import logging
import math
from typing import Sequence

from sentence_transformers import SentenceTransformer

from config import config

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when loading the model or generating embeddings fails."""


class EmbeddingService:
    """Wraps a single SentenceTransformer model for consistent vector generation."""

    def __init__(self, model_name: str = config.embedding_model) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazily load the embedding model once per instance."""
        if self._model is None:
            try:
                logger.info("[Embeddings] Loading model: %s", self.model_name)
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    @staticmethod
    def _validate_vector(vector: list[float], index: int, expected_dim: int | None) -> int:
        """Ensure an embedding vector is non-empty, finite, and matches expected dimensionality."""
        if not vector:
            raise EmbeddingError(f"Received an empty embedding vector at index {index}.")

        for dim_idx, value in enumerate(vector):
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise EmbeddingError(
                    f"Non-finite embedding value at chunk index {index}, dim {dim_idx}."
                )

        dim = len(vector)
        if expected_dim is not None and dim != expected_dim:
            raise EmbeddingError(
                f"Inconsistent embedding dimensions at index {index}: "
                f"expected {expected_dim}, received {dim}."
            )
        return dim

    def embed_documents(
        self, texts: Sequence[str], batch_size: int = 32
    ) -> list[list[float]]:
        """Generate normalized vector embeddings for a batch of document chunks."""
        if not texts:
            return []

        cleaned: list[str] = []
        for idx, text in enumerate(texts):
            if text is None or not isinstance(text, str):
                raise EmbeddingError(
                    f"Invalid chunk at index {idx}: expected str, got {type(text).__name__}."
                )
            stripped = text.strip()
            if not stripped:
                raise EmbeddingError(
                    f"One or more document chunks are empty (index {idx})."
                )
            cleaned.append(stripped)

        logger.info("[Embeddings] Chunks sent for embedding: %d", len(cleaned))

        try:
            raw_vectors = self.model.encode(
                cleaned,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            vectors = raw_vectors.tolist()
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Failed to generate document embeddings: {exc}") from exc

        if len(vectors) != len(cleaned):
            raise EmbeddingError(
                f"Embedding response count did not match input batch size "
                f"(sent {len(cleaned)}, received {len(vectors)})."
            )

        expected_dim: int | None = None
        for idx, vec in enumerate(vectors):
            expected_dim = self._validate_vector(vec, idx, expected_dim)

        logger.info(
            "[Embeddings] Returned embeddings: %d | Embedding dimensions: %d",
            len(vectors),
            expected_dim or 0,
        )
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized vector embedding for a user search query."""
        if query is None or not isinstance(query, str) or not query.strip():
            raise EmbeddingError("Query text cannot be empty.")

        try:
            raw_vector = self.model.encode(
                query.strip(),
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            vector = raw_vector.tolist()
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Failed to generate query embedding: {exc}") from exc

        self._validate_vector(vector, index=0, expected_dim=None)
        return vector
