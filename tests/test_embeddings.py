"""Unit tests for the Sentence Transformers embedding wrapper."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from embeddings import EmbeddingError, EmbeddingService


def test_embed_documents_returns_vectors() -> None:
    service = EmbeddingService(model_name="mock-model")
    fake_model = MagicMock()
    fake_model.encode.return_value = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    service._model = fake_model

    vectors = service.embed_documents(["first chunk", "second chunk"])

    assert len(vectors) == 2
    assert len(vectors[0]) == 3
    fake_model.encode.assert_called_once()


def test_embed_documents_rejects_empty_chunk() -> None:
    service = EmbeddingService(model_name="mock-model")
    with pytest.raises(EmbeddingError):
        service.embed_documents(["valid text", "   "])


def test_embed_query_returns_single_vector() -> None:
    service = EmbeddingService(model_name="mock-model")
    fake_model = MagicMock()
    fake_model.encode.return_value = np.array([0.5, 0.5, 0.5])
    service._model = fake_model

    vector = service.embed_query("What is RAG?")

    assert vector == [0.5, 0.5, 0.5]
    fake_model.encode.assert_called_once()


def test_embed_query_rejects_blank_input() -> None:
    service = EmbeddingService(model_name="mock-model")
    with pytest.raises(EmbeddingError):
        service.embed_query("   ")
