"""Unit tests for the RAG pipeline using mocked Gemini API calls."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from config import config
from rag_pipeline import RAGPipeline, RAGPipelineError
from vector_store import RetrievedChunk


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="doc1_p2_c0",
        text="The warranty period is 24 months from the purchase date.",
        filename="manual.pdf",
        page=2,
        chunk_index=0,
        score=0.92,
        document_id="doc1",
    )


def test_answer_question_returns_grounded_response_with_sources() -> None:
    embedder = MagicMock()
    embedder.embed_query.return_value = [0.1, 0.2, 0.3]

    store = MagicMock()
    store.count_chunks.return_value = 1
    store.similarity_search.return_value = [_sample_chunk()]

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "The warranty lasts 24 months (manual.pdf, p. 2)."
    mock_client.models.generate_content.return_value = mock_response

    pipeline = RAGPipeline(
        embedding_service=embedder,
        vector_store=store,
        api_key="test-key",
    )
    pipeline._client = mock_client

    result = pipeline.answer_question("How long is the warranty?", top_k=4)

    assert "24 months" in result.answer
    assert result.not_found is False
    assert len(result.sources) == 1
    assert result.sources[0].filename == "manual.pdf"
    assert result.sources[0].page == 2


def test_answer_question_handles_unsupported_question() -> None:
    embedder = MagicMock()
    embedder.embed_query.return_value = [0.1, 0.2, 0.3]

    store = MagicMock()
    store.count_chunks.return_value = 1
    store.similarity_search.return_value = [_sample_chunk()]

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = config.not_found_message
    mock_client.models.generate_content.return_value = mock_response

    pipeline = RAGPipeline(
        embedding_service=embedder,
        vector_store=store,
        api_key="test-key",
    )
    pipeline._client = mock_client

    result = pipeline.answer_question("What is the CEO's favorite color?")

    assert result.answer == config.not_found_message
    assert result.not_found is True


def test_answer_question_rejects_empty_store() -> None:
    embedder = MagicMock()
    store = MagicMock()
    store.count_chunks.return_value = 0

    pipeline = RAGPipeline(
        embedding_service=embedder,
        vector_store=store,
        api_key="test-key",
    )

    with pytest.raises(RAGPipelineError, match="No documents are indexed"):
        pipeline.answer_question("Summarize the report")


def test_answer_question_rejects_blank_question() -> None:
    embedder = MagicMock()
    store = MagicMock()

    pipeline = RAGPipeline(
        embedding_service=embedder,
        vector_store=store,
        api_key="test-key",
    )

    with pytest.raises(RAGPipelineError, match="Please enter a question"):
        pipeline.answer_question("   ")
