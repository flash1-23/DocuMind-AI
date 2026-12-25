"""End-to-end Retrieval-Augmented Generation (RAG) pipeline using Gemini."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from google import genai
from google.genai import types

from config import config
from embeddings import EmbeddingService
from utils.helpers import validate_question
from vector_store import ChromaVectorStore, RetrievedChunk

SYSTEM_INSTRUCTION = """You are DocuMind AI, a precise, evidence-based document question-answering assistant.

Follow these strict instructions:
1. Answer ONLY using the retrieved document context provided to you.
2. Do NOT invent facts, statistics, or external information not present in the context.
3. If the answer is not available in the uploaded documents, respond EXACTLY with:
"I couldn't find this information in the uploaded documents."
4. Never pretend unsupported information appears in a document.
5. Clearly distinguish between information explicitly stated in the documents and any uncertainty or partial coverage.
6. Cite source filenames and page numbers whenever available (e.g., report.pdf, p. 4)."""


class RAGPipelineError(Exception):
    """Raised when RAG retrieval or Gemini generation fails."""


@dataclass(frozen=True)
class RAGResponse:
    """Final grounded answer paired with supporting source chunks."""

    answer: str
    sources: list[RetrievedChunk]
    not_found: bool


class RAGPipeline:
    """Orchestrates query embedding, ChromaDB retrieval, and Gemini generation."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: ChromaVectorStore,
        api_key: str | None = None,
        model_name: str = config.gemini_model,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.model_name = model_name
        self._api_key = (api_key if api_key is not None else config.gemini_api_key).strip()
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        """Initialize the modern google-genai client lazily."""
        if not self._api_key or self._api_key == "your_gemini_api_key_here":
            raise RAGPipelineError(
                "Missing GEMINI_API_KEY. Please configure it in your .env file."
            )
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def build_prompt(
        self,
        question: str,
        contexts: Sequence[RetrievedChunk],
        chat_history: Sequence[dict[str, str]] | None = None,
    ) -> str:
        """Build a context-grounded prompt from retrieved chunks and recent history."""
        formatted_blocks: list[str] = []
        for idx, chunk in enumerate(contexts, start=1):
            page_label = f" | Page {chunk.page}" if chunk.page is not None else ""
            formatted_blocks.append(
                f"[Source {idx}: {chunk.filename}{page_label} | Chunk {chunk.chunk_index + 1} | Similarity {chunk.score:.3f}]\n"
                f"{chunk.text}"
            )

        context_section = "\n\n---\n\n".join(formatted_blocks)

        history_lines: list[str] = []
        if chat_history:
            for msg in list(chat_history)[-6:]:
                role = "User" if msg.get("role") == "user" else "Assistant"
                content = msg.get("content", "").strip()
                if content:
                    history_lines.append(f"{role}: {content}")

        parts: list[str] = []
        if history_lines:
            parts.append("Recent Conversation:\n" + "\n".join(history_lines))
        parts.append("Retrieved Document Context:\n" + context_section)
        parts.append("User Question:\n" + question.strip())
        parts.append(
            "Provide a clear, concise answer strictly based on the Retrieved Document Context above."
        )
        return "\n\n".join(parts)

    def retrieve(
        self,
        question: str,
        top_k: int = config.default_top_k,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the question and retrieve top-K chunks from ChromaDB."""
        query_vector = self.embedding_service.embed_query(question)
        return self.vector_store.similarity_search(
            query_embedding=query_vector,
            top_k=top_k,
            document_id=document_id,
        )

    def answer_question(
        self,
        question: str,
        top_k: int = config.default_top_k,
        chat_history: Sequence[dict[str, str]] | None = None,
        document_id: str | None = None,
    ) -> RAGResponse:
        """Run the full RAG workflow: validate, retrieve, prompt Gemini, and return citations."""
        is_valid, error_msg = validate_question(question)
        if not is_valid:
            raise RAGPipelineError(error_msg)

        if self.vector_store.count_chunks() == 0:
            raise RAGPipelineError(
                "No documents are indexed yet. Upload at least one PDF or TXT file first."
            )

        retrieved = self.retrieve(question, top_k=top_k, document_id=document_id)
        if not retrieved:
            return RAGResponse(
                answer=config.not_found_message,
                sources=[],
                not_found=True,
            )

        client = self._get_client()
        prompt = self.build_prompt(question, retrieved, chat_history=chat_history)

        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.2,
                ),
            )
            answer_text = (response.text or "").strip()
        except Exception as exc:
            raise RAGPipelineError(
                f"Gemini API request failed: {exc}"
            ) from exc

        if not answer_text:
            raise RAGPipelineError("Gemini returned an empty response. Please try again.")

        not_found = config.not_found_message.lower() in answer_text.lower()
        return RAGResponse(
            answer=answer_text,
            sources=retrieved,
            not_found=not_found,
        )
