"""Persistent ChromaDB vector store for document chunks and semantic search."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection

from config import config
from document_processor import DocumentChunk, ProcessedDocument

logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Raised when ChromaDB operations fail."""


@dataclass(frozen=True)
class RetrievedChunk:
    """Single chunk returned from semantic similarity search."""

    chunk_id: str
    text: str
    filename: str
    page: int | None
    chunk_index: int
    score: float
    document_id: str


@dataclass(frozen=True)
class IndexedDocumentSummary:
    """Summary of an indexed document stored in ChromaDB."""

    document_id: str
    filename: str
    file_type: str
    file_hash: str
    chunk_count: int
    uploaded_at: str


class ChromaVectorStore:
    """Manages persistent ChromaDB storage, deduplication, retrieval, and cleanup."""

    def __init__(
        self,
        persist_directory: str | Path = config.chroma_dir,
        collection_name: str = config.collection_name,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        try:
            self._client = chromadb.PersistentClient(path=str(self.persist_directory))
            # embedding_function=None ensures ChromaDB never invokes a conflicting
            # default embedder; embeddings are passed explicitly from EmbeddingService.
            self._collection: Collection = self._client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize ChromaDB: {exc}") from exc

    @staticmethod
    def _validate_insertion_payload(
        chunks: list[DocumentChunk],
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
        label: str,
    ) -> int:
        """Strictly verify alignment and vector dimensions before ChromaDB insertion."""
        if not (len(chunks) == len(embeddings) == len(ids) == len(metadatas) == len(texts)):
            logger.error(
                "[VectorStore] Count mismatch for '%s': chunks=%d, embeddings=%d, ids=%d, texts=%d, metadata=%d",
                label,
                len(chunks),
                len(embeddings),
                len(ids),
                len(texts),
                len(metadatas),
            )
            raise VectorStoreError(
                f"Insertion count mismatch for '{label}': "
                f"chunks={len(chunks)}, embeddings={len(embeddings)}, "
                f"ids={len(ids)}, texts={len(texts)}, metadata={len(metadatas)}."
            )

        if len(ids) != len(set(ids)):
            raise VectorStoreError(f"Duplicate chunk IDs detected before inserting '{label}'.")

        expected_dim: int | None = None
        for idx, vec in enumerate(embeddings):
            if not vec:
                raise VectorStoreError(f"Empty embedding vector at index {idx} for '{label}'.")
            if expected_dim is None:
                expected_dim = len(vec)
            elif len(vec) != expected_dim:
                raise VectorStoreError(
                    f"Embedding dimension mismatch for '{label}' at index {idx}: "
                    f"expected {expected_dim}, got {len(vec)}."
                )

        return expected_dim or 0

    def _insert_in_batches(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
        batch_size: int = 100,
    ) -> int:
        """Insert aligned records safely into ChromaDB in batches."""
        inserted = 0
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self._collection.add(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=texts[start:end],
                metadatas=metadatas[start:end],
            )
            inserted += len(ids[start:end])
        return inserted

    def document_exists(self, file_hash: str) -> bool:
        """Return True if a document with the same SHA-256 content hash is indexed."""
        try:
            existing = self._collection.get(
                where={"file_hash": file_hash},
                limit=1,
                include=["metadatas"],
            )
            return bool(existing.get("ids"))
        except Exception as exc:
            raise VectorStoreError(f"Failed to check duplicate document: {exc}") from exc

    def add_document(
        self,
        document: ProcessedDocument,
        embeddings: list[list[float]],
    ) -> int:
        """Insert document chunks and precomputed embeddings into ChromaDB."""
        if self.document_exists(document.file_hash):
            return 0

        ids = [chunk.chunk_id for chunk in document.chunks]
        texts = [chunk.text for chunk in document.chunks]
        metadatas = [dict(chunk.metadata) for chunk in document.chunks]

        dim = self._validate_insertion_payload(
            chunks=document.chunks,
            ids=ids,
            texts=texts,
            metadatas=metadatas,
            embeddings=embeddings,
            label=document.filename,
        )

        try:
            inserted = self._insert_in_batches(ids, texts, metadatas, embeddings)
            logger.info(
                "[VectorStore] Inserted '%s' | Records inserted: %d | Embedding dimensions: %d",
                document.filename,
                inserted,
                dim,
            )
            return inserted
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to store chunks for '{document.filename}': {exc}"
            ) from exc

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Low-level helper to insert chunk records with embeddings."""
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        texts = [c.text for c in chunks]
        metadatas = [dict(c.metadata) for c in chunks]

        dim = self._validate_insertion_payload(
            chunks=chunks,
            ids=ids,
            texts=texts,
            metadatas=metadatas,
            embeddings=embeddings,
            label="batch",
        )

        try:
            inserted = self._insert_in_batches(ids, texts, metadatas, embeddings)
            logger.info(
                "[VectorStore] Inserted batch | Records inserted: %d | Embedding dimensions: %d",
                inserted,
                dim,
            )
            return inserted
        except Exception as exc:
            raise VectorStoreError(f"Failed to add chunks to ChromaDB: {exc}") from exc

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = config.default_top_k,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Search ChromaDB for the top-K most semantically similar chunks."""
        total = self.count_chunks()
        if total == 0:
            return []

        n_results = max(1, min(int(top_k), total))
        where_filter = {"document_id": document_id} if document_id else None

        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Vector similarity search failed: {exc}") from exc

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids):
            meta = metas[idx] if idx < len(metas) and metas[idx] else {}
            distance = float(distances[idx]) if idx < len(distances) else 1.0
            # Cosine distance -> cosine similarity bounded to [0, 1]
            similarity = max(0.0, min(1.0, 1.0 - distance))
            raw_page = meta.get("page", -1)
            page_num = int(raw_page) if isinstance(raw_page, (int, float)) and raw_page > 0 else None

            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    text=str(docs[idx]) if idx < len(docs) else "",
                    filename=str(meta.get("filename", "Unknown")),
                    page=page_num,
                    chunk_index=int(meta.get("chunk_index", idx)),
                    score=round(similarity, 4),
                    document_id=str(meta.get("document_id", "")),
                )
            )

        return retrieved

    def list_documents(self) -> list[IndexedDocumentSummary]:
        """Return aggregated metadata for every indexed document."""
        try:
            payload = self._collection.get(include=["metadatas"])
        except Exception as exc:
            raise VectorStoreError(f"Failed to list indexed documents: {exc}") from exc

        metadatas = payload.get("metadatas") or []
        grouped: dict[str, dict[str, Any]] = {}

        for meta in metadatas:
            if not meta:
                continue
            doc_id = str(meta.get("document_id", ""))
            if not doc_id:
                continue
            if doc_id not in grouped:
                grouped[doc_id] = {
                    "document_id": doc_id,
                    "filename": str(meta.get("filename", "Unknown")),
                    "file_type": str(meta.get("file_type", "txt")),
                    "file_hash": str(meta.get("file_hash", "")),
                    "chunk_count": 0,
                    "uploaded_at": str(meta.get("uploaded_at", "")),
                }
            grouped[doc_id]["chunk_count"] += 1

        summaries = [IndexedDocumentSummary(**entry) for entry in grouped.values()]
        summaries.sort(key=lambda item: item.uploaded_at, reverse=True)
        return summaries

    def count_chunks(self) -> int:
        """Return total number of stored vector chunks."""
        try:
            return int(self._collection.count())
        except Exception as exc:
            raise VectorStoreError(f"Failed to count chunks: {exc}") from exc

    def delete_document(self, document_id: str) -> int:
        """Delete a document and all of its associated chunks from ChromaDB."""
        if not document_id:
            return 0
        try:
            existing = self._collection.get(
                where={"document_id": document_id},
                include=[],
            )
            ids = existing.get("ids") or []
            if not ids:
                return 0
            self._collection.delete(where={"document_id": document_id})
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete document '{document_id}': {exc}"
            ) from exc

    def clear_all(self) -> None:
        """Remove all documents and chunks from the ChromaDB collection."""
        try:
            self._client.delete_collection(name=self.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to clear vector database: {exc}") from exc
