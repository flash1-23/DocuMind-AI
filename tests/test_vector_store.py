"""Unit tests for persistent ChromaDB storage, deduplication, and deletion."""

from __future__ import annotations

from pathlib import Path

from document_processor import process_document
from vector_store import ChromaVectorStore


def _make_store(tmp_path: Path) -> ChromaVectorStore:
    return ChromaVectorStore(
        persist_directory=tmp_path / "chroma_test",
        collection_name="test_collection",
    )


def test_add_search_deduplicate_and_delete(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    doc = process_document(
        filename="policy.txt",
        file_bytes=b"Employees receive 20 paid vacation days per calendar year.",
        chunk_size=500,
        chunk_overlap=50,
        save_to_disk=False,
    )
    embeddings = [[1.0, 0.0, 0.0]]

    inserted = store.add_document(doc, embeddings)
    assert inserted == 1
    assert store.count_chunks() == 1
    assert store.document_exists(doc.file_hash) is True

    # Duplicate content must be skipped
    duplicate_inserted = store.add_document(doc, embeddings)
    assert duplicate_inserted == 0
    assert store.count_chunks() == 1

    # Semantic search retrieves the indexed chunk
    matches = store.similarity_search([0.99, 0.01, 0.0], top_k=2)
    assert len(matches) == 1
    assert matches[0].filename == "policy.txt"
    assert matches[0].score > 0.9

    # Delete removes both document and chunks
    removed = store.delete_document(doc.document_id)
    assert removed == 1
    assert store.count_chunks() == 0
    assert store.list_documents() == []


def test_clear_all_removes_multiple_documents(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    doc_a = process_document(
        "a.txt", b"Alpha document text.", save_to_disk=False
    )
    doc_b = process_document(
        "b.txt", b"Beta document text.", save_to_disk=False
    )

    store.add_document(doc_a, [[1.0, 0.0, 0.0]])
    store.add_document(doc_b, [[0.0, 1.0, 0.0]])
    assert store.count_chunks() == 2
    assert len(store.list_documents()) == 2

    store.clear_all()
    assert store.count_chunks() == 0
    assert store.list_documents() == []
