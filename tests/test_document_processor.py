"""Unit tests for PDF/TXT extraction and recursive text chunking."""

from __future__ import annotations

import pytest

from document_processor import (
    DocumentProcessingError,
    extract_txt_content,
    process_document,
    split_text_recursively,
)


def test_extract_txt_content_normalizes_whitespace() -> None:
    raw = b"Hello world.\r\n\r\n\r\nThis is   a test.\x00"
    result = extract_txt_content(raw, "sample.txt")
    assert "Hello world." in result
    assert "This is   a test." in result
    assert "\x00" not in result


def test_extract_txt_content_rejects_blank_file() -> None:
    with pytest.raises(DocumentProcessingError):
        extract_txt_content(b"   \n\t  ", "empty.txt")


def test_split_text_recursively_respects_chunk_bounds() -> None:
    paragraph = "Retrieval-Augmented Generation grounds responses in uploaded documents. "
    long_text = (paragraph * 40).strip()
    chunks = split_text_recursively(long_text, chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 2
    assert all(len(chunk) <= 300 for chunk in chunks)


def test_split_text_recursively_validates_overlap() -> None:
    with pytest.raises(ValueError):
        split_text_recursively("Short text", chunk_size=100, chunk_overlap=100)


def test_process_txt_document_preserves_metadata() -> None:
    content = (
        "Section 1: Overview.\n\n"
        + ("DocuMind AI uses ChromaDB for persistent vector storage. " * 25)
    ).encode("utf-8")

    doc = process_document(
        filename="overview.txt",
        file_bytes=content,
        chunk_size=350,
        chunk_overlap=50,
        save_to_disk=False,
    )

    assert doc.filename == "overview.txt"
    assert doc.file_type == "txt"
    assert len(doc.chunks) >= 2
    assert all(c.metadata["filename"] == "overview.txt" for c in doc.chunks)
    assert all(c.metadata["file_hash"] == doc.file_hash for c in doc.chunks)
    assert len({c.chunk_id for c in doc.chunks}) == len(doc.chunks)


def test_process_document_rejects_unsupported_extension() -> None:
    with pytest.raises(DocumentProcessingError, match="Unsupported file type"):
        process_document(
            filename="notes.docx",
            file_bytes=b"binary content",
            save_to_disk=False,
        )


def test_process_document_rejects_invalid_pdf_header() -> None:
    with pytest.raises(DocumentProcessingError, match="invalid header"):
        process_document(
            filename="broken.pdf",
            file_bytes=b"NOT_A_PDF",
            save_to_disk=False,
        )
