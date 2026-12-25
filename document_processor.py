"""Document extraction and recursive text chunking for PDF and TXT files."""

from __future__ import annotations

import io
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config import config
from utils.helpers import (
    compute_sha256,
    normalize_whitespace,
    sanitize_filename,
    validate_uploaded_file,
)


class DocumentProcessingError(Exception):
    """Raised when extracting or chunking a document fails."""


@dataclass(frozen=True)
class DocumentChunk:
    """Represents a single chunk prepared for embedding and vector indexing."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ProcessedDocument:
    """Container holding document-level metadata and generated chunks."""

    document_id: str
    filename: str
    file_type: str
    file_hash: str
    file_size: int
    page_count: int | None
    chunks: list[DocumentChunk]
    uploaded_at: str


def extract_pdf_pages(file_bytes: bytes, filename: str) -> tuple[list[tuple[int, str]], int]:
    """Extract readable text from each page of a PDF document."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except PdfReadError as exc:
        raise DocumentProcessingError(
            f"Could not read PDF '{filename}'. The file may be corrupted or encrypted."
        ) from exc
    except Exception as exc:
        raise DocumentProcessingError(
            f"Unexpected error while opening PDF '{filename}': {exc}"
        ) from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
            if decrypted == 0:
                raise DocumentProcessingError(
                    f"PDF '{filename}' is password-protected and cannot be indexed."
                )
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(
                f"Failed to decrypt PDF '{filename}'."
            ) from exc

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise DocumentProcessingError(f"PDF '{filename}' contains no pages.")

    extracted_pages: list[tuple[int, str]] = []
    for page_index, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise DocumentProcessingError(
                f"Failed extracting text from page {page_index} of '{filename}': {exc}"
            ) from exc

        cleaned = normalize_whitespace(raw_text)
        if cleaned:
            extracted_pages.append((page_index, cleaned))

    if not extracted_pages:
        raise DocumentProcessingError(
            f"No readable text was found in '{filename}'. It may be a scanned/image-only PDF."
        )

    return extracted_pages, total_pages


def extract_txt_content(file_bytes: bytes, filename: str) -> str:
    """Decode plain-text bytes safely with UTF-8 fallback to Latin-1."""
    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = file_bytes.decode("latin-1")
        except Exception as exc:
            raise DocumentProcessingError(
                f"Unable to decode text file '{filename}'."
            ) from exc

    cleaned = normalize_whitespace(text)
    if not cleaned:
        raise DocumentProcessingError(
            f"Text file '{filename}' contains no readable text."
        )
    return cleaned


def split_text_recursively(
    text: str,
    chunk_size: int = config.chunk_size,
    chunk_overlap: int = config.chunk_overlap,
) -> list[str]:
    """Split text into overlapping chunks using RecursiveCharacterTextSplitter."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )
    chunks = [chunk.strip() for chunk in splitter.split_text(text)]
    return [chunk for chunk in chunks if chunk]


def process_document(
    filename: str,
    file_bytes: bytes,
    chunk_size: int = config.chunk_size,
    chunk_overlap: int = config.chunk_overlap,
    save_to_disk: bool = True,
) -> ProcessedDocument:
    """Validate, extract, optionally persist, and recursively chunk an uploaded file."""
    safe_name = sanitize_filename(filename)
    is_valid, error_msg = validate_uploaded_file(
        safe_name,
        file_bytes,
        max_file_size_mb=config.max_file_size_mb,
        allowed_extensions=config.allowed_extensions,
    )
    if not is_valid:
        raise DocumentProcessingError(error_msg)

    ext = Path(safe_name).suffix.lower().lstrip(".")
    file_hash = compute_sha256(file_bytes)
    document_id = f"doc_{file_hash[:12]}"
    uploaded_at = datetime.now(timezone.utc).isoformat()

    if save_to_disk:
        config.ensure_directories()
        target_path = (config.uploads_dir / f"{document_id}_{safe_name}").resolve()
        if str(target_path).startswith(str(config.uploads_dir.resolve())):
            target_path.write_bytes(file_bytes)

    chunks: list[DocumentChunk] = []
    seen_ids: set[str] = set()
    chunk_index = 0
    page_count: int | None = None
    total_chars = 0

    if ext == "pdf":
        pages, page_count = extract_pdf_pages(file_bytes, safe_name)
        total_chars = sum(len(text) for _, text in pages)
        logger.info(
            "[DocumentProcessor] '%s' | Extracted pages: %d/%d | Total characters: %d",
            safe_name,
            len(pages),
            page_count,
            total_chars,
        )
        for page_num, page_text in pages:
            page_chunks = split_text_recursively(
                page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            for raw_chunk in page_chunks:
                chunk_text = raw_chunk.strip()
                if not chunk_text:
                    continue
                chunk_id = f"{document_id}_p{page_num}_c{chunk_index}_{uuid.uuid4().hex[:6]}"
                if chunk_id in seen_ids:
                    raise DocumentProcessingError(f"Duplicate chunk ID generated: {chunk_id}")
                seen_ids.add(chunk_id)
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=chunk_text,
                        metadata={
                            "document_id": document_id,
                            "filename": safe_name,
                            "file_type": "pdf",
                            "file_hash": file_hash,
                            "page": page_num,
                            "chunk_index": chunk_index,
                            "uploaded_at": uploaded_at,
                        },
                    )
                )
                chunk_index += 1
    else:
        txt_content = extract_txt_content(file_bytes, safe_name)
        total_chars = len(txt_content)
        logger.info(
            "[DocumentProcessor] '%s' | Extracted pages: 1 | Total characters: %d",
            safe_name,
            total_chars,
        )
        txt_chunks = split_text_recursively(
            txt_content, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for raw_chunk in txt_chunks:
            chunk_text = raw_chunk.strip()
            if not chunk_text:
                continue
            chunk_id = f"{document_id}_c{chunk_index}_{uuid.uuid4().hex[:6]}"
            if chunk_id in seen_ids:
                raise DocumentProcessingError(f"Duplicate chunk ID generated: {chunk_id}")
            seen_ids.add(chunk_id)
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    metadata={
                        "document_id": document_id,
                        "filename": safe_name,
                        "file_type": "txt",
                        "file_hash": file_hash,
                        "page": -1,
                        "chunk_index": chunk_index,
                        "uploaded_at": uploaded_at,
                    },
                )
            )
            chunk_index += 1

    if not chunks:
        raise DocumentProcessingError(
            f"No text chunks could be created from '{safe_name}'."
        )

    logger.info(
        "[DocumentProcessor] '%s' | Generated chunks: %d",
        safe_name,
        len(chunks),
    )

    return ProcessedDocument(
        document_id=document_id,
        filename=safe_name,
        file_type=ext,
        file_hash=file_hash,
        file_size=len(file_bytes),
        page_count=page_count,
        chunks=chunks,
        uploaded_at=uploaded_at,
    )
