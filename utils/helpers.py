"""Validation, hashing, and formatting utilities for DocuMind AI."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable


def sanitize_filename(filename: str) -> str:
    """Strip directory components and replace unsafe characters in filenames."""
    base = Path(filename or "document.txt").name
    cleaned = re.sub(r"[^\w.\- ()]", "_", base).strip()
    return cleaned or "document.txt"


def compute_sha256(content: bytes) -> str:
    """Compute a SHA-256 hex digest for deduplicating uploaded documents."""
    return hashlib.sha256(content).hexdigest()


def is_allowed_extension(
    filename: str, allowed_extensions: Iterable[str] = (".pdf", ".txt")
) -> bool:
    """Check whether a filename ends with a supported extension."""
    ext = Path(filename).suffix.lower()
    return ext in {item.lower() for item in allowed_extensions}


def validate_uploaded_file(
    filename: str,
    file_bytes: bytes,
    max_file_size_mb: int = 15,
    allowed_extensions: Iterable[str] = (".pdf", ".txt"),
) -> tuple[bool, str]:
    """Validate uploaded file extension, non-empty body, and size limits."""
    if not filename or not filename.strip():
        return False, "Filename is missing."

    if not is_allowed_extension(filename, allowed_extensions):
        allowed_str = ", ".join(allowed_extensions)
        return False, f"Unsupported file type. Allowed formats: {allowed_str}."

    if not file_bytes:
        return False, f"'{filename}' is empty and cannot be indexed."

    max_bytes = max_file_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        return (
            False,
            f"'{filename}' exceeds the maximum allowed size of {max_file_size_mb} MB.",
        )

    ext = Path(filename).suffix.lower()
    if ext == ".pdf" and not file_bytes.startswith(b"%PDF-"):
        return False, f"'{filename}' is not a valid PDF document (invalid header)."

    return True, ""


def normalize_whitespace(text: str) -> str:
    """Clean extracted document text while keeping paragraph boundaries."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def format_file_size(num_bytes: int) -> str:
    """Format byte size into a compact human-readable label."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def validate_question(question: str, max_length: int = 2000) -> tuple[bool, str]:
    """Ensure a user question is non-empty and within length limits."""
    if not question or not question.strip():
        return False, "Please enter a question before submitting."
    if len(question.strip()) > max_length:
        return False, f"Questions must be {max_length} characters or fewer."
    return True, ""
