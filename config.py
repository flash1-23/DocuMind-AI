"""Central configuration for DocuMind AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Streamlit Community Cloud exposes secrets through st.secrets, not .env.
try:
    import streamlit as st

    for secret_name in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "EMBEDDING_MODEL",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "TOP_K_RESULTS",
        "MAX_FILE_SIZE_MB",
        "CHROMA_COLLECTION",
    ):
        if secret_name not in os.environ:
            secret_value = st.secrets.get(secret_name)
            if secret_value is not None:
                os.environ[secret_name] = str(secret_value)
except Exception:
    # Local scripts and tests do not need Streamlit secrets.
    pass


@dataclass(frozen=True)
class AppConfig:
    """Immutable application settings loaded from environment variables."""

    app_name: str = "DocuMind AI – Intelligent Document Assistant"
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    ).strip()

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    default_top_k: int = int(os.getenv("TOP_K_RESULTS", "4"))

    max_file_size_mb: int = int(os.getenv("MAX_FILE_SIZE_MB", "15"))
    allowed_extensions: tuple[str, ...] = (".pdf", ".txt")

    data_dir: Path = BASE_DIR / "data"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"
    chroma_dir: Path = BASE_DIR / "chroma_db"
    collection_name: str = os.getenv("CHROMA_COLLECTION", "documind_chunks").strip()

    not_found_message: str = (
        "I couldn't find this information in the uploaded documents."
    )

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

    @property
    def has_api_key(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key != "your_gemini_api_key_here")


config = AppConfig()
config.ensure_directories()
