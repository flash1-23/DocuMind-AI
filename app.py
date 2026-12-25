"""Streamlit web interface for DocuMind AI – Intelligent Document Assistant."""

from __future__ import annotations

import html

import streamlit as st

from config import config
from document_processor import DocumentProcessingError, process_document
from embeddings import EmbeddingError, EmbeddingService
from rag_pipeline import RAGPipeline, RAGPipelineError
from vector_store import ChromaVectorStore, RetrievedChunk, VectorStoreError

st.set_page_config(
    page_title="DocuMind AI – Intelligent Document Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: #0b1020;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #11182c;
        border-right: 1px solid #1f2a44;
    }
    .documind-header {
        padding: 0.75rem 0 1.25rem 0;
        border-bottom: 1px solid #1f2a44;
        margin-bottom: 1.25rem;
    }
    .documind-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .documind-subtitle {
        font-size: 0.92rem;
        color: #94a3b8;
        margin: 0.35rem 0 0 0;
    }
    .stat-row {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.75rem;
        margin: 0.75rem 0 1rem 0;
    }
    .stat-box {
        background: #161f38;
        border: 1px solid #243252;
        border-radius: 10px;
        padding: 0.65rem 0.85rem;
    }
    .stat-label {
        font-size: 0.75rem;
        color: #94a3b8;
        margin: 0;
    }
    .stat-value {
        font-size: 1.2rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0.1rem 0 0 0;
        font-variant-numeric: tabular-nums;
    }
    .doc-item {
        background: #161f38;
        border: 1px solid #243252;
        border-radius: 10px;
        padding: 0.6rem 0.8rem;
        margin-bottom: 0.5rem;
    }
    .doc-name {
        font-size: 0.86rem;
        font-weight: 600;
        color: #f1f5f9;
        margin: 0;
        word-break: break-word;
    }
    .doc-meta {
        font-size: 0.74rem;
        color: #94a3b8;
        margin: 0.2rem 0 0 0;
    }
    .source-card {
        background: #11182c;
        border: 1px solid #243252;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.55rem;
    }
    .source-header {
        font-size: 0.78rem;
        font-weight: 600;
        color: #c7d2fe;
        margin-bottom: 0.35rem;
    }
    .source-text {
        font-size: 0.82rem;
        color: #cbd5e1;
        line-height: 1.5;
        white-space: pre-wrap;
        margin: 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_service() -> EmbeddingService:
    """Load the Sentence Transformer embedding model once per server process."""
    return EmbeddingService(config.embedding_model)


@st.cache_resource(show_spinner=False)
def get_vector_store() -> ChromaVectorStore:
    """Initialize persistent ChromaDB storage once per server process."""
    return ChromaVectorStore(
        persist_directory=config.chroma_dir,
        collection_name=config.collection_name,
    )


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "top_k" not in st.session_state:
        st.session_state.top_k = config.default_top_k
    if "chunk_size" not in st.session_state:
        st.session_state.chunk_size = config.chunk_size
    if "chunk_overlap" not in st.session_state:
        st.session_state.chunk_overlap = config.chunk_overlap


def render_sources(sources: list[RetrievedChunk]) -> None:
    """Display expandable source snippets for a generated response."""
    if not sources:
        return
    with st.expander(f"Source References ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, start=1):
            page_text = f" · Page {src.page}" if src.page is not None else ""
            header = f"{idx}. {src.filename}{page_text} · Chunk {src.chunk_index + 1} · Similarity {src.score:.3f}"
            safe_header = html.escape(header)
            safe_text = html.escape(src.text)
            st.markdown(
                f'<div class="source-card">'
                f'<div class="source-header">{safe_header}</div>'
                f'<p class="source-text">{safe_text}</p>'
                f"</div>",
                unsafe_allow_html=True,
            )


def index_uploaded_files(
    uploaded_files: list,
    vector_store: ChromaVectorStore,
    embedding_service: EmbeddingService,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    """Validate, chunk, embed, and store newly uploaded PDF/TXT documents."""
    progress = st.sidebar.progress(0, text="Preparing documents...")
    total = len(uploaded_files)

    for idx, uploaded_file in enumerate(uploaded_files, start=1):
        filename = uploaded_file.name
        progress.progress((idx - 1) / total, text=f"Processing {filename}...")
        try:
            file_bytes = uploaded_file.getvalue()
            processed = process_document(
                filename=filename,
                file_bytes=file_bytes,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                save_to_disk=True,
            )

            if vector_store.document_exists(processed.file_hash):
                st.sidebar.info(f"Skipped duplicate: {processed.filename}")
                continue

            progress.progress((idx - 0.5) / total, text=f"Embedding {filename}...")
            texts = [chunk.text for chunk in processed.chunks]
            vectors = embedding_service.embed_documents(texts)
            inserted = vector_store.add_document(processed, vectors)

            if inserted > 0:
                st.sidebar.success(f"Indexed {processed.filename} ({inserted} chunks)")
            else:
                st.sidebar.info(f"Skipped duplicate: {processed.filename}")
        except (DocumentProcessingError, EmbeddingError, VectorStoreError) as exc:
            st.sidebar.error(f"{filename}: {exc}")
        except Exception as exc:
            st.sidebar.error(f"Unexpected error for {filename}: {exc}")

    progress.progress(1.0, text="Indexing complete")
    progress.empty()


def main() -> None:
    """Run the DocuMind AI Streamlit application."""
    init_session_state()

    try:
        vector_store = get_vector_store()
        embedding_service = get_embedding_service()
    except (VectorStoreError, EmbeddingError) as exc:
        st.error(f"Initialization failed: {exc}")
        st.stop()

    pipeline = RAGPipeline(
        embedding_service=embedding_service,
        vector_store=vector_store,
        model_name=config.gemini_model,
    )

    # Sidebar: Document management & retrieval configuration
    with st.sidebar:
        st.markdown("### Document Library")

        uploaded_files = st.file_uploader(
            "Upload PDF or TXT documents",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            help="Maximum 15 MB per file. Duplicate documents are automatically skipped.",
        )

        if st.button(
            "Process & Index Documents",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        ):
            index_uploaded_files(
                uploaded_files=uploaded_files,
                vector_store=vector_store,
                embedding_service=embedding_service,
                chunk_size=st.session_state.chunk_size,
                chunk_overlap=st.session_state.chunk_overlap,
            )
            st.rerun()

        docs = vector_store.list_documents()
        total_chunks = vector_store.count_chunks()

        st.markdown(
            f'<div class="stat-row">'
            f'<div class="stat-box"><p class="stat-label">Documents</p><p class="stat-value">{len(docs)}</p></div>'
            f'<div class="stat-box"><p class="stat-label">Vector Chunks</p><p class="stat-value">{total_chunks}</p></div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        if docs:
            st.markdown("#### Indexed Files")
            for doc in docs:
                safe_name = html.escape(doc.filename)
                safe_type = html.escape(doc.file_type.upper())
                st.markdown(
                    f'<div class="doc-item">'
                    f'<p class="doc-name">{safe_name}</p>'
                    f'<p class="doc-meta">{safe_type} · {doc.chunk_count} chunks</p>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if st.button(
                    f"Remove {doc.filename}",
                    key=f"remove_{doc.document_id}",
                    use_container_width=True,
                ):
                    removed = vector_store.delete_document(doc.document_id)
                    st.toast(f"Removed {doc.filename} ({removed} chunks).")
                    st.rerun()

            st.divider()
            if st.button("Clear All Documents", use_container_width=True):
                vector_store.clear_all()
                st.toast("Cleared all indexed documents and chunks.")
                st.rerun()
        else:
            st.caption("No documents indexed yet. Upload PDF or TXT files to begin.")

        st.divider()
        with st.expander("Retrieval Settings", expanded=False):
            st.session_state.top_k = st.slider(
                "Top-K retrieved chunks",
                min_value=1,
                max_value=8,
                value=st.session_state.top_k,
                help="Number of most similar document chunks retrieved per question.",
            )
            st.session_state.chunk_size = st.number_input(
                "Chunk size (characters)",
                min_value=300,
                max_value=3000,
                step=100,
                value=st.session_state.chunk_size,
            )
            st.session_state.chunk_overlap = st.number_input(
                "Chunk overlap (characters)",
                min_value=0,
                max_value=600,
                step=50,
                value=st.session_state.chunk_overlap,
            )
            if st.session_state.chunk_overlap >= st.session_state.chunk_size:
                st.warning("Chunk overlap must be smaller than chunk size.")

    # Main conversation viewport
    col_title, col_action = st.columns([5, 1])
    with col_title:
        st.markdown(
            '<div class="documind-header">'
            '<h1 class="documind-title">DocuMind AI – Intelligent Document Assistant</h1>'
            '<p class="documind-subtitle">'
            "Ask questions grounded in your uploaded PDF and TXT documents with verifiable source citations."
            "</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    with col_action:
        st.write("")
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if not config.has_api_key:
        st.warning(
            "GEMINI_API_KEY is missing. Copy .env.example to .env, add your Gemini API key, and restart Streamlit."
        )

    if not st.session_state.messages:
        st.info(
            "Upload documents in the sidebar, click **Process & Index Documents**, and ask a question below."
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                render_sources(message["sources"])

    question = st.chat_input("Ask a question about your uploaded documents...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching vector database and generating grounded answer..."):
                try:
                    history_payload = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[:-1]
                    ]
                    result = pipeline.answer_question(
                        question=question,
                        top_k=st.session_state.top_k,
                        chat_history=history_payload,
                    )
                    st.markdown(result.answer)
                    render_sources(result.sources)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": result.answer,
                            "sources": result.sources,
                        }
                    )
                except (RAGPipelineError, EmbeddingError, VectorStoreError) as exc:
                    error_text = f"Unable to answer question: {exc}"
                    st.error(error_text)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_text, "sources": []}
                    )
                except Exception as exc:
                    error_text = f"An unexpected error occurred: {exc}"
                    st.error(error_text)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_text, "sources": []}
                    )


if __name__ == "__main__":
    main()
