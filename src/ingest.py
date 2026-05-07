"""
Document ingestion pipeline.

Loads all .txt files from the configured data directory, splits them into
overlapping chunks, and upserts them into ChromaDB using a content-hash as
the document ID — making ingestion fully idempotent.
"""
import hashlib
import logging
import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_settings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "rag_eval_docs"


def _hash_content(text: str) -> str:
    """Return a short, stable SHA-256 hex digest for a chunk of text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _load_documents(data_dir: str) -> list[Document]:
    """
    Load all .txt files from *data_dir* (recursively) and return them as
    LangChain Document objects with the absolute filepath stored in
    metadata["source"]. Uses only stdlib — no langchain-community dependency.
    """
    docs: list[Document] = []
    for path in sorted(Path(data_dir).rglob("*.txt")):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            logger.warning("Skipping '%s' — not valid UTF-8", path)
            continue
        docs.append(Document(page_content=text, metadata={"source": str(path)}))

    logger.info("Loaded %d raw document(s) from '%s'", len(docs), data_dir)
    return docs


def _chunk_documents(
    docs: list[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Split documents into overlapping chunks and attach chunk_index metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)

    # Attach source basename + sequential chunk_index per source file
    index_tracker: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        source_base = os.path.basename(source)
        chunk.metadata["source"] = source_base
        chunk.metadata["chunk_index"] = index_tracker.get(source_base, 0)
        index_tracker[source_base] = index_tracker.get(source_base, 0) + 1

    logger.info("Split into %d chunk(s) (size=%d, overlap=%d)", len(chunks), chunk_size, chunk_overlap)
    return chunks


def _build_vectorstore(persist_path: str) -> Chroma:
    """
    Build a Chroma vectorstore wired up with a Gemini embedding function.

    Note: we deliberately do NOT pass task_type here. The langchain-google-genai
    library auto-selects RETRIEVAL_DOCUMENT inside embed_documents() and
    RETRIEVAL_QUERY inside embed_query(), which is exactly what we want for
    ingestion vs. retrieval respectively.
    """
    settings = get_settings()
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.google_api_key,
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=persist_path,
    )


def ingest(data_dir: str | None = None, persist_path: str | None = None) -> int:
    """
    Full ingestion pipeline: load → chunk → upsert to ChromaDB.

    Uses content-hash IDs so re-running on the same files is a no-op.

    Args:
        data_dir: Override the data directory from settings.
        persist_path: Override the ChromaDB persist path from settings.

    Returns:
        The number of new chunks upserted.
    """
    settings = get_settings()
    data_dir = data_dir or settings.data_dir
    persist_path = persist_path or settings.chroma_persist_path

    if not Path(data_dir).exists():
        raise FileNotFoundError(f"Data directory not found: '{data_dir}'")

    raw_docs = _load_documents(data_dir)
    if not raw_docs:
        logger.warning("No .txt files found in '%s'. Nothing to ingest.", data_dir)
        return 0

    chunks = _chunk_documents(raw_docs, settings.chunk_size, settings.chunk_overlap)
    vectorstore = _build_vectorstore(persist_path)

    logger.info("Using embedding model: %s", settings.gemini_embedding_model)
    ids = [_hash_content(chunk.page_content) for chunk in chunks]
    texts = [chunk.page_content for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]

    # Use the LangChain wrapper (not the raw _collection) so that the configured
    # Gemini embedding function is actually called. add_texts() upserts when
    # ids are provided, so this remains idempotent.
    vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids)
    logger.info("Upserted %d chunk(s) to ChromaDB at '%s'", len(chunks), persist_path)
    return len(chunks)


def get_vectorstore(persist_path: str | None = None) -> Chroma:
    """Return a ChromaDB instance connected to the existing persisted collection."""
    settings = get_settings()
    persist_path = persist_path or settings.chroma_persist_path
    return _build_vectorstore(persist_path)
