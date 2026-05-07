"""
Retriever factory.

Wraps the persisted ChromaDB vectorstore and exposes a simple function
that returns the top-k most similar chunks for a given query string.
"""
import logging

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from src.config import get_settings
from src.ingest import get_vectorstore

logger = logging.getLogger(__name__)


def build_retriever(k: int | None = None) -> VectorStoreRetriever:
    """
    Build and return a LangChain retriever backed by ChromaDB.

    Args:
        k: Number of chunks to retrieve. Defaults to settings.retriever_k.

    Returns:
        A VectorStoreRetriever ready to call .invoke(query).
    """
    settings = get_settings()
    k = k or settings.retriever_k
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    logger.debug("Built retriever with k=%d", k)
    return retriever


def retrieve_docs(query: str, k: int | None = None) -> list[Document]:
    """
    Convenience function: retrieve top-k documents for a query.

    Args:
        query: The search query string.
        k: Number of results to return.

    Returns:
        A list of Document objects with page_content and metadata.
    """
    retriever = build_retriever(k=k)
    docs = retriever.invoke(query)
    logger.debug("Retrieved %d doc(s) for query: '%s'", len(docs), query[:80])
    return docs
