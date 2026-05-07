"""
Shared utility helpers used across evaluators and graph nodes.
"""
from typing import Sequence

from langchain_core.documents import Document


def format_docs(docs: Sequence[Document]) -> str:
    """
    Render a sequence of Documents as a single context block suitable for
    inclusion in an LLM prompt.

    Each chunk is prefixed with its source filename and chunk index so that
    the LLM (and the human reading logs) can trace claims back to the
    originating document.
    """
    return "\n\n---\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')} | "
        f"Chunk: {doc.metadata.get('chunk_index', '?')}]\n{doc.page_content}"
        for doc in docs
    )
