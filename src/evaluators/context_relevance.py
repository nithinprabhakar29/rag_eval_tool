"""
Context Relevance evaluator.

Grades whether the retrieved document chunks are relevant to the user's query.
Returns a score in [0, 1] plus a one-sentence reasoning string.
"""
import logging
from typing import Sequence

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import get_settings
from src.graph.state import ContextRelevanceScore
from src.utils import format_docs

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are an expert evaluator assessing the relevance of retrieved document chunks \
to a user query for a Retrieval-Augmented Generation (RAG) system.

Given the user query and the retrieved context, assign a relevance score from 0.0 \
to 1.0 where:
  0.0 = The context is completely irrelevant to the query
  0.5 = The context is partially relevant but missing key information
  1.0 = The context is highly relevant and directly addresses the query

Be strict: only award high scores when the context genuinely helps answer the query.\
"""

_HUMAN_PROMPT = """\
User Query: {query}

Retrieved Context:
{context}

Evaluate the relevance of the context to the query.\
"""

_PROMPT = ChatPromptTemplate.from_messages(
    [("system", _SYSTEM_PROMPT), ("human", _HUMAN_PROMPT)]
)


def grade_context_relevance(
    query: str,
    retrieved_docs: Sequence[Document],
) -> ContextRelevanceScore:
    """
    Call GPT-4o-mini to score how relevant the retrieved chunks are to the query.

    Args:
        query: The user's original question.
        retrieved_docs: Chunks returned by the retriever.

    Returns:
        A ContextRelevanceScore with a float score and a reasoning string.
    """
    settings = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        temperature=0,
        google_api_key=settings.google_api_key,
    ).with_structured_output(ContextRelevanceScore)

    chain = _PROMPT | llm
    result: ContextRelevanceScore = chain.invoke(
        {"query": query, "context": format_docs(retrieved_docs)}
    )
    logger.info(
        "Context relevance | score=%.2f | reasoning=%s",
        result.score,
        result.reasoning,
    )
    return result
