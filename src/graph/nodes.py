"""
LangGraph node functions.

Each function takes the current RAGState and returns a partial state dict
containing only the keys it modifies. LangGraph merges these updates into the
running state automatically.
"""
import logging
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import get_settings
from src.evaluators.answer_relevance import grade_answer_relevance
from src.evaluators.context_relevance import grade_context_relevance
from src.evaluators.faithfulness import grade_faithfulness
from src.graph.state import RAGState, TriadScores
from src.utils import format_docs
from src.retriever import retrieve_docs

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Generation prompt
# ---------------------------------------------------------------------------

_GENERATE_SYSTEM = """\
You are a helpful assistant. Answer the user's question using ONLY the \
information provided in the context below. If the context does not contain \
enough information to answer the question, say so explicitly.

Context:
{context}\
"""

_GENERATE_HUMAN = "{query}"

_GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [("system", _GENERATE_SYSTEM), ("human", _GENERATE_HUMAN)]
)

_REWRITE_SYSTEM = """\
You are a helpful assistant. Your previous answer was not sufficiently grounded \
in the provided context. Rewrite the answer so that EVERY claim is explicitly \
supported by the context. Do not introduce any information not present in the \
context.

Context:
{context}\
"""

_REWRITE_HUMAN = """\
Original Question: {query}

Previous (insufficiently grounded) Answer:
{previous_answer}

Write an improved answer that is fully grounded in the context.\
"""

_REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [("system", _REWRITE_SYSTEM), ("human", _REWRITE_HUMAN)]
)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def node_retrieve(state: RAGState) -> dict[str, Any]:
    """Retrieve the top-k relevant chunks for the query."""
    query = state["query"]
    logger.info("RETRIEVE | query='%s'", query[:100])
    docs = retrieve_docs(query)
    logger.debug("RETRIEVE | returned %d doc(s)", len(docs))
    return {"retrieved_docs": docs}


def node_grade_context(state: RAGState) -> dict[str, Any]:
    """
    Grade context relevance and store the score + reasoning in triad_scores.

    The conditional edge after this node reads triad_scores["context_relevance"]
    to decide whether to continue or exit early.
    """
    query = state["query"]
    docs = state["retrieved_docs"]
    logger.info("GRADE_CONTEXT | evaluating %d doc(s)", len(docs))

    result = grade_context_relevance(query, docs)
    existing: TriadScores = state.get("triad_scores", {})
    updated: TriadScores = {
        **existing,
        "context_relevance": result.score,
        "context_relevance_reasoning": result.reasoning,
    }
    return {"triad_scores": updated}


def node_generate(state: RAGState) -> dict[str, Any]:
    """Generate an answer from the retrieved context."""
    settings = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        temperature=0,
        google_api_key=settings.google_api_key,
    )
    query = state.get("rewritten_query") or state["query"]
    context = format_docs(state["retrieved_docs"])
    logger.info("GENERATE | loop_count=%d | query='%s'", state.get("loop_count", 0), query[:100])

    chain = _GENERATE_PROMPT | llm
    response = chain.invoke({"context": context, "query": query})
    answer: str = response.content
    logger.debug("GENERATE | answer length=%d chars", len(answer))
    return {"generated_answer": answer}


def node_grade_faithfulness(state: RAGState) -> dict[str, Any]:
    """Grade how well the generated answer is grounded in the retrieved context."""
    docs = state["retrieved_docs"]
    answer = state.get("generated_answer", "")
    logger.info("GRADE_FAITHFULNESS | loop_count=%d", state.get("loop_count", 0))

    result = grade_faithfulness(docs, answer)
    existing: TriadScores = state.get("triad_scores", {})
    updated: TriadScores = {
        **existing,
        "faithfulness": result.score,
        "faithfulness_reasoning": result.reasoning,
    }
    return {"triad_scores": updated}


def node_rewrite(state: RAGState) -> dict[str, Any]:
    """
    Rewrite the answer with a stricter grounding instruction and increment
    loop_count. The graph will route back to node_generate after this node.
    """
    settings = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        temperature=0,
        google_api_key=settings.google_api_key,
    )
    query = state["query"]
    context = format_docs(state["retrieved_docs"])
    previous_answer = state.get("generated_answer", "")
    new_loop = state.get("loop_count", 0) + 1
    logger.info("REWRITE | attempt %d", new_loop)

    # Instead of rewriting the answer here, we rewrite the QUERY to be 
    # more specific about grounding. This allows node_generate to 
    # produce the actual answer using the improved prompt.
    chain = _REWRITE_PROMPT | llm
    response = chain.invoke(
        {"context": context, "query": query, "previous_answer": previous_answer}
    )
    rewritten_query = f"Original Query: {query}. (CRITICAL: Answer ONLY using context. Previous attempt failed grounding.)"
    return {
        "rewritten_query": rewritten_query,
        "loop_count": new_loop,
    }


def node_grade_answer_relevance(state: RAGState) -> dict[str, Any]:
    """Grade whether the final answer actually addresses the original query."""
    query = state["query"]
    answer = state.get("generated_answer", "")
    logger.info("GRADE_ANSWER_RELEVANCE | final check")

    result = grade_answer_relevance(query, answer)
    existing: TriadScores = state.get("triad_scores", {})
    updated: TriadScores = {
        **existing,
        "answer_relevance": result.score,
        "answer_relevance_reasoning": result.reasoning,
    }
    return {"triad_scores": updated}
