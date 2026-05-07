"""
LangGraph StateGraph assembly.

Builds and compiles the RAG self-correction pipeline as a directed graph with
conditional edges that implement the RAG Triad evaluation loop.

Graph topology:
    retrieve
      └─► grade_context
            ├─[relevant]──► generate
            │                 └─► grade_faithfulness
            │                       ├─[faithful | max retries]──► grade_answer_relevance ──► END
            │                       └─[not faithful]──────────── rewrite ──► generate
            └─[irrelevant]─► END
"""
import logging
from typing import Literal

from langgraph.graph import END, START, StateGraph

from src.config import get_settings
from src.graph.nodes import (
    node_generate,
    node_grade_answer_relevance,
    node_grade_context,
    node_grade_faithfulness,
    node_retrieve,
    node_rewrite,
)
from src.graph.state import RAGState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Conditional edge routing functions
# (must return a string key present in the add_conditional_edges map)
# ---------------------------------------------------------------------------


def route_after_context_grade(
    state: RAGState,
) -> Literal["generate", "__end__"]:
    """Route to generate if context is relevant, otherwise exit early."""
    settings = get_settings()
    score: float = state.get("triad_scores", {}).get("context_relevance", 0.0)
    if score >= settings.context_relevance_threshold:
        logger.debug("route_context | score=%.2f → generate", score)
        return "generate"
    logger.info(
        "route_context | score=%.2f below threshold=%.2f → END (no relevant context)",
        score,
        settings.context_relevance_threshold,
    )
    return END


def route_after_faithfulness_grade(
    state: RAGState,
) -> Literal["grade_answer_relevance", "rewrite"]:
    """
    Route to grade_answer_relevance if the answer is faithful OR the retry
    budget is exhausted, otherwise trigger a rewrite.
    """
    settings = get_settings()
    score: float = state.get("triad_scores", {}).get("faithfulness", 0.0)
    loop_count: int = state.get("loop_count", 0)

    if score >= settings.faithfulness_threshold:
        logger.debug("route_faithfulness | score=%.2f → grade_answer_relevance", score)
        return "grade_answer_relevance"

    if loop_count >= settings.max_faithfulness_retries:
        logger.warning(
            "route_faithfulness | score=%.2f below threshold but max retries (%d) reached → grade_answer_relevance",
            score,
            settings.max_faithfulness_retries,
        )
        return "grade_answer_relevance"

    logger.info(
        "route_faithfulness | score=%.2f below threshold=%.2f | loop=%d → rewrite",
        score,
        settings.faithfulness_threshold,
        loop_count,
    )
    return "rewrite"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def build_graph() -> StateGraph:
    """Construct and compile the RAG evaluation StateGraph."""
    builder = StateGraph(RAGState)

    # Register nodes
    builder.add_node("retrieve", node_retrieve)
    builder.add_node("grade_context", node_grade_context)
    builder.add_node("generate", node_generate)
    builder.add_node("grade_faithfulness", node_grade_faithfulness)
    builder.add_node("rewrite", node_rewrite)
    builder.add_node("grade_answer_relevance", node_grade_answer_relevance)

    # Edges
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade_context")

    builder.add_conditional_edges(
        "grade_context",
        route_after_context_grade,
        {"generate": "generate", END: END},
    )

    builder.add_edge("generate", "grade_faithfulness")

    builder.add_conditional_edges(
        "grade_faithfulness",
        route_after_faithfulness_grade,
        {
            "grade_answer_relevance": "grade_answer_relevance",
            "rewrite": "rewrite",
        },
    )

    builder.add_edge("rewrite", "generate")
    builder.add_edge("grade_answer_relevance", END)

    return builder.compile()
