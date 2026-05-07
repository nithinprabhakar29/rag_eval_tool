"""
State schema for the RAG LangGraph pipeline.

RAGState is a TypedDict (required by LangGraph for proper reducer/checkpointing
support). Pydantic models are used only for structured evaluator outputs.
"""
from typing import Optional

from langchain_core.documents import Document
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# Evaluator output models (Pydantic — used with with_structured_output)
# ---------------------------------------------------------------------------


class ContextRelevanceScore(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0, description="0 = irrelevant, 1 = fully relevant")
    reasoning: str = Field(..., description="One-sentence explanation for the score")


class FaithfulnessScore(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0, description="0 = hallucinated, 1 = fully grounded")
    reasoning: str = Field(..., description="One-sentence explanation for the score")


class AnswerRelevanceScore(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0, description="0 = off-topic, 1 = directly answers query")
    reasoning: str = Field(..., description="One-sentence explanation for the score")


# ---------------------------------------------------------------------------
# Triad scores stored in pipeline state
# ---------------------------------------------------------------------------


class TriadScores(TypedDict, total=False):
    context_relevance: float
    context_relevance_reasoning: str
    faithfulness: float
    faithfulness_reasoning: str
    answer_relevance: float
    answer_relevance_reasoning: str


# ---------------------------------------------------------------------------
# Main graph state
# ---------------------------------------------------------------------------


class RAGState(TypedDict):
    query: str
    retrieved_docs: list[Document]
    generated_answer: Optional[str]
    triad_scores: TriadScores
    loop_count: int
    rewritten_query: Optional[str]
