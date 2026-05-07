"""
Faithfulness evaluator.

Grades whether the generated answer is fully grounded in the retrieved context
(i.e., no hallucinations). Returns a score in [0, 1] plus reasoning.
"""
import logging
from typing import Sequence

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import get_settings
from src.utils import format_docs
from src.graph.state import FaithfulnessScore

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are an expert evaluator assessing the faithfulness of a generated answer \
relative to a set of retrieved context documents in a RAG system.

Faithfulness measures whether every factual claim in the answer can be traced \
back to the provided context. It does NOT measure whether the answer is correct \
in the real world — only whether it is grounded in the given context.

Score from 0.0 to 1.0 where:
  0.0 = The answer contains significant hallucinations not supported by the context
  0.5 = The answer is partially grounded but contains unsupported claims
  1.0 = Every claim in the answer is directly supported by the context

Be strict: penalise any claim that cannot be verified from the context alone.\
"""

_HUMAN_PROMPT = """\
Retrieved Context:
{context}

Generated Answer:
{answer}

Evaluate how faithful the answer is to the context.\
"""

_PROMPT = ChatPromptTemplate.from_messages(
    [("system", _SYSTEM_PROMPT), ("human", _HUMAN_PROMPT)]
)


def grade_faithfulness(
    retrieved_docs: Sequence[Document],
    generated_answer: str,
) -> FaithfulnessScore:
    """
    Call GPT-4o-mini to score how faithful the generated answer is to the context.

    Args:
        retrieved_docs: Chunks used to generate the answer.
        generated_answer: The LLM-generated answer string.

    Returns:
        A FaithfulnessScore with a float score and a reasoning string.
    """
    settings = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        temperature=0,
        google_api_key=settings.google_api_key,
    ).with_structured_output(FaithfulnessScore)

    chain = _PROMPT | llm
    result: FaithfulnessScore = chain.invoke(
        {"context": format_docs(retrieved_docs), "answer": generated_answer}
    )
    logger.info(
        "Faithfulness | score=%.2f | reasoning=%s",
        result.score,
        result.reasoning,
    )
    return result
