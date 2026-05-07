"""
Answer Relevance evaluator.

Grades whether the generated answer actually addresses the user's query.
A faithful answer can still score low here if it answers the wrong question.
Returns a score in [0, 1] plus reasoning.
"""
import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import get_settings
from src.graph.state import AnswerRelevanceScore

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are an expert evaluator assessing the relevance of a generated answer \
to the user's original query in a RAG system.

Answer relevance measures whether the answer directly and completely addresses \
what the user asked. It does NOT penalise factual errors — only misalignment \
between the question and the response.

Score from 0.0 to 1.0 where:
  0.0 = The answer is completely off-topic or does not address the query
  0.5 = The answer partially addresses the query but is incomplete or tangential
  1.0 = The answer directly and fully addresses the user's query

Be strict: penalise answers that are verbose but fail to answer the core question.\
"""

_HUMAN_PROMPT = """\
User Query: {query}

Generated Answer:
{answer}

Evaluate how relevant the answer is to the user's query.\
"""

_PROMPT = ChatPromptTemplate.from_messages(
    [("system", _SYSTEM_PROMPT), ("human", _HUMAN_PROMPT)]
)


def grade_answer_relevance(
    query: str,
    generated_answer: str,
) -> AnswerRelevanceScore:
    """
    Call GPT-4o-mini to score how relevant the answer is to the query.

    Args:
        query: The user's original question.
        generated_answer: The LLM-generated answer string.

    Returns:
        An AnswerRelevanceScore with a float score and a reasoning string.
    """
    settings = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        temperature=0,
        google_api_key=settings.google_api_key,
    ).with_structured_output(AnswerRelevanceScore)

    chain = _PROMPT | llm
    result: AnswerRelevanceScore = chain.invoke(
        {"query": query, "answer": generated_answer}
    )
    logger.info(
        "Answer relevance | score=%.2f | reasoning=%s",
        result.score,
        result.reasoning,
    )
    return result
