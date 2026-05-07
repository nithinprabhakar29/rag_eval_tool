"""
RAG Evaluation & Observability Tool — CLI entry point.

Usage:
    # 1. Ingest documents from ./data into ChromaDB
    python main.py --ingest

    # 2. Run a query through the self-correcting RAG pipeline
    python main.py --query "What is retrieval-augmented generation?"

    # 3. Ingest then query in one step
    python main.py --ingest --query "What is RAG?"

    # 4. Enable verbose (DEBUG) logging
    python main.py --query "..." --verbose
"""
import argparse
import logging
import sys

from src.config import configure_logging, get_settings
from src.graph.graph import build_graph
from src.graph.state import RAGState, TriadScores
from src.ingest import ingest

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------


def _print_report(state: RAGState) -> None:
    """Print a human-readable evaluation summary to stdout."""
    scores: TriadScores = state.get("triad_scores", {})
    divider = "=" * 60

    print(f"\n{divider}")
    print("  RAG EVALUATION REPORT")
    print(divider)
    print(f"  Query       : {state['query']}")
    print(f"  Loop count  : {state.get('loop_count', 0)}")
    print(divider)

    ctx_score = scores.get("context_relevance")
    ctx_reason = scores.get("context_relevance_reasoning", "—")
    if ctx_score is not None:
        print(f"  Context Rel.: {ctx_score:.2f}  | {ctx_reason}")
    else:
        print("  Context Rel.: N/A")

    faith_score = scores.get("faithfulness")
    faith_reason = scores.get("faithfulness_reasoning", "—")
    if faith_score is not None:
        print(f"  Faithfulness: {faith_score:.2f}  | {faith_reason}")
    else:
        print("  Faithfulness: N/A")

    ans_score = scores.get("answer_relevance")
    ans_reason = scores.get("answer_relevance_reasoning", "—")
    if ans_score is not None:
        print(f"  Answer Rel. : {ans_score:.2f}  | {ans_reason}")
    else:
        print("  Answer Rel. : N/A  (pipeline exited early — no relevant context found)")

    print(divider)

    answer = state.get("generated_answer")
    if answer:
        print("\n  ANSWER\n")
        for line in answer.strip().splitlines():
            print(f"  {line}")
    else:
        print("\n  No answer generated (context was not relevant to the query).")

    print(f"\n{divider}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG Evaluation & Observability Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Ingest documents from the data directory into ChromaDB before querying.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="The question to answer using the RAG pipeline.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    return parser.parse_args()


def run_query(query: str) -> RAGState:
    """Build the graph and invoke it for a single query."""
    graph = build_graph()
    initial_state: RAGState = {
        "query": query,
        "retrieved_docs": [],
        "generated_answer": None,
        "triad_scores": {},
        "loop_count": 0,
        "rewritten_query": None,
    }
    logger.info("Invoking RAG pipeline for query: '%s'", query[:100])
    final_state: RAGState = graph.invoke(initial_state)
    return final_state


def main() -> None:
    args = parse_args()
    log_level = logging.DEBUG if args.verbose else logging.INFO
    configure_logging(level=log_level)

    settings = get_settings()

    if not args.ingest and not args.query:
        print("Nothing to do. Pass --ingest, --query, or both. Use --help for usage.")
        sys.exit(0)

    if args.ingest:
        logger.info("Starting ingestion from '%s'...", settings.data_dir)
        count = ingest()
        print(f"Ingestion complete. {count} chunk(s) upserted to ChromaDB.")

    if args.query:
        final_state = run_query(args.query)
        _print_report(final_state)


if __name__ == "__main__":
    main()
