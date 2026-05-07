# RAG Evaluation & Observability Tool

A modular, production-ready RAG pipeline with a self-correcting evaluation loop
implemented using **LangChain**, **LangGraph**, **ChromaDB**, and **Google Gemini**
(`gemini-2.5-flash` for chat, `gemini-embedding-001` for embeddings).

The system evaluates every response against the **RAG Triad** (Context Relevance,
Faithfulness, Answer Relevance) and automatically retries generation when the
faithfulness score falls below the configured threshold.

---

## Project Structure

```
rag_eval_tool/
├── data/                        # Drop your .txt files here
│   └── sample.txt
├── src/
│   ├── config.py                # Pydantic BaseSettings + logging setup
│   ├── ingest.py                # Load, chunk, upsert to ChromaDB (idempotent)
│   ├── retriever.py             # ChromaDB retriever factory
│   ├── graph/
│   │   ├── state.py             # RAGState (TypedDict) + evaluator output models
│   │   ├── nodes.py             # All LangGraph node functions
│   │   └── graph.py            # StateGraph assembly + conditional edges
│   └── evaluators/
│       ├── context_relevance.py
│       ├── faithfulness.py
│       └── answer_relevance.py
├── main.py                      # CLI entry point
├── requirements.txt
└── .env.example
```

---

## Pipeline Workflow

```
retrieve → grade_context
                ├─ [relevant]  → generate → grade_faithfulness
                │                               ├─ [faithful | max retries] → grade_answer_relevance → END
                │                               └─ [not faithful] → rewrite → generate (loop)
                └─ [irrelevant] → END (no answer)
```

---

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Edit .env and set your GOOGLE_API_KEY (get one at https://aistudio.google.com/apikey)
```

---

## Usage

### Ingest documents

Place `.txt` files in the `data/` directory, then run:

```bash
python main.py --ingest
```

This chunks each file and upserts the chunks into a local ChromaDB collection.
Re-running ingestion on the same files is safe — chunks are identified by a
content hash, so no duplicates are created.

### Ask a question

```bash
python main.py --query "What is the RAG Triad?"
```

### Ingest and query in one step

```bash
python main.py --ingest --query "How does self-correcting RAG work?"
```

### Enable verbose logging

```bash
python main.py --query "..." --verbose
```

---

## Sample Output

```
============================================================
  RAG EVALUATION REPORT
============================================================
  Query       : What is the RAG Triad?
  Loop count  : 0
============================================================
  Context Rel.: 0.95  | All chunks directly address the RAG Triad topic
  Faithfulness: 0.92  | Every claim traces back to explicit context sentences
  Answer Rel. : 0.88  | Answer directly and completely addresses the question
============================================================

  ANSWER

  The RAG Triad is a three-part evaluation framework for RAG systems:
  1. Context Relevance — are the retrieved chunks relevant to the query?
  2. Faithfulness — is the answer grounded in the context (no hallucinations)?
  3. Answer Relevance — does the answer actually address the user's question?

============================================================
```

---

## Configuration

All settings can be overridden via environment variables or `.env`:

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | *(required)* | Google Gemini API key |
| `GEMINI_CHAT_MODEL` | `gemini-2.5-flash` | Gemini chat model used for generation + grading |
| `GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Gemini embedding model |
| `CHROMA_PERSIST_PATH` | `./chroma_db` | ChromaDB storage directory |
| `DATA_DIR` | `./data` | Directory containing `.txt` source files |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between adjacent chunks |
| `RETRIEVER_K` | `4` | Number of chunks to retrieve per query |
| `MAX_FAITHFULNESS_RETRIES` | `3` | Max rewrite attempts before accepting |
| `CONTEXT_RELEVANCE_THRESHOLD` | `0.5` | Min score to proceed to generation |
| `FAITHFULNESS_THRESHOLD` | `0.7` | Min score to skip rewrite |
| `ANSWER_RELEVANCE_THRESHOLD` | `0.5` | Reported for observability only |

---

## Design Decisions

- **`TypedDict` for graph state** — LangGraph's reducers and checkpointing are
  designed around `TypedDict`. Using Pydantic `BaseModel` directly as state causes
  serialization issues at runtime.

- **`with_structured_output`** — Each evaluator uses `ChatGoogleGenerativeAI.with_structured_output(Model)`
  rather than manual JSON parsing. This delegates retry-on-malformed-output to the SDK
  and uses Gemini's native function-calling for reliable JSON.

- **Idempotent ingestion** — Each chunk gets a stable ID derived from a SHA-256
  hash of its content. Calling `--ingest` multiple times on unchanged files is a no-op.

- **`reasoning` on every score** — The LLM judge returns a human-readable explanation
  alongside every numeric score, making the evaluation report self-explanatory.

- **Rewrite without re-retrieval** — The `rewrite` node regenerates the answer with
  a stricter grounding instruction using the *already-retrieved* context. This avoids
  the latency cost of an extra retrieval call on each retry.
