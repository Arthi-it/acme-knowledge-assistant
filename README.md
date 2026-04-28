# Acme Knowledge Assistant

A small RAG app for the fictional brand **Acme Co.**

This project builds a retrieval-augmented generation pipeline with:
- corpus generation for ~1,500 short Acme documents
- incremental ingestion and chunking
- FAISS dense search + BM25 hybrid retrieval
- metadata filtering by `source`, `sentiment`, and `date range`
- a `POST /ask` API and a tiny Streamlit UI
- grounded answers with citations and refusal behavior when unsupported
- evaluation script for basic retrieval testing

## Files

- `app/generator.py` — generates the corpus in `data/raw_docs.json`
- `app/ingest.py` — ingests new docs, chunks text, embeds chunks, updates FAISS and metadata
- `app/retriever.py` — hybrid dense + BM25 search and filter application
- `app/rag.py` — answers questions by retrieving context and calling the LLM
- `app/main.py` — FastAPI server exposing `POST /ask`
- `app/ui.py` — Streamlit interface for interactive queries
- `app/evaluator.py` — simple eval runner for hand-written Q&A pairs
- `data/raw_docs.json` — generated corpus of Acme documents
- `data/faiss_index/` — stored FAISS index files
- `data/processed/meta.pkl` — stored ingestion metadata
- `eval/eval_set.json` — Eval questions and expected keywords

## Requirements

### Recommended: Using `uv`

Install `uv` (a fast Python package manager):

```bash
pip install uv
```

Then sync dependencies:

```bash
uv sync
```

### Alternative: Using pip

If you prefer pip, install dependencies with:

```bash
pip install -r requirement.txt
```

or using `pyproject.toml`:

```bash
pip install .
```

## Environment

The app uses the Groq-compatible OpenAI client in `app/rag.py`.
Create a `.env` file with:

```ini
GROQ_API_KEY=your_groq_api_key_here
```

## Generate the corpus

If the corpus does not exist or if you want to regenerate it:

```bash
python app/generator.py
```

This writes `data/raw_docs.json` with docs that include:
- `id`
- `source`
- `posted_at`
- `author`
- `body`
- `url`
- `sentiment`

## Ingest documents

Run ingestion to chunk, embed, and index new documents:

```bash
python app/ingest.py
```

This script supports **incremental ingestion**. On repeated runs, it detects existing docs and only processes new ones.

## Run the API

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

The endpoint is:

- `POST /ask`

### Request body

Only `question` is required. Optional filters are supported.

```json
{
  "question": "What negative feedback did Acme receive?",
  "source": "twitter",
  "sentiment": "negative",
  "start_date": "2026-04-01",
  "end_date": "2026-04-28",
  "mode": "qa"
}
```

### Request field behavior

- `question` — required question text
- `source` — optional filter by `twitter`, `news`, or `blog`
- `sentiment` — optional filter by `positive`, `negative`, or `neutral`
- `start_date` / `end_date` — optional ISO date filters
- `mode` — optional; default is `qa`, also supports `summary` and `compare`

### Response body

Example response:

```json
{
  "answer": "Acme received negative feedback about customer service and pricing.",
  "citations": ["doc-id-123", "doc-id-456"],
  "retrieved_count": 5
}
```

- `answer` — the generated answer based on retrieved corpus context
- `citations` — IDs of docs used to ground the answer
- `retrieved_count` — number of matching docs after filters

## Streamlit UI

For a simple UI, run:

```bash
streamlit run app/ui.py
```

This page sends queries to `http://localhost:8000/ask` and displays the answer, citation IDs, and retrieval count.

## Evaluation

Run the eval script to verify retrieval and citation behavior:

```bash
python app/evaluator.py
```

The evaluation uses `eval/eval_set.json` to run sample questions and report hit rate.

## How the system works

1. `app/generator.py` creates a synthetic Acme doc corpus.
2. `app/ingest.py` reads `data/raw_docs.json`, chunks `body`, embeds chunks, and stores them in FAISS.
3. `app/retriever.py` performs hybrid retrieval by combining dense vector similarity with BM25 keyword scores.
4. Filters are applied by `source`, `sentiment`, and date range.
5. `app/rag.py` builds a prompt using retrieved chunks and calls the LLM, returning a grounded answer with citations.

## Notes

- The project is designed to satisfy the assignment requirement for a public repo with a README and a corpus or corpus generator.
- The corpus generator is included in `app/generator.py` and the generated corpus is stored in `data/raw_docs.json`.
- Incremental ingestion is supported by tracking processed document IDs in `data/processed/meta.pkl`.
- Hybrid retrieval helps balance semantic similarity and exact keyword relevance.

## Example curl

```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What did Twitter say about Acme pricing?",
    "source": "twitter",
    "sentiment": "negative",
    "start_date": "2026-04-01",
    "end_date": "2026-04-28",
    "mode": "qa"
  }'
```

This README should provide the required usage instructions and clearly document the corpus generation path.
