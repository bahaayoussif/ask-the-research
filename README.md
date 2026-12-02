# Ask the Research

**Portfolio role:** AI Engineer

Ask a question about research papers. The service retrieves the most relevant abstracts and answers with numbered citations to them.

Stack: Python, FastAPI, React (Vite).

## Run it

Backend (Python 3.10+):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend (Node 18+), in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server forwards `/api` calls to the backend on port 8000.
Interactive API docs are at http://localhost:8000/docs.

Tests:

```bash
cd backend && pytest
```

## Run it with Docker

```bash
docker compose up --build
```

Open http://localhost:8080 (API docs at http://localhost:8000/docs). The
Docker files were written carefully but could not be built in the environment
that produced this project, so treat the first build as a test.

## How it works

- `app/rag.py`: TF-IDF index, retrieval, extractive answers, retrieval evaluation.
- `app/llm.py`: optional answer writing by an open-source model through Ollama.
- `app/main.py`: `POST /api/ask`, `GET /api/search`, `GET /api/evaluate`, `GET /api/meta`.

## Use real data

The project runs immediately on a small bundled sample. To switch to real data:

Download the **arXiv Dataset** metadata snapshot (Kaggle).

```bash
cd backend
python scripts/build_from_arxiv.py --snapshot /path/to/arxiv-metadata-oai-snapshot.json --category cs.LG --limit 20000
uvicorn app.main:app --reload
```

Optional open-source language model, served locally by [Ollama](https://ollama.com):

```bash
ollama pull llama3.2
LLM_ENABLED=1 uvicorn app.main:app --reload
```

Any Ollama model works: set `LLM_MODEL`. With Docker: `LLM_ENABLED=1 docker compose --profile llm up --build`, then `docker compose exec ollama ollama pull llama3.2`.

Without it, answers are the most relevant sentences quoted from the sources.

## What is real and what is not

- The 14 bundled abstracts are **fictional**, written for this demo. Their 'findings' are not real research.
- TF-IDF matches words, not meaning. Dense embeddings would retrieve better on paraphrased questions; this keeps the project dependency-light.
- The retrieval score (`/api/evaluate`) is measured on ten questions written for the sample abstracts, so it is a smoke test, not a benchmark.
- It indexes abstracts only, not full papers. The language-model path was not exercised by the tests (it needs a running Ollama).
