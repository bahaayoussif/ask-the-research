"""FastAPI service: ask a question, get an answer with cited papers."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import llm, rag

DATA = Path(__file__).resolve().parents[1] / "data"
REAL, SAMPLE = DATA / "papers.json", DATA / "sample_papers.json"

app = FastAPI(title="Ask the Research")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def papers_path() -> Path:
    if os.getenv("PAPERS_JSON"):
        return Path(os.environ["PAPERS_JSON"])
    return REAL if REAL.exists() else SAMPLE


@lru_cache
def index() -> rag.PaperIndex:
    return rag.PaperIndex.from_file(papers_path())


class Ask(BaseModel):
    question: str = Field(min_length=3)
    k: int = Field(4, ge=1, le=10)


@app.get("/api/meta")
def meta():
    return {"papers": len(index().papers), "is_sample": papers_path() == SAMPLE, "llm_enabled": llm.enabled()}


@app.post("/api/ask")
def ask(body: Ask):
    return index().answer(body.question, body.k)


@app.get("/api/search")
def search(q: str = Query(min_length=2), k: int = Query(5, ge=1, le=20)):
    return {"results": [{k2: v for k2, v in hit.items()} for hit in index().search(q, k)]}


@app.get("/api/evaluate")
def evaluate():
    """Retrieval quality on the bundled test questions (they refer to the sample papers)."""
    questions = json.loads((DATA / "sample_questions.json").read_text())
    return rag.evaluate(rag.PaperIndex.from_file(SAMPLE), questions)
