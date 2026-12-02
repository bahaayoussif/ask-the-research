"""Retrieval-augmented question answering over paper abstracts.

Retrieval is TF-IDF with cosine similarity: no GPU, no vector database, and easy
to reason about. Answers are extractive by default (the most relevant sentences,
each with a citation) and can be written by a language model when a key is set.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from . import llm

SENTENCE = re.compile(r"(?<=[.!?])\s+")


class PaperIndex:
    def __init__(self, papers: list[dict]):
        self.papers = papers
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(f"{p['title']}. {p['abstract']}" for p in papers)

    @classmethod
    def from_file(cls, path: Path) -> "PaperIndex":
        return cls(json.loads(Path(path).read_text()))

    def search(self, query: str, k: int = 5) -> list[dict]:
        scores = linear_kernel(self.vectorizer.transform([query]), self.matrix)[0]
        order = np.argsort(-scores)[:k]
        return [{**self.papers[i], "score": float(scores[i])} for i in order if scores[i] > 0]

    def _best_sentences(self, question: str, hits: list[dict], per_paper: int = 1, limit: int = 3) -> list[tuple[int, str]]:
        """Pick the sentences most similar to the question, tagged with their source number."""
        q = self.vectorizer.transform([question])
        scored = []
        for n, hit in enumerate(hits, start=1):
            sentences = [s.strip() for s in SENTENCE.split(hit["abstract"]) if len(s.split()) > 4]
            if not sentences:
                continue
            sims = linear_kernel(q, self.vectorizer.transform(sentences))[0]
            for i in np.argsort(-sims)[:per_paper]:
                scored.append((float(sims[i]) * (0.5 + hit["score"]), n, sentences[i]))
        scored.sort(reverse=True)
        return [(n, s) for _, n, s in scored[:limit]]

    def answer(self, question: str, k: int = 4, use_llm: bool = True) -> dict:
        hits = self.search(question, k)
        citations = [{"n": n, "id": h["id"], "title": h["title"], "score": round(h["score"], 3),
                      "categories": h.get("categories", "")} for n, h in enumerate(hits, start=1)]
        if not hits:
            return {"answer": "I could not find any papers related to that question.", "citations": [], "method": "none"}
        if use_llm and llm.enabled():
            text = llm.answer(question, hits)
            if text:
                return {"answer": text, "citations": citations, "method": "llm"}
        picked = self._best_sentences(question, hits)
        text = " ".join(f"{s} [{n}]" for n, s in picked) or f"The closest paper is \"{hits[0]['title']}\" [1]."
        return {"answer": text, "citations": citations, "method": "extractive"}


def evaluate(index: PaperIndex, questions: list[dict], k: int = 3) -> dict:
    """Retrieval quality: how often the known-relevant paper is in the top k, and its mean reciprocal rank."""
    hits, rr = 0, 0.0
    for q in questions:
        ids = [h["id"] for h in index.search(q["question"], k)]
        if q["relevant_id"] in ids:
            hits += 1
            rr += 1 / (ids.index(q["relevant_id"]) + 1)
    n = max(len(questions), 1)
    return {"questions": len(questions), "k": k, "hit_rate": hits / n, "mrr": rr / n}
