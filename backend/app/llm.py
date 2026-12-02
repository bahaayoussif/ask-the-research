"""Optional answer writing with an open-source model served by Ollama.

Enable it with LLM_ENABLED=1. Defaults: Ollama on this machine and the llama3.2
model. Override with LLM_BASE_URL and LLM_MODEL; any server that speaks the
OpenAI chat format works. With it off, answers are extractive. Not exercised by
the tests: it needs a running model server.
"""
from __future__ import annotations

import os

import httpx

SYSTEM = ("Answer the question using only the numbered sources. Cite sources inline like [1]. "
          "If the sources do not contain the answer, say so. Keep it under 120 words.")


def enabled() -> bool:
    return os.getenv("LLM_ENABLED", "").lower() in ("1", "true", "yes")


def answer(question: str, hits: list[dict]) -> str | None:
    sources = "\n\n".join(f"[{n}] {h['title']}\n{h['abstract']}" for n, h in enumerate(hits, start=1))
    try:
        res = httpx.post(
            os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY', 'ollama')}"},
            json={"model": os.getenv("LLM_MODEL", "llama3.2"), "temperature": 0.1,
                  "messages": [{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"}]},
            timeout=120,
        )
        res.raise_for_status()
        return res.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
