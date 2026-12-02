from fastapi.testclient import TestClient

from app import rag
from app.main import app

client = TestClient(app)

PAPERS = [
    {"id": "a", "title": "Cats and sleep", "abstract": "Cats sleep for most of the day. Kittens sleep even longer than adult cats."},
    {"id": "b", "title": "Bridges in wind", "abstract": "Suspension bridges can oscillate in strong wind. Dampers reduce the oscillation."},
]


def test_search_ranks_relevant_paper_first():
    index = rag.PaperIndex(PAPERS)
    assert index.search("how long do cats sleep")[0]["id"] == "a"
    assert index.search("zzzz qqqq") == []


def test_extractive_answer_cites_source():
    out = rag.PaperIndex(PAPERS).answer("Why do bridges oscillate in wind?", use_llm=False)
    assert out["method"] == "extractive" and "[1]" in out["answer"]
    assert out["citations"][0]["id"] == "b"


def test_ask_endpoint_and_validation():
    body = client.post("/api/ask", json={"question": "Is semantic caching safe for language model requests?"}).json()
    assert body["citations"][0]["id"] == "sample-0010" and "[" in body["answer"]
    assert client.post("/api/ask", json={"question": "a"}).status_code == 422


def test_retrieval_quality_on_sample_questions():
    report = client.get("/api/evaluate").json()
    assert report["questions"] == 10 and report["hit_rate"] >= 0.9
