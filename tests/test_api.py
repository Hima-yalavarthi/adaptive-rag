from fastapi.testclient import TestClient

from src.api.app import app
from src.generation.prompts import INSUFFICIENT_EVIDENCE
from src.retrieval.search import SearchHit
from src.verification.confidence import ConfidenceResult


class _FakeRAG:
    def __init__(self, answer: str, accept: bool = True):
        self.answer_text = answer
        self.accept = accept

    def answer(self, question: str):
        class Result:
            pass

        result = Result()
        result.question = question
        result.answer = self.answer_text
        result.citations = [1]
        result.attempts = 2
        result.total_s = 1.25
        result.abstained_by_verifier = not self.accept
        result.confidence = ConfidenceResult(
            score=0.91,
            threshold=0.35,
            entailment=0.8,
            retrieval=0.7,
            citation_bonus=1.0,
            accept=self.accept,
            calibrated=0.412,
        )
        result.evidence = [
            SearchHit(score=1.2, chunk={"title": "Ed Wood", "sent_id": 0, "text": "Ed Wood is a film."})
        ]
        return result


def test_ask_returns_calibrated_confidence():
    app.state.rag = _FakeRAG("Tim Burton")
    client = TestClient(app)
    response = client.post("/api/ask", json={"question": "Who directed Ed Wood?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Tim Burton"
    assert body["confidence"] == 0.91
    assert body["calibrated"] == 0.412
    assert body["abstained"] is False
    assert body["evidence"][0]["cited"] is True


def test_ask_marks_an_abstention():
    app.state.rag = _FakeRAG(INSUFFICIENT_EVIDENCE, accept=False)
    client = TestClient(app)
    response = client.post("/api/ask", json={"question": "  "})
    assert response.status_code == 400
    response = client.post("/api/ask", json={"question": "Unknown?"})
    assert response.json()["abstained"] is True


def test_home_page_loads():
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "Adaptive RAG" in response.text
