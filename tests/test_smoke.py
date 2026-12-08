"""End-to-end smoke test on a hand-made sample. No Ollama and no model downloads."""

from src.generation.llm import GeneratedAnswer
from src.generation.prompts import INSUFFICIENT_EVIDENCE
from src.pipeline.baseline import BaselineRAG
from src.retrieval.search import SearchHit
from src.verification.nli import VerificationResult

SAMPLE = [
    {"title": "Laleli Mosque", "sent_id": 0, "text": "The Laleli Mosque is in the Laleli neighborhood."},
    {"title": "Esma Sultan Mansion", "sent_id": 0, "text": "The Esma Sultan Mansion is in Ortakoy."},
]


class SampleRetriever:
    def search(self, query, *, top_k=5, example_id=None):
        return [SearchHit(score=1.0 - i / 10, chunk=c) for i, c in enumerate(SAMPLE[:top_k])]


class SampleReranker:
    def rerank(self, query, hits, top_k):
        return list(hits)[:top_k]


class ScriptedGenerator:
    def __init__(self, answers):
        self.answers = answers
        self.calls = 0

    def generate(self, question, chunks):
        answer = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        return GeneratedAnswer(
            answer=answer,
            citations=[1],
            cited_chunks=list(chunks),
            latency_s=0.01,
            prompt_tokens=12,
            completion_tokens=2,
        )


class RejectYes:
    def verify(self, question, answer, chunks, citations=None):
        ok = answer.strip().lower() == "no"
        return VerificationResult(
            supported=ok,
            entailment=0.8 if ok else 0.1,
            contradiction=0.1 if ok else 0.8,
            neutral=0.1,
            premise=chunks[0]["text"],
            hypothesis=answer,
            used_citations=bool(citations),
            latency_s=0.01,
        )


def test_smoke_pipeline_returns_a_supported_answer():
    rag = BaselineRAG(
        SampleRetriever(),
        ScriptedGenerator(["no"]),
        top_k=2,
        reranker=SampleReranker(),
        candidate_k=2,
        verifier=RejectYes(),
        confidence_threshold=0.2,
        max_retries=1,
    )
    result = rag.answer("Are they in the same neighborhood?", example_id="sample-1")

    assert result.answer == "no"
    assert result.citations == [1]
    assert len(result.evidence) == 2
    assert result.attempts == 1
    assert result.abstained_by_verifier is False
    assert result.confidence is not None
    assert result.total_s > 0


def test_smoke_pipeline_retries_then_withholds():
    rag = BaselineRAG(
        SampleRetriever(),
        ScriptedGenerator(["yes", "yes"]),
        top_k=2,
        reranker=SampleReranker(),
        candidate_k=2,
        verifier=RejectYes(),
        confidence_threshold=0.2,
        max_retries=1,
    )
    result = rag.answer("Are they in the same neighborhood?", example_id="sample-1")

    assert result.answer == INSUFFICIENT_EVIDENCE
    assert result.raw_answer == "yes"
    assert result.attempts == 2
    assert result.abstained_by_verifier is True
    assert result.queries[1] != result.queries[0]
    assert "Laleli Mosque" in result.queries[1]
