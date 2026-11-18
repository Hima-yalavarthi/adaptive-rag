from src.adaptive.rewrite import rewrite_query
from src.generation.llm import GeneratedAnswer
from src.generation.prompts import INSUFFICIENT_EVIDENCE
from src.pipeline.baseline import BaselineRAG
from src.retrieval.search import SearchHit
from src.verification.nli import VerificationResult

CHUNKS = [
    {"title": "Laleli Mosque", "sent_id": 0, "text": "The Laleli Mosque is in Laleli."},
    {"title": "Esma Sultan Mansion", "sent_id": 0, "text": "The Esma Sultan Mansion is in Ortakoy."},
    {"title": "Istanbul", "sent_id": 1, "text": "Laleli and Ortakoy are different neighborhoods."},
]


class ScriptedGenerator:
    def __init__(self, answers: list[str]):
        self.answers = answers
        self.calls = 0

    def generate(self, question, chunks):
        answer = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        return GeneratedAnswer(answer=answer, citations=[1], cited_chunks=list(chunks), latency_s=0.1)


class PoolRetriever:
    def __init__(self):
        self.calls = []

    def search(self, query, *, top_k=5, example_id=None):
        self.calls.append((query, top_k, example_id))
        return [SearchHit(score=1.0 - i / 10, chunk=c) for i, c in enumerate(CHUNKS[:top_k])]


class RejectYes:
    """Accept only the answer 'no'. Everything else is a contradiction."""

    def verify(self, question, answer, chunks, citations=None):
        ok = answer.strip().lower() == "no"
        return VerificationResult(
            supported=ok,
            entailment=0.9 if ok else 0.1,
            contradiction=0.05 if ok else 0.85,
            neutral=0.05,
            premise="p",
            hypothesis="h",
            used_citations=bool(citations),
            latency_s=0.01,
        )


def test_rewrite_adds_span_answer_and_titles():
    hits = [SearchHit(score=1.0, chunk=CHUNKS[0]), SearchHit(score=0.9, chunk=CHUNKS[1])]
    query = rewrite_query("Where is the mansion?", "Ortakoy", hits)
    assert query.startswith("Where is the mansion?")
    assert "Ortakoy" in query
    assert "Laleli Mosque" in query
    assert "Esma Sultan Mansion" in query


def test_rewrite_skips_yes_no_but_still_changes_the_query():
    hits = [SearchHit(score=1.0, chunk=CHUNKS[0])]
    query = rewrite_query("Same neighborhood?", "yes", hits)
    assert "yes" not in query.split()
    assert "Laleli Mosque" in query
    assert query != "Same neighborhood?"


def test_adaptive_retries_once_then_keeps_the_supported_answer():
    retriever = PoolRetriever()
    generator = ScriptedGenerator(["yes", "no"])
    rag = BaselineRAG(
        retriever,
        generator,
        top_k=2,
        reranker=None,
        candidate_k=2,
        verifier=RejectYes(),
        confidence_threshold=0.45,
        max_retries=1,
        max_candidate_k=4,
    )
    result = rag.answer("Same neighborhood?", example_id="ex1")

    assert result.answer == "no"
    assert result.attempts == 2
    assert result.abstained_by_verifier is False
    assert generator.calls == 2
    assert len(retriever.calls) == 2
    assert retriever.calls[0][0] == "Same neighborhood?"
    assert retriever.calls[1][0] != retriever.calls[0][0]
    assert retriever.calls[1][1] > retriever.calls[0][1]
    assert retriever.calls[0][2] == "ex1"


def test_adaptive_abstains_when_the_retry_is_still_rejected():
    rag = BaselineRAG(
        PoolRetriever(),
        ScriptedGenerator(["yes", "yes"]),
        top_k=2,
        verifier=RejectYes(),
        confidence_threshold=0.45,
        max_retries=1,
    )
    result = rag.answer("Same neighborhood?")
    assert result.answer == INSUFFICIENT_EVIDENCE
    assert result.raw_answer == "yes"
    assert result.abstained_by_verifier is True
    assert result.attempts == 2


def test_adaptive_does_not_retry_a_supported_first_answer():
    retriever = PoolRetriever()
    generator = ScriptedGenerator(["no", "yes"])
    rag = BaselineRAG(
        retriever,
        generator,
        top_k=2,
        verifier=RejectYes(),
        confidence_threshold=0.45,
        max_retries=1,
    )
    result = rag.answer("Same neighborhood?")
    assert result.answer == "no"
    assert result.attempts == 1
    assert generator.calls == 1
    assert len(retriever.calls) == 1
