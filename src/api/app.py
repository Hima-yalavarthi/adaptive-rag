"""Local web demo for adaptive RAG.

Run with `python -m src.api`. The first question loads the retrieval,
reranker, and NLI models, so it is slower than later ones. Generation uses
the local Ollama server.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.generation.prompts import INSUFFICIENT_EVIDENCE

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Adaptive RAG")


class AskRequest(BaseModel):
    """Question submitted to the local demo."""
    question: str = Field(min_length=1, max_length=500)


def get_rag():
    """Build the adaptive pipeline once. Tests can set app.state.rag instead."""
    existing = getattr(app.state, "rag", None)
    if existing is not None:
        return existing
    from src.generation.llm import OllamaGenerator
    from src.pipeline.baseline import BaselineRAG
    from src.reranking.cross_encoder import CrossEncoderReranker
    from src.retrieval.search import FaissRetriever
    from src.verification.nli import NLIVerifier

    app.state.rag = BaselineRAG(
        FaissRetriever(split="validation"),
        OllamaGenerator(),
        top_k=5,
        reranker=CrossEncoderReranker(),
        candidate_k=20,
        verifier=NLIVerifier(),
        max_retries=1,
    )
    return app.state.rag


@app.get("/")
def index() -> FileResponse:
    """Serve the demo page."""
    return FileResponse(STATIC / "index.html")


@app.post("/api/ask")
def ask(body: AskRequest) -> dict:
    """Run adaptive RAG on one question and return JSON."""
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Enter a question.")
    try:
        result = get_rag().answer(question)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    confidence = result.confidence
    verification = getattr(result, "verification", None)
    answer = result.answer
    abstained = bool(result.abstained_by_verifier) or answer.strip().lower() == INSUFFICIENT_EVIDENCE
    return {
        "question": result.question,
        "answer": answer,
        "abstained": abstained,
        "attempts": result.attempts,
        "confidence": None if confidence is None else round(confidence.score, 4),
        "calibrated": None if confidence is None else round(confidence.calibrated, 4),
        "raw_score": None if confidence is None else round(confidence.score, 4),
        "accepted": None if confidence is None else confidence.accept,
        "entailment": None if verification is None else round(verification.entailment, 4),
        "contradiction": None if verification is None else round(verification.contradiction, 4),
        "seconds": round(result.total_s, 2),
        "evidence": [
            {
                "title": hit.chunk["title"],
                "text": hit.chunk["text"],
                "cited": (i + 1) in result.citations,
            }
            for i, hit in enumerate(result.evidence)
        ],
    }
