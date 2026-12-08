"""Standard / Reranked / Verified / Adaptive RAG.

- Standard RAG: take the FAISS top-k sentences.
- Reranked RAG (--rerank): take the FAISS top candidate-k, rerank with a
  cross-encoder, keep the top-k.
- Verified RAG (--verify): after generation, NLI-check the answer against
  evidence and abstain when confidence is below the threshold.
- Adaptive RAG (--adaptive): verified RAG that, before abstaining, rewrites
  the query and retrieves a wider candidate pool, once by default.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Any

from src.adaptive.rewrite import rewrite_query
from src.generation.llm import GeneratedAnswer, OllamaGenerator
from src.generation.prompts import INSUFFICIENT_EVIDENCE
from src.ingestion.load_hotpotqa import load_hotpotqa_local
from src.reranking.cross_encoder import CrossEncoderReranker
from src.retrieval.search import FaissRetriever, SearchHit
from src.verification.confidence import DEFAULT_THRESHOLD, ConfidenceResult, score_confidence
from src.verification.nli import NLIVerifier, VerificationResult


@dataclass
class RAGResult:
    """One question's retrieval, answer, verification, and timing."""
    question: str
    answer: str
    citations: list[int]
    evidence: list[SearchHit]
    retrieval_s: float
    generation_s: float
    generated: GeneratedAnswer
    rerank_s: float = 0.0
    verify_s: float = 0.0
    verification: VerificationResult | None = None
    confidence: ConfidenceResult | None = None
    abstained_by_verifier: bool = False
    raw_answer: str = ""
    attempts: int = 1
    queries: list[str] = field(default_factory=list)

    @property
    def total_s(self) -> float:
        return self.retrieval_s + self.rerank_s + self.generation_s + self.verify_s


class BaselineRAG:
    """Retrieve, rerank, generate, verify, and optionally retry once."""
    def __init__(
        self,
        retriever: FaissRetriever,
        generator: OllamaGenerator,
        top_k: int = 5,
        reranker: CrossEncoderReranker | None = None,
        candidate_k: int = 20,
        verifier: NLIVerifier | None = None,
        confidence_threshold: float = DEFAULT_THRESHOLD,
        max_retries: int = 0,
        max_candidate_k: int = 40,
    ):
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k
        self.reranker = reranker
        self.candidate_k = max(candidate_k, top_k)
        self.verifier = verifier
        self.confidence_threshold = confidence_threshold
        self.max_retries = max(0, max_retries)
        self.max_candidate_k = max(self.candidate_k, max_candidate_k)

    def answer(self, question: str, example_id: str | None = None) -> RAGResult:
        fetch_k = self.candidate_k if self.reranker else self.top_k
        query = question
        pool: list[SearchHit] = []
        queries: list[str] = []
        retrieval_s = rerank_s = verify_s = 0.0
        prompt_tokens = completion_tokens = 0
        generation_s = 0.0
        result: RAGResult | None = None

        for attempt in range(self.max_retries + 1):
            queries.append(query)
            start = time.perf_counter()
            fresh = self.retriever.search(query, top_k=fetch_k, example_id=example_id)
            retrieval_s += time.perf_counter() - start
            pool = _merge_hits(pool, fresh)

            if self.reranker:
                start = time.perf_counter()
                hits = self.reranker.rerank(question, pool, top_k=self.top_k)
                rerank_s += time.perf_counter() - start
            else:
                hits = _prefer_fresh(fresh, pool, self.top_k)

            generated = self.generator.generate(question, [h.chunk for h in hits])
            generation_s += generated.latency_s
            prompt_tokens += generated.prompt_tokens
            completion_tokens += generated.completion_tokens

            answer = generated.answer
            citations = list(generated.citations)
            verification = None
            confidence = None
            abstained = False
            if self.verifier and not generated.is_insufficient:
                verification = self.verifier.verify(
                    question, generated.answer, [h.chunk for h in hits], generated.citations
                )
                verify_s += verification.latency_s
                confidence = score_confidence(
                    verification,
                    hits,
                    generated.citations,
                    threshold=self.confidence_threshold,
                )
                if confidence.reject:
                    answer = INSUFFICIENT_EVIDENCE
                    citations = []
                    abstained = True

            generated = GeneratedAnswer(
                answer=generated.answer,
                citations=list(generated.citations),
                cited_chunks=generated.cited_chunks,
                latency_s=generation_s,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                raw=generated.raw,
            )
            result = RAGResult(
                question=question,
                answer=answer,
                citations=citations,
                evidence=hits,
                retrieval_s=retrieval_s,
                rerank_s=rerank_s,
                generation_s=generation_s,
                verify_s=verify_s,
                generated=generated,
                verification=verification,
                confidence=confidence,
                abstained_by_verifier=abstained,
                raw_answer=generated.answer,
                attempts=attempt + 1,
                queries=list(queries),
            )
            needs_retry = abstained or generated.is_insufficient
            if attempt >= self.max_retries or not needs_retry:
                break
            query = rewrite_query(question, generated.answer, hits)
            fetch_k = min(max(fetch_k * 2, fetch_k + self.top_k), self.max_candidate_k)

        assert result is not None
        return result


def _hit_key(hit: SearchHit) -> tuple[str, str, int | str]:
    chunk = hit.chunk
    return (str(chunk.get("title", "")), str(chunk.get("text", "")), chunk.get("sent_id", ""))


def _prefer_fresh(fresh: list[SearchHit], pool: list[SearchHit], top_k: int) -> list[SearchHit]:
    """Without a reranker, show the newest sentences first, then backfill."""
    chosen: list[SearchHit] = []
    seen: set[tuple[str, str, int | str]] = set()
    for hit in fresh + pool:
        key = _hit_key(hit)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(hit)
        if len(chosen) >= top_k:
            break
    return chosen


def _merge_hits(previous: list[SearchHit], fresh: list[SearchHit]) -> list[SearchHit]:
    """Keep earlier hits, then append new sentences from the latest search."""
    merged: list[SearchHit] = []
    seen: set[tuple[str, str, int | str]] = set()
    for hit in previous + fresh:
        key = _hit_key(hit)
        if key in seen:
            continue
        seen.add(key)
        merged.append(hit)
    return merged


def gold_facts(example: dict[str, Any]) -> set[tuple[str, int]]:
    """Return gold supporting facts as (title, sentence id) pairs."""
    facts = example["supporting_facts"]
    return set(zip(facts["title"], facts["sent_id"]))


def find_example(split: str, example_id: str | None, index: int | None) -> dict[str, Any]:
    """Load one curated HotpotQA example by id or by index."""
    examples = load_hotpotqa_local(split)
    if example_id is not None:
        for ex in examples:
            if ex["id"] == example_id:
                return ex
        raise ValueError(f"example_id {example_id} not found in {split}")
    return examples[index]


def print_result(result: RAGResult, example: dict[str, Any] | None) -> None:
    """Print the answer, evidence, and gold comparison for the CLI."""
    gold = gold_facts(example) if example else set()

    print(f"Question: {result.question}")
    print(f"Answer:   {result.answer}")
    if result.attempts > 1:
        print(f"Attempts: {result.attempts}  (retried before the final answer)")
    if result.abstained_by_verifier:
        print(f"Raw LLM:  {result.raw_answer}  (abstained by verifier)")
    if example:
        print(f"Gold:     {example['answer']}")
    parts = [f"retrieval {result.retrieval_s:.2f}s"]
    if result.rerank_s:
        parts.append(f"rerank {result.rerank_s:.2f}s")
    parts.append(f"generation {result.generation_s:.2f}s")
    if result.verify_s:
        parts.append(f"verify {result.verify_s:.2f}s")
    print(f"Time:     {' + '.join(parts)}")

    if result.confidence is not None and result.verification is not None:
        c, v = result.confidence, result.verification
        decision = "ACCEPT" if c.accept else "ABSTAIN"
        print(
            f"Verify:   {decision}  calibrated={c.calibrated:.0%} "
            f"(raw={c.score:.3f}, cutoff={c.threshold:.2f} on the raw score; "
            f"entail={v.entailment:.3f} "
            f"contradict={v.contradiction:.3f} neutral={v.neutral:.3f})"
        )
        print(f"Hypothesis: {v.hypothesis}")

    print(f"\nRetrieved evidence (top {len(result.evidence)}; * = cited by model, G = gold supporting fact):")
    for i, hit in enumerate(result.evidence, start=1):
        c = hit.chunk
        cited = "*" if i in (result.generated.citations if result.abstained_by_verifier else result.citations) else " "
        is_gold = "G" if (c["title"], c["sent_id"]) in gold else " "
        print(f" {cited}{is_gold} [{i}] {hit.score:.3f} ({c['title']}) {c['text']}")

    if example:
        found = {(h.chunk["title"], h.chunk["sent_id"]) for h in result.evidence} & gold
        print(f"\nGold supporting facts retrieved: {len(found)}/{len(gold)}")


def main() -> None:
    """Command-line entry point for one question."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--question", help="Ask any question over the whole split.")
    source.add_argument("--example-id", help="Use the question from this HotpotQA example.")
    source.add_argument("--index", type=int, help="Use the question from the N-th example in the split.")
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rerank", action="store_true", help="Rerank candidates with a cross-encoder.")
    parser.add_argument("--candidate-k", type=int, default=20, help="Candidates retrieved before reranking.")
    parser.add_argument("--verify", action="store_true", help="Verify the answer with NLI and abstain if weak.")
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Verified RAG that rewrites the query and retrieves more before abstaining.",
    )
    parser.add_argument("--max-retries", type=int, default=1, help="Retry limit used with --adaptive.")
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Abstain when confidence is below this (default: {DEFAULT_THRESHOLD}).",
    )
    parser.add_argument(
        "--scope",
        choices=("example", "global"),
        default="example",
        help="For dataset questions: search only that example's context (example) or the whole split (global).",
    )
    args = parser.parse_args()
    if args.adaptive:
        args.verify = True
        args.rerank = True

    example = None
    question = args.question
    example_filter = None
    if args.question is None:
        example = find_example(args.split, args.example_id, args.index)
        question = example["question"]
        if args.scope == "example":
            example_filter = example["id"]

    rag = BaselineRAG(
        FaissRetriever(split=args.split),
        OllamaGenerator(),
        top_k=args.top_k,
        reranker=CrossEncoderReranker() if args.rerank else None,
        candidate_k=args.candidate_k,
        verifier=NLIVerifier() if args.verify else None,
        confidence_threshold=args.confidence_threshold,
        max_retries=args.max_retries if args.adaptive else 0,
    )
    print_result(rag.answer(question, example_id=example_filter), example)


if __name__ == "__main__":
    main()
