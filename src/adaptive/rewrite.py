"""Second-pass retrieval queries for adaptive retry.

The first pass searches with the raw question. If that answer is rejected,
the next search keeps the question and adds the rejected answer (when it is
not yes/no) plus the article titles already in hand, so retrieval looks for
the missing hop instead of repeating the same sentences.
"""

from __future__ import annotations

from src.retrieval.search import SearchHit

_SKIP_ANSWERS = frozenset({"", "yes", "no", "insufficient evidence"})


def rewrite_query(question: str, rejected_answer: str, hits: list[SearchHit]) -> str:
    """Build a wider query from the question, a rejected answer, and seen titles."""
    titles: list[str] = []
    for hit in hits:
        title = str(hit.chunk.get("title", "")).strip()
        if title and title not in titles:
            titles.append(title)

    parts = [question.strip()]
    answer = (rejected_answer or "").strip()
    if answer.lower() not in _SKIP_ANSWERS:
        parts.append(answer)
    if titles:
        parts.append(" ".join(titles[:4]))

    rewritten = " ".join(part for part in parts if part)
    if rewritten == question.strip():
        return f"{question.strip()} supporting evidence"
    return rewritten
