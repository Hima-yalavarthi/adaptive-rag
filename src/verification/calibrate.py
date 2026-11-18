"""Map the raw confidence blend onto a probability of being correct.

The map is an isotonic regression fit on verified-RAG questions 101–300.
The label is whether the raw answer was an exact match. Questions 301–500
were not used to fit it. Most raw scores land on the same probability,
because a higher raw score was not more often correct.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_PATH = Path(__file__).with_name("calibration.json")


@lru_cache(maxsize=1)
def _table() -> tuple[tuple[float, ...], tuple[float, ...]]:
    data = json.loads(_PATH.read_text(encoding="utf-8"))
    return tuple(data["x"]), tuple(data["y"])


def calibrate(raw_score: float) -> float:
    """Piecewise-constant isotonic map. Matches sklearn's clipped predict."""
    xs, ys = _table()
    score = float(raw_score)
    if score <= xs[0]:
        return float(ys[0])
    if score >= xs[-1]:
        return float(ys[-1])
    # Largest threshold still <= score.
    lo = 0
    hi = len(xs) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if xs[mid] <= score:
            lo = mid
        else:
            hi = mid - 1
    return float(ys[lo])
