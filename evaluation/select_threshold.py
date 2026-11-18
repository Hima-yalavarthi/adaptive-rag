"""Freeze the confidence threshold on the tuning slice.

Rule, fixed before looking at questions 301–500:

Search the grid below. Keep the threshold with the lowest confidently-wrong
rate. Break ties by higher exact match, then by the lower threshold.

The score and the NLI support flag come from one verified run. Changing the
threshold only changes whether that run's raw answer is kept or replaced
with "insufficient evidence". It does not call the model again.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.metrics import exact_match, f1_score
from src.generation.prompts import INSUFFICIENT_EVIDENCE

GRID = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)


def apply_threshold(row: dict, threshold: float) -> tuple[str, bool]:
    """Return (final answer, abstained by the verifier) at this threshold."""
    raw = str(row.get("raw_prediction") or row.get("prediction") or "").strip()
    if raw.lower() == INSUFFICIENT_EVIDENCE:
        return raw, False
    supported = row.get("nli_supported")
    score = row.get("confidence")
    if supported is None or score is None:
        return str(row.get("prediction") or raw), bool(row.get("abstained_by_verifier"))
    if (not supported) or float(score) < threshold:
        return INSUFFICIENT_EVIDENCE, True
    return raw, False


def score_threshold(rows: list[dict], threshold: float) -> dict:
    em_sum = f1_sum = wrong_sum = abstain_sum = 0.0
    for row in rows:
        prediction, abstained = apply_threshold(row, threshold)
        gold = row["gold_answer"]
        em = exact_match(prediction, gold)
        insufficient = prediction.strip().lower() == INSUFFICIENT_EVIDENCE
        em_sum += em
        f1_sum += f1_score(prediction, gold)
        wrong_sum += float((not insufficient) and (not em))
        abstain_sum += float(abstained)
    n = len(rows)
    return {
        "threshold": threshold,
        "n": n,
        "em": round(em_sum / n, 4),
        "f1": round(f1_sum / n, 4),
        "confidently_wrong": round(wrong_sum / n, 4),
        "abstained_by_verifier": round(abstain_sum / n, 4),
    }


def select_threshold(rows: list[dict], grid: tuple[float, ...] = GRID) -> dict:
    if not rows:
        raise ValueError("Tuning slice is empty.")
    ranked = [score_threshold(rows, t) for t in grid]
    best = sorted(
        ranked,
        key=lambda row: (row["confidently_wrong"], -row["em"], row["threshold"]),
    )[0]
    return {"rule": "min confidently_wrong, then max em, then lower threshold", "grid": ranked, "chosen": best}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, help="Verified-RAG jsonl for the tuning slice.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = select_threshold(rows)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    chosen = result["chosen"]
    print(
        f"Chosen threshold {chosen['threshold']:.2f} on n={chosen['n']}: "
        f"EM {chosen['em']:.1%}, confidently wrong {chosen['confidently_wrong']:.1%}"
    )
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
