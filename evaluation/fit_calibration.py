"""Fit the confidence map on questions 101–300 and record held-out error.

Writes src/verification/calibration.json. Do not refit on questions 301–500.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

from src.ingestion.load_hotpotqa import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "evaluation" / "results"
OUT = PROJECT_ROOT / "src" / "verification" / "calibration.json"


def _rows(name: str) -> list[dict]:
    path = RESULTS / name
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("confidence") is None:
            continue
        rows.append(row)
    return rows


def expected_calibration_error(prob: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for i in range(bins):
        if i == bins - 1:
            mask = (prob >= edges[i]) & (prob <= edges[i + 1])
        else:
            mask = (prob >= edges[i]) & (prob < edges[i + 1])
        if not mask.any():
            continue
        total += mask.mean() * abs(correct[mask].mean() - prob[mask].mean())
    return float(total)


def main() -> None:
    tune = _rows("verified_tune_s100_n200_k5.jsonl")
    held = _rows("heldout_verified_s300_n200_k5.jsonl")
    x_tune = np.array([r["confidence"] for r in tune], dtype=float)
    y_tune = np.array([r["raw_em"] for r in tune], dtype=float)
    x_held = np.array([r["confidence"] for r in held], dtype=float)
    y_held = np.array([r["raw_em"] for r in held], dtype=float)

    model = IsotonicRegression(out_of_bounds="clip")
    model.fit(x_tune, y_tune)
    tuned = model.predict(x_tune)
    held_p = model.predict(x_held)

    payload = {
        "method": "isotonic",
        "fit_on": "HotpotQA validation questions 101-300, verified RAG",
        "label": "raw exact match, before abstention",
        "x": [round(float(v), 6) for v in model.X_thresholds_],
        "y": [round(float(v), 6) for v in model.y_thresholds_],
        "tune_n": len(tune),
        "tune_raw_em": round(float(y_tune.mean()), 4),
        "tune_ece_before": round(expected_calibration_error(x_tune, y_tune), 4),
        "tune_ece_after": round(expected_calibration_error(tuned, y_tune), 4),
        "heldout_n": len(held),
        "heldout_raw_em": round(float(y_held.mean()), 4),
        "heldout_ece_before": round(expected_calibration_error(x_held, y_held), 4),
        "heldout_ece_after": round(expected_calibration_error(held_p, y_held), 4),
        "heldout_mean_calibrated": round(float(held_p.mean()), 4),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in payload if k not in {"x", "y"}}, indent=2))
    print(f"Saved: {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
