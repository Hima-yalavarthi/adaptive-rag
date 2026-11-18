"""The reported probability should match how often that raw score was right."""

import json

import numpy as np

from evaluation.fit_calibration import expected_calibration_error
from src.ingestion.load_hotpotqa import PROJECT_ROOT
from src.verification.calibrate import _table, calibrate


def test_calibrate_is_clipped_and_flat_through_the_middle():
    xs, ys = _table()
    assert calibrate(xs[0] - 1) == ys[0]
    assert calibrate(xs[-1] + 1) == ys[-1]
    # Scores from just above the floor through 0.90 share one probability.
    mid = [calibrate(v) for v in (0.50, 0.70, 0.90)]
    assert mid[0] == mid[1] == mid[2]
    grid = [calibrate(v) for v in np.linspace(0, 1, 21)]
    assert grid == sorted(grid)


def test_heldout_calibration_error_drops():
    path = PROJECT_ROOT / "evaluation" / "results" / "heldout_verified_s300_n200_k5.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("confidence") is None:
            continue
        rows.append(row)
    raw = np.array([r["confidence"] for r in rows], dtype=float)
    correct = np.array([r["raw_em"] for r in rows], dtype=float)
    mapped = np.array([calibrate(v) for v in raw])
    before = expected_calibration_error(raw, correct)
    after = expected_calibration_error(mapped, correct)
    assert before > 0.20
    assert after < 0.05
    assert abs(mapped.mean() - correct.mean()) < 0.05
