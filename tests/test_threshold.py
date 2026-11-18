from evaluation.select_threshold import apply_threshold, select_threshold


def _row(raw, gold, supported, score):
    return {
        "raw_prediction": raw,
        "prediction": raw,
        "gold_answer": gold,
        "nli_supported": supported,
        "confidence": score,
        "abstained_by_verifier": False,
    }


def test_threshold_keeps_a_supported_answer_above_the_cutoff():
    answer, abstained = apply_threshold(_row("Paris", "Paris", True, 0.8), 0.35)
    assert answer == "Paris"
    assert abstained is False


def test_threshold_abstains_when_the_score_is_below_the_cutoff():
    answer, abstained = apply_threshold(_row("Paris", "Lyon", True, 0.2), 0.35)
    assert answer == "insufficient evidence"
    assert abstained is True


def test_threshold_abstains_when_nli_rejects_even_if_the_score_is_high():
    answer, abstained = apply_threshold(_row("yes", "no", False, 0.9), 0.35)
    assert answer == "insufficient evidence"
    assert abstained is True


def test_selector_prefers_fewer_confident_errors_then_higher_exact_match():
    rows = [
        _row("Paris", "Paris", True, 0.9),
        _row("Lyon", "Paris", True, 0.3),
        _row("no", "yes", False, 0.8),
    ]
    chosen = select_threshold(rows, grid=(0.2, 0.35))["chosen"]
    # 0.20 still emits the wrong "Lyon". 0.35 abstains on it and on the NLI reject.
    assert chosen["threshold"] == 0.35
    assert chosen["confidently_wrong"] < select_threshold(rows, grid=(0.2,))["chosen"]["confidently_wrong"]
