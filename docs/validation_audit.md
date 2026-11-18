# Validation Audit

CAI 6826 · Adaptive RAG for Reliable Question Answering  
Hima Yalavarthi · 28 Oct 2026

Numbers below use the same 100 HotpotQA validation questions (first 100 of the
curated validation split), `llama3.2:3b`, temperature 0, distractor retrieval.
Intervals are **paired bootstrap 95% CIs over questions** (10,000 resamples,
seed 0), not over model seeds. There is **one run** per system because
temperature 0 is deterministic. Code: `evaluation/compare.py`.

**Decision rule:** I only claim a system beats a baseline if the 95% CI of the
difference **excludes 0**.

---

## Q1 · Claim

**Claim:** Adaptive / Verified RAG should give fewer **confidently wrong**
answers than Standard RAG (retrieve + generate), by checking evidence support
and abstaining when confidence is low.

**Data:** HotpotQA distractor, curated validation, n = 100 questions.

**Metric and number (reliability):**

Confidently wrong = **0.26 [0.18, 0.35]** · Δ vs. Standard RAG = **−0.22 [−0.32, −0.13]** · 1 run, n = 100

The CI of the difference **excludes 0**, so I can claim Verified RAG reduces
confident errors vs. Standard RAG on this development set.

I do **not** claim higher answer accuracy. Reranked RAG exact match is
0.44 [0.34, 0.54] vs. Standard 0.40 [0.30, 0.49]; Δ = **+0.04 [−0.04, +0.12]**,
which **includes 0**.

---

## Q2 · Split

| Split | Size | Use |
| --- | --- | --- |
| Train JSON | 2,000 | Index / development only. The LLM is **not** fine-tuned. |
| Validation Q1–100 | 100 | Development results (October runs plus adaptive at cutoff 0.35). |
| Validation Q101–300 | 200 | Tuning. Cutoffs 0.20–0.60 were identical, so 0.20 was frozen. |
| Validation Q301–500 | 200 | Held-out comparison. Reported below. Untouched during tuning. |

Train and validation example IDs do not overlap (see leakage test). Evaluation
searches only that example’s context (HotpotQA distractor), not the train index.

This split now supports the final comparison. The cutoff was chosen only on
questions 101–300, and questions 301–500 were scored once at that frozen cutoff.

---

## Q3 · Leakage

Possible paths and what I checked:

1. **Train/test ID overlap.** Could the same HotpotQA example sit in both
   splits? **Checked:** `tests/test_splits.py` asserts train and validation
   share **no** example IDs (2,000 vs 500, overlap = 0).
2. **Eval files mixing train IDs.** **Checked:** the same test asserts
   `baseline_n100_k5.jsonl`, `reranked_n100_k5.jsonl`, and
   `verified_n100_k5.jsonl` IDs are a subset of validation and disjoint from
   train.
3. **Test-set reuse (peeking).** The 0.35 confidence threshold was chosen
   after looking at these 100 questions. That is **leakage into the reported
   number**. Mitigation: freeze the threshold on Q101–300, report on Q301–500.
4. **Gold supporting facts.** Used only to **score** retrieval/citations, not
   as input to the LLM.
5. **Distractor setting.** Each question retrieves from its own ~10-article
   context, which is easier than full-corpus search. I label results as
   distractor, not open-domain.

---

## Q4 · Metric and uncertainty

**Metrics.** Exact match and F1 (HotpotQA official normalization) for
correctness; **confidently wrong** (wrong and not abstaining) for reliability;
retrieval recall@5 for evidence.

**Baselines.** Standard RAG (no rerank, no verify). Also Reranked RAG.

**Unit of resampling.** One row per **question** (not per sentence). Paired
because every system answers the same 100 IDs.

**95% intervals and paired comparison** (`python -m evaluation.compare`):

| Comparison | Metric | System | Baseline | Δ [95% CI] | Excludes 0? |
| --- | --- | ---: | ---: | ---: | --- |
| Reranked vs Standard | Exact match | 0.44 | 0.40 | +0.04 [−0.04, +0.12] | No |
| Reranked vs Standard | Retrieval recall@5 | 0.72 | 0.60 | **+0.12 [+0.07, +0.18]** | **Yes** |
| Verified vs Standard | Confidently wrong | 0.26 | 0.48 | **−0.22 [−0.32, −0.13]** | **Yes** |
| Verified vs Standard | Exact match | 0.25 | 0.40 | −0.15 [−0.25, −0.05] | Yes (worse) |

McNemar on reranked vs standard EM: 11 fixed, 7 broken, exact p ≈ 0.48.

**Smallest gain that would matter:** about **10 fewer confident errors per 100
questions** (Δ ≤ −0.10 on confidently wrong). The verified-vs-standard drop
(−0.22) is larger than that, but it **costs EM** (−0.15), which is why retry
must come next instead of abstaining only.

I will recompute the same table on **held-out Q301–500 by 4 Nov 2026**, after
freezing the threshold on Q101–300.

---

## Q5 · Trust

The raw blend is **not** a probability. Mean raw confidence on Verified RAG
is **0.78** while exact match is **0.25**. An isotonic map, fit only on
questions 101–300, is what the system now reports. On held-out scored answers
(n = 177) expected calibration error falls from **0.375** to **0.022**, and
the mean reported probability is **0.42** against a raw exact-match rate of
**0.41**. The map is nearly flat from a raw score of 0.46 to 0.96, so it
does not rank which answers are right. Accept or abstain still follows the
NLI support flag and the raw cutoff.

The grader is an **NLI cross-encoder** (`cross-encoder/nli-deberta-v3-xsmall`),
not an LLM-as-judge and not a person. I have **not** validated it against human
“supported / not supported” labels. Temperature 0 makes generation repeatable;
it does not make confidence trustworthy.

---

## Q6 · After launch

**Monitor:** exact match / F1, abstain rate, confidently-wrong rate, false
abstentions, latency, retry count, NLI contradiction rate.

**What could fail:** over-abstain (user gets no answer) or under-abstain
(wrong answer looks final). Retrieval drift if the corpus changes. Ollama /
model version changes can move EM even at temperature 0.

**Who is harmed:** the **user** who trusts a wrong answer, or who cannot get
an answer when evidence actually exists.

---

## Q7 · Verdict

**Calibration:** the gap in the raw score is confirmed and the reported
number is now a probability. On the development adaptive run the mean raw
score is 0.79 while exact match is 0.25. Cutoffs from 0.20 to 0.60 never
changed who was accepted, because every NLI-supported answer already scored
at least about 0.67. The isotonic map (questions 101–300 only) cuts held-out
calibration error from 0.375 to 0.022. It does not add a better abstain rule:
across most of the range the calibrated value stays near 41%.

**What was run:** questions 101–300 were used only to choose the cutoff.
Every cutoff from 0.20 to 0.60 produced the same exact match (0.245) and the
same confidently-wrong rate (0.33), because abstention follows the NLI support
flag rather than the numeric cutoff. The tie rule kept 0.20. Questions
301–500 were then scored once at that cutoff (n = 200):

| | Standard | Reranked | Verified | Adaptive |
| --- | ---: | ---: | ---: | ---: |
| Exact match | 0.320 | 0.365 | 0.195 | 0.210 |
| Confidently wrong | 0.500 | 0.520 | 0.335 | 0.360 |
| Recall@5 | 0.613 | 0.751 | 0.751 | 0.757 |

Adaptive versus standard, paired bootstrap 95% CI: confidently wrong
−0.14 [−0.22, −0.07] (excludes 0); exact match −0.11 [−0.18, −0.05]
(excludes 0, and the change is a loss). Adaptive versus verified: exact match
+0.015 [0.00, +0.035] (includes 0); confidently wrong +0.025 [+0.005, +0.050]
(excludes 0, retry is slightly worse). One retry does not recover the exact
match that verification gives up.

---

## How to reproduce the intervals

```bash
python -m evaluation.compare \
  evaluation/results/baseline_n100_k5.jsonl \
  evaluation/results/reranked_n100_k5.jsonl

python -m evaluation.compare \
  evaluation/results/baseline_n100_k5.jsonl \
  evaluation/results/verified_n100_k5.jsonl
```

Leakage test: `tests/test_splits.py`.
