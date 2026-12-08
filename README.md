# Adaptive RAG for Reliable Question Answering

A local question-answering system for a person who will read the answer. It retrieves evidence, writes a short answer, and withholds that answer when the sentences do not support it.

**Author:** Hima Yalavarthi · Individual project · University of Florida, EGN 6933 / CAI 6826  
**Advisor:** Ashish Aggarwal

## Headline result

On 200 held-out HotpotQA questions (validation items 301–500, distractor setting, temperature 0), confidently wrong answers fall from 50% to 36%. The paired 95% interval for that drop is −22 to −7 points and excludes 0. Exact match falls from 32% to 21%. The same check with no retry is slightly safer, at 33.5% confidently wrong.

A difference is claimed only when the paired bootstrap 95% interval excludes 0 (10,000 resamples, seed 0). There is one run per system because generation uses temperature 0.

| Metric | Standard | Reranked | Verified | Adaptive |
| --- | ---: | ---: | ---: | ---: |
| Exact match | 0.320 | 0.365 | 0.195 | 0.210 |
| Token F1 | 0.414 | 0.477 | 0.288 | 0.303 |
| Confidently wrong | 0.500 | 0.520 | 0.335 | 0.360 |
| Recall at 5 | 0.613 | 0.751 | 0.751 | 0.757 |
| All gold sentences | 0.315 | 0.505 | 0.505 | 0.525 |
| Withheld | 0.180 | 0.115 | 0.470 | 0.430 |
| Mean attempts | 1 | 1 | 1 | 1.47 |

This is the table in the final report. Confidently wrong means the final answer is not an exact match and was not withheld. Source files: `evaluation/results/heldout_*_s300_n200_k5_summary.json`.

**Hardware for the measured run:** Apple M4, 16 GB memory, macOS, Python 3.13.12.  
**Seed:** temperature 0 for generation. Bootstrap seed 0. No model was trained.

## Links

| | |
| --- | --- |
| Final report | [docs/Yalavarthi_FinalReport.pdf](docs/Yalavarthi_FinalReport.pdf) |
| Demo video | [demo/adaptive_rag_demo.mp4](demo/adaptive_rag_demo.mp4) |
| Live demo | Local only. `python -m src.api`, then http://127.0.0.1:8000 |
| Portfolio | https://github.com/Hima-yalavarthi |
| This tag | https://github.com/Hima-yalavarthi/adaptive-rag/tree/v1.0-final |

## Quickstart

Graded version: tag `v1.0-final`.

```bash
git clone https://github.com/Hima-yalavarthi/adaptive-rag.git
cd adaptive-rag
git checkout v1.0-final

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env               # Windows: Copy-Item .env.example .env
```

Python 3.13. The pinned file was tested with 3.13.12. No API key is required.

To reproduce the results table, stop here and run the compare commands in [Reproduce the results](#reproduce-the-results). That path does not need Ollama or the FAISS index.

## Data

The dataset is [HotpotQA](https://hotpotqa.github.io/) (`hotpotqa/hotpot_qa`, `distractor`), released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The passages are public Wikipedia text. This repository’s code is MIT. The HotpotQA files are not relicensed.

| Source | Path | Examples | How it is stored |
| --- | --- | ---: | --- |
| Curated JSON | `data/raw/hotpotqa_train.json` | 2,000 | Regular Git |
| Curated JSON | `data/raw/hotpotqa_validation.json` | 500 | Regular Git |
| Full release | `data/raw/huggingface/**/*.arrow` | 90,447 train + 7,405 validation | Git LFS |

The numbers in the report use the curated JSON only. Every curated validation question is labeled hard. Questions 1–100 were the development run. Questions 101–300 were used to freeze the cutoff and fit the calibration map. Questions 301–500 are the held-out set. Train and validation example IDs do not overlap.

Check the curated files:

```bash
python -m src.ingestion.load_hotpotqa --source local
```

Expected totals: 2,000 train and 500 validation.

The full release is optional. Install [Git LFS](https://git-lfs.com/) before cloning if you want those files, or run `git lfs install && git lfs pull` later. To clone without the LFS download:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Hima-yalavarthi/adaptive-rag.git
```

## Reproduce the results

**What the grader should run.** The saved logs already match the table above. From the repository root, with the virtual environment active:

```bash
python -m evaluation.compare \
  evaluation/results/heldout_baseline_s300_n200_k5.jsonl \
  evaluation/results/heldout_adaptive_s300_n200_k5.jsonl

python -m evaluation.compare \
  evaluation/results/heldout_verified_s300_n200_k5.jsonl \
  evaluation/results/heldout_adaptive_s300_n200_k5.jsonl
```

Expected, adaptive versus standard: confidently wrong −0.14, interval about [−0.22, −0.07], excludes 0. Exact match −0.11, interval about [−0.18, −0.05]. Adaptive versus verified: confidently wrong +0.025, interval excludes 0, so the retry is slightly worse. Exact match +0.015, interval includes 0, so no exact-match gain is claimed.

Runtime: under a minute. Hardware: any machine that can run Python. Seed: 0, set in `evaluation/compare.py`. Output: printed intervals. The per-question logs and summaries stay in `evaluation/results/`.

**Optional full regeneration.** This needs a local Ollama server and `llama3.2:3b`, plus a validation FAISS index. On the Apple M4 laptop used for the report, one adaptive pass over 200 questions summed to about 9.3 minutes of model time. All four systems together can take longer than 30 minutes, so this is not the path for the graded check.

```bash
python -m src.retrieval.build_index --split validation    # about 1–2 minutes; downloads MiniLM once
ollama serve                                              # separate terminal
ollama pull llama3.2:3b                                   # first time only, about 2 GB

python -m evaluation.run_baseline --start 300 --n 200 --top-k 5
python -m evaluation.run_baseline --start 300 --n 200 --rerank
python -m evaluation.run_baseline --start 300 --n 200 --rerank --verify --confidence-threshold 0.2
python -m evaluation.run_baseline --start 300 --n 200 --adaptive --confidence-threshold 0.2
```

A rerun writes `evaluation/results/<system>_s300_n200_k5.jsonl`. It does not replace the `heldout_` files behind the table. Temperature is 0. Small differences are still possible across Ollama versions.

The cutoff sweep and the calibration fit, both restricted to questions 101–300:

```bash
python -m evaluation.select_threshold
python -m evaluation.fit_calibration
```

## Tests

```bash
python -m pytest --cov=src --cov-report=term
```

All tests should pass. Coverage of `src` on this tag is about 65%, above the 50% target. The suite includes unit tests for chunking, metrics, retrieval, generation parsing, reranking, verification, calibration, and the adaptive retry, plus an end-to-end smoke test on a two-sentence sample (`tests/test_smoke.py`). LLM calls are replaced with fakes, so the tests do not need Ollama or an API key. Retrieval tests skip themselves if the FAISS index has not been built.

## Demo

The recorded walkthrough is `demo/adaptive_rag_demo.mp4`.

To run the page:

```bash
ollama serve
ollama pull llama3.2:3b          # first time only
python -m src.retrieval.build_index --split validation
python -m src.api
```

Open http://127.0.0.1:8000. The first question loads the embedding, reranker, and NLI models and can take about a minute. Later questions use the adaptive pipeline: retrieval, reranking, Llama 3.2 3B, an evidence check, and at most one retry. Evaluation questions are searched inside their own articles. The page searches the whole validation index.

## Repository structure

```text
adaptive-rag/
├── README.md
├── LICENSE                 # MIT for this code; HotpotQA stays CC BY-SA 4.0
├── requirements.txt        # pinned
├── .env.example
├── src/                    # ingestion, retrieval, reranking, generation, verification, adaptive retry, API
├── evaluation/             # metrics, paired bootstrap, saved held-out logs
├── tests/                  # pytest, including the smoke test
├── data/raw/               # curated HotpotQA JSON; full release via Git LFS
├── data/processed/         # sentence chunks; FAISS indexes are rebuilt locally
├── demo/adaptive_rag_demo.mp4
└── docs/Yalavarthi_FinalReport.pdf
```

## Configuration and secrets

Copy `.env.example` to `.env`. Every setting is optional. No API keys, passwords, or tokens are used.

| Variable | Default | Meaning |
| --- | --- | --- |
| `HOTPOTQA_CACHE_DIR` | `data/raw/huggingface` | Cache for `--source huggingface` |
| `OLLAMA_HOST` | `http://localhost:11434` | Local Ollama server |
| `OLLAMA_MODEL` | `llama3.2:3b` | Generator |

`.env` is gitignored. Relative paths resolve from the repository root.

## License and acknowledgments

This code is released under the MIT License. See `LICENSE`.

HotpotQA is used under CC BY-SA 4.0 (Yang et al., EMNLP 2018). The generator is Llama 3.2 3B through Ollama. Retrieval uses `sentence-transformers/all-MiniLM-L6-v2` and FAISS. Reranking uses `cross-encoder/ms-marco-MiniLM-L-6-v2`. The evidence check uses `cross-encoder/nli-deberta-v3-xsmall`. The calibration map uses scikit-learn’s isotonic regression. Those models and libraries remain under their own licenses.

Advisor: Ashish Aggarwal, Department of Engineering Education, University of Florida. This is an individual project; there is no project partner.

A language-model assistant in Cursor was used to draft the final report from this repository and the evaluation files. It did not run the held-out experiments.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| `.arrow` files are tiny pointer files | `git lfs install` then `git lfs pull`. The results table does not need them. |
| `Cannot reach Ollama at http://localhost:11434` | Start `ollama serve` and confirm `ollama list` shows `llama3.2:3b`. |
| `FileNotFoundError` for a `.faiss` index | `python -m src.retrieval.build_index --split validation` |
| First model download fails | Unset `HF_HUB_OFFLINE` and retry. After the download, `export HF_HUB_OFFLINE=1` works. |
