"""Retrieval-only sweep: dense top-k vs. cross-encoder reranking from more candidates.

No LLM is called, so this runs on all validation questions in a few minutes.
For each question, retrieves the largest candidate pool once, then measures
gold supporting-sentence recall for each configuration.
"""

from __future__ import annotations

import argparse
import json
import statistics

from tqdm import tqdm

from evaluation.metrics import set_precision_recall
from evaluation.run_baseline import RESULTS_DIR
from src.ingestion.load_hotpotqa import PROJECT_ROOT, load_hotpotqa_local
from src.pipeline.baseline import gold_facts
from src.reranking.cross_encoder import CrossEncoderReranker
from src.retrieval.search import FaissRetriever


def keys(hits) -> set[tuple[str, int]]:
    return {(h.chunk["title"], h.chunk["sent_id"]) for h in hits}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=None, help="Number of validation questions (default: all).")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidates", type=int, nargs="+", default=[10, 20, 30, 50])
    args = parser.parse_args()

    examples = load_hotpotqa_local("validation")[: args.n]
    retriever = FaissRetriever(split="validation")
    reranker = CrossEncoderReranker()
    pool_k = max(args.candidates)

    configs = [f"dense@{args.top_k}", f"dense@{pool_k}"] + [f"rerank {c}->{args.top_k}" for c in args.candidates]
    recall: dict[str, list[float]] = {c: [] for c in configs}
    all_gold: dict[str, list[float]] = {c: [] for c in configs}

    for ex in tqdm(examples, desc="Sweep"):
        gold = gold_facts(ex)
        pool = retriever.search(ex["question"], top_k=pool_k, example_id=ex["id"])
        ranked = {
            f"dense@{args.top_k}": pool[: args.top_k],
            f"dense@{pool_k}": pool,
        }
        for c in args.candidates:
            ranked[f"rerank {c}->{args.top_k}"] = reranker.rerank(ex["question"], pool[:c], top_k=args.top_k)
        for name, hits in ranked.items():
            got = keys(hits)
            recall[name].append(set_precision_recall(got, gold)[1])
            all_gold[name].append(float(gold <= got))

    summary = {
        "n": len(examples),
        "top_k": args.top_k,
        "embedding_model": retriever.model_name,
        "reranker": reranker.model_name,
        "results": {
            c: {
                "recall": round(statistics.mean(recall[c]), 4),
                "all_gold_retrieved": round(statistics.mean(all_gold[c]), 4),
            }
            for c in configs
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"retrieval_sweep_n{len(examples)}_k{args.top_k}.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nRetrieval sweep on {len(examples)} validation questions\n")
    print(f"  {'config':<16} {'recall':>8} {'all gold':>9}")
    for c, r in summary["results"].items():
        print(f"  {c:<16} {r['recall']:>8.1%} {r['all_gold_retrieved']:>9.1%}")
    print(f"\nSaved: {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
