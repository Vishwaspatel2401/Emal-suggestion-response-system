"""End-to-end evaluation: generate replies for the held-out test split and
score them, per-response and in aggregate, for one or more generator modes.

Usage:
    python eval/evaluate.py
    python eval/evaluate.py --modes rag_fewshot           # skip the zero-shot baseline
    python eval/evaluate.py --limit 5                     # quick smoke test
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.metrics import llm_judge_score, tfidf_similarity  # noqa: E402
from generator.reply_generator import ReplyGenerator, load_dataset  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(HERE, "..", "data", "dataset.jsonl")
RESULTS_DIR = os.path.join(HERE, "..", "results")


def run_mode(mode, train, test, limit=None):
    gen = ReplyGenerator(train, mode=mode)
    records = test[:limit] if limit else test
    per_response = []
    for i, r in enumerate(records):
        try:
            candidate = gen.generate(r["incoming_subject"], r["incoming_body"])
            cand_body = candidate.get("body", "")
            tfidf = tfidf_similarity(cand_body, r["reference_reply_body"])
            judge = llm_judge_score(r["incoming_body"], r["reference_reply_body"], cand_body)
        except Exception as e:  # noqa: BLE001
            print(f"  [{mode}] skip {r['id']}: {e}")
            continue
        per_response.append(
            {
                "id": r["id"],
                "category": r["category"],
                "source": r["source"],
                "mode": mode,
                "generated_subject": candidate.get("subject", ""),
                "generated_body": cand_body,
                "tfidf_similarity": round(tfidf, 4),
                "judge_scores": judge,
            }
        )
        print(f"  [{mode}] [{i + 1}/{len(records)}] {r['id']} -> {judge['weighted_overall_pct']}%")
    return per_response


def aggregate(per_response):
    if not per_response:
        return {}
    overall = [r["judge_scores"]["weighted_overall_pct"] for r in per_response]
    tfidf = [r["tfidf_similarity"] for r in per_response]
    by_cat = {}
    for r in per_response:
        by_cat.setdefault(r["category"], []).append(r["judge_scores"]["weighted_overall_pct"])
    return {
        "n": len(per_response),
        "mean_judge_score_pct": round(statistics.mean(overall), 2),
        "median_judge_score_pct": round(statistics.median(overall), 2),
        "stdev_judge_score_pct": round(statistics.pstdev(overall), 2) if len(overall) > 1 else 0.0,
        "mean_tfidf_similarity": round(statistics.mean(tfidf), 4),
        "mean_judge_score_pct_by_category": {
            cat: round(statistics.mean(vals), 2) for cat, vals in sorted(by_cat.items())
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET_PATH)
    ap.add_argument("--modes", nargs="+", default=["rag_fewshot", "zero_shot"])
    ap.add_argument("--limit", type=int, default=None, help="cap test examples per mode, for quick runs")
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data = load_dataset(args.dataset)
    train = [r for r in data if r["split"] == "train"]
    test = [r for r in data if r["split"] == "test"]
    print(f"Loaded {len(train)} train / {len(test)} test records")

    all_per_response = []
    summary = {}
    started = time.time()
    for mode in args.modes:
        print(f"Running mode: {mode}")
        per_response = run_mode(mode, train, test, limit=args.limit)
        all_per_response.extend(per_response)
        summary[mode] = aggregate(per_response)

    with open(os.path.join(args.out_dir, "eval_results.jsonl"), "w", encoding="utf-8") as f:
        for r in all_per_response:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary["_meta"] = {"elapsed_sec": round(time.time() - started, 1)}
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
