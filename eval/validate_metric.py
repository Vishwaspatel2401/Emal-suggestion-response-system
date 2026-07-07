"""Checks whether the automated metrics track human judgment: `sample`
exports a scored slice of results for manual 0-5 rating, `score` computes
the Spearman correlation once you've filled it in. See README.md
("Validating the metric isn't just validating itself") for what this
found and its limitations.

Usage:
    python eval/validate_metric.py sample --n 15
    # ... fill in results/human_validation_sample.csv by hand ...
    python eval/validate_metric.py score
"""
import argparse
import csv
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "..", "results")
DATASET_PATH = os.path.join(HERE, "..", "data", "dataset.jsonl")
EVAL_RESULTS_PATH = os.path.join(RESULTS_DIR, "eval_results.jsonl")
SAMPLE_CSV_PATH = os.path.join(RESULTS_DIR, "human_validation_sample.csv")
REPORT_PATH = os.path.join(RESULTS_DIR, "validation_report.json")


def _load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_sample(args):
    responses = [r for r in _load_jsonl(EVAL_RESULTS_PATH) if r["mode"] == args.mode]
    if not responses:
        raise SystemExit(f"No results for mode={args.mode} in {EVAL_RESULTS_PATH}. Run eval/evaluate.py first.")
    dataset_by_id = {r["id"]: r for r in _load_jsonl(DATASET_PATH)}

    # Stratify across the score range rather than pure random, so the
    # correlation check isn't computed on a bunch of near-identical scores.
    responses.sort(key=lambda r: r["judge_scores"]["weighted_overall_pct"])
    n = min(args.n, len(responses))
    step = max(1, len(responses) // n)
    picked = responses[::step][:n]
    random.Random(args.seed).shuffle(picked)

    rows = []
    for r in picked:
        d = dataset_by_id.get(r["id"], {})
        rows.append(
            {
                "id": r["id"],
                "incoming_email": d.get("incoming_body", ""),
                "reference_reply": d.get("reference_reply_body", ""),
                "generated_reply": r["generated_body"],
                "judge_score_pct": r["judge_scores"]["weighted_overall_pct"],
                "tfidf_similarity": r["tfidf_similarity"],
                "human_score": "",  # fill in 0-5 by hand before running `score`
            }
        )

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(SAMPLE_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {SAMPLE_CSV_PATH}")
    print("Open it, read each email/reply pair, and fill in human_score (0-5) yourself, then run:")
    print("  python eval/validate_metric.py score")


def cmd_score(args):
    from scipy.stats import spearmanr

    if not os.path.exists(SAMPLE_CSV_PATH):
        raise SystemExit(f"{SAMPLE_CSV_PATH} not found. Run `sample` first.")

    human, judge, tfidf = [], [], []
    with open(SAMPLE_CSV_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["human_score"].strip() == "":
                continue
            human.append(float(row["human_score"]))
            judge.append(float(row["judge_score_pct"]))
            tfidf.append(float(row["tfidf_similarity"]))

    if len(human) < 5:
        raise SystemExit(
            f"Only {len(human)} rows have a human_score filled in. Rate at least 5-10 rows in "
            f"{SAMPLE_CSV_PATH} before scoring."
        )

    judge_corr, judge_p = spearmanr(human, judge)
    tfidf_corr, tfidf_p = spearmanr(human, tfidf)
    report = {
        "n_rated": len(human),
        "llm_judge_vs_human": {"spearman_r": round(judge_corr, 3), "p_value": round(judge_p, 4)},
        "tfidf_vs_human": {"spearman_r": round(tfidf_corr, 3), "p_value": round(tfidf_p, 4)},
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    if judge_corr > tfidf_corr:
        print("\nLLM-judge correlates with human judgment better than TF-IDF similarity, "
              "supporting it as the primary accuracy metric.")
    else:
        print("\nWARNING: TF-IDF similarity correlated with human judgment at least as well as "
              "the LLM judge on this sample - inspect the judge rubric/prompt before trusting it.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)

    sample_p = sub.add_parser("sample", help="export a scored sample for manual rating")
    sample_p.add_argument("--n", type=int, default=15)
    sample_p.add_argument("--mode", default="rag_fewshot")
    sample_p.add_argument("--seed", type=int, default=7)
    sample_p.set_defaults(func=cmd_sample)

    score_p = sub.add_parser("score", help="compute correlation once human_score is filled in")
    score_p.set_defaults(func=cmd_score)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
