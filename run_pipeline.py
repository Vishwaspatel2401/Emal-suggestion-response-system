"""Single entry point: build the dataset if missing, then run evaluation.

    python run_pipeline.py                # full run
    python run_pipeline.py --limit 5       # quick smoke test end-to-end
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(HERE, "data", "dataset.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="cap test examples per mode, for a quick run")
    ap.add_argument("--rebuild-dataset", action="store_true", help="regenerate the dataset even if it exists")
    ap.add_argument("--modes", nargs="+", default=["rag_fewshot", "zero_shot"])
    args = ap.parse_args()

    if args.rebuild_dataset or not os.path.exists(DATASET_PATH):
        print("=== Building dataset ===")
        subprocess.run([sys.executable, os.path.join(HERE, "data", "build_dataset.py")], check=True)
    else:
        print(f"=== Using existing dataset at {DATASET_PATH} (--rebuild-dataset to regenerate) ===")

    print("\n=== Running evaluation ===")
    cmd = [sys.executable, os.path.join(HERE, "eval", "evaluate.py"), "--modes", *args.modes]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    subprocess.run(cmd, check=True)

    print(
        "\nDone. See results/summary.json and results/eval_results.jsonl.\n"
        "To validate the accuracy metric against human judgment, run:\n"
        "  python eval/validate_metric.py sample\n"
        "  (fill in human_score in results/human_validation_sample.csv)\n"
        "  python eval/validate_metric.py score"
    )


if __name__ == "__main__":
    main()
