"""Builds data/dataset.jsonl by mixing real Enron-seeded emails (LLM-authored
reference replies) with fully-synthetic category pairs. See README.md
("1. Dataset") for the full provenance/honesty rationale.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import zipfile

import requests

csv.field_size_limit(10_000_000)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.llm_client import complete_json  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, "raw")
ENRON_ZIP_URL = "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.zip"
ENRON_ZIP_PATH = os.path.join(RAW_DIR, "enron_spam_data.zip")
ENRON_CSV_NAME = "enron_spam_data.csv"
OUT_PATH = os.path.join(HERE, "dataset.jsonl")

CATEGORIES = [
    {
        "name": "customer_support",
        "brief": "A customer emails about a product defect, bug, or service outage and wants a resolution.",
    },
    {
        "name": "scheduling",
        "brief": "Someone requests a meeting, or needs to reschedule/cancel an existing one.",
    },
    {
        "name": "sales_followup",
        "brief": "A prospective customer follows up after a demo or asks pricing/next-step questions.",
    },
    {
        "name": "internal_hr",
        "brief": "An employee asks HR/a manager about PTO, benefits, or an internal policy.",
    },
    {
        "name": "vendor_invoice",
        "brief": "A vendor or client emails about an overdue invoice, payment terms, or a billing discrepancy.",
    },
    {
        "name": "project_status",
        "brief": "A stakeholder asks for a status update or timeline on an ongoing project.",
    },
    {
        "name": "escalation_complaint",
        "brief": "An upset customer escalates a complaint and expects an empathetic, concrete response.",
    },
    {
        "name": "general_inquiry",
        "brief": "Someone asks a straightforward informational question that needs a short factual reply.",
    },
]


def ensure_enron_csv() -> str:
    os.makedirs(RAW_DIR, exist_ok=True)
    csv_path = os.path.join(RAW_DIR, ENRON_CSV_NAME)
    if os.path.exists(csv_path):
        return csv_path
    if not os.path.exists(ENRON_ZIP_PATH):
        print("Downloading Enron ham/spam corpus (~15MB)...")
        resp = requests.get(ENRON_ZIP_URL, timeout=60)
        resp.raise_for_status()
        with open(ENRON_ZIP_PATH, "wb") as f:
            f.write(resp.content)
    with zipfile.ZipFile(ENRON_ZIP_PATH) as z:
        z.extractall(RAW_DIR)
    return csv_path


def load_real_candidates(csv_path: str, min_len=200, max_len=1500):
    candidates = []
    with open(csv_path, newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(line.replace("\0", "") for line in f)
        for row in reader:
            if row.get("Spam/Ham") != "ham":
                continue
            body = (row.get("Message") or "").strip()
            subject = (row.get("Subject") or "").strip()
            if not (min_len <= len(body) <= max_len):
                continue
            if "forwarded by" in body.lower():
                continue  # skip forwarded chains, too much header noise
            candidates.append({"subject": subject or "(no subject)", "body": body})
    return candidates


def dedupe(candidates):
    seen = set()
    out = []
    for c in candidates:
        h = hashlib.sha1(c["body"].encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append(c)
    return out


REFERENCE_REPLY_SYSTEM = (
    "You are simulating how a competent professional recipient would reply to a real "
    "workplace email. Given the email below, write a plausible, concrete, well-formed reply. "
    "Return ONLY a JSON object: {\"reply_subject\": str, \"reply_body\": str}."
)


def _require_nonempty(result: dict, keys: list, attempts_left: int, retry_fn):
    """complete_json can return syntactically valid JSON with a field present
    but blank (seen ~7% of the time on synthetic generation) - that silently
    ships a record with no real reference reply, which then lets a generated
    reply be "graded" against nothing. Retry a few times before giving up."""
    missing = [k for k in keys if not str(result.get(k, "")).strip()]
    if not missing:
        return result
    if attempts_left <= 0:
        raise ValueError(f"empty field(s) {missing} after retries: {result}")
    return retry_fn(attempts_left - 1)


def generate_reference_reply(email: dict, _attempts: int = 3) -> dict:
    user = f"Subject: {email['subject']}\n\nBody:\n{email['body']}"
    result = complete_json(REFERENCE_REPLY_SYSTEM, user, max_tokens=1200)
    return _require_nonempty(
        result, ["reply_subject", "reply_body"], _attempts, lambda n: generate_reference_reply(email, n)
    )


SYNTHETIC_PAIR_SYSTEM = (
    "You invent realistic workplace email exchanges for building a training/eval dataset. "
    "Given a scenario category, write ONE fictional incoming email and the reply a competent "
    "recipient would send. Vary sender names, companies, and specifics each time so pairs don't "
    "repeat. Keep both emails realistic in length (60-250 words). "
    'Return ONLY a JSON object: {"subject": str, "body": str, "reply_subject": str, "reply_body": str}.'
)


def generate_synthetic_pair(category: dict, variation_hint: str, _attempts: int = 3) -> dict:
    user = (
        f"Category: {category['name']}\n"
        f"Scenario: {category['brief']}\n"
        f"Make this instance distinct: {variation_hint}"
    )
    result = complete_json(SYNTHETIC_PAIR_SYSTEM, user, max_tokens=1400)
    return _require_nonempty(
        result,
        ["subject", "body", "reply_subject", "reply_body"],
        _attempts,
        lambda n: generate_synthetic_pair(category, variation_hint, n),
    )


def assign_split(record_id: str, test_fraction=0.2) -> str:
    h = int(hashlib.sha1(record_id.encode("utf-8")).hexdigest(), 16)
    return "test" if (h % 100) < int(test_fraction * 100) else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-n", type=int, default=45, help="number of real-Enron-seeded pairs")
    ap.add_argument("--synthetic-per-category", type=int, default=10)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()

    random.seed(args.seed)
    records = []

    csv_path = ensure_enron_csv()
    candidates = dedupe(load_real_candidates(csv_path))
    random.shuffle(candidates)
    real_sample = candidates[: args.real_n]

    print(f"Generating reference replies for {len(real_sample)} real Enron emails...")
    for i, email in enumerate(real_sample):
        try:
            reply = generate_reference_reply(email)
        except Exception as e:  # noqa: BLE001
            print(f"  skip real[{i}]: {e}")
            continue
        rid = f"real_{i}"
        records.append(
            {
                "id": rid,
                "source": "real_enron_seeded",
                "reply_source": "synthetic_reference",
                "category": "real_enron",
                "incoming_subject": email["subject"],
                "incoming_body": email["body"],
                "reference_reply_subject": reply.get("reply_subject", ""),
                "reference_reply_body": reply.get("reply_body", ""),
                "split": assign_split(rid),
            }
        )
        print(f"  [{i + 1}/{len(real_sample)}] done")

    print(f"Generating {args.synthetic_per_category} synthetic pairs x {len(CATEGORIES)} categories...")
    for cat in CATEGORIES:
        for j in range(args.synthetic_per_category):
            variation_hint = f"variation #{j + 1}, keep it distinct from prior ones in this category"
            try:
                pair = generate_synthetic_pair(cat, variation_hint)
            except Exception as e:  # noqa: BLE001
                print(f"  skip {cat['name']}[{j}]: {e}")
                continue
            rid = f"syn_{cat['name']}_{j}"
            records.append(
                {
                    "id": rid,
                    "source": "synthetic",
                    "reply_source": "synthetic_reference",
                    "category": cat["name"],
                    "incoming_subject": pair.get("subject", ""),
                    "incoming_body": pair.get("body", ""),
                    "reference_reply_subject": pair.get("reply_subject", ""),
                    "reference_reply_body": pair.get("reply_body", ""),
                    "split": assign_split(rid),
                }
            )
        print(f"  category '{cat['name']}' done")

    with open(args.out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_train = sum(1 for r in records if r["split"] == "train")
    n_test = sum(1 for r in records if r["split"] == "test")
    print(f"Wrote {len(records)} records to {args.out} ({n_train} train / {n_test} test)")


if __name__ == "__main__":
    main()
