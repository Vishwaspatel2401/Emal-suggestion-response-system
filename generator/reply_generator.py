"""Generates a suggested reply for an incoming email, in "rag_fewshot" or
"zero_shot" mode. See README.md ("2. Response generator") for why both
modes exist and what the eval harness found comparing them.
"""
import json
import os
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.llm_client import complete_json  # noqa: E402

SYSTEM_PROMPT = (
    "You are an assistant that drafts suggested email replies for a professional inbox. "
    "You are drafting the reply as the RECIPIENT of the incoming email, writing back to its sender - "
    "never write from the original sender's perspective, never repeat their message back as if you were "
    "them, and never sign with their name.\n\n"
    "Draft a reply that a competent recipient would plausibly send: address the actual request and keep "
    "an appropriate professional tone. Two different situations call for two different behaviors:\n"
    "- If the question is about something squarely inside the replier's own role or ownership (e.g. an "
    "HR partner asked about the leave policy, a PM asked about their own project's status, a sales rep "
    "asked for their own pricing) - just answer it naturally and decisively, the way that person actually "
    "would. Don't defer to 'let me check' on your own turf.\n"
    "- If the question depends on something outside the replier's own knowledge or authority (a third "
    "party's calendar, another team's system, a record you wouldn't have memorized), say so plainly and "
    "describe what you'd check or who you'd loop in, rather than guessing a specific number or fact.\n"
    "In both cases, never contradict or override something already stated as fact in the incoming email "
    "or the retrieved examples (e.g. don't claim something is available if the context says it isn't), "
    "and never invent named third parties, specific dates, or commitments the email/examples don't support. "
    'Return ONLY a JSON object: {"subject": str, "body": str}.'
)


def load_dataset(path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


class ReplyGenerator:
    def __init__(self, train_pool, mode="rag_fewshot", top_k=3):
        if mode not in ("rag_fewshot", "zero_shot"):
            raise ValueError(f"unknown mode: {mode}")
        self.mode = mode
        self.top_k = top_k
        self.train_pool = train_pool
        self._vectorizer = None
        self._matrix = None
        if mode == "rag_fewshot" and train_pool:
            corpus = [r["incoming_subject"] + "\n" + r["incoming_body"] for r in train_pool]
            self._vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
            self._matrix = self._vectorizer.fit_transform(corpus)

    def _retrieve(self, subject, body):
        query = self._vectorizer.transform([subject + "\n" + body])
        sims = cosine_similarity(query, self._matrix)[0]
        top_idx = sims.argsort()[::-1][: self.top_k]
        return [self.train_pool[i] for i in top_idx]

    def generate(self, subject: str, body: str) -> dict:
        if self.mode == "zero_shot" or not self.train_pool:
            user = f"Incoming email\nSubject: {subject}\n\nBody:\n{body}"
        else:
            examples = self._retrieve(subject, body)
            blocks = []
            for ex in examples:
                blocks.append(
                    "Example incoming email:\n"
                    f"Subject: {ex['incoming_subject']}\nBody:\n{ex['incoming_body']}\n\n"
                    "Example reply sent:\n"
                    f"Subject: {ex['reference_reply_subject']}\nBody:\n{ex['reference_reply_body']}"
                )
            examples_text = "\n\n---\n\n".join(blocks)
            user = (
                f"Here are {len(examples)} similar past email/reply pairs for style and structure reference:\n\n"
                f"{examples_text}\n\n---\n\nNow draft a reply for this new incoming email "
                f"(do not copy the examples, just match their tone/structure/level of detail):\n"
                f"Subject: {subject}\n\nBody:\n{body}"
            )
        return complete_json(SYSTEM_PROMPT, user, max_tokens=1200)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(os.path.dirname(__file__), "..", "data", "dataset.jsonl"))
    ap.add_argument("--mode", default="rag_fewshot", choices=["rag_fewshot", "zero_shot"])
    ap.add_argument("--subject", required=True)
    ap.add_argument("--body", required=True)
    args = ap.parse_args()

    data = load_dataset(args.dataset)
    train = [r for r in data if r["split"] == "train"]
    gen = ReplyGenerator(train, mode=args.mode)
    print(json.dumps(gen.generate(args.subject, args.body), indent=2))
