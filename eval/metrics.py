"""Accuracy metrics for suggested replies: a weighted LLM-as-judge rubric
(primary) and TF-IDF cosine similarity (lexical baseline). See README.md
("3. Accuracy / evaluation system") for why exact/lexical match is the
wrong bar and how these weights were chosen.
"""
import os
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.llm_client import complete_json  # noqa: E402

# See README.md for the rationale behind these weights.
RUBRIC_WEIGHTS = {
    "relevance": 0.35,
    "correctness": 0.30,
    "tone": 0.15,
    "completeness": 0.20,
}

JUDGE_SYSTEM = (
    "You are grading a suggested email reply against a reference reply that was actually sent. "
    "Score the CANDIDATE reply on each dimension from 0 (fails badly) to 5 (excellent), independent of "
    "exact wording match to the reference:\n"
    "- relevance: does it address what the sender actually asked for?\n"
    "- correctness: is it factually/contractually consistent with the reference reply "
    "(no invented commitments, no contradicted facts)?\n"
    "- tone: is the tone/register appropriate for the context?\n"
    "- completeness: does it cover the necessary points / give an actionable next step, "
    "the way the reference reply does?\n"
    "Return ONLY a JSON object: "
    '{"relevance": int, "correctness": int, "tone": int, "completeness": int, "justification": str}'
)


def tfidf_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    vec = TfidfVectorizer(stop_words="english")
    try:
        matrix = vec.fit_transform([text_a, text_b])
    except ValueError:
        return 0.0  # empty vocabulary after stopword removal
    return float(cosine_similarity(matrix[0], matrix[1])[0][0])


def llm_judge_score(incoming_body: str, reference_reply: str, candidate_reply: str) -> dict:
    user = (
        f"Original incoming email:\n{incoming_body}\n\n"
        f"Reference reply (actually sent / accepted as correct):\n{reference_reply}\n\n"
        f"Candidate reply to grade:\n{candidate_reply}"
    )
    scores = complete_json(JUDGE_SYSTEM, user, max_tokens=1000)
    weighted = sum(RUBRIC_WEIGHTS[k] * float(scores.get(k, 0)) for k in RUBRIC_WEIGHTS)
    scores["weighted_overall_0_5"] = round(weighted, 3)
    scores["weighted_overall_pct"] = round(weighted / 5 * 100, 1)
    return scores
