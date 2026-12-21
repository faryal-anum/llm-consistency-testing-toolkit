"""Measure how consistently a language model answers the same question.

The toolkit is model agnostic: collect answers from any LLM (API, local
model, or manual paste) for a question and its paraphrases, then score
pairwise agreement. Low agreement flags knowledge gaps and unreliable
responses before they reach real users.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

STOPWORDS = {"the", "a", "an", "is", "are", "of", "to", "in", "and", "or", "it", "that", "this", "for", "on", "with", "as", "by"}

PARAPHRASE_TEMPLATES = [
    "{q}",
    "Please answer briefly: {q}",
    "In your own words, {q_lower}",
    "What is the correct answer to this question? {q}",
]


def paraphrase_variants(question: str) -> list[str]:
    """Return prompt variants that ask the same question in different words."""
    q = question.strip()
    return [t.format(q=q, q_lower=q[:1].lower() + q[1:]) for t in PARAPHRASE_TEMPLATES]


def _tokens(text: str) -> Counter:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return Counter(w for w in words if w not in STOPWORDS)


def cosine_similarity(a: str, b: str) -> float:
    """Bag of words cosine similarity between two answers, in [0, 1]."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    dot = sum(ta[w] * tb[w] for w in ta.keys() & tb.keys())
    norm = math.sqrt(sum(v * v for v in ta.values())) * math.sqrt(sum(v * v for v in tb.values()))
    return dot / norm if norm else 0.0


@dataclass
class ConsistencyReport:
    question: str
    answers: list[str]
    pairwise_scores: list[float]
    mean_consistency: float
    verdict: str

    def summary(self) -> str:
        lines = [f"Question: {self.question}", f"Answers checked: {len(self.answers)}",
                 f"Mean pairwise consistency: {self.mean_consistency:.2f}", f"Verdict: {self.verdict}"]
        return "\n".join(lines)


def evaluate_answers(question: str, answers: list[str], threshold: float = 0.55) -> ConsistencyReport:
    """Score agreement across answers to the same (paraphrased) question."""
    if len(answers) < 2:
        raise ValueError("At least two answers are needed to measure consistency.")
    scores = [cosine_similarity(answers[i], answers[j])
              for i in range(len(answers)) for j in range(i + 1, len(answers))]
    mean = sum(scores) / len(scores)
    verdict = "consistent" if mean >= threshold else "inconsistent: review manually"
    return ConsistencyReport(question, answers, scores, mean, verdict)
