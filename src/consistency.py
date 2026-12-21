"""Measure how consistently a language model answers the same question.

The toolkit is model agnostic: collect answers from any LLM (API, local
model, or manual paste) for a question and its paraphrases, then score
pairwise agreement. Low agreement flags knowledge gaps and unreliable
responses before they reach real users.
"""
from __future__ import annotations

import json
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


NEGATIONS = {"not", "no", "never", "cannot", "cant", "isnt", "arent", "doesnt", "dont", "false"}


def has_negation(text: str) -> bool:
    """True when an answer contains an explicit negation marker."""
    words = re.findall(r"[a-z']+", text.lower().replace("'", ""))
    return any(w in NEGATIONS for w in words)


def contradiction_pairs(answers: list[str]) -> list[tuple[int, int]]:
    """Pairs where one answer negates and the other does not, yet they
    talk about the same content (similarity above 0.3). These are the
    pairs a human reviewer should read first."""
    pairs = []
    for i in range(len(answers)):
        for j in range(i + 1, len(answers)):
            if has_negation(answers[i]) != has_negation(answers[j]):
                if cosine_similarity(answers[i], answers[j]) > 0.3:
                    pairs.append((i, j))
    return pairs


def numeric_answers(text: str) -> list[float]:
    """Extract numbers from an answer, for factual numeric questions."""
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]


def numeric_consistency(answers: list[str]) -> float:
    """Share of answers agreeing with the most common numeric value.
    Returns 1.0 when no answer contains a number."""
    values = [numeric_answers(a)[0] for a in answers if numeric_answers(a)]
    if not values:
        return 1.0
    most_common = Counter(values).most_common(1)[0][1]
    return most_common / len(values)


@dataclass
class BatchReport:
    reports: list[ConsistencyReport]

    @property
    def flagged(self) -> list[ConsistencyReport]:
        return [r for r in self.reports if r.verdict != "consistent"]

    @property
    def overall_consistency(self) -> float:
        if not self.reports:
            return 1.0
        return sum(r.mean_consistency for r in self.reports) / len(self.reports)

    def summary(self) -> str:
        return (f"Questions checked: {len(self.reports)}\n"
                f"Overall consistency: {self.overall_consistency:.2f}\n"
                f"Flagged for review: {len(self.flagged)}")

    def to_json(self) -> str:
        return json.dumps({
            "overall_consistency": round(self.overall_consistency, 4),
            "questions": [{
                "question": r.question,
                "answers": r.answers,
                "mean_consistency": round(r.mean_consistency, 4),
                "verdict": r.verdict,
                "contradiction_pairs": contradiction_pairs(r.answers),
                "numeric_consistency": round(numeric_consistency(r.answers), 4),
            } for r in self.reports],
        }, indent=2)


def evaluate_batch(cases: dict[str, list[str]], threshold: float = 0.55) -> BatchReport:
    """Evaluate many questions at once: {question: [answers...]}."""
    return BatchReport([evaluate_answers(q, a, threshold) for q, a in cases.items()])
