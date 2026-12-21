# LLM Consistency Testing Toolkit

A small, model agnostic Python toolkit for testing whether a large language model answers the same question consistently when it is asked in different words. Inconsistent answers are an early warning sign of knowledge gaps and unreliable responses, so this kind of testing matters before LLM based tools are trusted in real software.

## How it works

1. `paraphrase_variants(question)` generates prompt variants that ask the same question in different phrasings.
2. You collect the model's answers to those variants, from any API, local model, or manual session.
3. `evaluate_answers(question, answers)` scores pairwise agreement between answers and returns a consistency verdict.

## Quick start

```bash
python examples/demo.py
python -m unittest discover tests
```

No external dependencies; Python 3.10 or newer.

## Example

```python
from consistency import evaluate_answers

report = evaluate_answers(
    "Which organ pumps blood through the human body?",
    ["The heart pumps blood through the body.",
     "Blood is pumped around the body by the heart."],
)
print(report.summary())
```

## Author

Faryal Anum, Lecturer in Software Engineering, NASTP Institute of Information Technology (NIIT), Lahore. Research interests: trustworthy AI, AI system testing, and software quality.
