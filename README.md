# LLM Consistency Testing Toolkit

A model agnostic Python toolkit for testing whether a large language model answers the same question consistently when it is asked in different words. Inconsistent answers are an early warning sign of knowledge gaps and unreliable responses, so this kind of testing matters before LLM based tools are trusted in real software.

## How it works

```mermaid
flowchart LR
    Q[Question] --> P[Paraphrase variants]
    P --> M[Any LLM: API, local model, or manual session]
    M --> A[Collected answers]
    A --> S[Pairwise similarity scoring]
    A --> C[Contradiction pair detection]
    A --> N[Numeric agreement check]
    S --> R[Consistency report]
    C --> R
    N --> R
    R --> F{Consistent?}
    F -->|Yes| OK[Accept]
    F -->|No| H[Flag for human review]
```

## Features

- Paraphrase prompt generation for the same question
- Pairwise answer agreement scoring (bag of words cosine similarity)
- Contradiction detection: pairs where one answer negates and the other does not
- Numeric answer consistency for factual questions with numbers
- Batch evaluation across many questions with JSON report export
- Zero external dependencies, Python 3.10 or newer

## Quick start

```bash
python examples/demo.py
python examples/batch_demo.py
python -m unittest discover tests
```

## Example

```python
from consistency import evaluate_answers, evaluate_batch

report = evaluate_answers(
    "Which organ pumps blood through the human body?",
    ["The heart pumps blood through the body.",
     "Blood is pumped around the body by the heart."],
)
print(report.summary())

batch = evaluate_batch({"How many days in a leap year?": ["366 days", "366 days"]})
print(batch.to_json())
```

## Project structure

```
src/consistency.py        scoring, contradiction and numeric checks, batch reports
examples/demo.py          single question demo
examples/batch_demo.py    batch evaluation with JSON output
tests/test_consistency.py unit tests
docs/design.md            design notes and limitations
```

## Limitations

Similarity is lexical, not semantic: two correct answers in very different words can score low, and a fluent wrong answer can score high. The toolkit flags cases for human review; it does not replace it. See [docs/design.md](docs/design.md).

## Author

Faryal Anum, Software Engineer. Research interests: trustworthy AI, AI system testing, and software quality.

## License

MIT, see [LICENSE](LICENSE).
