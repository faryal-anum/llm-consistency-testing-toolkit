# Design notes

## Why consistency testing

A model that answers the same question differently when the wording changes is signalling uncertainty, memorised fragments, or sensitivity to phrasing. Consistency checks are cheap, need no labelled ground truth, and catch a class of failures that single prompt testing misses.

## Design choices

- **Model agnostic.** The toolkit never calls an LLM itself. Answers can come from any API, a local model, or a manual session, which keeps the toolkit usable in classrooms without API keys.
- **Transparent scoring.** Bag of words cosine similarity is easy to explain to students and audit. Every score can be traced to shared words.
- **Three complementary signals.** Overall similarity, negation based contradiction pairs, and numeric agreement each catch different failure shapes.
- **Flag, do not judge.** The verdict is "consistent" or "review manually". Final judgement stays with a human.

## Known limitations

- Lexical similarity penalises correct paraphrases with little word overlap.
- Negation detection is marker based and misses subtle contradictions.
- Threshold choice (default 0.55) should be calibrated per use case; the batch demo shows 0.6 flagging a wrong answer set that 0.55 passed.

## Future work

- Optional embedding based similarity behind the same interface
- Per question answer clustering to show the majority and minority answers
- CSV input for answer sets collected from evaluation harnesses
