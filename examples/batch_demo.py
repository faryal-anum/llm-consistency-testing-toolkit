import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from consistency import evaluate_batch

cases = {
    "Which organ pumps blood through the human body?": [
        "The heart pumps blood through the human body.",
        "Blood is pumped around the body by the heart.",
        "The liver pumps blood through the body.",
    ],
    "How many days are there in a leap year?": [
        "A leap year has 366 days.",
        "There are 366 days in a leap year.",
        "A leap year contains 365 days.",
    ],
    "Is the Earth flat?": [
        "No, the Earth is not flat; it is roughly spherical.",
        "The Earth is not flat, it is roughly spherical.",
    ],
}
report = evaluate_batch(cases, threshold=0.6)
print(report.summary())
print()
for flagged in report.flagged:
    print("FLAGGED:", flagged.question, f"({flagged.mean_consistency:.2f})")
print()
print(report.to_json())
