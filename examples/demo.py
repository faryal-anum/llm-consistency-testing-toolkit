import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from consistency import evaluate_answers, paraphrase_variants

question = "Which organ pumps blood through the human body?"
print("Prompt variants sent to the model:")
for variant in paraphrase_variants(question):
    print(" -", variant)

answers = [
    "The heart pumps blood through the human body.",
    "Blood is pumped around the body by the heart.",
    "The human heart is the organ responsible for pumping blood.",
    "The liver pumps blood through the body.",  # deliberately wrong answer
]
print()
print(evaluate_answers(question, answers).summary())
