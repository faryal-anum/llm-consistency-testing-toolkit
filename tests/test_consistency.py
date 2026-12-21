import sys, pathlib, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from consistency import cosine_similarity, evaluate_answers, paraphrase_variants

class TestConsistency(unittest.TestCase):
    def test_identical_answers_score_one(self):
        self.assertAlmostEqual(cosine_similarity("the heart pumps blood", "the heart pumps blood"), 1.0)

    def test_unrelated_answers_score_low(self):
        self.assertLess(cosine_similarity("the heart pumps blood", "cats sleep all day"), 0.2)

    def test_consistent_set_passes(self):
        report = evaluate_answers("Q?", ["The heart pumps blood.", "Blood is pumped by the heart."])
        self.assertEqual(report.verdict, "consistent")

    def test_single_answer_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_answers("Q?", ["only one"])

    def test_paraphrases_keep_question(self):
        variants = paraphrase_variants("What is gravity?")
        self.assertEqual(len(variants), 4)
        self.assertTrue(all("gravity" in v for v in variants))

if __name__ == "__main__":
    unittest.main()

from consistency import contradiction_pairs, evaluate_batch, numeric_consistency

class TestAdvancedChecks(unittest.TestCase):
    def test_contradiction_pair_detected(self):
        answers = ["The Earth is flat.", "The Earth is not flat."]
        self.assertEqual(contradiction_pairs(answers), [(0, 1)])

    def test_no_contradiction_when_both_negate(self):
        answers = ["The Earth is not flat.", "It is not true that the Earth is flat."]
        self.assertEqual(contradiction_pairs(answers), [])

    def test_numeric_consistency(self):
        answers = ["366 days", "There are 366 days", "365 days"]
        self.assertAlmostEqual(numeric_consistency(answers), 2 / 3)

    def test_numeric_consistency_without_numbers(self):
        self.assertEqual(numeric_consistency(["yes", "yes indeed"]), 1.0)

    def test_batch_report_flags_inconsistent(self):
        report = evaluate_batch({
            "Q1": ["The heart pumps blood.", "Blood is pumped by the heart."],
            "Q2": ["Cats are mammals.", "Quantum tunnelling enables diodes."],
        })
        self.assertEqual(len(report.flagged), 1)
        self.assertIn("overall_consistency", report.to_json())
