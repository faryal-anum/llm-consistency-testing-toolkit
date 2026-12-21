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
