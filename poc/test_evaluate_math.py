import unittest

from poc.evaluate_math import evaluate_records, extract_final_answer


class ExtractFinalAnswerTests(unittest.TestCase):
    def test_gsm8k_reference_marker(self):
        self.assertEqual(
            extract_final_answer("work: 6 * 7 = 42\n#### 42"), "42"
        )

    def test_boxed_and_labeled_answers(self):
        self.assertEqual(extract_final_answer(r"Thus, \boxed{1,200}."), "1200")
        self.assertEqual(extract_final_answer("Final answer: $42.0"), "42")

    def test_standalone_numeric_last_line(self):
        self.assertEqual(extract_final_answer("Reasoning above.\n-3.50"), "-3.5")

    def test_rejects_unparseable_prediction(self):
        self.assertIsNone(extract_final_answer("I cannot determine the answer."))

    def test_evaluation_reports_accuracy_and_parse_rate(self):
        result = evaluate_records(
            [
                {"id": "one", "reference": "#### 42", "prediction": "Answer: 42"},
                {"id": "two", "reference": "#### 15", "prediction": "#### 14"},
                {"id": "three", "reference": "#### 8", "prediction": "unknown"},
            ]
        )
        self.assertEqual(result["examples"], 3)
        self.assertEqual(result["correct"], 1)
        self.assertAlmostEqual(result["accuracy"], 1 / 3)
        self.assertAlmostEqual(result["prediction_parse_rate"], 2 / 3)

    def test_invalid_reference_fails_loudly(self):
        with self.assertRaisesRegex(ValueError, "no parseable numeric reference"):
            evaluate_records(
                [{"reference": "missing", "prediction": "42"}]
            )


if __name__ == "__main__":
    unittest.main()
