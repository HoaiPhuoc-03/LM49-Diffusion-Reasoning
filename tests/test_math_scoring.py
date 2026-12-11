from fractions import Fraction
import unittest

from lm49.evaluation.evaluate_math import evaluate_records
from lm49.evaluation.math_answers import parse_prediction, score_answer
from lm49.training.rewards import math_reward


class MathAnswerTests(unittest.TestCase):
    def test_supported_formats(self):
        cases = (
            ("<answer>\n10\n</answer><|eot_id|><|endoftext|>", "10", "answer_tag"),
            (r"<answer> \boxed{10.00}</answer>", "10", "answer_tag"),
            (r"<answer> \boxed{10}", "10", "answer_tag_unclosed"),
            (r"Thus, \boxed{1,200} goats.", "1200", "boxed"),
            ("Final answer: $42.0", "42", "label"),
            ("After calculating, the answer is 42.", "42", "label"),
            ("#### 42", "42", "label"),
            ("Reasoning above.\n-3.50", "-7/2", "last_line"),
            ("<answer>−3.50</answer>", "-7/2", "answer_tag"),
            ("<answer>Final answer: 1 / 2</answer>", "1/2", "answer_tag"),
            ("Final answer: 1/2", "1/2", "label"),
            (r"\boxed{\frac{1}{2}}", "1/2", "boxed"),
            (r"\boxed{-\dfrac{1}{2}}", "-1/2", "boxed"),
            (r"\boxed{8}\n\boxed{8.0}", "8", "boxed"),
            (r"<answer>8 or \boxed{8.0}</answer>", "8", "answer_tag"),
        )
        for completion, value, source in cases:
            with self.subTest(completion=completion):
                answer = parse_prediction(completion)
                self.assertEqual(answer.value, Fraction(value))
                self.assertEqual(answer.status, "ok")
                self.assertEqual(answer.source, source)

    def test_conflicting_answers(self):
        cases = (
            "<answer>8 or 10</answer>",
            r"<answer>\boxed{8} or \boxed{10}</answer>",
            "<answer>8</answer><answer>10</answer>",
            r"<answer>8</answer> \boxed{10}",
            r"\boxed{8} \boxed{10}",
            r"\boxed{8} or 10",
            "Answer: 8\nFinal answer: 10",
            "After calculating, the answer is 8. The final answer is 10.",
        )
        for completion in cases:
            with self.subTest(completion=completion):
                answer = parse_prediction(completion)
                self.assertIsNone(answer.value)
                self.assertEqual(answer.status, "conflict")
                self.assertEqual(math_reward(completion, "#### 10"), 0)

    def test_malformed_or_incomplete_answer_is_not_partially_accepted(self):
        cases = (
            r"\boxed{10} <answer></answer>",
            "<answer>1/0</answer>",
            "Final answer: 1/0",
            "Final answer: 1 + 2",
            "Final answer: 10,00",
            "<answer>NaN</answer>",
            "<answer>10, 42</answer>",
            r"\boxed{10} \boxed{",
            "I cannot determine the answer.",
            "",
        )
        for completion in cases:
            with self.subTest(completion=completion):
                self.assertIsNone(parse_prediction(completion).value)
                self.assertEqual(math_reward(completion, "#### 10"), 0)

    def test_explicit_reasoning_and_text_after_stop_are_excluded(self):
        self.assertEqual(math_reward(r"<reasoning>\boxed{3}</reasoning> \boxed{10}", "#### 10"), 1)
        self.assertEqual(math_reward(r"<reasoning>\boxed{10}</reasoning>", "#### 10"), 0)
        self.assertEqual(math_reward("<answer>8</answer><|eot_id|><answer>10</answer>", "#### 8"), 1)

    def test_numeric_equivalence_is_exact(self):
        self.assertTrue(score_answer(r"\boxed{\frac{1}{2}}", "calculation\n#### 0.5").correct)
        self.assertFalse(score_answer("Final answer: 0.3333333333333333", "#### 1/3").correct)
        self.assertTrue(score_answer("0.123456789012345678901234567890", "#### 0.123456789012345678901234567890").correct)

    def test_evaluator_uses_reward_labels_and_counts_parse_errors(self):
        records = [
            {"id": "right", "reference": "#### 10", "prediction": "<answer>10</answer>"},
            {"id": "wrong", "reference": "#### 10", "prediction": "<answer>11</answer>"},
            {"id": "missing", "reference": "#### 10", "prediction": ""},
            {"id": "conflict", "reference": "#### 10", "prediction": "<answer>10 or 11</answer>"},
        ]
        result = evaluate_records(records)
        rewards = [math_reward(row["prediction"], row["reference"]) for row in records]
        self.assertEqual(rewards, [1, 0, 0, 0])
        self.assertEqual(rewards, [int(item["correct"]) for item in result["items"]])
        self.assertEqual(result["examples"], 4)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["accuracy"], 0.25)
        self.assertEqual(result["prediction_parse_rate"], 0.5)

    def test_invalid_reference_surfaces_as_dataset_error(self):
        with self.assertRaisesRegex(ValueError, "Record bad has no parseable numeric reference"):
            evaluate_records([{"id": "bad", "reference": "#### NaN", "prediction": "10"}])
        with self.assertRaisesRegex(ValueError, "No parseable numeric reference"):
            math_reward("10", "")

    def test_empty_evaluation(self):
        result = evaluate_records([])
        self.assertEqual(result["accuracy"], 0)
        self.assertEqual(result["prediction_parse_rate"], 0)
        self.assertEqual(result["items"], [])
