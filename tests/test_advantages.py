"""Unit tests for grouped math reward scoring and advantage normalization."""

from __future__ import annotations

import unittest

from lm49.training.advantages import evaluate_group_rewards, group_advantages


class GroupAdvantageTests(unittest.TestCase):
    def test_mixed_group_gives_signed_advantages_and_signal(self) -> None:
        summary = evaluate_group_rewards(
            completions=[
                "<reasoning>5 + 3 = 8</reasoning><answer>\\boxed{8}</answer>",
                "<reasoning>5 + 3 = 9</reasoning><answer>\\boxed{9}</answer>",
            ],
            reference="Minh has 5 + 3 = 8 books.\n#### 8",
            eps=1e-4,
            ddof=0,
        )
        self.assertEqual(summary.rewards, [1, 0])
        self.assertEqual(summary.parse_statuses, ["ok", "ok"])
        self.assertEqual(summary.predicted_values, ["8", "9"])
        self.assertEqual(summary.reference_value, "8")
        self.assertTrue(summary.has_signal)
        self.assertEqual(summary.num_correct, 1)
        self.assertEqual(summary.num_parsed, 2)
        self.assertGreater(summary.advantages[0], 0.0)
        self.assertLess(summary.advantages[1], 0.0)
        self.assertAlmostEqual(summary.advantages[0], -summary.advantages[1], places=6)
        self.assertAlmostEqual(summary.advantages[0], 0.5 / (0.5 + 1e-4), places=6)

    def test_homogeneous_groups_return_exact_zeros_without_signal(self) -> None:
        all_right = evaluate_group_rewards(
            ["<answer>10</answer>", "Final answer: 10"],
            "#### 10",
        )
        self.assertEqual(all_right.rewards, [1, 1])
        self.assertEqual(all_right.advantages, [0.0, 0.0])
        self.assertFalse(all_right.has_signal)

        all_wrong = evaluate_group_rewards(
            ["<answer>11</answer>", ""],
            "#### 10",
        )
        self.assertEqual(all_wrong.rewards, [0, 0])
        self.assertEqual(all_wrong.parse_statuses, ["ok", "missing"])
        self.assertEqual(all_wrong.advantages, [0.0, 0.0])
        self.assertFalse(all_wrong.has_signal)

    def test_parse_errors_and_conflicts_receive_zero_reward(self) -> None:
        summary = evaluate_group_rewards(
            completions=[
                "<answer>\\boxed{1/2}</answer>",
                "<answer>0.5 or 0.75</answer>",
                "<answer>not a number</answer>",
                "",
            ],
            reference="#### 0.5",
        )
        self.assertEqual(summary.rewards, [1, 0, 0, 0])
        self.assertEqual(summary.parse_statuses, ["ok", "conflict", "invalid", "missing"])
        self.assertTrue(summary.has_signal)
        self.assertEqual(summary.num_correct, 1)
        self.assertEqual(summary.num_parsed, 1)

    def test_invalid_gold_reference_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_group_rewards(["<answer>8</answer>", "<answer>9</answer>"], "no gold here")

    def test_ddof_options_and_validation(self) -> None:
        adv_pop, sig_pop, mean_pop, std_pop = group_advantages([1, 0], eps=1e-4, ddof=0)
        adv_smp, sig_smp, _, std_smp = group_advantages([1, 0], eps=1e-4, ddof=1)
        self.assertTrue(sig_pop and sig_smp)
        self.assertAlmostEqual(mean_pop, 0.5)
        self.assertAlmostEqual(std_pop, 0.5)
        self.assertAlmostEqual(std_smp, (0.5) ** 0.5)
        self.assertGreater(abs(adv_pop[0]), abs(adv_smp[0]))

        with self.assertRaises(ValueError):
            group_advantages([])
        with self.assertRaises(ValueError):
            group_advantages([1, 0], ddof=2)
        with self.assertRaises(ValueError):
            group_advantages([1, 0], eps=0.0)


if __name__ == "__main__":
    unittest.main()
