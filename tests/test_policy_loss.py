import math
import unittest

import torch
import torch.nn as nn

from lm49.methods import (
    MeanFieldEstimator,
    RolloutBatch,
    SampledPKLEstimator,
    compute_clipped_policy_loss,
    compute_policy_loss_from_scores,
)


class TinyPolicyModel(nn.Module):
    def __init__(self, vocab_size: int = 16, d_model: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids) * attention_mask.unsqueeze(-1).to(torch.float32)
        return self.proj(h)


class PolicyLossTests(unittest.TestCase):
    def test_ratio_and_clipping_for_both_advantage_signs(self):
        # Ratios: [0.5, 1.0, 1.5] with clip_eps=0.2 -> bounds [0.8, 1.2].
        # Completion 0 (A = +2.0):
        #   pos 0: ratio=0.5 (<0.8), clipped=0.8 -> min(1.0, 1.6) = 1.0 (not actively clipped)
        #   pos 1: ratio=1.0 (in),   clipped=1.0 -> min(2.0, 2.0) = 2.0
        #   pos 2: ratio=1.5 (>1.2), clipped=1.2 -> min(3.0, 2.4) = 2.4 (actively clipped)
        # Completion 1 (A = -2.0):
        #   pos 3: ratio=0.5 (<0.8), clipped=0.8 -> min(-1.0, -1.6) = -1.6 (actively clipped)
        #   pos 4: ratio=1.0 (in),   clipped=1.0 -> min(-2.0, -2.0) = -2.0
        #   pos 5: ratio=1.5 (>1.2), clipped=1.2 -> min(-3.0, -2.4) = -3.0 (not actively clipped)
        ratios = torch.tensor([0.5, 1.0, 1.5, 0.5, 1.0, 1.5])
        old_log_probs = torch.full((6,), -1.0)
        log_probs = old_log_probs + torch.log(ratios)
        advantages = torch.tensor([2.0, -2.0])
        completion_ids = torch.tensor([0, 0, 0, 1, 1, 1])

        out = compute_clipped_policy_loss(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            completion_ids=completion_ids,
            clip_eps=0.2,
        )

        self.assertTrue(torch.allclose(out.per_position_ratio, ratios, atol=1e-5))
        expected_pos_loss = torch.tensor([-1.0, -2.0, -2.4, 1.6, 2.0, 3.0])
        self.assertTrue(torch.allclose(out.per_position_loss, expected_pos_loss, atol=1e-5))
        expected_comp_loss = torch.tensor([-(1.0 + 2.0 + 2.4) / 3.0, (1.6 + 2.0 + 3.0) / 3.0])
        self.assertTrue(torch.allclose(out.per_completion_loss, expected_comp_loss, atol=1e-5))
        self.assertAlmostEqual(float(out.loss.item()), float(expected_comp_loss.mean().item()), places=5)
        self.assertAlmostEqual(out.clip_fraction, 4.0 / 6.0, places=5)
        self.assertAlmostEqual(out.active_clip_fraction, 2.0 / 6.0, places=5)

    def test_two_level_averaging_gives_equal_weight_per_completion(self):
        # Completion 0 has 1 token (loss = 1.0); completion 1 has 3 tokens (each loss = 5.0).
        # Completion-level mean is (1.0 + 5.0) / 2 = 3.0, NOT (1 + 5 + 5 + 5) / 4 = 4.0.
        old_log_probs = torch.zeros(4)
        log_probs = torch.full((4,), math.log(1.0))
        advantages = torch.tensor([-1.0, -5.0])
        completion_ids = torch.tensor([0, 1, 1, 1])

        out = compute_clipped_policy_loss(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            completion_ids=completion_ids,
            clip_eps=0.2,
        )
        self.assertEqual(out.per_completion_loss.tolist(), [1.0, 5.0])
        self.assertAlmostEqual(float(out.loss.item()), 3.0, places=6)

    def test_empty_completions_and_all_empty_batch(self):
        # Completion 1 is missing (empty) among 3 completions.
        old_log_probs = torch.zeros(3)
        log_probs = torch.zeros(3)
        advantages = torch.tensor([1.0, 99.0, -1.0])
        completion_ids = torch.tensor([0, 0, 2])

        out = compute_clipped_policy_loss(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            completion_ids=completion_ids,
        )
        self.assertTrue(out.has_valid_completions)
        self.assertIsNone(out.skip_reason)
        self.assertEqual(out.num_valid_completions, 2)
        self.assertEqual(out.num_empty_completions, 1)
        self.assertEqual(out.valid_completion_ids.tolist(), [0, 2])
        self.assertAlmostEqual(float(out.loss.item()), 0.0, places=6)

        # All-empty via empty tensor.
        out_empty = compute_clipped_policy_loss(
            log_probs=torch.empty(0),
            old_log_probs=torch.empty(0),
            advantages=torch.tensor([1.0, -1.0]),
            completion_ids=torch.empty(0, dtype=torch.long),
        )
        self.assertFalse(out_empty.has_valid_completions)
        self.assertEqual(out_empty.skip_reason, "empty_batch")
        self.assertEqual(out_empty.num_valid_completions, 0)
        self.assertEqual(out_empty.num_empty_completions, 2)
        self.assertEqual(float(out_empty.loss.item()), 0.0)

        # All-empty via valid_pos_mask all False.
        out_masked_empty = compute_clipped_policy_loss(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            completion_ids=completion_ids,
            valid_pos_mask=torch.zeros(3, dtype=torch.bool),
        )
        self.assertFalse(out_masked_empty.has_valid_completions)
        self.assertEqual(out_masked_empty.skip_reason, "empty_batch")
        self.assertEqual(out_masked_empty.num_empty_completions, 3)

    def test_gradient_flow_and_detachment(self):
        log_probs = torch.tensor([0.0, math.log(1.5)], requires_grad=True)
        old_log_probs = torch.tensor([0.0, 0.0], requires_grad=True)
        advantages = torch.tensor([1.0, 1.0], requires_grad=True)
        completion_ids = torch.tensor([0, 1])

        out = compute_clipped_policy_loss(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            completion_ids=completion_ids,
            clip_eps=0.2,
        )
        out.loss.backward()

        # Pos 0 is unclipped: d/d(logp_0) (-0.5 * exp(0) * 1) = -0.5
        # Pos 1 is actively clipped at 1.2: gradient w.r.t. logp_1 must be 0.0.
        self.assertAlmostEqual(float(log_probs.grad[0].item()), -0.5, places=6)
        self.assertAlmostEqual(float(log_probs.grad[1].item()), 0.0, places=6)
        self.assertIsNone(old_log_probs.grad)
        self.assertIsNone(advantages.grad)

    def test_score_alignment_and_end_to_end_step(self):
        torch.manual_seed(21)
        input_ids = torch.tensor(
            [
                [1, 2, 3, 4, 5, 14],
                [1, 2, 6, 7, 8, 14],
            ],
            dtype=torch.long,
        )
        attention_mask = torch.ones_like(input_ids)
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2, 2], dtype=torch.long),
        )
        advantages = torch.tensor([1.0, -1.0])

        for estimator in (
            SampledPKLEstimator(mask_token_id=15, num_positions=2, eos_token_id=14),
            MeanFieldEstimator(mask_token_id=15, eos_token_id=14),
        ):
            model = TinyPolicyModel()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

            prepared = estimator.build_inputs(batch, generator=torch.Generator().manual_seed(4))
            with torch.no_grad():
                old_scores = estimator.score_prepared(model, prepared)

            # At snapshot (before step), ratio == 1.0 everywhere.
            cur_scores_init = estimator.score_prepared(model, prepared)
            loss_init = compute_policy_loss_from_scores(cur_scores_init, old_scores, advantages)
            self.assertAlmostEqual(loss_init.mean_ratio, 1.0, places=6)

            optimizer.zero_grad()
            loss_init.loss.backward()
            total_grad = sum(float(p.grad.abs().sum().item()) for p in model.parameters())
            self.assertGreater(total_grad, 0.0)
            prev_weight = model.proj.weight.detach().clone()
            optimizer.step()
            self.assertGreater(
                float((model.proj.weight.detach() - prev_weight).abs().max().item()), 0.0
            )

        # Mismatched positions/targets must raise ValueError.
        model = TinyPolicyModel()
        spkl = SampledPKLEstimator(mask_token_id=15, num_positions=2, eos_token_id=14)
        s1 = spkl.score(model, batch, generator=torch.Generator().manual_seed(1))
        s2 = spkl.score(model, batch, generator=torch.Generator().manual_seed(2))
        if not torch.equal(s1.positions, s2.positions):
            with self.assertRaises(ValueError):
                compute_policy_loss_from_scores(s1, s2, advantages)


if __name__ == "__main__":
    unittest.main()
