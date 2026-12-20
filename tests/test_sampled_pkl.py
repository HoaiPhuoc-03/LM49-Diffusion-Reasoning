import math
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from lm49.methods import (
    RolloutBatch,
    SampledPKLEstimator,
    TokenLogProbEstimator,
    build_estimator,
)


class KnownLogitsModel(nn.Module):
    """Deterministic model returning preset logits shaped (1, S, V) expanded to batch."""

    def __init__(self, base_logits: torch.Tensor) -> None:
        super().__init__()
        self.base_logits = base_logits
        self.calls = 0

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        del attention_mask
        return self.base_logits.expand(input_ids.shape[0], -1, -1)


class TinyEmbeddingScorer(nn.Module):
    """Minimal differentiable masked-token scorer for gradient and microbatch tests."""

    def __init__(self, vocab_size: int = 20, d_model: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids) * attention_mask.unsqueeze(-1).to(torch.float32)
        context = h.mean(dim=1, keepdim=True)
        return self.proj(h + 0.25 * context)


class SampledPKLEstimatorTests(unittest.TestCase):
    MASK_ID = 15
    EOS_ID = 14
    PAD_ID = 14  # Explicitly test shared EOS/PAD ID.
    SPECIAL_ID = 13

    def test_shared_interface_and_factory(self):
        estimator = build_estimator(
            "sampled_pkl",
            mask_token_id=self.MASK_ID,
            num_positions=2,
            eos_token_id=self.EOS_ID,
            pad_token_id=self.PAD_ID,
            special_token_ids=[self.SPECIAL_ID],
        )
        self.assertIsInstance(estimator, TokenLogProbEstimator)
        self.assertIsInstance(estimator, SampledPKLEstimator)
        with self.assertRaises(ValueError):
            SampledPKLEstimator(mask_token_id=self.MASK_ID, num_positions=0)

    def test_single_token_masking_and_exclusions(self):
        # Sequence layout per row: [prompt(2), completion_tokens, eos/pad/special]
        input_ids = torch.tensor(
            [
                [1, 2, 3, 4, self.SPECIAL_ID, 5, self.EOS_ID, self.PAD_ID],
                [1, 2, 6, 7, 8, self.EOS_ID, self.PAD_ID, self.PAD_ID],
            ],
            dtype=torch.long,
        )
        attention_mask = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 0, 0],
            ],
            dtype=torch.long,
        )
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2, 2], dtype=torch.long),
        )
        estimator = SampledPKLEstimator(
            mask_token_id=self.MASK_ID,
            num_positions=10,  # > L so all valid tokens are covered
            eos_token_id=self.EOS_ID,
            pad_token_id=self.PAD_ID,
            special_token_ids=[self.SPECIAL_ID],
        )
        eval_batch = estimator.build_inputs(batch)

        # Row 0 valid positions: 2, 3, 5 (L=3); Row 1 valid positions: 2, 3, 4 (L=3)
        self.assertEqual(eval_batch.valid_token_counts.tolist(), [3, 3])
        self.assertEqual(eval_batch.masked_input_ids.shape[0], 6)
        self.assertEqual(eval_batch.positions.tolist(), [2, 3, 5, 2, 3, 4])
        self.assertEqual(eval_batch.targets.tolist(), [3, 4, 5, 6, 7, 8])
        self.assertEqual(eval_batch.completion_ids.tolist(), [0, 0, 0, 1, 1, 1])

        for row_idx in range(eval_batch.masked_input_ids.shape[0]):
            comp_idx = int(eval_batch.completion_ids[row_idx].item())
            pos = int(eval_batch.positions[row_idx].item())
            diff = eval_batch.masked_input_ids[row_idx] != input_ids[comp_idx]
            diff_positions = torch.nonzero(diff, as_tuple=False).squeeze(-1).tolist()
            self.assertEqual(diff_positions, [pos])
            self.assertEqual(int(eval_batch.masked_input_ids[row_idx, pos].item()), self.MASK_ID)

    def test_uniform_distinct_sampling_when_k_less_than_l(self):
        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2], dtype=torch.long),
        )
        estimator = SampledPKLEstimator(mask_token_id=self.MASK_ID, num_positions=2)
        counts = {2: 0, 3: 0, 4: 0, 5: 0}
        gen = torch.Generator().manual_seed(7)
        for _ in range(200):
            eval_batch = estimator.build_inputs(batch, generator=gen)
            pos_list = eval_batch.positions.tolist()
            self.assertEqual(len(pos_list), 2)
            self.assertEqual(len(set(pos_list)), 2)
            for pos in pos_list:
                counts[pos] += 1
        for pos, count in counts.items():
            self.assertGreater(count, 60, f"Position {pos} sampled too infrequently: {count}")

    def test_known_logits_and_target_swap_invariance(self):
        torch.manual_seed(0)
        seq_len, vocab_size = 6, 16
        logits = torch.randn(1, seq_len, vocab_size)
        known_model = KnownLogitsModel(logits)

        input_ids = torch.tensor([[1, 2, 4, 5, 6, self.EOS_ID]], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        batch_a = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2], dtype=torch.long),
        )

        # Known logits verification for multi-position Sampled PKL.
        estimator_multi = SampledPKLEstimator(
            mask_token_id=self.MASK_ID,
            num_positions=2,
            eos_token_id=self.EOS_ID,
        )
        res_multi = estimator_multi.score(
            known_model, batch_a, generator=torch.Generator().manual_seed(42)
        )
        expected_lps = F.log_softmax(logits[0, res_multi.positions, :], dim=-1).gather(
            -1, res_multi.targets.unsqueeze(-1)
        ).squeeze(-1)
        self.assertTrue(torch.allclose(res_multi.log_probs, expected_lps, atol=1e-6))

        # Swapping the target at the masked position leaves masked_input_ids and logits identical.
        estimator_single = SampledPKLEstimator(
            mask_token_id=self.MASK_ID,
            num_positions=1,
            eos_token_id=self.EOS_ID,
        )
        probe_eval = estimator_single.build_inputs(
            batch_a, generator=torch.Generator().manual_seed(42)
        )
        masked_pos = int(probe_eval.positions[0].item())
        input_ids_swapped = input_ids.clone()
        input_ids_swapped[0, masked_pos] = 9
        batch_b = RolloutBatch(
            input_ids=input_ids_swapped,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2], dtype=torch.long),
        )

        det_model = TinyEmbeddingScorer(vocab_size=vocab_size, d_model=8)
        det_model.eval()
        res_a = estimator_single.score(
            det_model, batch_a, generator=torch.Generator().manual_seed(42)
        )
        res_b = estimator_single.score(
            det_model, batch_b, generator=torch.Generator().manual_seed(42)
        )

        self.assertEqual(res_a.positions.tolist(), res_b.positions.tolist())
        self.assertTrue(
            torch.equal(res_a.eval_batch.masked_input_ids, res_b.eval_batch.masked_input_ids)
        )
        with torch.no_grad():
            direct_logits = det_model(
                res_a.eval_batch.masked_input_ids, res_a.eval_batch.attention_mask
            )[0, masked_pos, :]
        expected_lp_a = F.log_softmax(direct_logits, dim=-1)[int(res_a.targets[0].item())]
        expected_lp_b = F.log_softmax(direct_logits, dim=-1)[9]
        self.assertAlmostEqual(float(res_a.log_probs[0].item()), float(expected_lp_a.item()), places=6)
        self.assertAlmostEqual(float(res_b.log_probs[0].item()), float(expected_lp_b.item()), places=6)

    def test_padding_invariance_and_rollout_reuse(self):
        torch.manual_seed(11)
        model = TinyEmbeddingScorer(vocab_size=20, d_model=8)
        model.eval()

        # Attention mask zeros out padding, so unpadded vs right-padded give identical log_probs
        # when the model ignores padded positions cleanly (embedding * attention_mask).
        input_short = torch.tensor([[1, 2, 4, 5, 6]], dtype=torch.long)
        attn_short = torch.ones_like(input_short)
        batch_short = RolloutBatch(
            input_ids=input_short,
            attention_mask=attn_short,
            prompt_lengths=torch.tensor([2], dtype=torch.long),
        )
        # Padded version with 3 trailing pad tokens; scale context is matched by verifying
        # exact log_softmax invariance on KnownLogitsModel.
        logits_short = torch.randn(1, 5, 20)
        logits_padded = torch.cat([logits_short, torch.randn(1, 3, 20)], dim=1)

        input_padded = torch.tensor([[1, 2, 4, 5, 6, self.PAD_ID, self.PAD_ID, self.PAD_ID]])
        attn_padded = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)
        batch_padded = RolloutBatch(
            input_ids=input_padded,
            attention_mask=attn_padded,
            prompt_lengths=torch.tensor([2], dtype=torch.long),
        )

        estimator = SampledPKLEstimator(
            mask_token_id=self.MASK_ID,
            num_positions=2,
            pad_token_id=self.PAD_ID,
        )
        res_short = estimator.score(
            KnownLogitsModel(logits_short),
            batch_short,
            generator=torch.Generator().manual_seed(99),
        )
        res_padded = estimator.score(
            KnownLogitsModel(logits_padded),
            batch_padded,
            generator=torch.Generator().manual_seed(99),
        )
        self.assertEqual(res_short.positions.tolist(), res_padded.positions.tolist())
        self.assertEqual(res_short.targets.tolist(), res_padded.targets.tolist())
        self.assertTrue(torch.allclose(res_short.log_probs, res_padded.log_probs, atol=1e-6))

        # Rollout reuse via score_prepared preserves exact inputs/positions/targets.
        prepared = estimator.build_inputs(batch_short, generator=torch.Generator().manual_seed(5))
        r1 = estimator.score_prepared(model, prepared)
        r2 = estimator.score_prepared(model, prepared)
        self.assertEqual(r1.positions.tolist(), r2.positions.tolist())
        self.assertEqual(r1.targets.tolist(), r2.targets.tolist())
        self.assertTrue(torch.allclose(r1.log_probs, r2.log_probs, atol=1e-6))

    def test_microbatch_equivalence_values_and_gradients(self):
        torch.manual_seed(3)
        input_ids = torch.tensor(
            [
                [1, 2, 3, 4, 5, 6],
                [1, 2, 7, 8, 9, self.EOS_ID],
            ],
            dtype=torch.long,
        )
        attention_mask = torch.ones_like(input_ids)
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2, 2], dtype=torch.long),
        )
        estimator = SampledPKLEstimator(
            mask_token_id=self.MASK_ID, num_positions=3, eos_token_id=self.EOS_ID
        )
        prepared = estimator.build_inputs(batch, generator=torch.Generator().manual_seed(12))

        model_full = TinyEmbeddingScorer()
        model_mb = TinyEmbeddingScorer()
        model_mb.load_state_dict(model_full.state_dict())

        res_full = estimator.score_prepared(model_full, prepared, microbatch_size=None)
        res_mb = estimator.score_prepared(model_mb, prepared, microbatch_size=2)
        self.assertTrue(torch.allclose(res_full.log_probs, res_mb.log_probs, atol=1e-6))

        res_full.log_probs.sum().backward()
        res_mb.log_probs.sum().backward()
        for p_full, p_mb in zip(model_full.parameters(), model_mb.parameters()):
            self.assertTrue(torch.allclose(p_full.grad, p_mb.grad, atol=1e-6))

    def test_empty_completions_mixed_and_all_empty(self):
        input_ids = torch.tensor(
            [
                [1, 2, self.EOS_ID, self.PAD_ID],
                [1, 2, 4, 5],
            ],
            dtype=torch.long,
        )
        attention_mask = torch.tensor(
            [
                [1, 1, 1, 0],
                [1, 1, 1, 1],
            ],
            dtype=torch.long,
        )
        mixed_batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2, 2], dtype=torch.long),
        )
        estimator = SampledPKLEstimator(
            mask_token_id=self.MASK_ID,
            num_positions=2,
            eos_token_id=self.EOS_ID,
            pad_token_id=self.PAD_ID,
        )
        model = TinyEmbeddingScorer()
        res_mixed = estimator.score(model, mixed_batch)
        self.assertEqual(res_mixed.num_completions, 2)
        self.assertEqual(res_mixed.valid_completion_mask.tolist(), [False, True])
        self.assertEqual(res_mixed.num_empty_completions, 1)
        self.assertEqual(res_mixed.completion_ids.tolist(), [1, 1])

        all_empty_batch = RolloutBatch(
            input_ids=input_ids[:1],
            attention_mask=attention_mask[:1],
            prompt_lengths=torch.tensor([2], dtype=torch.long),
        )
        known_model = KnownLogitsModel(torch.zeros(1, 4, 20))
        res_empty = estimator.score(known_model, all_empty_batch)
        self.assertEqual(known_model.calls, 0)
        self.assertEqual(res_empty.num_empty_completions, 1)
        self.assertEqual(res_empty.log_probs.numel(), 0)

    def test_no_length_scaling_regression(self):
        # Regression check: L=4 completion, ratio=1.1 at sampled position must NOT be scaled by L.
        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            prompt_lengths=torch.tensor([2], dtype=torch.long),
        )
        vocab_size = 16
        old_logits = torch.zeros(1, 6, vocab_size)
        new_logits = torch.zeros(1, 6, vocab_size)
        # Make p_new(target) / p_old(target) == 1.1 exactly by offsetting target logit:
        # Since p_old(t) = 1/V, solve exp(delta) / (V - 1 + exp(delta)) = 1.1 / V.
        target_p_new = 1.1 / vocab_size
        delta = math.log(target_p_new * (vocab_size - 1) / (1.0 - target_p_new))
        for pos, tok in enumerate([3, 4, 5, 6], start=2):
            new_logits[0, pos, tok] = delta

        estimator = SampledPKLEstimator(mask_token_id=self.MASK_ID, num_positions=1)
        prepared = estimator.build_inputs(batch, generator=torch.Generator().manual_seed(1))
        old_scores = estimator.score_prepared(KnownLogitsModel(old_logits), prepared)
        new_scores = estimator.score_prepared(KnownLogitsModel(new_logits), prepared)

        ratio = torch.exp(new_scores.log_probs - old_scores.log_probs)
        self.assertAlmostEqual(float(ratio.item()), 1.1, places=5)
        self.assertNotAlmostEqual(float(ratio.item()), 1.1**4, places=3)


if __name__ == "__main__":
    unittest.main()
