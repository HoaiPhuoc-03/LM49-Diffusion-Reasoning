import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from lm49.methods import (
    MeanFieldEstimator,
    RolloutBatch,
    SampledPKLEstimator,
    TokenLogProbEstimator,
    build_estimator,
)


class KnownLogitsModel(nn.Module):
    def __init__(self, base_logits: torch.Tensor) -> None:
        super().__init__()
        self.base_logits = base_logits
        self.calls = 0

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        del attention_mask
        return self.base_logits.expand(input_ids.shape[0], -1, -1)


class TinyEmbeddingScorer(nn.Module):
    def __init__(self, vocab_size: int = 20, d_model: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids) * attention_mask.unsqueeze(-1).to(torch.float32)
        return self.proj(h)


class MeanFieldEstimatorTests(unittest.TestCase):
    MASK_ID = 15
    EOS_ID = 14
    PAD_ID = 14
    SPECIAL_ID = 13

    def test_shared_interface_and_factory(self):
        estimator = build_estimator(
            "mean_field",
            mask_token_id=self.MASK_ID,
            num_positions=3,  # Ignored cleanly for unified config construction.
            eos_token_id=self.EOS_ID,
            pad_token_id=self.PAD_ID,
        )
        self.assertIsInstance(estimator, TokenLogProbEstimator)
        self.assertIsInstance(estimator, MeanFieldEstimator)

    def test_full_completion_masking_and_exclusions(self):
        input_ids = torch.tensor(
            [
                [1, 2, 3, 4, self.SPECIAL_ID, 5, self.EOS_ID, self.PAD_ID],
                [1, 2, 6, 7, self.EOS_ID, self.PAD_ID, self.PAD_ID, self.PAD_ID],
            ],
            dtype=torch.long,
        )
        attention_mask = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 0, 0, 0],
            ],
            dtype=torch.long,
        )
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2, 2], dtype=torch.long),
        )
        estimator = MeanFieldEstimator(
            mask_token_id=self.MASK_ID,
            eos_token_id=self.EOS_ID,
            pad_token_id=self.PAD_ID,
            special_token_ids=[self.SPECIAL_ID],
        )
        eval_batch = estimator.build_inputs(batch)

        self.assertEqual(eval_batch.masked_input_ids.shape[0], 2)
        self.assertEqual(eval_batch.row_indices.tolist(), [0, 0, 0, 1, 1])
        self.assertEqual(eval_batch.completion_ids.tolist(), [0, 0, 0, 1, 1])
        self.assertEqual(eval_batch.positions.tolist(), [2, 3, 5, 2, 3])
        self.assertEqual(eval_batch.targets.tolist(), [3, 4, 5, 6, 7])

        expected_row0 = torch.tensor(
            [1, 2, self.MASK_ID, self.MASK_ID, self.SPECIAL_ID, self.MASK_ID, self.EOS_ID, self.PAD_ID]
        )
        expected_row1 = torch.tensor(
            [1, 2, self.MASK_ID, self.MASK_ID, self.EOS_ID, self.PAD_ID, self.PAD_ID, self.PAD_ID]
        )
        self.assertTrue(torch.equal(eval_batch.masked_input_ids[0], expected_row0))
        self.assertTrue(torch.equal(eval_batch.masked_input_ids[1], expected_row1))

    def test_known_logits_and_matches_sampled_pkl_when_l_equals_1(self):
        torch.manual_seed(5)
        logits = torch.randn(1, 5, 16)
        model = KnownLogitsModel(logits)

        input_ids = torch.tensor([[1, 2, 7, self.EOS_ID, self.PAD_ID]], dtype=torch.long)
        attention_mask = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.long)
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2], dtype=torch.long),
        )

        mf = MeanFieldEstimator(
            mask_token_id=self.MASK_ID, eos_token_id=self.EOS_ID, pad_token_id=self.PAD_ID
        )
        spkl = SampledPKLEstimator(
            mask_token_id=self.MASK_ID,
            num_positions=4,
            eos_token_id=self.EOS_ID,
            pad_token_id=self.PAD_ID,
        )
        res_mf = mf.score(model, batch)
        res_spkl = spkl.score(model, batch)

        expected = F.log_softmax(logits[0, [2], :], dim=-1)[0, 7]
        self.assertAlmostEqual(float(res_mf.log_probs.item()), float(expected.item()), places=6)
        self.assertTrue(torch.allclose(res_mf.log_probs, res_spkl.log_probs, atol=1e-6))
        self.assertEqual(res_mf.positions.tolist(), res_spkl.positions.tolist())
        self.assertEqual(res_mf.targets.tolist(), res_spkl.targets.tolist())

    def test_microbatch_equivalence_and_gradient_flow(self):
        torch.manual_seed(9)
        input_ids = torch.tensor(
            [
                [1, 2, 3, 4, 5],
                [1, 2, 6, 7, self.EOS_ID],
                [1, 2, 8, 9, 10],
            ],
            dtype=torch.long,
        )
        attention_mask = torch.ones_like(input_ids)
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2, 2, 2], dtype=torch.long),
        )
        estimator = MeanFieldEstimator(mask_token_id=self.MASK_ID, eos_token_id=self.EOS_ID)
        prepared = estimator.build_inputs(batch)

        model_full = TinyEmbeddingScorer()
        model_mb = TinyEmbeddingScorer()
        model_mb.load_state_dict(model_full.state_dict())

        res_full = estimator.score_prepared(model_full, prepared, microbatch_size=None)
        res_mb = estimator.score_prepared(model_mb, prepared, microbatch_size=1)
        self.assertTrue(torch.allclose(res_full.log_probs, res_mb.log_probs, atol=1e-6))

        res_full.log_probs.sum().backward()
        res_mb.log_probs.sum().backward()
        has_nonzero_grad = False
        for p_full, p_mb in zip(model_full.parameters(), model_mb.parameters()):
            self.assertTrue(torch.allclose(p_full.grad, p_mb.grad, atol=1e-6))
            if float(p_full.grad.abs().max().item()) > 0.0:
                has_nonzero_grad = True
        self.assertTrue(has_nonzero_grad)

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
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2, 2], dtype=torch.long),
        )
        estimator = MeanFieldEstimator(
            mask_token_id=self.MASK_ID, eos_token_id=self.EOS_ID, pad_token_id=self.PAD_ID
        )
        res = estimator.score(TinyEmbeddingScorer(), batch)
        self.assertEqual(res.valid_completion_mask.tolist(), [False, True])
        self.assertEqual(res.num_empty_completions, 1)
        self.assertEqual(res.completion_ids.tolist(), [1, 1])

        empty_only = RolloutBatch(
            input_ids=input_ids[:1],
            attention_mask=attention_mask[:1],
            prompt_lengths=torch.tensor([2], dtype=torch.long),
        )
        known_model = KnownLogitsModel(torch.zeros(1, 4, 20))
        res_empty = estimator.score(known_model, empty_only)
        self.assertEqual(known_model.calls, 0)
        self.assertEqual(res_empty.log_probs.numel(), 0)
        self.assertEqual(res_empty.num_empty_completions, 1)


if __name__ == "__main__":
    unittest.main()
