"""Part B & Part C verification tests for Method Implementation & Sampled PKL (Phong)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from lm49.methods import (
    MeanFieldEstimator,
    RolloutBatch,
    SampledPKLEstimator,
    build_plan,
    compute_policy_loss,
    compute_policy_loss_from_scores,
    measure_microbatch_profile,
    score_plan,
)
from lm49.methods.gsm8k_data import (
    DEFAULT_PREPARED_DIR,
    format_gsm8k_prompt,
    load_gsm8k_manifest,
    load_gsm8k_split,
    verify_train_dev_disjoint,
)
from lm49.methods.pkl_training import (
    ByteTokenizer,
    SampledPKLPilotConfig,
    TinyLoRAMaskedDiffusionLM,
    get_lora_parameters,
    group_advantages,
    run_sampled_pkl_cpu_pilot,
    verify_adapter_reload,
)


def _make_tiny_lm(seed: int = 0) -> TinyLoRAMaskedDiffusionLM:
    torch.manual_seed(seed)
    return TinyLoRAMaskedDiffusionLM(
        vocab_size=32,
        d_model=16,
        n_heads=4,
        n_layers=2,
        max_len=32,
        lora_rank=4,
        lora_alpha=8.0,
        mask_token_id=31,
    )


class PhongMethodChecksTests(unittest.TestCase):
    MASK_ID = 31
    EOS_ID = 30
    PAD_ID = 30  # Shared EOS/PAD token ID case

    def test_explicit_single_token_masking_equivalence_2layer_transformer(self):
        model_est = _make_tiny_lm(seed=1)
        model_exp = _make_tiny_lm(seed=1)
        # Initialize lora_b non-zero so both lora_a and lora_b receive gradients immediately.
        with torch.no_grad():
            for p_e, p_x in zip(get_lora_parameters(model_est), get_lora_parameters(model_exp)):
                if p_e.ndim == 2:
                    p_e.add_(0.05 * torch.randn_like(p_e))
                    p_x.copy_(p_e)

        input_ids = torch.tensor(
            [
                [1, 2, 5, 6, 7, self.EOS_ID, self.PAD_ID],
                [1, 2, 8, 9, self.EOS_ID, self.PAD_ID, self.PAD_ID],
            ],
            dtype=torch.long,
        )
        attention_mask = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 0, 0],
            ],
            dtype=torch.long,
        )
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2, 2], dtype=torch.long),
        )

        # SampledPKL with K >= L must match explicit leave-one-out loop exactly.
        plan = build_plan(
            "sampled_pkl",
            batch,
            mask_token_id=self.MASK_ID,
            num_positions=10,
            eos_token_id=self.EOS_ID,
            pad_token_id=self.PAD_ID,
        )
        est_scores = score_plan(model_est, plan, microbatch_size=2)

        explicit_lps = []
        valid_positions_per_row = ([2, 3, 4], [2, 3])
        for b, positions in enumerate(valid_positions_per_row):
            for pos in positions:
                seq = input_ids[b : b + 1].clone()
                seq[0, pos] = self.MASK_ID
                logits = model_exp(seq, attention_mask=attention_mask[b : b + 1])[0, pos, :]
                lp = F.log_softmax(logits.to(torch.float32), dim=-1)[int(input_ids[b, pos].item())]
                explicit_lps.append(lp)
        explicit_lps_t = torch.stack(explicit_lps, dim=0)

        self.assertTrue(torch.allclose(est_scores.log_probs, explicit_lps_t, atol=1e-5))

        est_scores.log_probs.sum().backward()
        explicit_lps_t.sum().backward()
        for p_est, p_exp in zip(get_lora_parameters(model_est), get_lora_parameters(model_exp)):
            self.assertIsNotNone(p_est.grad)
            self.assertTrue(torch.allclose(p_est.grad, p_exp.grad, atol=1e-5))

    def test_mean_field_matches_explicit_all_masked_and_differs_from_pkl(self):
        model = _make_tiny_lm(seed=2)
        input_ids = torch.tensor([[1, 2, 4, 5, 6, self.EOS_ID]], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2], dtype=torch.long),
        )

        mf_plan = build_plan(
            MeanFieldEstimator(
                mask_token_id=self.MASK_ID,
                eos_token_id=self.EOS_ID,
                pad_token_id=self.PAD_ID,
            ),
            batch,
        )
        mf_scores = score_plan(model, mf_plan)

        seq_all_masked = input_ids.clone()
        seq_all_masked[0, 2:5] = self.MASK_ID
        logits = model(seq_all_masked, attention_mask=attention_mask)[0, 2:5, :]
        expected_mf = F.log_softmax(logits.to(torch.float32), dim=-1).gather(
            -1, input_ids[0, 2:5].unsqueeze(-1)
        ).squeeze(-1)
        self.assertTrue(torch.allclose(mf_scores.log_probs, expected_mf, atol=1e-5))

        pkl_plan = build_plan(
            SampledPKLEstimator(
                mask_token_id=self.MASK_ID,
                num_positions=3,
                eos_token_id=self.EOS_ID,
                pad_token_id=self.PAD_ID,
            ),
            batch,
        )
        pkl_scores = score_plan(model, pkl_plan)
        # In a 2-layer bidirectional Transformer with L=3 unmasked context tokens,
        # single-token leave-one-out differs from all-masked mean-field.
        self.assertFalse(torch.allclose(mf_scores.log_probs, pkl_scores.log_probs, atol=1e-4))

    def test_padding_invariance_real_attention_transformer(self):
        model_short = _make_tiny_lm(seed=3)
        model_pad = _make_tiny_lm(seed=3)

        ids_short = torch.tensor([[1, 2, 5, 6, 7, self.EOS_ID]], dtype=torch.long)
        mask_short = torch.ones_like(ids_short)
        ids_pad = torch.tensor(
            [[1, 2, 5, 6, 7, self.EOS_ID, self.PAD_ID, self.PAD_ID, self.PAD_ID]],
            dtype=torch.long,
        )
        mask_pad = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)

        batch_short = RolloutBatch(
            input_ids=ids_short, attention_mask=mask_short, prompt_lengths=torch.tensor([2])
        )
        batch_pad = RolloutBatch(
            input_ids=ids_pad, attention_mask=mask_pad, prompt_lengths=torch.tensor([2])
        )

        est = SampledPKLEstimator(
            mask_token_id=self.MASK_ID,
            num_positions=3,
            eos_token_id=self.EOS_ID,
            pad_token_id=self.PAD_ID,
        )
        plan_short = build_plan(est, batch_short)
        plan_pad = build_plan(est, batch_pad)

        scores_short = score_plan(model_short, plan_short)
        scores_pad = score_plan(model_pad, plan_pad)
        self.assertEqual(scores_short.positions.tolist(), scores_pad.positions.tolist())
        self.assertEqual(scores_short.targets.tolist(), scores_pad.targets.tolist())
        self.assertTrue(torch.allclose(scores_short.log_probs, scores_pad.log_probs, atol=1e-5))

        adv = torch.tensor([1.0])
        old_short = scores_short.log_probs.detach() - 0.1
        loss_short = compute_policy_loss(
            scores_short.log_probs, old_short, adv, scores_short.completion_ids
        )
        loss_pad = compute_policy_loss(
            scores_pad.log_probs, old_short, adv, scores_pad.completion_ids
        )
        self.assertAlmostEqual(float(loss_short.loss.item()), float(loss_pad.loss.item()), places=5)

        loss_short.loss.backward()
        loss_pad.loss.backward()
        for p_s, p_p in zip(get_lora_parameters(model_short), get_lora_parameters(model_pad)):
            self.assertTrue(torch.allclose(p_s.grad, p_p.grad, atol=1e-5))

    def test_pkl_mc_no_length_scaling_regression_L4_ratio_1_1(self):
        # Regression guard: with L=4 and true single-token ratio=1.1, pre-clipping ratio MUST be 1.1.
        # (Not 1.1**4 = 1.4641, which happens if log-prob is multiplied by L before exp.)
        vocab_size = 16
        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            prompt_lengths=torch.tensor([2]),
        )
        old_logits = torch.zeros(1, 6, vocab_size)
        new_logits = torch.zeros(1, 6, vocab_size)
        p_new = 1.1 / vocab_size
        delta = math.log(p_new * (vocab_size - 1) / (1.0 - p_new))
        for pos, tok in enumerate([3, 4, 5, 6], start=2):
            new_logits[0, pos, tok] = delta

        for k in (1, 2):
            plan = build_plan(
                "sampled_pkl",
                batch,
                generator=torch.Generator().manual_seed(42),
                mask_token_id=self.MASK_ID,
                num_positions=k,
            )
            old_scores = score_plan(
                lambda ids, mask: old_logits.expand(ids.shape[0], -1, -1), plan
            )
            new_scores = score_plan(
                lambda ids, mask: new_logits.expand(ids.shape[0], -1, -1), plan
            )
            loss_out = compute_policy_loss_from_scores(
                new_scores, old_scores, advantages=torch.tensor([1.0]), clip_eps=0.2
            )
            expected = torch.full((k,), 1.1)
            self.assertTrue(torch.allclose(loss_out.per_position_ratio, expected, atol=1e-5))
            self.assertAlmostEqual(loss_out.clip_fraction, 0.0, places=6)
            self.assertAlmostEqual(float(loss_out.loss.item()), -1.1, places=5)

    def test_rollout_reuse_lora_snapshot_and_gradients(self):
        model = _make_tiny_lm(seed=5)
        lora_params = get_lora_parameters(model)
        frozen_params = [
            p for n, p in model.named_parameters() if ("lora_a" not in n and "lora_b" not in n)
        ]

        input_ids = torch.tensor(
            [
                [1, 2, 3, 4, 5, 6, self.EOS_ID],
                [1, 2, 7, 8, 9, 10, self.EOS_ID],
            ],
            dtype=torch.long,
        )
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            prompt_lengths=torch.tensor([2, 2]),
        )
        advantages = group_advantages(torch.tensor([1.0, 0.0]))
        plan = build_plan(
            "sampled_pkl",
            batch,
            generator=torch.Generator().manual_seed(7),
            mask_token_id=self.MASK_ID,
            num_positions=2,
            eos_token_id=self.EOS_ID,
        )

        with torch.no_grad():
            old_scores = score_plan(model, plan)
        saved_positions = plan.positions.clone()
        saved_targets = plan.targets.clone()
        saved_old_lp = old_scores.log_probs.clone()

        optimizer = torch.optim.SGD(lora_params, lr=0.5)

        # Epoch 0: snapshot parity -> ratio == 1.0, real LoRA update, frozen base has grad=None.
        optimizer.zero_grad()
        cur0 = score_plan(model, plan)
        loss0 = compute_policy_loss_from_scores(cur0, old_scores, advantages, clip_eps=0.2)
        self.assertAlmostEqual(loss0.mean_ratio, 1.0, places=6)
        self.assertTrue(torch.isfinite(loss0.loss))
        loss0.loss.backward()
        self.assertTrue(all(p.grad is None for p in frozen_params))
        lora_grad_norm0 = math.sqrt(
            sum(float(p.grad.pow(2).sum().item()) for p in lora_params if p.grad is not None)
        )
        self.assertGreater(lora_grad_norm0, 0.0)
        prev_lora0 = [p.detach().clone() for p in lora_params]
        optimizer.step()
        delta0 = sum(float((p.detach() - prev).abs().sum().item()) for p, prev in zip(lora_params, prev_lora0))
        self.assertGreater(delta0, 0.0)

        # Epoch 1: reuse exact same plan and old_scores -> ratio deviates from 1.0.
        self.assertTrue(torch.equal(plan.positions, saved_positions))
        self.assertTrue(torch.equal(plan.targets, saved_targets))
        self.assertTrue(torch.equal(old_scores.log_probs, saved_old_lp))
        optimizer.zero_grad()
        cur1 = score_plan(model, plan)
        loss1 = compute_policy_loss_from_scores(cur1, old_scores, advantages, clip_eps=0.2)
        self.assertTrue(torch.isfinite(loss1.loss))
        self.assertGreater(
            float((loss1.per_position_ratio - 1.0).abs().max().item()), 1e-4
        )
        loss1.loss.backward()
        optimizer.step()

    def test_forward_logits_callable_and_microbatch_profile(self):
        model = _make_tiny_lm(seed=8)
        model.eval()
        forward_logits = lambda input_ids, attention_mask: model(input_ids, attention_mask)

        input_ids = torch.tensor(
            [
                [1, 2, 3, 4, 5, 6],
                [1, 2, 7, 8, 9, 10],
            ],
            dtype=torch.long,
        )
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            prompt_lengths=torch.tensor([2, 2]),
        )
        plan = build_plan(
            "sampled_pkl",
            batch,
            generator=torch.Generator().manual_seed(9),
            mask_token_id=self.MASK_ID,
            num_positions=4,
        )
        profiles = measure_microbatch_profile(
            forward_logits, plan, microbatch_sizes=(None, 4, 2, 1)
        )
        self.assertEqual([p.microbatch_size for p in profiles], [None, 4, 2, 1])
        for prof in profiles:
            self.assertLess(prof.max_abs_logp_diff, 1e-5)
            self.assertGreaterEqual(prof.elapsed_ms, 0.0)
            self.assertGreaterEqual(prof.peak_mem_mib, 0.0)

    @unittest.skipUnless(
        (DEFAULT_PREPARED_DIR / "manifest.json").is_file(),
        "Prepared GSM8K dataset from Drive is not present locally",
    )
    def test_real_gsm8k_prepared_dataset_integrity(self):
        manifest = load_gsm8k_manifest(DEFAULT_PREPARED_DIR)
        self.assertEqual(manifest["dataset"], "openai/gsm8k")
        self.assertEqual(manifest["config"], "main")
        self.assertEqual(manifest["dataset_commit"], "e53f048856ff4f594e959d75785d2c2d37b678ee")

        train_examples = load_gsm8k_split("train", DEFAULT_PREPARED_DIR)
        dev_examples = load_gsm8k_split("dev", DEFAULT_PREPARED_DIR)
        test_examples = load_gsm8k_split("test", DEFAULT_PREPARED_DIR)

        self.assertEqual(len(train_examples), 7453)
        self.assertEqual(len(dev_examples), 20)
        self.assertEqual(len(test_examples), 1319)
        verify_train_dev_disjoint(train_examples, dev_examples)

        sample = dev_examples[0]
        prompt = format_gsm8k_prompt(sample.question)
        self.assertIn("<answer>", prompt)
        self.assertNotIn("####", prompt)
        self.assertNotIn(sample.reference, prompt)

    @unittest.skipUnless(
        (DEFAULT_PREPARED_DIR / "manifest.json").is_file(),
        "Prepared GSM8K dataset from Drive is not present locally",
    )
    def test_cpu_pilot_training_and_adapter_reload_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = SampledPKLPilotConfig(
                run_id="test_roundtrip_run",
                seed=13,
                num_prompts=2,
                group_size=2,
                num_positions=1,
                mu=2,
                d_model=16,
                n_heads=4,
                n_layers=2,
                lora_rank=4,
                lora_alpha=8.0,
                max_prompt_len=64,
                gen_len=12,
                denoise_steps=2,
                verify_reload=True,
            )
            summary = run_sampled_pkl_cpu_pilot(
                cfg, dataset_dir=DEFAULT_PREPARED_DIR, output_root=tmpdir
            )
            run_dir = Path(tmpdir) / "test_roundtrip_run"
            self.assertTrue((run_dir / "train_log.jsonl").is_file())
            self.assertTrue((run_dir / "summary.json").is_file())
            self.assertTrue((run_dir / "adapter" / "adapter_weights.pt").is_file())
            self.assertTrue((run_dir / "adapter" / "run_metadata.json").is_file())
            self.assertTrue((run_dir / "dev_paired_comparison.json").is_file())
            self.assertEqual(summary["dataset_commit"], "e53f048856ff4f594e959d75785d2c2d37b678ee")
            self.assertEqual(summary["dev_split_count"], 20)
            self.assertTrue(summary["reload_check"]["passed"])
            self.assertEqual(summary["reload_check"]["run_id"], "test_roundtrip_run")
            self.assertEqual(summary["reload_check"]["max_abs_logit_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
