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
    accumulate_policy_loss_microbatched,
    build_plan,
    compute_policy_loss,
    compute_policy_loss_from_scores,
    measure_microbatch_profile,
    score_plan,
    summarize_token_scores,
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

    def test_summarize_token_scores_diagnostics(self):
        input_ids = torch.tensor([[1, 2, 3, 4, 5, self.EOS_ID]], dtype=torch.long)
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            prompt_lengths=torch.tensor([2]),
        )
        plan = build_plan(
            "sampled_pkl",
            batch,
            generator=torch.Generator().manual_seed(11),
            mask_token_id=self.MASK_ID,
            num_positions=2,
            eos_token_id=self.EOS_ID,
        )
        logits = torch.zeros(1, 6, 32)
        pos0, pos1 = int(plan.positions[0].item()), int(plan.positions[1].item())
        tgt0, tgt1 = int(plan.targets[0].item()), int(plan.targets[1].item())
        # Position 0 is near-certain (p > 0.99); position 1 is uniform (p = 1/32 = 0.03125).
        logits[0, pos0, tgt0] = 12.0
        scores = score_plan(lambda ids, mask: logits.expand(ids.shape[0], -1, -1), plan)
        diag = summarize_token_scores(scores, near_certain_threshold=0.99)

        self.assertEqual(diag["num_scored_positions"], 2)
        self.assertEqual(diag["positions"], [pos0, pos1])
        self.assertEqual(diag["targets"], [tgt0, tgt1])
        self.assertGreater(diag["probs"][0], 0.99)
        self.assertAlmostEqual(diag["probs"][1], 1.0 / 32.0, places=5)
        self.assertAlmostEqual(diag["near_certain_fraction"], 0.5, places=6)
        self.assertAlmostEqual(diag["mean_prob"], sum(diag["probs"]) / 2.0, places=6)

        empty_batch = RolloutBatch(
            input_ids=torch.tensor([[1, 2, self.EOS_ID]], dtype=torch.long),
            attention_mask=torch.tensor([[1, 1, 1]], dtype=torch.long),
            prompt_lengths=torch.tensor([2]),
        )
        empty_plan = build_plan(
            "sampled_pkl",
            empty_batch,
            mask_token_id=self.MASK_ID,
            num_positions=1,
            eos_token_id=self.EOS_ID,
        )
        empty_scores = score_plan(lambda ids, mask: logits.expand(ids.shape[0], -1, -1), empty_plan)
        empty_diag = summarize_token_scores(empty_scores)
        self.assertEqual(empty_diag["num_scored_positions"], 0)
        self.assertIsNone(empty_diag["mean_log_prob"])
        self.assertEqual(empty_diag["near_certain_fraction"], 0.0)

    def test_near_certain_conditional_gradient_attenuation(self):
        # Quantifies E5_AND_RUNTIME.md §4.4: grad of log-softmax w.r.t. logits scales as (1 - p_target).
        target_id = 3
        logits_certain = torch.zeros(1, 16, requires_grad=True)
        with torch.no_grad():
            logits_certain_val = torch.zeros(1, 16)
            logits_certain_val[0, target_id] = 13.0  # p ~= 0.999966
        logits_certain = logits_certain_val.clone().requires_grad_(True)
        logits_uncertain = torch.zeros(1, 16, requires_grad=True)  # p = 1/16 = 0.0625

        lp_c = F.log_softmax(logits_certain, dim=-1)[0, target_id]
        lp_u = F.log_softmax(logits_uncertain, dim=-1)[0, target_id]
        lp_c.backward()
        lp_u.backward()

        grad_norm_c = float(logits_certain.grad.norm().item())
        grad_norm_u = float(logits_uncertain.grad.norm().item())
        # E5 saw Sampled PKL grads 3-5 orders of magnitude smaller than mean-field.
        self.assertLess(grad_norm_c, grad_norm_u * 1e-3)

    def test_accumulate_policy_loss_microbatched_exact_gradient_parity(self):
        # Test K=4, G=2 with unequal completion lengths and both advantage signs.
        model_full = _make_tiny_lm(seed=19)
        model_mb = _make_tiny_lm(seed=19)
        # Make lora_b non-zero so both lora_a and lora_b get gradients on the first step.
        with torch.no_grad():
            for p_f, p_m in zip(get_lora_parameters(model_full), get_lora_parameters(model_mb)):
                p_f.add_(0.05 * torch.randn_like(p_f))
                p_m.copy_(p_f)

        input_ids = torch.tensor(
            [
                [1, 2, 3, 4, 5, 6, 7, self.EOS_ID],
                [1, 2, 8, 9, self.EOS_ID, self.PAD_ID, self.PAD_ID, self.PAD_ID],
            ],
            dtype=torch.long,
        )
        attention_mask = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 0, 0, 0],
            ],
            dtype=torch.long,
        )
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([2, 2]),
        )
        advantages = group_advantages(torch.tensor([1.0, 0.0]))
        plan = build_plan(
            "sampled_pkl",
            batch,
            generator=torch.Generator().manual_seed(23),
            mask_token_id=self.MASK_ID,
            num_positions=4,
            eos_token_id=self.EOS_ID,
            pad_token_id=self.PAD_ID,
        )
        # Perturb old_logp so ratios actively clip on BOTH A > 0 (ratio > 1.2) and A < 0 (ratio < 0.8).
        with torch.no_grad():
            raw_old = score_plan(model_full, plan)
            offsets = torch.tensor([0.4, -0.4, 0.0, 0.4, -0.4, 0.4], dtype=raw_old.log_probs.dtype)
            from lm49.methods.base import TokenScoreResult

            old_scores = TokenScoreResult(
                completion_ids=raw_old.completion_ids,
                positions=raw_old.positions,
                targets=raw_old.targets,
                log_probs=raw_old.log_probs - offsets,
                num_completions=raw_old.num_completions,
                valid_completion_mask=raw_old.valid_completion_mask,
                num_empty_completions=raw_old.num_empty_completions,
                eval_batch=raw_old.eval_batch,
            )

        # Full-batch reference.
        cur_full = score_plan(model_full, plan, microbatch_size=None)
        out_full = compute_policy_loss_from_scores(cur_full, old_scores, advantages, clip_eps=0.2)
        out_full.loss.backward()

        for mb in (1, 2):
            for p in get_lora_parameters(model_mb):
                p.grad = None
            out_mb = accumulate_policy_loss_microbatched(
                lambda ids, mask: model_mb(ids, mask),
                plan,
                old_scores,
                advantages,
                clip_eps=0.2,
                microbatch_size=mb,
            )
            self.assertAlmostEqual(float(out_mb.loss.item()), float(out_full.loss.item()), places=5)
            self.assertTrue(torch.allclose(out_mb.per_position_ratio, out_full.per_position_ratio, atol=1e-5))
            self.assertTrue(torch.allclose(out_mb.per_completion_loss, out_full.per_completion_loss, atol=1e-5))
            self.assertAlmostEqual(out_mb.clip_fraction, out_full.clip_fraction, places=6)
            self.assertAlmostEqual(out_mb.active_clip_fraction, out_full.active_clip_fraction, places=6)
            self.assertGreater(out_mb.active_clip_fraction, 0.0)
            for p_f, p_m in zip(get_lora_parameters(model_full), get_lora_parameters(model_mb)):
                self.assertIsNotNone(p_m.grad)
                self.assertTrue(torch.allclose(p_f.grad, p_m.grad, atol=1e-5))

    def test_accumulate_policy_loss_microbatched_empty_and_alignment_guard(self):
        calls = 0

        def counting_forward(ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            nonlocal calls
            calls += 1
            return torch.zeros(ids.shape[0], ids.shape[1], 32)

        empty_batch = RolloutBatch(
            input_ids=torch.tensor([[1, 2, self.EOS_ID]], dtype=torch.long),
            attention_mask=torch.tensor([[1, 1, 1]], dtype=torch.long),
            prompt_lengths=torch.tensor([2]),
        )
        empty_plan = build_plan(
            "sampled_pkl",
            empty_batch,
            mask_token_id=self.MASK_ID,
            num_positions=2,
            eos_token_id=self.EOS_ID,
        )
        empty_old = score_plan(counting_forward, empty_plan)
        out = accumulate_policy_loss_microbatched(
            counting_forward, empty_plan, empty_old, advantages=torch.tensor([1.0]), microbatch_size=1
        )
        self.assertEqual(calls, 0)
        self.assertFalse(out.has_valid_completions)
        self.assertEqual(out.skip_reason, "empty_batch")
        self.assertEqual(out.num_empty_completions, 1)

        # Misaligned old_scores must raise ValueError.
        valid_batch = RolloutBatch(
            input_ids=torch.tensor([[1, 2, 3, 4, self.EOS_ID]], dtype=torch.long),
            attention_mask=torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long),
            prompt_lengths=torch.tensor([2]),
        )
        p1 = build_plan(
            "sampled_pkl",
            valid_batch,
            generator=torch.Generator().manual_seed(1),
            mask_token_id=self.MASK_ID,
            num_positions=1,
            eos_token_id=self.EOS_ID,
        )
        p2 = build_plan(
            "sampled_pkl",
            valid_batch,
            generator=torch.Generator().manual_seed(2),
            mask_token_id=self.MASK_ID,
            num_positions=1,
            eos_token_id=self.EOS_ID,
        )
        s2 = score_plan(counting_forward, p2)
        if not torch.equal(p1.positions, p2.positions):
            with self.assertRaises(ValueError):
                accumulate_policy_loss_microbatched(
                    counting_forward, p1, s2, advantages=torch.tensor([1.0]), microbatch_size=1
                )

    def test_llada_shared_eos_pad_and_eot_exclusion(self):
        # Exact LLaDA-8B-Instruct special token IDs from origin/thi/feature/llada-runtime:configs/model.yaml.
        bos_id = 126080
        eos_id = 126081
        pad_id = 126081  # shared with EOS
        eot_id = 126348
        mask_id = 126336

        input_ids = torch.tensor(
            [
                [bos_id, 100, 200, 10, 20, 30, eot_id, eos_id, pad_id],
                [bos_id, 100, 200, 40, 50, eos_id, pad_id, pad_id, pad_id],
            ],
            dtype=torch.long,
        )
        # Strict true-length attention mask (never input_ids != pad_id because EOS == PAD).
        attention_mask = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 0, 0, 0],
            ],
            dtype=torch.long,
        )
        # Mirror Thi's Completion.content_mask: True up to (excluding) first EOT/EOS.
        completion_mask = torch.tensor(
            [
                [0, 0, 0, 1, 1, 1, 0, 0, 0],
                [0, 0, 0, 1, 1, 0, 0, 0, 0],
            ],
            dtype=torch.bool,
        )
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=torch.tensor([3, 3]),
            completion_mask=completion_mask,
        )
        shared_kwargs = dict(
            mask_token_id=mask_id,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            special_token_ids=(bos_id, eot_id),
        )
        mf_plan = build_plan("mean_field", batch, **shared_kwargs)
        pkl_plan = build_plan("sampled_pkl", batch, num_positions=10, **shared_kwargs)

        self.assertEqual(mf_plan.positions.tolist(), [3, 4, 5, 3, 4])
        self.assertEqual(mf_plan.targets.tolist(), [10, 20, 30, 40, 50])
        self.assertEqual(mf_plan.positions.tolist(), pkl_plan.positions.tolist())
        self.assertEqual(mf_plan.targets.tolist(), pkl_plan.targets.tolist())
        self.assertEqual(mf_plan.completion_ids.tolist(), pkl_plan.completion_ids.tolist())
        self.assertEqual(mf_plan.masked_input_ids.shape[0], 2)
        self.assertEqual(pkl_plan.masked_input_ids.shape[0], 5)
        # Ensure EOT, EOS, PAD, and BOS remain completely unmasked in both estimators.
        for row_idx in range(mf_plan.masked_input_ids.shape[0]):
            for special_pos in (0, 6 if row_idx == 0 else 5, 7 if row_idx == 0 else 6):
                self.assertNotEqual(int(mf_plan.masked_input_ids[row_idx, special_pos].item()), mask_id)


if __name__ == "__main__":
    unittest.main()
