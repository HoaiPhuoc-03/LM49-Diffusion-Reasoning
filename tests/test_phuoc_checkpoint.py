"""Unit tests for trainable parameter delta checks and atomic rollout checkpointing."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

if HAS_TORCH:
    from lm49.training.checkpoint import (
        RolloutCheckpointState,
        compute_prompt_order_hash,
        load_rollout_checkpoint,
        measure_param_delta,
        save_rollout_checkpoint,
        snapshot_trainable_params,
    )
    from lm49.training.trainer import build_lr_scheduler


@unittest.skipUnless(HAS_TORCH, "torch is required for checkpoint tests")
class CheckpointTests(unittest.TestCase):
    def _tiny_model(self) -> nn.Module:
        model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 3))
        # Freeze first layer to mimic quantized base weights + trainable LoRA adapters.
        for param in model[0].parameters():
            param.requires_grad_(False)
        return model

    def test_param_delta_detects_real_and_zero_updates(self) -> None:
        torch.manual_seed(0)
        model = self._tiny_model()
        before = snapshot_trainable_params(model)
        self.assertEqual(len(before), 2)

        zero_delta = measure_param_delta(model, before)
        self.assertFalse(zero_delta.changed)
        self.assertEqual(zero_delta.max_abs_delta, 0.0)

        with torch.no_grad():
            model[2].weight.add_(0.05)

        moved = measure_param_delta(model, before)
        self.assertTrue(moved.changed)
        self.assertAlmostEqual(moved.max_abs_delta, 0.05, places=6)
        self.assertEqual(moved.num_changed_tensors, 1)
        self.assertEqual(moved.num_trainable_tensors, 2)

    def test_atomic_save_and_resume_restores_weights_optimizer_and_rng(self) -> None:
        torch.manual_seed(123)
        model = self._tiny_model()
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=1e-2)
        scheduler = build_lr_scheduler(optimizer, lr_schedule="constant", warmup_steps=0)
        est_gen = torch.Generator(device="cpu").manual_seed(77)

        # Perform one real optimizer step so AdamW state buffers are populated.
        x = torch.randn(2, 4)
        loss = model(x).sum()
        loss.backward()
        optimizer.step()
        scheduler.step()
        _ = torch.randperm(5, generator=est_gen)

        order_hash = compute_prompt_order_hash(["main/train/0", "main/train/1", "main/train/2"])
        state = RolloutCheckpointState(
            run_id="20261220_sampled-pkl_s42_r01",
            estimator_name="sampled_pkl",
            seed=42,
            prompt_order_sha256=order_hash,
            next_prompt_index=2,
            global_step=4,
            real_update_steps=3,
            total_prompts_seen=2,
            signal_groups=2,
            completed_prompt_ids=["main/train/0", "main/train/1"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_root = Path(tmp) / "checkpoints"
            saved_dir = save_rollout_checkpoint(
                ckpt_root,
                tag="step_0002",
                model=model,
                optimizer=optimizer,
                state=state,
                scheduler=scheduler,
                estimator_generator=est_gen,
            )
            self.assertTrue((saved_dir / "trainer_state.pt").is_file())
            self.assertTrue((saved_dir / "metadata.json").is_file())
            self.assertTrue((ckpt_root / "latest.json").is_file())

            # Record expected next draw from estimator generator right after save.
            expected_perm = torch.randperm(10, generator=est_gen)

            # Build fresh model/optimizer/generator and resume from checkpoint root (via latest.json).
            fresh_model = self._tiny_model()
            fresh_opt = torch.optim.AdamW(
                [p for p in fresh_model.parameters() if p.requires_grad], lr=1e-2
            )
            fresh_sched = build_lr_scheduler(fresh_opt, lr_schedule="constant", warmup_steps=0)
            fresh_gen = torch.Generator(device="cpu").manual_seed(999)

            restored = load_rollout_checkpoint(
                ckpt_root,
                model=fresh_model,
                optimizer=fresh_opt,
                scheduler=fresh_sched,
                estimator_generator=fresh_gen,
                expected_prompt_order_hash=order_hash,
                expected_estimator="sampled_pkl",
            )
            self.assertEqual(restored.next_prompt_index, 2)
            self.assertEqual(restored.real_update_steps, 3)
            self.assertEqual(restored.completed_prompt_ids, ["main/train/0", "main/train/1"])
            self.assertTrue(torch.allclose(fresh_model[2].weight, model[2].weight))
            self.assertTrue(torch.equal(torch.randperm(10, generator=fresh_gen), expected_perm))

            # Mismatched prompt order or estimator must fail loudly.
            with self.assertRaises(ValueError):
                load_rollout_checkpoint(
                    ckpt_root,
                    model=fresh_model,
                    optimizer=fresh_opt,
                    expected_prompt_order_hash="wrong-hash",
                    expected_estimator="sampled_pkl",
                )
            with self.assertRaises(ValueError):
                load_rollout_checkpoint(
                    ckpt_root,
                    model=fresh_model,
                    optimizer=fresh_opt,
                    expected_prompt_order_hash=order_hash,
                    expected_estimator="mean_field",
                )

            meta = json.loads((saved_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["prompt_order_sha256"], order_hash)
            self.assertFalse(meta["has_peft_adapter"])


if __name__ == "__main__":
    unittest.main()
