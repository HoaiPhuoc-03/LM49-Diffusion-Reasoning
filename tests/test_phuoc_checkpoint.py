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

    def test_resume_restores_grad_scaler_state_after_skip(self) -> None:
        torch.manual_seed(10)
        model = self._tiny_model()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)

        class _MockGradScaler:
            """Deterministic CPU stand-in implementing GradScaler's state_dict protocol."""

            def __init__(self, init_scale: float = 32768.0) -> None:
                self._scale = float(init_scale)
                self._growth_tracker = 0

            def simulate_overflow_skip(self) -> None:
                self._scale *= 0.5
                self._growth_tracker = 0

            def state_dict(self) -> dict[str, float | int]:
                return {"scale": self._scale, "growth_tracker": self._growth_tracker}

            def load_state_dict(self, state_dict: dict[str, float | int]) -> None:
                self._scale = float(state_dict["scale"])
                self._growth_tracker = int(state_dict["growth_tracker"])

        scaler_before = _MockGradScaler(init_scale=32768.0)
        scaler_before.simulate_overflow_skip()  # 32768 -> 16384 after a NaN skip
        self.assertEqual(scaler_before._scale, 16384.0)

        order_hash = compute_prompt_order_hash(["main/train/0", "main/train/1"])
        state = RolloutCheckpointState(
            run_id="scaler_resume_test",
            estimator_name="mean_field",
            seed=42,
            prompt_order_sha256=order_hash,
            next_prompt_index=1,
            global_step=2,
            real_update_steps=1,
            skipped_counts={"grad_scaler_skip": 1},
        )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_root = Path(tmp) / "checkpoints"
            save_rollout_checkpoint(
                ckpt_root,
                tag="step_0001",
                model=model,
                optimizer=opt,
                state=state,
                scaler=scaler_before,
            )

            fresh_model = self._tiny_model()
            fresh_opt = torch.optim.AdamW(
                [p for p in fresh_model.parameters() if p.requires_grad], lr=1e-2
            )
            fresh_scaler = _MockGradScaler(init_scale=32768.0)
            restored = load_rollout_checkpoint(
                ckpt_root,
                model=fresh_model,
                optimizer=fresh_opt,
                scaler=fresh_scaler,
                expected_prompt_order_hash=order_hash,
                expected_estimator="mean_field",
            )
            self.assertEqual(fresh_scaler._scale, 16384.0)
            self.assertEqual(restored.skipped_counts.get("grad_scaler_skip"), 1)

    def test_resume_restores_lr_scheduler_mid_warmup(self) -> None:
        torch.manual_seed(20)
        base_lr = 4e-3
        # Reference uninterrupted scheduler across 4 steps with warmup_steps=4:
        # step 0 -> 0.25*lr, step 1 -> 0.50*lr, step 2 -> 0.75*lr, step 3 -> 1.00*lr.
        ref_model = self._tiny_model()
        ref_opt = torch.optim.AdamW([p for p in ref_model.parameters() if p.requires_grad], lr=base_lr)
        ref_sched = build_lr_scheduler(
            ref_opt, lr_schedule="constant_with_warmup", warmup_steps=4
        )

        model = self._tiny_model()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=base_lr)
        sched = build_lr_scheduler(
            opt, lr_schedule="constant_with_warmup", warmup_steps=4
        )
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.25 * base_lr, places=8)

        # Advance 1 step (mid-warmup -> 0.50*base_lr) before saving checkpoint.
        opt.step()
        sched.step()
        ref_opt.step()
        ref_sched.step()
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.50 * base_lr, places=8)

        order_hash = compute_prompt_order_hash(["p0", "p1"])
        state = RolloutCheckpointState(
            run_id="warmup_resume_test",
            estimator_name="sampled_pkl",
            seed=42,
            prompt_order_sha256=order_hash,
            next_prompt_index=1,
            global_step=1,
            real_update_steps=1,
        )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_root = Path(tmp) / "checkpoints"
            save_rollout_checkpoint(
                ckpt_root,
                tag="step_0001",
                model=model,
                optimizer=opt,
                state=state,
                scheduler=sched,
            )

            resumed_model = self._tiny_model()
            resumed_opt = torch.optim.AdamW(
                [p for p in resumed_model.parameters() if p.requires_grad], lr=base_lr
            )
            resumed_sched = build_lr_scheduler(
                resumed_opt, lr_schedule="constant_with_warmup", warmup_steps=4
            )
            load_rollout_checkpoint(
                ckpt_root,
                model=resumed_model,
                optimizer=resumed_opt,
                scheduler=resumed_sched,
                expected_prompt_order_hash=order_hash,
                expected_estimator="sampled_pkl",
            )
            self.assertAlmostEqual(resumed_opt.param_groups[0]["lr"], 0.50 * base_lr, places=8)

            # Next two steps must match the uninterrupted reference scheduler identically.
            for expected_mult in (0.75, 1.0):
                resumed_opt.step()
                resumed_sched.step()
                ref_opt.step()
                ref_sched.step()
                self.assertAlmostEqual(
                    resumed_opt.param_groups[0]["lr"],
                    ref_opt.param_groups[0]["lr"],
                    places=10,
                )
                self.assertAlmostEqual(
                    resumed_opt.param_groups[0]["lr"],
                    expected_mult * base_lr,
                    places=8,
                )


if __name__ == "__main__":
    unittest.main()
