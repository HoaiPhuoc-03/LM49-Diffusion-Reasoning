"""CPU unit and end-to-end integration tests for the shared LM49 RL trainer."""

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
    from lm49.training.trainer import (
        CompletionRecord,
        MethodHooks,
        PromptRecord,
        RLTrainer,
        derive_prompt_seed,
        make_dummy_method_hooks,
        pack_rollout_batch,
    )
    from lm49.utils.config import TrainConfig


if HAS_TORCH:

    class TinyToyLM(nn.Module):
        def __init__(self, vocab_size: int = 40, hidden_size: int = 16) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_size)
            self.proj = nn.Linear(hidden_size, vocab_size)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del attention_mask
            return self.proj(torch.tanh(self.embed(input_ids)))


def _make_cpu_config(estimator: str = "sampled_pkl", mu: int = 2, lr: float = 5e-2) -> TrainConfig:
    cfg = TrainConfig()
    cfg.run.seed = 42
    cfg.model.tokens = {
        "bos_id": 1,
        "eos_id": 2,
        "pad_id": 2,  # Intentionally equal to eos_id, matching LLaDA.
        "eot_id": 3,
        "mask_id": 4,
    }
    cfg.generation.group_size = 2
    cfg.generation.gen_length = 4
    cfg.generation.steps = 2
    cfg.generation.block_length = 2
    cfg.estimator.name = estimator
    cfg.estimator.num_positions = 1
    cfg.optimization.mu_iterations = mu
    cfg.optimization.lr = lr
    cfg.optimization.warmup_steps = 0
    cfg.optimization.weight_decay = 0.0
    cfg.optimization.kl_coef = 0.0
    cfg.optimization.use_amp_fp16 = False
    cfg.checkpoint.save_every_prompts = 2
    cfg.checkpoint.stop_after_consecutive_no_signal = None
    cfg.checkpoint.stop_after_consecutive_no_real_update = None
    cfg.validate()
    return cfg


@unittest.skipUnless(HAS_TORCH, "torch is required for trainer tests")
class RLTrainerTests(unittest.TestCase):
    def test_pack_rollout_batch_handles_shared_pad_eos_and_zero_based_ids(self) -> None:
        completions = [
            CompletionRecord(
                completion_id=10,
                text="<answer>8</answer>",
                token_ids=[10, 11, 2, 2],  # 2 is both EOS and PAD
                content_mask=[True, True, False, False],
            ),
            CompletionRecord(
                completion_id=11,
                text="<answer>9</answer>",
                token_ids=[12, 2],  # Shorter completion to test right-padding
                content_mask=[True, False],
            ),
        ]
        batch = pack_rollout_batch([5, 6, 7], completions, pad_token_id=2, device="cpu")
        self.assertEqual(tuple(batch.input_ids.shape), (2, 7))
        # Row 0 has full length 7; row 1 has true length 5 then 2 pad tokens.
        self.assertEqual(batch.attention_mask[0].tolist(), [1, 1, 1, 1, 1, 1, 1])
        self.assertEqual(batch.attention_mask[1].tolist(), [1, 1, 1, 1, 1, 0, 0])
        self.assertEqual(batch.prompt_lengths.tolist(), [3, 3])
        self.assertEqual(batch.completion_ids.tolist(), [0, 1])
        self.assertEqual(batch.completion_mask[0].tolist(), [False, False, False, True, True, False, False])
        self.assertEqual(batch.completion_mask[1].tolist(), [False, False, False, True, False, False, False])

    def test_two_synthetic_completions_real_update_and_rollout_reuse_across_mu(self) -> None:
        for estimator_name in ("sampled_pkl", "mean_field"):
            with self.subTest(estimator=estimator_name), tempfile.TemporaryDirectory() as tmp:
                torch.manual_seed(11)
                cfg = _make_cpu_config(estimator=estimator_name, mu=2, lr=5e-3)
                model = TinyToyLM()
                optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimization.lr)
                base_hooks = make_dummy_method_hooks()

                seen_plans: list[object] = []
                seen_old_logps: list[torch.Tensor] = []
                build_calls = 0

                def tracked_build(*args, **kwargs):
                    nonlocal build_calls
                    build_calls += 1
                    return base_hooks.build_plan(*args, **kwargs)

                def tracked_loss(cur, old, adv, **kwargs):
                    seen_plans.append(cur.eval_batch)
                    seen_old_logps.append(old.log_probs.detach().clone())
                    return base_hooks.compute_policy_loss(cur, old, adv, **kwargs)

                hooks = MethodHooks(
                    build_plan=tracked_build,
                    score_plan=base_hooks.score_plan,
                    compute_policy_loss=tracked_loss,
                )

                def generate_one_right_one_wrong(prompt: PromptRecord, prompt_seed: int):
                    del prompt, prompt_seed
                    return [
                        CompletionRecord(0, "<answer>\\boxed{8}</answer>", [10, 11, 12, 2], [True, True, True, False]),
                        CompletionRecord(1, "<answer>\\boxed{9}</answer>", [13, 14, 15, 2], [True, True, True, False]),
                    ]

                trainer = RLTrainer(
                    cfg,
                    model,
                    optimizer,
                    generate_fn=generate_one_right_one_wrong,
                    method_hooks=hooks,
                    device="cpu",
                    output_dir=tmp,
                    run_id=f"test_{estimator_name}",
                )
                prompts = [PromptRecord("dev/0", "5 + 3 = ?", "#### 8", [5, 6, 7], split="dev")]
                summary = trainer.train(prompts)

                # Rollout plan built ONCE and reused identically across both mu steps.
                self.assertEqual(build_calls, 1)
                self.assertEqual(len(seen_plans), 2)
                self.assertIs(seen_plans[0], seen_plans[1])
                self.assertTrue(torch.equal(seen_old_logps[0], seen_old_logps[1]))

                self.assertEqual(summary["signal_groups"], 1)
                self.assertEqual(summary["real_update_steps"], 2)

                metrics_lines = [
                    json.loads(line)
                    for line in Path(summary["metrics_path"]).read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(len(metrics_lines), 2)
                # At mu=0 current policy == old policy so ratio == 1.0; at mu=1 policy has moved.
                self.assertAlmostEqual(metrics_lines[0]["mean_ratio"], 1.0, places=5)
                self.assertNotAlmostEqual(metrics_lines[1]["mean_ratio"], 1.0, places=4)
                for row in metrics_lines:
                    self.assertTrue(row["is_real_update"])
                    self.assertGreater(row["grad_norm_before_clip"], 0.0)
                    self.assertGreater(row["max_abs_param_delta"], 0.0)
                    self.assertIsNone(row["skip_reason"])

    def test_uniform_reward_and_empty_batch_and_zero_lr_are_accounted_correctly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(3)
            cfg = _make_cpu_config(estimator="sampled_pkl", mu=2, lr=5e-2)
            model = TinyToyLM()
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimization.lr)
            initial_weight = model.proj.weight.detach().clone()

            def generate_edge_cases(prompt: PromptRecord, prompt_seed: int):
                del prompt_seed
                if prompt.sample_id == "p_uniform":
                    return [
                        CompletionRecord(0, "<answer>8</answer>", [10, 11, 2, 2], [True, True, False, False]),
                        CompletionRecord(1, "<answer>8</answer>", [12, 13, 2, 2], [True, True, False, False]),
                    ]
                # Mixed reward, but both completions have zero valid content tokens -> empty batch.
                return [
                    CompletionRecord(0, "<answer>8</answer>", [2, 2, 2, 2], [False, False, False, False]),
                    CompletionRecord(1, "<answer>9</answer>", [2, 2, 2, 2], [False, False, False, False]),
                ]

            trainer = RLTrainer(
                cfg,
                model,
                optimizer,
                generate_fn=generate_edge_cases,
                method_hooks=make_dummy_method_hooks(),
                device="cpu",
                output_dir=tmp,
                run_id="test_skips",
            )
            prompts = [
                PromptRecord("p_uniform", "q1", "#### 8", [5, 6]),
                PromptRecord("p_empty", "q2", "#### 8", [5, 6]),
            ]
            summary = trainer.train(prompts)

            self.assertEqual(summary["real_update_steps"], 0)
            self.assertEqual(summary["skipped_counts"].get("uniform_reward"), 1)
            self.assertEqual(summary["skipped_counts"].get("empty_batch"), 1)
            self.assertTrue(torch.equal(model.proj.weight, initial_weight))

        # Zero learning rate must NOT be counted as a real update even with nonzero gradient.
        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(4)
            cfg_zero = _make_cpu_config(estimator="sampled_pkl", mu=1, lr=0.0)
            model_zero = TinyToyLM()
            opt_zero = torch.optim.AdamW(model_zero.parameters(), lr=0.0)
            trainer_zero = RLTrainer(
                cfg_zero,
                model_zero,
                opt_zero,
                generate_fn=lambda p, s: [
                    CompletionRecord(0, "<answer>8</answer>", [10, 11, 2, 2], [True, True, False, False]),
                    CompletionRecord(1, "<answer>9</answer>", [12, 13, 2, 2], [True, True, False, False]),
                ],
                method_hooks=make_dummy_method_hooks(),
                device="cpu",
                output_dir=tmp,
                run_id="test_zero_lr",
            )
            summary_zero = trainer_zero.train([PromptRecord("p0", "q", "#### 8", [5, 6])])
            self.assertEqual(summary_zero["real_update_steps"], 0)
            self.assertEqual(summary_zero["skipped_counts"].get("zero_lr"), 1)

    def test_partial_empty_completion_still_updates_on_valid_completion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(5)
            cfg = _make_cpu_config(estimator="sampled_pkl", mu=1, lr=5e-2)
            model = TinyToyLM()
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimization.lr)
            trainer = RLTrainer(
                cfg,
                model,
                optimizer,
                generate_fn=lambda p, s: [
                    CompletionRecord(0, "<answer>8</answer>", [10, 11, 2, 2], [True, True, False, False]),
                    CompletionRecord(1, "", [2, 2, 2, 2], [False, False, False, False]),
                ],
                method_hooks=make_dummy_method_hooks(),
                device="cpu",
                output_dir=tmp,
                run_id="test_partial_empty",
            )
            summary = trainer.train([PromptRecord("p0", "q", "#### 8", [5, 6])])
            self.assertEqual(summary["real_update_steps"], 1)
            row = json.loads(Path(summary["metrics_path"]).read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(row["num_valid_completions"], 1)
            self.assertEqual(row["num_empty_completions"], 1)

    def test_resume_continues_without_duplicate_or_skipped_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prompts = [
                PromptRecord(f"main/train/{i}", f"q{i}", f"#### {10 + i}", [5, 6, 7 + i])
                for i in range(4)
            ]
            seen_first_leg: list[tuple[str, int]] = []
            seen_second_leg: list[tuple[str, int]] = []

            def make_gen(log_bucket: list[tuple[str, int]]):
                def _gen(prompt: PromptRecord, prompt_seed: int):
                    log_bucket.append((prompt.sample_id, prompt_seed))
                    gold = prompt.reference.replace("####", "").strip()
                    wrong = str(int(gold) + 1)
                    return [
                        CompletionRecord(0, f"<answer>{gold}</answer>", [10, 11, 12, 2], [True, True, True, False]),
                        CompletionRecord(1, f"<answer>{wrong}</answer>", [13, 14, 15, 2], [True, True, True, False]),
                    ]

                return _gen

            # Leg 1: run only the first 2 prompts (simulate interruption after checkpoint at step 2).
            torch.manual_seed(99)
            cfg1 = _make_cpu_config(estimator="sampled_pkl", mu=1, lr=2e-2)
            cfg1.checkpoint.save_every_prompts = 2
            model1 = TinyToyLM()
            opt1 = torch.optim.AdamW(model1.parameters(), lr=cfg1.optimization.lr)
            trainer1 = RLTrainer(
                cfg1,
                model1,
                opt1,
                generate_fn=make_gen(seen_first_leg),
                method_hooks=make_dummy_method_hooks(),
                device="cpu",
                output_dir=tmp,
                run_id="resume_test",
            )
            # Save a checkpoint after 2 prompts using the full 4-prompt order hash.
            # We trigger early stop after 2 prompts cleanly by resuming from step_0002.
            summary1 = trainer1.train(prompts[:2])
            self.assertEqual([sid for sid, _ in seen_first_leg], ["main/train/0", "main/train/1"])

            # Now test real 4-prompt list interrupted mid-run by manually pointing trainer to stop after 2.
            cfg_full = _make_cpu_config(estimator="sampled_pkl", mu=1, lr=2e-2)
            cfg_full.checkpoint.save_every_prompts = 2
            model_a = TinyToyLM()
            opt_a = torch.optim.AdamW(model_a.parameters(), lr=cfg_full.optimization.lr)
            seen_a: list[str] = []

            class _InterruptAfterTwo(Exception):
                pass

            def gen_interrupt(prompt: PromptRecord, prompt_seed: int):
                del prompt_seed
                if len(seen_a) == 2:
                    raise _InterruptAfterTwo("simulated Kaggle disconnect")
                seen_a.append(prompt.sample_id)
                gold = prompt.reference.replace("####", "").strip()
                wrong = str(int(gold) + 1)
                return [
                    CompletionRecord(0, f"<answer>{gold}</answer>", [10, 11, 12, 2], [True, True, True, False]),
                    CompletionRecord(1, f"<answer>{wrong}</answer>", [13, 14, 15, 2], [True, True, True, False]),
                ]

            trainer_a = RLTrainer(
                cfg_full,
                model_a,
                opt_a,
                generate_fn=gen_interrupt,
                method_hooks=make_dummy_method_hooks(),
                device="cpu",
                output_dir=tmp,
                run_id="interrupted_run",
            )
            with self.assertRaises(_InterruptAfterTwo):
                trainer_a.train(prompts)
            self.assertEqual(seen_a, ["main/train/0", "main/train/1"])

            # Leg 2: resume from checkpoint root (latest.json -> step_0002) and finish prompts 2 & 3.
            model_b = TinyToyLM()
            opt_b = torch.optim.AdamW(model_b.parameters(), lr=cfg_full.optimization.lr)
            trainer_b = RLTrainer(
                cfg_full,
                model_b,
                opt_b,
                generate_fn=make_gen(seen_second_leg),
                method_hooks=make_dummy_method_hooks(),
                device="cpu",
                output_dir=tmp,
                run_id="interrupted_run",
            )
            summary_b = trainer_b.train(prompts, resume_from=trainer_a.checkpoint_root)
            self.assertEqual([sid for sid, _ in seen_second_leg], ["main/train/2", "main/train/3"])
            self.assertEqual(summary_b["prompts_completed"], 4)
            self.assertEqual(summary_b["real_update_steps"], 4)
            self.assertEqual(
                trainer_b.state.completed_prompt_ids,
                ["main/train/0", "main/train/1", "main/train/2", "main/train/3"],
            )
            # Per-prompt seeds are distinct and deterministic across runs.
            self.assertEqual(
                seen_second_leg[0][1],
                derive_prompt_seed(cfg_full.run.seed, 2, "main/train/2"),
            )
            self.assertNotEqual(seen_second_leg[0][1], seen_second_leg[1][1])


if __name__ == "__main__":
    unittest.main()
