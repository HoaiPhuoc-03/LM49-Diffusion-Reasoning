"""Four-branch CPU integration tests before T4 E5 (Kiet + Thi + Phong + Phuoc)."""

from __future__ import annotations

from functools import partial
import json
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lm49.datasets.gsm8k import from_source_row, write_jsonl
from lm49.utils.config import load_train_config

if HAS_TORCH:
    from lm49.models.generation import generate_group
    from lm49.models.llada import count_trainable, forward_logits, load_config as load_model_config
    from lm49.training.trainer import RLTrainer, default_method_hooks
    from scripts.train import load_prompt_records


if HAS_TORCH:

    class _MockChatTokenizer:
        """Minimal tokenizer implementing the chat template contract used by Kiet and Thi."""

        def apply_chat_template(self, messages, add_generation_prompt: bool = True, tokenize: bool = False) -> str:
            del add_generation_prompt, tokenize
            return messages[0]["content"] + "\n"

        def __call__(self, text: str) -> dict[str, list[int]]:
            # Deterministic non-special prompt IDs in [10, 19].
            length = 4 + (len(text) % 3)
            return {"input_ids": [10 + (i % 8) for i in range(length)]}

        def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            if not token_ids:
                return ""
            # Parity of first content token toggles between answer 8 and 9 so stochastic
            # sampling produces mixed-reward groups reliably on CPU.
            return "<answer>\\boxed{8}</answer>" if (int(token_ids[0]) % 2 == 0) else "<answer>\\boxed{9}</answer>"


    class _FrozenBaseWithLoRAToyLM(nn.Module):
        """Tiny masked-diffusion LM with frozen base weights and trainable LoRA-like adapter."""

        def __init__(self, vocab_size: int = 32, hidden_size: int = 16, rank: int = 4) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_size)
            self.base_proj = nn.Linear(hidden_size, vocab_size)
            for param in self.embed.parameters():
                param.requires_grad_(False)
            for param in self.base_proj.parameters():
                param.requires_grad_(False)

            self.lora_a = nn.Linear(hidden_size, rank, bias=False)
            self.lora_b = nn.Linear(rank, vocab_size, bias=False)
            nn.init.normal_(self.lora_a.weight, std=0.1)
            nn.init.normal_(self.lora_b.weight, std=0.05)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del attention_mask
            h = torch.tanh(self.embed(input_ids))
            return self.base_proj(h) + self.lora_b(self.lora_a(h))


def _write_sample_gsm8k_jsonl(path: Path, count: int) -> None:
    rows = [
        from_source_row(
            {
                "question": f"Lan has {5} books and Minh has {3} more books (case {i}). How many does Minh have?",
                "answer": "Minh has 5 + 3 = 8 books.\n#### 8",
            },
            split="train",
            source_index=i,
        ).to_dict()
        for i in range(count)
    ]
    write_jsonl(path, rows)


@unittest.skipUnless(HAS_TORCH, "torch is required for 4-branch integration tests")
class FourBranchIntegrationTests(unittest.TestCase):
    def test_e5_and_train_configs_sync_tokens_from_thi_model_yaml(self) -> None:
        model_cfg = load_model_config(REPO_ROOT / "configs" / "model.yaml")
        for preset in ("e5.yaml", "train.yaml"):
            cfg = load_train_config(REPO_ROOT / "configs" / preset)
            for key in ("bos_id", "eos_id", "pad_id", "eot_id", "mask_id"):
                self.assertEqual(cfg.model.tokens[key], model_cfg["tokens"][key])
            self.assertEqual(cfg.model.lora_dropout_override, 0.0)
            self.assertEqual(cfg.estimator.p_mask_prompt, 0.0)
            self.assertIsNone(cfg.checkpoint.stop_after_consecutive_no_signal)
            self.assertIsNone(cfg.checkpoint.stop_after_consecutive_no_real_update)

    def test_both_estimators_flow_gradients_only_to_trainable_adapter_and_reuse_rollout(self) -> None:
        for estimator_name in ("sampled_pkl", "mean_field"):
            with self.subTest(estimator=estimator_name), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                dev_jsonl = tmp_path / "dev.jsonl"
                _write_sample_gsm8k_jsonl(dev_jsonl, count=8)

                cfg = load_train_config(
                    REPO_ROOT / "configs" / "e5.yaml",
                    overrides={
                        "estimator.name": estimator_name,
                        "data.train_jsonl": str(dev_jsonl),
                        "data.max_prompts": 8,
                        "optimization.lr": 5e-3,
                        "run.output_dir": str(tmp_path / "runs"),
                    },
                )
                cfg.optimization.use_amp_fp16 = False
                cfg.generation.gen_length = 4
                cfg.generation.steps = 2
                cfg.generation.block_length = 2
                cfg.generation.temperature = 1.0
                cfg.model.tokens = {"bos_id": 1, "eos_id": 2, "pad_id": 2, "eot_id": 3, "mask_id": 4}

                tokenizer = _MockChatTokenizer()
                prompts = load_prompt_records(cfg, tokenizer)
                self.assertEqual(len(prompts), 8)

                torch.manual_seed(42)
                model = _FrozenBaseWithLoRAToyLM()
                self.assertEqual(count_trainable(model), 4 * 16 + 32 * 4)
                frozen_embed_before = model.embed.weight.detach().clone()
                frozen_base_before = model.base_proj.weight.detach().clone()
                lora_before = model.lora_b.weight.detach().clone()

                trainable_params = [p for p in model.parameters() if p.requires_grad]
                optimizer = torch.optim.AdamW(trainable_params, lr=cfg.optimization.lr)
                fwd = partial(forward_logits, model)
                sampler_cfg = cfg.generation.to_sampler_dict()
                tokens_cfg = dict(cfg.model.tokens)

                def _gen(prompt, prompt_seed):
                    return generate_group(
                        model=model,
                        tokenizer=tokenizer,
                        prompt_ids=prompt.prompt_ids,
                        group_size=cfg.generation.group_size,
                        gen_cfg=sampler_cfg,
                        tokens=tokens_cfg,
                        seed=prompt_seed,
                        logits_fn=fwd,
                    )

                trainer = RLTrainer(
                    cfg,
                    model,
                    optimizer,
                    generate_fn=_gen,
                    forward_logits_fn=fwd,
                    method_hooks=default_method_hooks(),
                    device="cpu",
                    run_id=f"int_{estimator_name}",
                )
                summary = trainer.train(prompts)

                self.assertEqual(summary["prompts_completed"], 8)
                self.assertGreaterEqual(summary["signal_groups"], 1)
                self.assertEqual(summary["real_update_steps"], summary["signal_groups"] * 2)

                # Frozen base weights stay untouched; trainable LoRA weights genuinely move.
                self.assertIsNone(model.embed.weight.grad)
                self.assertIsNone(model.base_proj.weight.grad)
                self.assertTrue(torch.equal(model.embed.weight, frozen_embed_before))
                self.assertTrue(torch.equal(model.base_proj.weight, frozen_base_before))
                self.assertFalse(torch.equal(model.lora_b.weight, lora_before))

                # Check per-phase timer records from Thi's real PhaseTimer.
                phases = summary["timing"]["phases"]
                for required_phase in ("generate", "reward", "old_logp", "current_logp", "backward", "optimizer"):
                    self.assertIn(required_phase, phases)

                # Verify rollout reuse invariants on every signal group's mu=0 and mu=1 steps.
                rows = [
                    json.loads(line)
                    for line in Path(summary["metrics_path"]).read_text(encoding="utf-8").splitlines()
                ]
                signal_rows = [r for r in rows if r["has_signal"]]
                self.assertEqual(len(signal_rows), summary["signal_groups"] * 2)
                for idx in range(0, len(signal_rows), 2):
                    r0, r1 = signal_rows[idx], signal_rows[idx + 1]
                    self.assertEqual(r0["mu_index"], 0)
                    self.assertEqual(r1["mu_index"], 1)
                    self.assertAlmostEqual(r0["mean_ratio"], 1.0, places=5)
                    self.assertTrue(r0["is_real_update"])
                    self.assertTrue(r1["is_real_update"])
                    self.assertGreater(r0["max_abs_param_delta"], 0.0)
                    self.assertGreater(r1["max_abs_param_delta"], 0.0)
                    self.assertGreater(len(r0["scored_positions"]), 0)
                    self.assertEqual(len(r0["scored_positions"]), len(r0["old_logp_values"]))

    def test_interrupt_and_resume_with_real_kiet_thi_phong_modules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dev_jsonl = tmp_path / "dev.jsonl"
            _write_sample_gsm8k_jsonl(dev_jsonl, count=4)

            cfg = load_train_config(
                REPO_ROOT / "configs" / "e5.yaml",
                overrides={
                    "estimator.name": "sampled_pkl",
                    "data.train_jsonl": str(dev_jsonl),
                    "data.max_prompts": 4,
                    "optimization.lr": 5e-3,
                    "run.output_dir": str(tmp_path / "runs"),
                },
            )
            cfg.optimization.use_amp_fp16 = False
            cfg.generation.gen_length = 4
            cfg.generation.steps = 2
            cfg.generation.block_length = 2
            cfg.generation.temperature = 1.0
            cfg.checkpoint.save_every_prompts = 2
            cfg.model.tokens = {"bos_id": 1, "eos_id": 2, "pad_id": 2, "eot_id": 3, "mask_id": 4}

            tokenizer = _MockChatTokenizer()
            prompts = load_prompt_records(cfg, tokenizer)

            class _SimulatedDisconnect(Exception):
                pass

            seen_leg1: list[str] = []
            torch.manual_seed(7)
            model1 = _FrozenBaseWithLoRAToyLM()
            opt1 = torch.optim.AdamW([p for p in model1.parameters() if p.requires_grad], lr=5e-3)
            fwd1 = partial(forward_logits, model1)

            def _gen_interrupt(prompt, prompt_seed):
                if len(seen_leg1) == 2:
                    raise _SimulatedDisconnect("Kaggle timeout")
                seen_leg1.append(prompt.sample_id)
                return generate_group(
                    model=model1,
                    tokenizer=tokenizer,
                    prompt_ids=prompt.prompt_ids,
                    group_size=2,
                    gen_cfg=cfg.generation.to_sampler_dict(),
                    tokens=cfg.model.tokens,
                    seed=prompt_seed,
                    logits_fn=fwd1,
                )

            trainer1 = RLTrainer(
                cfg,
                model1,
                opt1,
                generate_fn=_gen_interrupt,
                forward_logits_fn=fwd1,
                method_hooks=default_method_hooks(),
                device="cpu",
                run_id="resume_int",
            )
            with self.assertRaises(_SimulatedDisconnect):
                trainer1.train(prompts)
            self.assertEqual(seen_leg1, ["main/train/0", "main/train/1"])

            seen_leg2: list[str] = []
            model2 = _FrozenBaseWithLoRAToyLM()
            opt2 = torch.optim.AdamW([p for p in model2.parameters() if p.requires_grad], lr=5e-3)
            fwd2 = partial(forward_logits, model2)

            def _gen_resume(prompt, prompt_seed):
                seen_leg2.append(prompt.sample_id)
                return generate_group(
                    model=model2,
                    tokenizer=tokenizer,
                    prompt_ids=prompt.prompt_ids,
                    group_size=2,
                    gen_cfg=cfg.generation.to_sampler_dict(),
                    tokens=cfg.model.tokens,
                    seed=prompt_seed,
                    logits_fn=fwd2,
                )

            trainer2 = RLTrainer(
                cfg,
                model2,
                opt2,
                generate_fn=_gen_resume,
                forward_logits_fn=fwd2,
                method_hooks=default_method_hooks(),
                device="cpu",
                run_id="resume_int",
            )
            summary = trainer2.train(prompts, resume_from=trainer1.checkpoint_root)
            self.assertEqual(seen_leg2, ["main/train/2", "main/train/3"])
            self.assertEqual(summary["prompts_completed"], 4)
            self.assertEqual(
                trainer2.state.completed_prompt_ids,
                ["main/train/0", "main/train/1", "main/train/2", "main/train/3"],
            )


if __name__ == "__main__":
    unittest.main()
