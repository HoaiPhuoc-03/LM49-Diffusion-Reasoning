"""Unit tests for YAML training configuration loading and validation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

from lm49.utils.config import (
    TrainConfig,
    load_train_config,
    resolve_run_id,
    write_resolved_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_load_e5_and_train_presets(self) -> None:
        e5 = load_train_config(REPO_ROOT / "configs" / "e5.yaml")
        self.assertEqual(e5.estimator.name, "sampled_pkl")
        self.assertEqual(e5.estimator.num_positions, 1)
        self.assertEqual(e5.estimator.p_mask_prompt, 0.0)
        self.assertEqual(e5.generation.group_size, 2)
        self.assertEqual(e5.generation.gen_length, 128)
        self.assertEqual(e5.generation.steps, 64)
        self.assertEqual(e5.generation.block_length, 32)
        self.assertEqual(e5.optimization.mu_iterations, 2)
        self.assertEqual(e5.optimization.kl_coef, 0.0)
        self.assertEqual(e5.optimization.weight_decay, 0.0)
        self.assertEqual(e5.model.lora_dropout_override, 0.0)

        train = load_train_config(REPO_ROOT / "configs" / "train.yaml")
        self.assertEqual(train.data.shuffle_seed, 42)
        self.assertEqual(train.data.max_prompts, 480)
        self.assertEqual(train.estimator.num_positions, 8)
        self.assertEqual(train.estimator.microbatch_size, 2)
        self.assertEqual(train.estimator.p_mask_prompt, 0.0)
        self.assertEqual(train.model.lora_dropout_override, 0.0)
        self.assertEqual(train.optimization.grad_scaler_init_scale, 32768.0)
        self.assertIsNone(train.checkpoint.stop_after_consecutive_no_signal)
        self.assertIsNone(train.checkpoint.stop_after_consecutive_no_real_update)

    def test_cli_overrides_switch_estimator_and_budget(self) -> None:
        cfg = load_train_config(
            REPO_ROOT / "configs" / "train.yaml",
            overrides={
                "estimator.name": "mean_field",
                "data.max_prompts": 64,
                "run.seed": 7,
                "estimator.microbatch_size": 1,
            },
        )
        self.assertEqual(cfg.estimator.name, "mean_field")
        self.assertEqual(cfg.data.max_prompts, 64)
        self.assertEqual(cfg.run.seed, 7)
        self.assertEqual(cfg.estimator.microbatch_size, 1)

    def test_rejects_invalid_estimator_and_nonzero_prompt_masking(self) -> None:
        with self.assertRaises(ValueError):
            load_train_config(
                REPO_ROOT / "configs" / "e5.yaml",
                overrides={"estimator.name": "invalid_method"},
            )
        with self.assertRaises(ValueError):
            load_train_config(
                REPO_ROOT / "configs" / "e5.yaml",
                overrides={"estimator.p_mask_prompt": 0.15},
            )
        with self.assertRaises(ValueError):
            load_train_config(
                REPO_ROOT / "configs" / "e5.yaml",
                overrides={"generation.group_size": 1},
            )
        with self.assertRaises(ValueError):
            load_train_config(
                REPO_ROOT / "configs" / "train.yaml",
                overrides={"optimization.grad_scaler_init_scale": 0.0},
            )

    def test_syncs_tokens_from_model_yaml_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_yaml = tmp_path / "model.yaml"
            model_yaml.write_text(
                "tokens:\n"
                "  bos_id: 11\n"
                "  eos_id: 12\n"
                "  pad_id: 12\n"
                "  eot_id: 13\n"
                "  mask_id: 14\n",
                encoding="utf-8",
            )
            train_yaml = tmp_path / "train.yaml"
            train_yaml.write_text(
                f"model:\n  model_config_path: {model_yaml}\n",
                encoding="utf-8",
            )
            cfg = load_train_config(train_yaml)
            self.assertEqual(cfg.model.tokens["mask_id"], 14)
            self.assertEqual(cfg.model.tokens["eos_id"], 12)
            self.assertEqual(cfg.model.tokens["pad_id"], 12)

    def test_resolve_run_id_and_write_manifest(self) -> None:
        cfg = TrainConfig()
        fixed_time = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
        run_id = resolve_run_id(cfg, run_index=2, now=fixed_time)
        self.assertEqual(run_id, "20261220_sampled-pkl_s42_r02")

        with tempfile.TemporaryDirectory() as tmp:
            out = write_resolved_config(
                cfg,
                Path(tmp) / "resolved_config.json",
                run_id=run_id,
                extra={"num_prompts": 5},
            )
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(saved["run_id"], run_id)
            self.assertEqual(saved["config"]["estimator"]["name"], "sampled_pkl")
            self.assertEqual(saved["extra"]["num_prompts"], 5)


if __name__ == "__main__":
    unittest.main()
