"""CLI entry point for Sampled PKL training and LoRA adapter verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import yaml

from lm49.methods.gsm8k_data import DEFAULT_PREPARED_DIR
from lm49.methods.pkl_training import (
    SampledPKLPilotConfig,
    run_sampled_pkl_cpu_pilot,
    run_sampled_pkl_llada_gpu,
)


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config {path}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sampled PKL training on prepared GSM8K.")
    parser.add_argument("--config", type=Path, default=Path("configs/sampled_pkl.yaml"))
    parser.add_argument("--backend", choices=("tiny_lora", "llada"), default="tiny_lora")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sampled_pkl"))
    parser.add_argument("--num-prompts", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--verify-reload", action="store_true")
    args = parser.parse_args()

    raw_cfg = _load_yaml(args.config)
    if args.backend == "llada":
        cfg = dict(raw_cfg.get("llada_t4", {}))
        if args.run_id is not None:
            cfg["run_id"] = args.run_id
        summary = run_sampled_pkl_llada_gpu(
            cfg, dataset_dir=args.dataset_dir, output_root=args.output_dir
        )
    else:
        preset = dict(raw_cfg.get("tiny_lora_cpu", {}))
        if args.num_prompts is not None:
            preset["num_prompts"] = args.num_prompts
        if args.seed is not None:
            preset["seed"] = args.seed
        if args.run_id is not None:
            preset["run_id"] = args.run_id
        if args.verify_reload:
            preset["verify_reload"] = True
        cfg_obj = SampledPKLPilotConfig(**preset)
        summary = run_sampled_pkl_cpu_pilot(
            cfg_obj, dataset_dir=args.dataset_dir, output_root=args.output_dir
        )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
