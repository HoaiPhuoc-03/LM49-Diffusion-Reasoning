"""Shared CLI entry point for LM49 grouped RL training (Sampled PKL & Adapted Diffu-GRPO).

Examples:
    # Fast CPU smoke test with two synthetic completions (one correct, one incorrect)
    PYTHONPATH=src python3 scripts/train.py --config configs/e5.yaml --estimator sampled_pkl --dummy-smoke

    # Real GPU run (requires merged dataset, model, and method branches on Kaggle T4)
    PYTHONPATH=src python3 scripts/train.py --config configs/e5.yaml --estimator sampled_pkl
    PYTHONPATH=src python3 scripts/train.py --config configs/e5.yaml --estimator mean_field
"""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from lm49.training.checkpoint import get_adapter_dir
from lm49.training.trainer import (
    CompletionRecord,
    PromptRecord,
    RLTrainer,
    default_method_hooks,
    make_dummy_method_hooks,
)
from lm49.utils.config import TrainConfig, load_train_config, resolve_run_id


def _read_jsonl_fallback(path: Path) -> list[dict[str, Any]]:
    content = path.read_text(encoding="utf-8")
    if content.lstrip().startswith("["):
        rows = json.loads(content)
        if not isinstance(rows, list):
            raise ValueError(f"expected JSON array in {path}")
        return [dict(row) for row in rows]
    rows_out: list[dict[str, Any]] = []
    for line in content.splitlines():
        if line.strip():
            rows_out.append(json.loads(line))
    return rows_out


def load_prompt_records(
    cfg: TrainConfig,
    tokenizer: Any,
) -> list[PromptRecord]:
    """Load prepared GSM8K JSONL rows, apply deterministic ordering, and tokenize prompts."""
    try:
        from lm49.datasets.gsm8k import (  # type: ignore[import-not-found]
            build_prompt,
            read_jsonl,
        )
    except ImportError as error:
        raise ImportError(
            "lm49.datasets.gsm8k (Kiet's dataset package) is required to load real GSM8K prompts."
        ) from error

    raw_rows = read_jsonl(Path(cfg.data.train_jsonl))
    rows = list(raw_rows)
    if cfg.data.shuffle_seed is not None:
        rng = random.Random(int(cfg.data.shuffle_seed))
        rng.shuffle(rows)

    prompts: list[PromptRecord] = []
    max_len = cfg.data.max_prompt_length
    for idx, row in enumerate(rows):
        sample_id = str(row.get("id", f"row/{idx}"))
        question = str(row["question"])
        reference = str(row.get("reference") or row.get("answer") or "")
        if not reference.strip():
            raise ValueError(f"sample {sample_id!r} is missing a gold reference answer")

        prompt_ids = list(build_prompt(question, tokenizer))
        exceeded = bool(max_len is not None and len(prompt_ids) > max_len)
        if exceeded:
            if cfg.data.overlong_policy == "error":
                raise ValueError(
                    f"prompt {sample_id!r} has {len(prompt_ids)} tokens > max_prompt_length={max_len}"
                )
            if cfg.data.overlong_policy == "skip":
                continue

        prompts.append(
            PromptRecord(
                sample_id=sample_id,
                question=question,
                reference=reference,
                prompt_ids=prompt_ids,
                split=str(row.get("split", "train")),
                source_index=(
                    None if row.get("source_index") is None else int(row["source_index"])
                ),
                prompt_length_exceeded=exceeded,
            )
        )
        if cfg.data.max_prompts is not None and len(prompts) >= cfg.data.max_prompts:
            break

    return prompts


class _TinyDummyLM(nn.Module):
    """Tiny differentiable CPU language model for ``--dummy-smoke`` verification."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 16) -> None:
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


def run_dummy_smoke(cfg: TrainConfig) -> dict[str, Any]:
    """Run an end-to-end CPU smoke check with two synthetic completions (1 right, 1 wrong)."""
    cfg.optimization.use_amp_fp16 = False
    cfg.model.tokens = {
        "bos_id": 1,
        "eos_id": 2,
        "pad_id": 2,
        "eot_id": 3,
        "mask_id": 4,
    }
    cfg.optimization.lr = max(cfg.optimization.lr, 1e-2)
    cfg.optimization.warmup_steps = 0

    torch.manual_seed(cfg.run.seed)
    model = _TinyDummyLM(vocab_size=64, hidden_size=16)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.optimization.lr,
        weight_decay=cfg.optimization.weight_decay,
    )

    try:
        hooks = default_method_hooks()
        hooks_source = "lm49.methods"
    except ImportError:
        hooks = make_dummy_method_hooks()
        hooks_source = "dummy_fallback"

    num_prompts = min(cfg.data.max_prompts or 2, 2)
    prompts = [
        PromptRecord(
            sample_id=f"dummy/dev/{i}",
            question=f"What is {i + 5} + 3?",
            reference=f"#### {i + 8}",
            prompt_ids=[10 + i, 11, 12],
            split="dev",
            source_index=i,
        )
        for i in range(num_prompts)
    ]

    def _dummy_generate(prompt: PromptRecord, prompt_seed: int) -> Sequence[CompletionRecord]:
        gold_num = prompt.reference.replace("####", "").strip()
        wrong_num = str(int(gold_num) + 1)
        return [
            CompletionRecord(
                completion_id=0,
                text=f"<answer>\\boxed{{{gold_num}}}</answer>",
                token_ids=[20, 21, 22, 2],
                content_mask=[True, True, True, False],
                stats={"seed": prompt_seed * 1000 + 0},
            ),
            CompletionRecord(
                completion_id=1,
                text=f"<answer>\\boxed{{{wrong_num}}}</answer>",
                token_ids=[23, 24, 25, 2],
                content_mask=[True, True, True, False],
                stats={"seed": prompt_seed * 1000 + 1},
            ),
        ]

    run_id = resolve_run_id(cfg)
    trainer = RLTrainer(
        cfg,
        model,
        optimizer,
        generate_fn=_dummy_generate,
        method_hooks=hooks,
        device="cpu",
        run_id=run_id,
    )
    summary = trainer.train(prompts, extra_meta={"mode": "dummy_smoke", "hooks": hooks_source})
    return summary


def run_llada_training(cfg: TrainConfig) -> dict[str, Any]:
    """Run real LLaDA-8B NF4+LoRA grouped RL training using Thi, Kiet, and Phong modules."""
    try:
        from lm49.models.generation import generate_group  # type: ignore[import-not-found]
        from lm49.models.llada import (  # type: ignore[import-not-found]
            forward_logits,
            load_config as load_model_config,
            load_llada,
        )
    except ImportError as error:
        raise ImportError(
            "lm49.models.llada and lm49.models.generation (Thi's runtime package) "
            "are required for real LLaDA training. Use --dummy-smoke for CPU testing."
        ) from error

    model_cfg = load_model_config(cfg.model.model_config_path)
    if cfg.model.lora_dropout_override is not None:
        model_cfg = dict(model_cfg)
        lora_cfg = dict(model_cfg["lora"])
        lora_cfg["dropout"] = float(cfg.model.lora_dropout_override)
        model_cfg["lora"] = lora_cfg

    adapter_dir: str | Path | None = cfg.model.adapter_dir
    if cfg.run.resume_from is not None:
        resumed_adapter = get_adapter_dir(cfg.run.resume_from)
        if resumed_adapter is not None:
            adapter_dir = resumed_adapter

    model, tokenizer, model_info = load_llada(
        model_cfg,
        adapter_dir=adapter_dir,
        trainable=True,
        device=cfg.model.device,
        cache_dir=cfg.model.cache_dir,
    )
    cfg.model.tokens = {
        key: int(model_cfg["tokens"][key])
        for key in ("bos_id", "eos_id", "pad_id", "eot_id", "mask_id")
    }

    prompts = load_prompt_records(cfg, tokenizer)
    if not prompts:
        raise ValueError("no prompts loaded for training")

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.optimization.lr,
        weight_decay=cfg.optimization.weight_decay,
    )

    forward_fn = partial(forward_logits, model)
    sampler_cfg = cfg.generation.to_sampler_dict()
    tokens_cfg = dict(model_cfg["tokens"])

    def _generate(prompt: PromptRecord, prompt_seed: int) -> Sequence[Any]:
        return generate_group(
            model=model,
            tokenizer=tokenizer,
            prompt_ids=prompt.prompt_ids,
            group_size=cfg.generation.group_size,
            gen_cfg=sampler_cfg,
            tokens=tokens_cfg,
            seed=prompt_seed,
            logits_fn=forward_fn,
        )

    run_id = resolve_run_id(cfg)
    trainer = RLTrainer(
        cfg,
        model,
        optimizer,
        generate_fn=_generate,
        forward_logits_fn=forward_fn,
        method_hooks=default_method_hooks(),
        device=next(model.parameters()).device,
        run_id=run_id,
    )
    return trainer.train(
        prompts,
        resume_from=cfg.run.resume_from,
        load_model_weights_on_resume=False,
        extra_meta={"mode": "llada", "model_info": model_info},
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LM49 shared grouped RL training entry point.")
    parser.add_argument("--config", type=Path, required=True, help="Path to e5.yaml or train.yaml")
    parser.add_argument(
        "--estimator",
        choices=("sampled_pkl", "mean_field"),
        default=None,
        help="Override estimator.name (selects Sampled PKL or Adapted Diffu-GRPO)",
    )
    parser.add_argument("--train-jsonl", type=str, default=None, help="Override data.train_jsonl")
    parser.add_argument("--max-prompts", type=int, default=None, help="Override data.max_prompts")
    parser.add_argument("--num-positions", type=int, default=None, help="Override estimator.num_positions (K)")
    parser.add_argument("--microbatch-size", type=int, default=None, help="Override estimator.microbatch_size")
    parser.add_argument("--seed", type=int, default=None, help="Override run.seed")
    parser.add_argument("--run-id", type=str, default=None, help="Override run.run_id")
    parser.add_argument("--output-dir", type=str, default=None, help="Override run.output_dir")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint dir or latest.json to resume")
    parser.add_argument(
        "--dummy-smoke",
        action="store_true",
        help="Run a fast CPU smoke test with a tiny model and two synthetic completions",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    overrides: dict[str, Any] = {
        "estimator.name": args.estimator,
        "data.train_jsonl": args.train_jsonl,
        "data.max_prompts": args.max_prompts,
        "estimator.num_positions": args.num_positions,
        "estimator.microbatch_size": args.microbatch_size,
        "run.seed": args.seed,
        "run.run_id": args.run_id,
        "run.output_dir": args.output_dir,
        "run.resume_from": args.resume,
    }
    cfg = load_train_config(args.config, overrides=overrides)
    summary = run_dummy_smoke(cfg) if args.dummy_smoke else run_llada_training(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
