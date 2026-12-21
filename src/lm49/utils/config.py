"""YAML configuration loading, validation, and run-manifest serialization for LM49 training."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from typing import Any, Mapping

import yaml

VALID_ESTIMATORS = ("sampled_pkl", "mean_field")
VALID_REMASKING = ("low_confidence", "random")
VALID_LR_SCHEDULES = ("constant", "constant_with_warmup", "cosine")
VALID_OVERLONG_POLICIES = ("warn", "skip", "error")

DEFAULT_LLADA_TOKENS: dict[str, int] = {
    "bos_id": 126080,
    "eos_id": 126081,
    "pad_id": 126081,
    "eot_id": 126348,
    "mask_id": 126336,
}


@dataclass
class RunConfig:
    run_id: str | None = None
    seed: int = 42
    output_dir: str = "outputs/runs"
    resume_from: str | None = None
    log_rollouts: bool = True


@dataclass
class DataConfig:
    train_jsonl: str = "data/processed/gsm8k/train.jsonl"
    shuffle_seed: int | None = None
    max_prompts: int | None = None
    max_prompt_length: int | None = 200
    overlong_policy: str = "warn"


@dataclass
class ModelRefConfig:
    model_config_path: str = "configs/model.yaml"
    generation_preset: str = "train"
    adapter_dir: str | None = None
    device: int = 0
    cache_dir: str | None = None
    lora_dropout_override: float | None = None
    tokens: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_LLADA_TOKENS))


@dataclass
class GenerationConfig:
    group_size: int = 2
    generation_batch_size: int = 1
    gen_length: int = 128
    steps: int = 64
    block_length: int = 32
    temperature: float = 0.9
    remasking: str = "low_confidence"

    def to_sampler_dict(self) -> dict[str, Any]:
        """Return the dict expected by ``lm49.models.generation.generate_group``."""
        return {
            "gen_length": self.gen_length,
            "steps": self.steps,
            "block_length": self.block_length,
            "temperature": self.temperature,
            "remasking": self.remasking,
        }


@dataclass
class EstimatorConfig:
    name: str = "sampled_pkl"
    num_positions: int = 1
    microbatch_size: int | None = None
    p_mask_prompt: float = 0.0


@dataclass
class OptimizationConfig:
    mu_iterations: int = 2
    clip_eps: float = 0.2
    max_log_ratio: float | None = 20.0
    lr: float = 3e-6
    warmup_steps: int = 0
    total_update_steps: int | None = None
    lr_schedule: str = "constant_with_warmup"
    weight_decay: float = 0.0
    kl_coef: float = 0.0
    max_grad_norm: float = 1.0
    advantage_ddof: int = 0
    advantage_eps: float = 1e-4
    skip_uniform_reward: bool = True
    use_amp_fp16: bool = True
    grad_scaler_init_scale: float = 32768.0


@dataclass
class CheckpointConfig:
    save_every_prompts: int = 10
    save_every_minutes: float = 30.0
    stop_after_consecutive_no_signal: int | None = 10
    stop_after_consecutive_no_real_update: int | None = 10


@dataclass
class TrainConfig:
    run: RunConfig = field(default_factory=RunConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelRefConfig = field(default_factory=ModelRefConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        """Validate configuration invariants required by the LM49 Master Design."""
        if self.estimator.name not in VALID_ESTIMATORS:
            raise ValueError(
                f"estimator.name must be one of {VALID_ESTIMATORS}, got {self.estimator.name!r}"
            )
        if self.estimator.num_positions < 1:
            raise ValueError(
                f"estimator.num_positions must be >= 1, got {self.estimator.num_positions}"
            )
        if self.estimator.microbatch_size is not None and self.estimator.microbatch_size < 1:
            raise ValueError(
                f"estimator.microbatch_size must be >= 1, got {self.estimator.microbatch_size}"
            )
        if self.estimator.p_mask_prompt != 0.0:
            raise ValueError(
                "estimator.p_mask_prompt must be 0.0 for the controlled Phase 2 comparison "
                f"(got {self.estimator.p_mask_prompt})"
            )

        if self.generation.group_size < 2:
            raise ValueError(
                f"generation.group_size must be >= 2 for grouped RL, got {self.generation.group_size}"
            )
        if self.generation.generation_batch_size < 1:
            raise ValueError(
                "generation.generation_batch_size must be >= 1, "
                f"got {self.generation.generation_batch_size}"
            )
        if min(self.generation.gen_length, self.generation.steps, self.generation.block_length) < 1:
            raise ValueError("generation gen_length, steps, and block_length must be positive")
        if self.generation.gen_length % self.generation.block_length != 0:
            raise ValueError(
                f"generation.gen_length ({self.generation.gen_length}) must be divisible by "
                f"block_length ({self.generation.block_length})"
            )
        num_blocks = self.generation.gen_length // self.generation.block_length
        if self.generation.steps % num_blocks != 0:
            raise ValueError(
                f"generation.steps ({self.generation.steps}) must be divisible by "
                f"num_blocks ({num_blocks})"
            )
        if self.generation.temperature < 0.0:
            raise ValueError(
                f"generation.temperature must be >= 0.0, got {self.generation.temperature}"
            )
        if self.generation.remasking not in VALID_REMASKING:
            raise ValueError(
                f"generation.remasking must be one of {VALID_REMASKING}, "
                f"got {self.generation.remasking!r}"
            )

        if self.optimization.mu_iterations < 1:
            raise ValueError(
                f"optimization.mu_iterations must be >= 1, got {self.optimization.mu_iterations}"
            )
        if self.optimization.clip_eps < 0.0:
            raise ValueError(
                f"optimization.clip_eps must be >= 0.0, got {self.optimization.clip_eps}"
            )
        if self.optimization.max_log_ratio is not None and self.optimization.max_log_ratio <= 0.0:
            raise ValueError(
                f"optimization.max_log_ratio must be > 0, got {self.optimization.max_log_ratio}"
            )
        if self.optimization.lr < 0.0:
            raise ValueError(f"optimization.lr must be >= 0.0, got {self.optimization.lr}")
        if self.optimization.warmup_steps < 0:
            raise ValueError(
                f"optimization.warmup_steps must be >= 0, got {self.optimization.warmup_steps}"
            )
        if self.optimization.lr_schedule not in VALID_LR_SCHEDULES:
            raise ValueError(
                f"optimization.lr_schedule must be one of {VALID_LR_SCHEDULES}, "
                f"got {self.optimization.lr_schedule!r}"
            )
        if self.optimization.weight_decay < 0.0:
            raise ValueError(
                f"optimization.weight_decay must be >= 0.0, got {self.optimization.weight_decay}"
            )
        if self.optimization.kl_coef < 0.0:
            raise ValueError(
                f"optimization.kl_coef must be >= 0.0, got {self.optimization.kl_coef}"
            )
        if self.optimization.max_grad_norm <= 0.0:
            raise ValueError(
                f"optimization.max_grad_norm must be > 0.0, got {self.optimization.max_grad_norm}"
            )
        if self.optimization.advantage_ddof not in (0, 1):
            raise ValueError(
                f"optimization.advantage_ddof must be 0 or 1, got {self.optimization.advantage_ddof}"
            )
        if self.optimization.advantage_eps <= 0.0:
            raise ValueError(
                f"optimization.advantage_eps must be > 0.0, got {self.optimization.advantage_eps}"
            )
        if self.optimization.grad_scaler_init_scale <= 0.0:
            raise ValueError(
                "optimization.grad_scaler_init_scale must be > 0.0, "
                f"got {self.optimization.grad_scaler_init_scale}"
            )

        if self.data.max_prompts is not None and self.data.max_prompts < 1:
            raise ValueError(f"data.max_prompts must be >= 1, got {self.data.max_prompts}")
        if self.data.max_prompt_length is not None and self.data.max_prompt_length < 1:
            raise ValueError(
                f"data.max_prompt_length must be >= 1, got {self.data.max_prompt_length}"
            )
        if self.data.overlong_policy not in VALID_OVERLONG_POLICIES:
            raise ValueError(
                f"data.overlong_policy must be one of {VALID_OVERLONG_POLICIES}, "
                f"got {self.data.overlong_policy!r}"
            )

        if self.model.lora_dropout_override is not None and not (
            0.0 <= self.model.lora_dropout_override < 1.0
        ):
            raise ValueError(
                "model.lora_dropout_override must be in [0.0, 1.0), "
                f"got {self.model.lora_dropout_override}"
            )
        required_token_keys = ("bos_id", "eos_id", "pad_id", "eot_id", "mask_id")
        missing_tokens = [key for key in required_token_keys if key not in self.model.tokens]
        if missing_tokens:
            raise ValueError(f"model.tokens missing keys: {', '.join(missing_tokens)}")

        if self.checkpoint.save_every_prompts < 0:
            raise ValueError(
                f"checkpoint.save_every_prompts must be >= 0, got {self.checkpoint.save_every_prompts}"
            )
        if self.checkpoint.save_every_minutes < 0:
            raise ValueError(
                f"checkpoint.save_every_minutes must be >= 0, got {self.checkpoint.save_every_minutes}"
            )


def _construct_section(cls: type[Any], values: Mapping[str, Any] | None, section_name: str) -> Any:
    if values is None:
        return cls()
    if not isinstance(values, Mapping):
        raise ValueError(f"config section {section_name!r} must be a mapping")
    valid_fields = set(cls.__dataclass_fields__.keys())
    unknown = sorted(set(values.keys()) - valid_fields)
    if unknown:
        raise ValueError(
            f"unknown keys in config section {section_name!r}: {', '.join(unknown)}"
        )
    return cls(**dict(values))


def _apply_overrides(raw: dict[str, Any], overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    if not overrides:
        return raw
    merged = {
        section: dict(value) if isinstance(value, Mapping) else value
        for section, value in raw.items()
    }
    for dotted_key, value in overrides.items():
        if value is None:
            continue
        parts = dotted_key.split(".")
        if len(parts) != 2:
            raise ValueError(
                f"override key must use 'section.field' format, got {dotted_key!r}"
            )
        section, field_name = parts
        section_map = dict(merged.get(section) or {})
        section_map[field_name] = value
        merged[section] = section_map
    return merged


def _sync_tokens_from_model_yaml(cfg: TrainConfig, config_dir: Path) -> None:
    """Load authoritative special token IDs from Thi's ``configs/model.yaml`` if present."""
    model_path = Path(cfg.model.model_config_path)
    candidates = [model_path]
    if not model_path.is_absolute():
        candidates.append(config_dir / model_path)
        candidates.append(config_dir.parent / model_path)
    resolved = next((path for path in candidates if path.is_file()), None)
    if resolved is None:
        return
    with resolved.open("r", encoding="utf-8") as handle:
        model_yaml = yaml.safe_load(handle)
    if not isinstance(model_yaml, Mapping):
        return
    tokens_section = model_yaml.get("tokens")
    if isinstance(tokens_section, Mapping):
        updated = dict(cfg.model.tokens)
        for key in ("bos_id", "eos_id", "pad_id", "eot_id", "mask_id"):
            if key in tokens_section:
                updated[key] = int(tokens_section[key])
        cfg.model.tokens = updated


def load_train_config(
    path: str | Path,
    overrides: Mapping[str, Any] | None = None,
) -> TrainConfig:
    """Load, merge overrides, sync model tokens if available, and validate a training YAML."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"config file {config_path} must contain a YAML mapping")

    valid_sections = {
        "run",
        "data",
        "model",
        "generation",
        "estimator",
        "optimization",
        "checkpoint",
    }
    unknown_sections = sorted(set(raw.keys()) - valid_sections)
    if unknown_sections:
        raise ValueError(f"unknown top-level config sections: {', '.join(unknown_sections)}")

    merged = _apply_overrides(dict(raw), overrides)

    # Normalize estimator name early so case/whitespace differences fail cleanly or match.
    est_raw = dict(merged.get("estimator") or {})
    if "name" in est_raw and isinstance(est_raw["name"], str):
        est_raw["name"] = est_raw["name"].strip().lower()
        merged["estimator"] = est_raw

    model_raw = dict(merged.get("model") or {})
    if "tokens" in model_raw and isinstance(model_raw["tokens"], Mapping):
        merged_tokens = dict(DEFAULT_LLADA_TOKENS)
        merged_tokens.update({str(k): int(v) for k, v in model_raw["tokens"].items()})
        model_raw["tokens"] = merged_tokens
        merged["model"] = model_raw

    cfg = TrainConfig(
        run=_construct_section(RunConfig, merged.get("run"), "run"),
        data=_construct_section(DataConfig, merged.get("data"), "data"),
        model=_construct_section(ModelRefConfig, merged.get("model"), "model"),
        generation=_construct_section(GenerationConfig, merged.get("generation"), "generation"),
        estimator=_construct_section(EstimatorConfig, merged.get("estimator"), "estimator"),
        optimization=_construct_section(
            OptimizationConfig, merged.get("optimization"), "optimization"
        ),
        checkpoint=_construct_section(CheckpointConfig, merged.get("checkpoint"), "checkpoint"),
    )
    _sync_tokens_from_model_yaml(cfg, config_path.parent)
    cfg.validate()
    return cfg


def resolve_run_id(cfg: TrainConfig, *, run_index: int = 1, now: datetime | None = None) -> str:
    """Return ``cfg.run.run_id`` or generate ``YYYYMMDD_<estimator>_s<seed>_r<NN>``."""
    if cfg.run.run_id and cfg.run.run_id.strip():
        return cfg.run.run_id.strip()
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d")
    slug = cfg.estimator.name.replace("_", "-")
    return f"{stamp}_{slug}_s{cfg.run.seed}_r{run_index:02d}"


def get_git_commit(repo_root: str | Path | None = None) -> str | None:
    """Return current HEAD commit SHA, or None when git is unavailable."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=None if repo_root is None else str(repo_root),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        sha = completed.stdout.strip()
        return sha or None
    except (OSError, subprocess.SubprocessError):
        return None


def write_resolved_config(
    cfg: TrainConfig,
    output_path: str | Path,
    *,
    run_id: str,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Persist the fully resolved config and provenance metadata as JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "run_id": run_id,
        "git_commit": get_git_commit(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg.to_dict(),
    }
    if extra:
        payload["extra"] = dict(extra)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target
