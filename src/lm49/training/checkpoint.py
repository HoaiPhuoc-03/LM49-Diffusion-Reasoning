"""Trainable parameter delta checks and atomic rollout-boundary checkpointing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from lm49.utils.config import get_git_commit


@dataclass(frozen=True)
class ParamDelta:
    """Summary of trainable parameter movement across one optimizer step."""

    max_abs_delta: float
    l2_delta: float
    num_changed_tensors: int
    num_trainable_tensors: int

    @property
    def changed(self) -> bool:
        return self.max_abs_delta > 0.0 and self.num_changed_tensors > 0


@dataclass
class RolloutCheckpointState:
    """Mutable trainer progress persisted at rollout boundaries."""

    run_id: str
    estimator_name: str
    seed: int
    prompt_order_sha256: str
    next_prompt_index: int = 0
    global_step: int = 0
    real_update_steps: int = 0
    total_prompts_seen: int = 0
    signal_groups: int = 0
    consecutive_no_signal: int = 0
    consecutive_no_real_update: int = 0
    skipped_counts: dict[str, int] = field(default_factory=dict)
    completed_prompt_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RolloutCheckpointState:
        return cls(
            run_id=str(data["run_id"]),
            estimator_name=str(data["estimator_name"]),
            seed=int(data["seed"]),
            prompt_order_sha256=str(data["prompt_order_sha256"]),
            next_prompt_index=int(data.get("next_prompt_index", 0)),
            global_step=int(data.get("global_step", 0)),
            real_update_steps=int(data.get("real_update_steps", 0)),
            total_prompts_seen=int(data.get("total_prompts_seen", 0)),
            signal_groups=int(data.get("signal_groups", 0)),
            consecutive_no_signal=int(data.get("consecutive_no_signal", 0)),
            consecutive_no_real_update=int(data.get("consecutive_no_real_update", 0)),
            skipped_counts={
                str(k): int(v) for k, v in dict(data.get("skipped_counts", {})).items()
            },
            completed_prompt_ids=[str(x) for x in data.get("completed_prompt_ids", [])],
        )


def snapshot_trainable_params(model: nn.Module) -> dict[str, torch.Tensor]:
    """Clone all trainable parameter tensors (LoRA adapters on GPU or tiny models on CPU)."""
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def measure_param_delta(
    model: nn.Module,
    before: Mapping[str, torch.Tensor],
) -> ParamDelta:
    """Measure max-abs and L2 change on trainable parameters relative to ``before``."""
    max_abs = 0.0
    sq_sum = 0.0
    changed_tensors = 0
    trainable_tensors = 0

    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            trainable_tensors += 1
            if name not in before:
                raise KeyError(f"trainable parameter {name!r} missing from pre-step snapshot")
            diff = (param.detach() - before[name].to(device=param.device, dtype=param.dtype)).float()
            tensor_max = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
            if tensor_max > 0.0:
                changed_tensors += 1
                if tensor_max > max_abs:
                    max_abs = tensor_max
                sq_sum += float((diff * diff).sum().item())

    return ParamDelta(
        max_abs_delta=max_abs,
        l2_delta=sq_sum**0.5,
        num_changed_tensors=changed_tensors,
        num_trainable_tensors=trainable_tensors,
    )


def compute_prompt_order_hash(sample_ids: Sequence[str]) -> str:
    """Compute a deterministic SHA-256 hash over an ordered sequence of sample IDs."""
    payload = json.dumps([str(sid) for sid in sample_ids], ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def capture_rng_state(estimator_generator: torch.Generator | None = None) -> dict[str, Any]:
    """Capture Python, PyTorch CPU/CUDA, and estimator RNG states for exact resume."""
    state: dict[str, Any] = {
        "python_random": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    if estimator_generator is not None:
        state["estimator_generator"] = estimator_generator.get_state().cpu()
    return state


def restore_rng_state(
    rng_state: Mapping[str, Any],
    estimator_generator: torch.Generator | None = None,
) -> None:
    """Restore RNG states captured by :func:`capture_rng_state`."""
    if "python_random" in rng_state:
        random.setstate(rng_state["python_random"])
    if "torch_cpu" in rng_state:
        torch.set_rng_state(rng_state["torch_cpu"])
    if "torch_cuda_all" in rng_state and torch.cuda.is_available():
        saved_cuda = rng_state["torch_cuda_all"]
        if len(saved_cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(saved_cuda)
    if estimator_generator is not None and "estimator_generator" in rng_state:
        gen_state = rng_state["estimator_generator"]
        estimator_generator.set_state(gen_state.to(device=estimator_generator.device))


def _save_model_weights(
    model: nn.Module,
    target_dir: Path,
    meta: Mapping[str, Any],
) -> bool:
    """Save PEFT adapter (via Thi's helper when available) or trainable state_dict.

    Returns ``True`` when a PEFT adapter directory was written, ``False`` otherwise.
    """
    if hasattr(model, "save_pretrained"):
        adapter_dir = target_dir / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        try:
            from lm49.models.llada import save_adapter  # type: ignore[import-not-found]
        except ImportError:
            model.save_pretrained(str(adapter_dir))
        else:
            save_adapter(model, adapter_dir, meta)
        return True

    trainable_state = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    torch.save(trainable_state, target_dir / "trainable_state.pt")
    return False


def get_adapter_dir(checkpoint_dir: str | Path) -> Path | None:
    """Return the PEFT adapter directory inside a rollout checkpoint if present."""
    resolved = resolve_checkpoint_dir(checkpoint_dir)
    adapter_dir = resolved / "adapter"
    return adapter_dir if adapter_dir.is_dir() else None


def resolve_checkpoint_dir(path: str | Path) -> Path:
    """Resolve a checkpoint step dir, a ``latest.json`` file, or a checkpoint root."""
    candidate = Path(path)
    if candidate.is_file() and candidate.name == "latest.json":
        pointer = json.loads(candidate.read_text(encoding="utf-8"))
        return candidate.parent / pointer["checkpoint_dir"]
    if candidate.is_dir() and (candidate / "latest.json").is_file() and not (
        candidate / "trainer_state.pt"
    ).is_file():
        pointer = json.loads((candidate / "latest.json").read_text(encoding="utf-8"))
        return candidate / pointer["checkpoint_dir"]
    return candidate


def save_rollout_checkpoint(
    checkpoint_root: str | Path,
    *,
    tag: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    state: RolloutCheckpointState,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    estimator_generator: torch.Generator | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save adapter/weights, optimizer, scheduler, GradScaler, RNG, and progress."""
    root = Path(checkpoint_root)
    root.mkdir(parents=True, exist_ok=True)

    final_dir = root / tag
    tmp_dir = root / f".{tag}.tmp.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {
        "run_id": state.run_id,
        "estimator_name": state.estimator_name,
        "seed": state.seed,
        "next_prompt_index": state.next_prompt_index,
        "global_step": state.global_step,
        "real_update_steps": state.real_update_steps,
        "total_prompts_seen": state.total_prompts_seen,
        "signal_groups": state.signal_groups,
        "prompt_order_sha256": state.prompt_order_sha256,
        "completed_prompt_ids": list(state.completed_prompt_ids),
        "git_commit": get_git_commit(),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if extra_meta:
        meta["extra"] = dict(extra_meta)

    try:
        has_peft_adapter = _save_model_weights(model, tmp_dir, meta)
        meta["has_peft_adapter"] = has_peft_adapter

        trainer_payload: dict[str, Any] = {
            "state": state.to_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "rng_state": capture_rng_state(estimator_generator),
        }
        torch.save(trainer_payload, tmp_dir / "trainer_state.pt")
        (tmp_dir / "metadata.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        if final_dir.exists():
            backup_dir = root / f".{tag}.old.{os.getpid()}"
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            final_dir.rename(backup_dir)
            try:
                tmp_dir.rename(final_dir)
            except Exception:
                backup_dir.rename(final_dir)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            tmp_dir.rename(final_dir)

        latest_tmp = root / f".latest.json.tmp.{os.getpid()}"
        latest_payload = {
            "checkpoint_dir": tag,
            "run_id": state.run_id,
            "next_prompt_index": state.next_prompt_index,
            "real_update_steps": state.real_update_steps,
            "saved_at_utc": meta["saved_at_utc"],
        }
        latest_tmp.write_text(
            json.dumps(latest_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(latest_tmp, root / "latest.json")
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return final_dir


def load_rollout_checkpoint(
    checkpoint_path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    estimator_generator: torch.Generator | None = None,
    expected_prompt_order_hash: str | None = None,
    expected_estimator: str | None = None,
    load_model_weights: bool = True,
) -> RolloutCheckpointState:
    """Validate and restore a rollout-boundary checkpoint into trainer objects."""
    ckpt_dir = resolve_checkpoint_dir(checkpoint_path)
    state_file = ckpt_dir / "trainer_state.pt"
    if not state_file.is_file():
        raise FileNotFoundError(f"trainer_state.pt not found in checkpoint {ckpt_dir}")

    payload = torch.load(state_file, map_location="cpu", weights_only=False)
    state = RolloutCheckpointState.from_dict(payload["state"])

    if expected_estimator is not None and state.estimator_name != expected_estimator:
        raise ValueError(
            f"checkpoint estimator {state.estimator_name!r} does not match "
            f"configured estimator {expected_estimator!r}"
        )
    if (
        expected_prompt_order_hash is not None
        and state.prompt_order_sha256 != expected_prompt_order_hash
    ):
        raise ValueError(
            "checkpoint prompt_order_sha256 does not match the current dataset split/order; "
            "refusing to resume to prevent duplicate or skipped prompts"
        )

    if load_model_weights:
        weights_file = ckpt_dir / "trainable_state.pt"
        if weights_file.is_file():
            saved_params: dict[str, torch.Tensor] = torch.load(
                weights_file, map_location="cpu", weights_only=True
            )
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in saved_params:
                        param.copy_(saved_params[name].to(device=param.device, dtype=param.dtype))

    optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    if "rng_state" in payload:
        restore_rng_state(payload["rng_state"], estimator_generator=estimator_generator)

    return state
