"""Shared grouped RL training loop integrating data, generation, estimators, and logging.

Connects the Phase 2 team modules without duplicating their responsibilities:
- Kiet (`lm49.datasets.gsm8k`): prompt records and tokenized prompt IDs.
- Thi (`lm49.models.llada`, `lm49.models.generation`, `lm49.utils.gpu_metrics`):
  LLaDA forward pass, sequential group sampling, and non-nested phase timing.
- Phong (`lm49.methods.scoring`, `lm49.methods.policy_loss`):
  ``build_plan``, ``score_plan``, and ``compute_policy_loss_from_scores``.
- Phuoc (`lm49.training`): rewards, group advantages, rollout snapshot reuse,
  FP16/GradScaler-aware update accounting, JSONL logs, and atomic resume.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from lm49.training.advantages import GroupRewardSummary, evaluate_group_rewards
from lm49.training.checkpoint import (
    ParamDelta,
    RolloutCheckpointState,
    compute_prompt_order_hash,
    load_rollout_checkpoint,
    measure_param_delta,
    save_rollout_checkpoint,
    snapshot_trainable_params,
)
from lm49.utils.config import TrainConfig, resolve_run_id, write_resolved_config


@dataclass(frozen=True)
class PromptRecord:
    """One tokenized prompt record ready for grouped rollout generation."""

    sample_id: str
    question: str
    reference: str
    prompt_ids: list[int]
    split: str = "train"
    source_index: int | None = None
    prompt_length_exceeded: bool = False


@dataclass(frozen=True)
class CompletionRecord:
    """Normalized completion view matching Thi's ``lm49.models.generation.Completion``."""

    completion_id: int
    text: str
    token_ids: list[int]
    content_mask: list[bool]
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _FallbackRolloutBatch:
    """Structurally identical mirror of ``lm49.methods.base.RolloutBatch`` for standalone runs."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_lengths: torch.Tensor | None = None
    prompt_mask: torch.Tensor | None = None
    completion_mask: torch.Tensor | None = None
    completion_ids: torch.Tensor | None = None


@dataclass(frozen=True)
class _DummyPlan:
    masked_input_ids: torch.Tensor
    attention_mask: torch.Tensor
    completion_ids: torch.Tensor
    positions: torch.Tensor
    targets: torch.Tensor
    num_completions: int
    num_empty_completions: int


@dataclass(frozen=True)
class _DummyScoreResult:
    completion_ids: torch.Tensor
    positions: torch.Tensor
    targets: torch.Tensor
    log_probs: torch.Tensor
    num_completions: int
    num_empty_completions: int
    eval_batch: Any


@dataclass(frozen=True)
class _DummyPolicyLossOutput:
    loss: torch.Tensor
    num_valid_completions: int
    num_empty_completions: int
    num_valid_positions: int
    has_valid_completions: bool
    skip_reason: str | None
    mean_ratio: float
    min_ratio: float
    max_ratio: float
    clip_fraction: float
    active_clip_fraction: float


class _FallbackPhaseTimer:
    """Non-nested phase timer mirroring ``lm49.utils.gpu_metrics.PhaseTimer``."""

    def __init__(self, device: int | str | torch.device | None = None) -> None:
        self.device = torch.device(device) if device is not None else None
        self.records: list[dict[str, Any]] = []
        self.failed_in: str | None = None
        self._active: str | None = None

    def _cuda(self) -> bool:
        return self.device is not None and self.device.type == "cuda" and torch.cuda.is_available()

    @contextmanager
    def phase(self, name: str, **extra: Any) -> Iterator[dict[str, Any]]:
        if self._active is not None:
            raise RuntimeError(f"phase {name!r} started inside phase {self._active!r}")
        self._active = name
        record: dict[str, Any] = {"phase": name, **extra}
        if self._cuda():
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        try:
            yield record
        except BaseException as error:
            record["error"] = type(error).__name__
            if self.failed_in is None:
                self.failed_in = name
            raise
        finally:
            if self._cuda():
                torch.cuda.synchronize(self.device)
                record["peak_allocated_gib"] = round(
                    torch.cuda.max_memory_allocated(self.device) / (1024**3), 3
                )
                record["allocated_after_gib"] = round(
                    torch.cuda.memory_allocated(self.device) / (1024**3), 3
                )
            record["seconds"] = round(time.perf_counter() - started, 4)
            self.records.append(record)
            self._active = None

    def summary(self) -> dict[str, Any]:
        phases: OrderedDict[str, dict[str, Any]] = OrderedDict()
        for record in self.records:
            entry = phases.setdefault(
                record["phase"], {"count": 0, "seconds": 0.0, "peak_allocated_gib": None}
            )
            entry["count"] += 1
            entry["seconds"] = round(entry["seconds"] + record["seconds"], 4)
            peak = record.get("peak_allocated_gib")
            if peak is not None:
                entry["peak_allocated_gib"] = (
                    peak
                    if entry["peak_allocated_gib"] is None
                    else max(entry["peak_allocated_gib"], peak)
                )
        return {"phases": dict(phases), "failed_in": self.failed_in}


def _create_phase_timer(device: torch.device | None) -> Any:
    try:
        from lm49.utils.gpu_metrics import PhaseTimer  # type: ignore[import-not-found]
    except ImportError:
        return _FallbackPhaseTimer(device=device)
    return PhaseTimer(device=device)


def _resolve_rollout_batch_cls() -> type[Any]:
    try:
        from lm49.methods.base import RolloutBatch  # type: ignore[import-not-found]
    except ImportError:
        return _FallbackRolloutBatch
    return RolloutBatch


@dataclass(frozen=True)
class MethodHooks:
    """Pluggable estimator and policy-loss callbacks matching Phong's ``lm49.methods`` API."""

    build_plan: Callable[..., Any]
    score_plan: Callable[..., Any]
    compute_policy_loss: Callable[..., Any]


def default_method_hooks() -> MethodHooks:
    """Bind Phong's ``build_plan``, ``score_plan``, and ``compute_policy_loss_from_scores``."""
    try:
        from lm49.methods.policy_loss import (  # type: ignore[import-not-found]
            compute_policy_loss_from_scores,
        )
        from lm49.methods.scoring import (  # type: ignore[import-not-found]
            build_plan,
            score_plan,
        )
    except ImportError as error:
        raise ImportError(
            "lm49.methods (Phong's estimator package) is required for real training. "
            "Merge phong/feature/token-estimators or use make_dummy_method_hooks() for CPU smoke tests."
        ) from error

    return MethodHooks(
        build_plan=build_plan,
        score_plan=score_plan,
        compute_policy_loss=compute_policy_loss_from_scores,
    )


def make_dummy_method_hooks() -> MethodHooks:
    """Lightweight differentiable mock hooks for standalone CPU testing before merging methods."""

    def _dummy_build_plan(
        estimator_or_name: str,
        batch: Any,
        *,
        generator: torch.Generator | None = None,
        mask_token_id: int,
        num_positions: int = 1,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        special_token_ids: Sequence[int] | None = None,
        microbatch_size: int | None = None,
    ) -> _DummyPlan:
        del microbatch_size
        device = batch.input_ids.device
        batch_size, seq_len = batch.input_ids.shape
        valid = batch.attention_mask.bool().clone()
        if batch.prompt_lengths is not None:
            pos = torch.arange(seq_len, device=device).unsqueeze(0)
            valid &= pos >= batch.prompt_lengths.unsqueeze(1)
        if batch.completion_mask is not None:
            valid &= batch.completion_mask.bool()
        excluded = {int(mask_token_id)}
        if eos_token_id is not None:
            excluded.add(int(eos_token_id))
        if pad_token_id is not None:
            excluded.add(int(pad_token_id))
        if special_token_ids:
            excluded.update(int(x) for x in special_token_ids)
        excl_tensor = torch.tensor(sorted(excluded), dtype=batch.input_ids.dtype, device=device)
        valid &= ~torch.isin(batch.input_ids, excl_tensor)

        masked_rows: list[torch.Tensor] = []
        attn_rows: list[torch.Tensor] = []
        comp_ids: list[torch.Tensor] = []
        positions: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        empty_count = 0
        gen_device = generator.device if generator is not None else torch.device("cpu")

        for b in range(batch_size):
            valid_pos = torch.nonzero(valid[b], as_tuple=False).squeeze(-1)
            length = int(valid_pos.numel())
            if length == 0:
                empty_count += 1
                continue
            cid = batch.completion_ids[b] if batch.completion_ids is not None else torch.tensor(b, device=device)
            if estimator_or_name == "mean_field":
                seq = batch.input_ids[b].clone()
                seq[valid_pos] = mask_token_id
                masked_rows.append(seq)
                attn_rows.append(batch.attention_mask[b])
                comp_ids.append(cid.expand(length))
                positions.append(valid_pos)
                targets.append(batch.input_ids[b, valid_pos])
            else:
                m = min(int(num_positions), length)
                perm = torch.randperm(length, generator=generator, device=gen_device)[:m]
                chosen = torch.sort(valid_pos.index_select(0, perm.to(device=device))).values
                for pos_t in chosen:
                    seq = batch.input_ids[b].clone()
                    seq[pos_t] = mask_token_id
                    masked_rows.append(seq)
                    attn_rows.append(batch.attention_mask[b])
                    comp_ids.append(cid.unsqueeze(0))
                    positions.append(pos_t.unsqueeze(0))
                    targets.append(batch.input_ids[b, pos_t].unsqueeze(0))

        if not masked_rows:
            return _DummyPlan(
                masked_input_ids=torch.empty((0, seq_len), dtype=batch.input_ids.dtype, device=device),
                attention_mask=torch.empty((0, seq_len), dtype=batch.attention_mask.dtype, device=device),
                completion_ids=torch.empty((0,), dtype=torch.long, device=device),
                positions=torch.empty((0,), dtype=torch.long, device=device),
                targets=torch.empty((0,), dtype=batch.input_ids.dtype, device=device),
                num_completions=batch_size,
                num_empty_completions=empty_count,
            )

        return _DummyPlan(
            masked_input_ids=torch.stack(masked_rows, dim=0),
            attention_mask=torch.stack(attn_rows, dim=0),
            completion_ids=torch.cat(comp_ids, dim=0),
            positions=torch.cat(positions, dim=0),
            targets=torch.cat(targets, dim=0),
            num_completions=batch_size,
            num_empty_completions=empty_count,
        )

    def _dummy_score_plan(
        forward_logits_fn: Callable[[torch.Tensor, torch.Tensor], Any],
        plan: _DummyPlan,
        *,
        microbatch_size: int | None = None,
    ) -> _DummyScoreResult:
        del microbatch_size
        device = plan.masked_input_ids.device
        if plan.positions.numel() == 0:
            return _DummyScoreResult(
                completion_ids=plan.completion_ids,
                positions=plan.positions,
                targets=plan.targets,
                log_probs=torch.empty((0,), dtype=torch.float32, device=device),
                num_completions=plan.num_completions,
                num_empty_completions=plan.num_empty_completions,
                eval_batch=plan,
            )

        out = forward_logits_fn(plan.masked_input_ids, plan.attention_mask)
        logits = out if isinstance(out, torch.Tensor) else out.logits
        if plan.masked_input_ids.shape[0] == plan.positions.numel():
            row_idx = torch.arange(plan.positions.numel(), device=device)
        else:
            # Mean-field: one row per valid completion in order of first appearance.
            _, row_idx = torch.unique_consecutive(plan.completion_ids, return_inverse=True)
        selected = logits[row_idx, plan.positions, :].float()
        log_probs = F.log_softmax(selected, dim=-1).gather(-1, plan.targets.unsqueeze(-1)).squeeze(-1)
        return _DummyScoreResult(
            completion_ids=plan.completion_ids,
            positions=plan.positions,
            targets=plan.targets,
            log_probs=log_probs,
            num_completions=plan.num_completions,
            num_empty_completions=plan.num_empty_completions,
            eval_batch=plan,
        )

    def _dummy_policy_loss(
        current_scores: _DummyScoreResult,
        old_scores: _DummyScoreResult,
        advantages: torch.Tensor,
        *,
        clip_eps: float = 0.2,
        max_log_ratio: float | None = 20.0,
    ) -> _DummyPolicyLossOutput:
        if not torch.equal(current_scores.completion_ids, old_scores.completion_ids):
            raise ValueError("mismatched completion_ids")
        if not torch.equal(current_scores.positions, old_scores.positions):
            raise ValueError("mismatched positions")
        if not torch.equal(current_scores.targets, old_scores.targets):
            raise ValueError("mismatched targets")

        device = current_scores.log_probs.device
        n_pos = int(current_scores.log_probs.numel())
        if n_pos == 0:
            return _DummyPolicyLossOutput(
                loss=torch.zeros((), dtype=torch.float32, device=device),
                num_valid_completions=0,
                num_empty_completions=current_scores.num_completions,
                num_valid_positions=0,
                has_valid_completions=False,
                skip_reason="empty_batch",
                mean_ratio=0.0,
                min_ratio=0.0,
                max_ratio=0.0,
                clip_fraction=0.0,
                active_clip_fraction=0.0,
            )

        log_ratio = current_scores.log_probs.float() - old_scores.log_probs.detach().float()
        if max_log_ratio is not None:
            log_ratio = torch.clamp(log_ratio, min=-max_log_ratio, max=max_log_ratio)
        ratio = torch.exp(log_ratio)
        adv = advantages.detach().to(device=device, dtype=torch.float32)[current_scores.completion_ids]
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        per_pos_loss = -torch.minimum(unclipped, clipped)

        unique_ids, inverse = torch.unique(
            current_scores.completion_ids, sorted=True, return_inverse=True
        )
        num_valid = int(unique_ids.numel())
        sums = torch.zeros(num_valid, dtype=per_pos_loss.dtype, device=device).scatter_add(
            0, inverse, per_pos_loss
        )
        counts = torch.bincount(inverse, minlength=num_valid).to(per_pos_loss.dtype)
        loss = (sums / counts).mean()

        with torch.no_grad():
            outside = (ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)
            active = clipped < unclipped
            return _DummyPolicyLossOutput(
                loss=loss,
                num_valid_completions=num_valid,
                num_empty_completions=current_scores.num_completions - num_valid,
                num_valid_positions=n_pos,
                has_valid_completions=True,
                skip_reason=None,
                mean_ratio=float(ratio.mean().item()),
                min_ratio=float(ratio.min().item()),
                max_ratio=float(ratio.max().item()),
                clip_fraction=float(outside.float().mean().item()),
                active_clip_fraction=float(active.float().mean().item()),
            )

    return MethodHooks(
        build_plan=_dummy_build_plan,
        score_plan=_dummy_score_plan,
        compute_policy_loss=_dummy_policy_loss,
    )


def coerce_completion(raw: Any, fallback_id: int) -> CompletionRecord:
    """Convert Thi's ``Completion``, a ``CompletionRecord``, or a mapping into ``CompletionRecord``."""
    if isinstance(raw, CompletionRecord):
        return raw
    if isinstance(raw, Mapping):
        token_ids = [int(t) for t in raw["token_ids"]]
        mask = [bool(m) for m in raw["content_mask"]]
        return CompletionRecord(
            completion_id=int(raw.get("completion_id", fallback_id)),
            text=str(raw["text"]),
            token_ids=token_ids,
            content_mask=mask,
            stats=dict(raw.get("stats", {})),
        )
    token_ids = [int(t) for t in raw.token_ids]
    mask = [bool(m) for m in raw.content_mask]
    return CompletionRecord(
        completion_id=int(getattr(raw, "completion_id", fallback_id)),
        text=str(raw.text),
        token_ids=token_ids,
        content_mask=mask,
        stats=dict(getattr(raw, "stats", {})),
    )


def derive_prompt_seed(base_seed: int, prompt_index: int, sample_id: str) -> int:
    """Derive a deterministic per-prompt seed safe for ``seed * 1000 + completion_id``."""
    key = f"{int(base_seed)}:{int(prompt_index)}:{sample_id}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    # Keep in [1, 2^31 - 1] so Thi's `seed * 1000 + completion_id` never overflows int64.
    return (int.from_bytes(digest[:4], "big") % (2**31 - 1)) + 1


def pack_rollout_batch(
    prompt_ids: Sequence[int],
    completions: Sequence[CompletionRecord],
    *,
    pad_token_id: int,
    device: torch.device | str = "cpu",
) -> Any:
    """Pack one prompt and its ``G`` completions into Phong's ``RolloutBatch`` format.

    Builds ``attention_mask`` strictly from true sequence lengths (never from
    ``input_ids != pad_token_id``) because LLaDA shares the same token ID for PAD and EOS.
    Assigns 0-based ``completion_ids = [0, ..., G-1]`` to align with ``advantages``.
    """
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids must not be empty")
    if len(completions) == 0:
        raise ValueError("completions must not be empty")

    prompt_list = [int(t) for t in prompt_ids]
    prompt_len = len(prompt_list)
    group_size = len(completions)

    for comp in completions:
        if len(comp.token_ids) != len(comp.content_mask):
            raise ValueError(
                f"completion {comp.completion_id} token_ids ({len(comp.token_ids)}) "
                f"and content_mask ({len(comp.content_mask)}) length mismatch"
            )

    max_comp_len = max(len(comp.token_ids) for comp in completions)
    seq_len = prompt_len + max_comp_len
    target_device = torch.device(device)

    input_ids = torch.full((group_size, seq_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((group_size, seq_len), dtype=torch.long)
    completion_mask = torch.zeros((group_size, seq_len), dtype=torch.bool)
    prompt_lengths = torch.full((group_size,), prompt_len, dtype=torch.long)
    completion_ids = torch.arange(group_size, dtype=torch.long)

    for row, comp in enumerate(completions):
        comp_len = len(comp.token_ids)
        total_len = prompt_len + comp_len
        input_ids[row, :prompt_len] = torch.tensor(prompt_list, dtype=torch.long)
        if comp_len > 0:
            input_ids[row, prompt_len:total_len] = torch.tensor(comp.token_ids, dtype=torch.long)
            completion_mask[row, prompt_len:total_len] = torch.tensor(
                comp.content_mask, dtype=torch.bool
            )
        attention_mask[row, :total_len] = 1

    rollout_batch_cls = _resolve_rollout_batch_cls()
    return rollout_batch_cls(
        input_ids=input_ids.to(target_device),
        attention_mask=attention_mask.to(target_device),
        prompt_lengths=prompt_lengths.to(target_device),
        prompt_mask=None,
        completion_mask=completion_mask.to(target_device),
        completion_ids=completion_ids.to(target_device),
    )


@dataclass(frozen=True)
class RolloutSnapshot:
    """Immutable rollout bundle reused across all ``mu`` optimization iterations."""

    sample_id: str
    prompt_index: int
    prompt_seed: int
    prompt_ids: list[int]
    completions: list[CompletionRecord]
    reward_summary: GroupRewardSummary
    rollout_batch: Any
    plan: Any
    old_scores: Any
    phase_seconds: dict[str, float]
    phase_peak_vram_gib: dict[str, float | None]


@dataclass
class StepRecord:
    """Structured per-step log record emitted to ``metrics.jsonl``."""

    run_id: str
    estimator: str
    prompt_index: int
    sample_id: str
    prompt_seed: int
    mu_index: int
    global_step: int
    rewards: list[int]
    parse_statuses: list[str]
    advantages: list[float]
    has_signal: bool
    num_correct: int
    num_parsed: int
    num_valid_completions: int = 0
    num_empty_completions: int = 0
    num_valid_positions: int = 0
    scored_positions: list[int] = field(default_factory=list)
    old_logp_values: list[float] = field(default_factory=list)
    old_logp_mean: float | None = None
    old_logp_min: float | None = None
    old_logp_max: float | None = None
    loss: float | None = None
    mean_ratio: float | None = None
    min_ratio: float | None = None
    max_ratio: float | None = None
    clip_fraction: float | None = None
    active_clip_fraction: float | None = None
    grad_norm_before_clip: float | None = None
    lr: float | None = None
    scaler_scale_before: float | None = None
    scaler_scale_after: float | None = None
    optimizer_skipped_by_scaler: bool = False
    max_abs_param_delta: float = 0.0
    l2_param_delta: float = 0.0
    num_changed_tensors: int = 0
    is_real_update: bool = False
    skip_reason: str | None = None
    phase_seconds: dict[str, float] = field(default_factory=dict)
    phase_peak_vram_gib: dict[str, float | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    lr_schedule: str,
    warmup_steps: int,
    total_update_steps: int | None = None,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a deterministic LR scheduler matching ``OptimizationConfig``."""
    warmup = max(0, int(warmup_steps))
    total = total_update_steps

    def _lr_lambda(step: int) -> float:
        if lr_schedule == "constant":
            return 1.0
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if lr_schedule == "constant_with_warmup":
            return 1.0
        if lr_schedule == "cosine":
            if total is None or total <= warmup:
                return 1.0
            progress = min(1.0, max(0.0, float(step - warmup) / float(total - warmup)))
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        raise ValueError(f"unsupported lr_schedule {lr_schedule!r}")

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(dict(payload), ensure_ascii=False)
    rendered = rendered.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(rendered + "\n")


def _extract_score_diagnostics(
    plan: Any,
    old_scores: Any,
    *,
    max_items: int = 32,
) -> tuple[list[int], list[float], float | None, float | None, float | None]:
    """Extract scored positions and old log-prob summary stats for metrics.jsonl."""
    positions_tensor = getattr(plan, "positions", None)
    old_logps = getattr(old_scores, "log_probs", None)
    if positions_tensor is None or old_logps is None or int(old_logps.numel()) == 0:
        return [], [], None, None, None

    with torch.no_grad():
        logp_f32 = old_logps.detach().to(torch.float32)
        pos_list = [int(p) for p in positions_tensor[:max_items].detach().cpu().tolist()]
        val_list = [round(float(v), 6) for v in logp_f32[:max_items].cpu().tolist()]
        mean_val = float(logp_f32.mean().item())
        min_val = float(logp_f32.min().item())
        max_val = float(logp_f32.max().item())
    return pos_list, val_list, mean_val, min_val, max_val


def _merge_peak_gib(current: float | None, candidate: float | None) -> float | None:
    if candidate is None:
        return current
    return candidate if current is None else max(current, candidate)


class RLTrainer:
    """Shared grouped RL trainer supporting both ``sampled_pkl`` and ``mean_field``."""

    def __init__(
        self,
        config: TrainConfig,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        generate_fn: Callable[[PromptRecord, int], Sequence[Any]],
        forward_logits_fn: Callable[[torch.Tensor, torch.Tensor], Any] | None = None,
        method_hooks: MethodHooks | None = None,
        scheduler: Any | None = None,
        device: torch.device | str | None = None,
        run_id: str | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        config.validate()
        if config.optimization.kl_coef > 0.0:
            raise NotImplementedError(
                "KL regularization requires a separate frozen reference policy; "
                "set optimization.kl_coef=0.0 for Phase 2."
            )

        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.generate_fn = generate_fn
        self.method_hooks = method_hooks or default_method_hooks()

        if device is not None:
            self.device = torch.device(device)
        else:
            first_param = next(model.parameters(), None)
            self.device = first_param.device if first_param is not None else torch.device("cpu")

        if forward_logits_fn is not None:
            self.forward_logits_fn = forward_logits_fn
        else:
            self.forward_logits_fn = lambda input_ids, attention_mask: self.model(
                input_ids=input_ids, attention_mask=attention_mask
            )

        self.use_amp_fp16 = bool(
            config.optimization.use_amp_fp16
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        )
        self.scaler: Any = (
            torch.amp.GradScaler(
                "cuda",
                init_scale=float(config.optimization.grad_scaler_init_scale),
                enabled=True,
            )
            if self.use_amp_fp16
            else torch.amp.GradScaler(
                "cpu",
                init_scale=float(config.optimization.grad_scaler_init_scale),
                enabled=False,
            )
        )

        if scheduler is not None:
            self.scheduler = scheduler
        else:
            self.scheduler = build_lr_scheduler(
                optimizer,
                lr_schedule=config.optimization.lr_schedule,
                warmup_steps=config.optimization.warmup_steps,
                total_update_steps=config.optimization.total_update_steps,
            )

        self.run_id = run_id or resolve_run_id(config)
        base_out = Path(output_dir) if output_dir is not None else Path(config.run.output_dir)
        self.run_dir = base_out / self.run_id
        self.checkpoint_root = self.run_dir / "checkpoints"
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.rollouts_path = self.run_dir / "rollouts.jsonl"

        self.estimator_generator = torch.Generator(device="cpu").manual_seed(int(config.run.seed))
        self.timer = _create_phase_timer(device=self.device)
        self.state: RolloutCheckpointState | None = None

    def _trainable_params(self) -> list[nn.Parameter]:
        return [param for param in self.model.parameters() if param.requires_grad]

    def _increment_skip(self, reason: str) -> None:
        if self.state is None:
            return
        self.state.skipped_counts[reason] = self.state.skipped_counts.get(reason, 0) + 1

    def _estimator_kwargs(self) -> dict[str, Any]:
        tokens = self.config.model.tokens
        special_ids = tuple(
            sorted({int(tokens["bos_id"]), int(tokens["eot_id"])})
        )
        return {
            "mask_token_id": int(tokens["mask_id"]),
            "num_positions": int(self.config.estimator.num_positions),
            "eos_token_id": int(tokens["eos_id"]),
            "pad_token_id": int(tokens["pad_id"]),
            "special_token_ids": special_ids,
            "microbatch_size": self.config.estimator.microbatch_size,
        }

    def build_rollout_snapshot(
        self,
        prompt: PromptRecord,
        prompt_index: int,
    ) -> tuple[RolloutSnapshot | None, StepRecord | None]:
        """Generate ``G`` completions, score rewards/advantages, and freeze ``plan`` + ``old_scores``."""
        prompt_seed = derive_prompt_seed(self.config.run.seed, prompt_index, prompt.sample_id)
        phase_seconds: dict[str, float] = {}
        phase_vram: dict[str, float | None] = {}

        with self.timer.phase("generate", prompt_index=prompt_index) as gen_rec:
            raw_completions = list(self.generate_fn(prompt, prompt_seed))
        phase_seconds["generate"] = float(gen_rec["seconds"])
        phase_vram["generate"] = gen_rec.get("peak_allocated_gib")

        completions = [coerce_completion(item, idx) for idx, item in enumerate(raw_completions)]
        if len(completions) != self.config.generation.group_size:
            raise ValueError(
                f"generate_fn returned {len(completions)} completions, "
                f"expected group_size={self.config.generation.group_size}"
            )

        with self.timer.phase("reward", prompt_index=prompt_index) as rew_rec:
            reward_summary = evaluate_group_rewards(
                [comp.text for comp in completions],
                prompt.reference,
                eps=self.config.optimization.advantage_eps,
                ddof=self.config.optimization.advantage_ddof,
            )
        phase_seconds["reward"] = float(rew_rec["seconds"])
        phase_vram["reward"] = rew_rec.get("peak_allocated_gib")

        if self.config.run.log_rollouts:
            _append_jsonl(
                self.rollouts_path,
                {
                    "run_id": self.run_id,
                    "estimator": self.config.estimator.name,
                    "prompt_index": prompt_index,
                    "sample_id": prompt.sample_id,
                    "prompt_seed": prompt_seed,
                    "prompt_length": len(prompt.prompt_ids),
                    "prompt_length_exceeded": prompt.prompt_length_exceeded,
                    "reference_value": reward_summary.reference_value,
                    "has_signal": reward_summary.has_signal,
                    "rewards": reward_summary.rewards,
                    "advantages": reward_summary.advantages,
                    "parse_statuses": reward_summary.parse_statuses,
                    "predicted_values": reward_summary.predicted_values,
                    "completions": [
                        {
                            "completion_id": comp.completion_id,
                            "text": comp.text,
                            "num_tokens": len(comp.token_ids),
                            "num_content_tokens": sum(1 for keep in comp.content_mask if keep),
                            "stats": comp.stats,
                        }
                        for comp in completions
                    ],
                },
            )

        if self.state is not None:
            self.state.total_prompts_seen += 1
            if reward_summary.has_signal:
                self.state.signal_groups += 1
                self.state.consecutive_no_signal = 0
            else:
                self.state.consecutive_no_signal += 1

        if not reward_summary.has_signal and self.config.optimization.skip_uniform_reward:
            self._increment_skip("uniform_reward")
            if self.state is not None:
                self.state.consecutive_no_real_update += 1
            skip_record = StepRecord(
                run_id=self.run_id,
                estimator=self.config.estimator.name,
                prompt_index=prompt_index,
                sample_id=prompt.sample_id,
                prompt_seed=prompt_seed,
                mu_index=0,
                global_step=0 if self.state is None else self.state.global_step,
                rewards=list(reward_summary.rewards),
                parse_statuses=list(reward_summary.parse_statuses),
                advantages=list(reward_summary.advantages),
                has_signal=False,
                num_correct=reward_summary.num_correct,
                num_parsed=reward_summary.num_parsed,
                skip_reason="uniform_reward",
                phase_seconds=dict(phase_seconds),
                phase_peak_vram_gib=dict(phase_vram),
            )
            return None, skip_record

        rollout_batch = pack_rollout_batch(
            prompt.prompt_ids,
            completions,
            pad_token_id=int(self.config.model.tokens["pad_id"]),
            device=self.device,
        )
        plan = self.method_hooks.build_plan(
            self.config.estimator.name,
            rollout_batch,
            generator=self.estimator_generator,
            **self._estimator_kwargs(),
        )

        num_positions = int(plan.positions.numel())
        if num_positions == 0:
            self._increment_skip("empty_batch")
            if self.state is not None:
                self.state.consecutive_no_real_update += 1
            skip_record = StepRecord(
                run_id=self.run_id,
                estimator=self.config.estimator.name,
                prompt_index=prompt_index,
                sample_id=prompt.sample_id,
                prompt_seed=prompt_seed,
                mu_index=0,
                global_step=0 if self.state is None else self.state.global_step,
                rewards=list(reward_summary.rewards),
                parse_statuses=list(reward_summary.parse_statuses),
                advantages=list(reward_summary.advantages),
                has_signal=reward_summary.has_signal,
                num_correct=reward_summary.num_correct,
                num_parsed=reward_summary.num_parsed,
                num_valid_completions=0,
                num_empty_completions=len(completions),
                num_valid_positions=0,
                skip_reason="empty_batch",
                phase_seconds=dict(phase_seconds),
                phase_peak_vram_gib=dict(phase_vram),
            )
            return None, skip_record

        with self.timer.phase("old_logp", prompt_index=prompt_index) as old_rec:
            with torch.no_grad():
                old_scores = self.method_hooks.score_plan(
                    self.forward_logits_fn,
                    plan,
                    microbatch_size=self.config.estimator.microbatch_size,
                )
        phase_seconds["old_logp"] = float(old_rec["seconds"])
        phase_vram["old_logp"] = old_rec.get("peak_allocated_gib")

        snapshot = RolloutSnapshot(
            sample_id=prompt.sample_id,
            prompt_index=prompt_index,
            prompt_seed=prompt_seed,
            prompt_ids=list(prompt.prompt_ids),
            completions=completions,
            reward_summary=reward_summary,
            rollout_batch=rollout_batch,
            plan=plan,
            old_scores=old_scores,
            phase_seconds=phase_seconds,
            phase_peak_vram_gib=phase_vram,
        )
        return snapshot, None

    def _run_chunked_microbatch_backward(
        self,
        snapshot: RolloutSnapshot,
        mu_index: int,
        advantages_tensor: torch.Tensor,
    ) -> dict[str, Any]:
        """Forward and backward one row-chunk at a time so peak VRAM stays bounded by microbatch_size.

        Mathematically equivalent to full-batch two-level averaging:
        ``L = sum_e (1 / (B_valid * n_{c_e})) * loss_e``.
        """
        plan = snapshot.plan
        chunk_size = int(self.config.estimator.microbatch_size or plan.masked_input_ids.shape[0])
        num_rows = int(plan.masked_input_ids.shape[0])
        num_entries = int(plan.positions.numel())
        clip_eps = float(self.config.optimization.clip_eps)
        max_log_ratio = self.config.optimization.max_log_ratio

        if num_entries == 0 or num_rows == 0:
            return {
                "has_valid_completions": False,
                "skip_reason": "empty_batch",
                "num_valid_completions": 0,
                "num_empty_completions": int(plan.num_completions),
                "num_valid_positions": 0,
                "loss": 0.0,
                "mean_ratio": 0.0,
                "min_ratio": 0.0,
                "max_ratio": 0.0,
                "clip_fraction": 0.0,
                "active_clip_fraction": 0.0,
                "current_logp_seconds": 0.0,
                "current_logp_peak_gib": None,
                "backward_seconds": 0.0,
                "backward_peak_gib": None,
                "nonfinite_loss": False,
            }

        unique_ids, inverse = torch.unique(plan.completion_ids, sorted=True, return_inverse=True)
        num_valid_completions = int(unique_ids.numel())
        counts_per_unique = torch.bincount(inverse, minlength=num_valid_completions).to(
            dtype=torch.float32, device=self.device
        )
        entry_weights = 1.0 / (float(num_valid_completions) * counts_per_unique[inverse])

        self.optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        ratio_chunks: list[torch.Tensor] = []
        outside_chunks: list[torch.Tensor] = []
        active_chunks: list[torch.Tensor] = []
        cur_seconds = 0.0
        cur_peak_gib: float | None = None
        bwd_seconds = 0.0
        bwd_peak_gib: float | None = None
        nonfinite_loss = False

        old_log_probs_all = snapshot.old_scores.log_probs.detach().to(torch.float32)

        for start in range(0, num_rows, chunk_size):
            end = min(num_rows, start + chunk_size)
            entry_mask = (plan.row_indices >= start) & (plan.row_indices < end)
            if not bool(entry_mask.any().item()):
                continue

            entry_indices = torch.nonzero(entry_mask, as_tuple=False).squeeze(-1)
            sub_plan = type(plan)(
                masked_input_ids=plan.masked_input_ids[start:end],
                attention_mask=plan.attention_mask[start:end],
                row_indices=plan.row_indices[entry_indices] - start,
                completion_ids=plan.completion_ids[entry_indices],
                positions=plan.positions[entry_indices],
                targets=plan.targets[entry_indices],
                num_completions=plan.num_completions,
                valid_completion_mask=plan.valid_completion_mask,
                num_empty_completions=plan.num_empty_completions,
                valid_token_counts=plan.valid_token_counts,
            )

            with self.timer.phase(
                "current_logp",
                prompt_index=snapshot.prompt_index,
                mu_index=mu_index,
                microbatch_start=start,
            ) as cur_rec:
                chunk_scores = self.method_hooks.score_plan(
                    self.forward_logits_fn,
                    sub_plan,
                    microbatch_size=None,
                )
                log_ratio = chunk_scores.log_probs.to(torch.float32) - old_log_probs_all[entry_indices]
                if max_log_ratio is not None:
                    log_ratio = torch.clamp(log_ratio, min=-max_log_ratio, max=max_log_ratio)
                ratio = torch.exp(log_ratio)
                adv = advantages_tensor[chunk_scores.completion_ids]
                unclipped = ratio * adv
                clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                per_pos_loss = -torch.minimum(unclipped, clipped)
                chunk_loss = (per_pos_loss * entry_weights[entry_indices]).sum()
            cur_seconds = round(cur_seconds + float(cur_rec["seconds"]), 4)
            cur_peak_gib = _merge_peak_gib(cur_peak_gib, cur_rec.get("peak_allocated_gib"))

            chunk_loss_val = float(chunk_loss.detach().item())
            if not math.isfinite(chunk_loss_val):
                nonfinite_loss = True
                self.optimizer.zero_grad(set_to_none=True)
                del chunk_scores, log_ratio, ratio, unclipped, clipped, per_pos_loss, chunk_loss
                break

            with torch.no_grad():
                ratio_det = ratio.detach()
                ratio_chunks.append(ratio_det)
                outside_chunks.append((ratio_det < 1.0 - clip_eps) | (ratio_det > 1.0 + clip_eps))
                active_chunks.append(clipped.detach() < unclipped.detach())
                total_loss += chunk_loss_val

            with self.timer.phase(
                "backward",
                prompt_index=snapshot.prompt_index,
                mu_index=mu_index,
                microbatch_start=start,
            ) as bwd_rec:
                if self.use_amp_fp16:
                    self.scaler.scale(chunk_loss).backward()
                else:
                    chunk_loss.backward()
            bwd_seconds = round(bwd_seconds + float(bwd_rec["seconds"]), 4)
            bwd_peak_gib = _merge_peak_gib(bwd_peak_gib, bwd_rec.get("peak_allocated_gib"))

            del chunk_scores, log_ratio, ratio, unclipped, clipped, per_pos_loss, chunk_loss

        if ratio_chunks:
            all_ratios = torch.cat(ratio_chunks, dim=0)
            all_outside = torch.cat(outside_chunks, dim=0)
            all_active = torch.cat(active_chunks, dim=0)
            mean_ratio = float(all_ratios.mean().item())
            min_ratio = float(all_ratios.min().item())
            max_ratio = float(all_ratios.max().item())
            clip_fraction = float(all_outside.float().mean().item())
            active_clip_fraction = float(all_active.float().mean().item())
        else:
            mean_ratio = min_ratio = max_ratio = clip_fraction = active_clip_fraction = 0.0

        return {
            "has_valid_completions": True,
            "skip_reason": None,
            "num_valid_completions": num_valid_completions,
            "num_empty_completions": int(plan.num_completions) - num_valid_completions,
            "num_valid_positions": num_entries,
            "loss": float("nan") if nonfinite_loss else total_loss,
            "mean_ratio": mean_ratio,
            "min_ratio": min_ratio,
            "max_ratio": max_ratio,
            "clip_fraction": clip_fraction,
            "active_clip_fraction": active_clip_fraction,
            "current_logp_seconds": cur_seconds,
            "current_logp_peak_gib": cur_peak_gib,
            "backward_seconds": bwd_seconds,
            "backward_peak_gib": bwd_peak_gib,
            "nonfinite_loss": nonfinite_loss,
        }

    def update_once(self, snapshot: RolloutSnapshot, mu_index: int) -> StepRecord:
        """Run one policy-gradient update step reusing the frozen ``snapshot``."""
        if self.state is not None:
            self.state.global_step += 1
            global_step = self.state.global_step
        else:
            global_step = mu_index + 1

        phase_seconds: dict[str, float] = (
            dict(snapshot.phase_seconds) if mu_index == 0 else {}
        )
        phase_vram: dict[str, float | None] = (
            dict(snapshot.phase_peak_vram_gib) if mu_index == 0 else {}
        )

        self.model.train()
        trainable_params = self._trainable_params()
        before_snapshot = snapshot_trainable_params(self.model)
        advantages_tensor = torch.tensor(
            snapshot.reward_summary.advantages,
            dtype=torch.float32,
            device=self.device,
        )
        scored_positions, old_logp_values, old_logp_mean, old_logp_min, old_logp_max = (
            _extract_score_diagnostics(snapshot.plan, snapshot.old_scores)
        )

        chunk_size = self.config.estimator.microbatch_size
        use_chunked_backward = bool(
            chunk_size is not None
            and hasattr(snapshot.plan, "row_indices")
            and hasattr(snapshot.plan, "masked_input_ids")
            and int(snapshot.plan.masked_input_ids.shape[0]) > int(chunk_size)
        )

        lr_before = float(self.optimizer.param_groups[0]["lr"])

        if use_chunked_backward:
            stats = self._run_chunked_microbatch_backward(snapshot, mu_index, advantages_tensor)
            phase_seconds["current_logp"] = stats["current_logp_seconds"]
            phase_vram["current_logp"] = stats["current_logp_peak_gib"]
            phase_seconds["backward"] = stats["backward_seconds"]
            phase_vram["backward"] = stats["backward_peak_gib"]

            record = StepRecord(
                run_id=self.run_id,
                estimator=self.config.estimator.name,
                prompt_index=snapshot.prompt_index,
                sample_id=snapshot.sample_id,
                prompt_seed=snapshot.prompt_seed,
                mu_index=mu_index,
                global_step=global_step,
                rewards=list(snapshot.reward_summary.rewards),
                parse_statuses=list(snapshot.reward_summary.parse_statuses),
                advantages=list(snapshot.reward_summary.advantages),
                has_signal=snapshot.reward_summary.has_signal,
                num_correct=snapshot.reward_summary.num_correct,
                num_parsed=snapshot.reward_summary.num_parsed,
                num_valid_completions=int(stats["num_valid_completions"]),
                num_empty_completions=int(stats["num_empty_completions"]),
                num_valid_positions=int(stats["num_valid_positions"]),
                scored_positions=scored_positions,
                old_logp_values=old_logp_values,
                old_logp_mean=old_logp_mean,
                old_logp_min=old_logp_min,
                old_logp_max=old_logp_max,
                loss=float(stats["loss"]),
                mean_ratio=float(stats["mean_ratio"]),
                min_ratio=float(stats["min_ratio"]),
                max_ratio=float(stats["max_ratio"]),
                clip_fraction=float(stats["clip_fraction"]),
                active_clip_fraction=float(stats["active_clip_fraction"]),
                lr=lr_before,
                phase_seconds=phase_seconds,
                phase_peak_vram_gib=phase_vram,
            )

            if not stats["has_valid_completions"]:
                reason = stats["skip_reason"] or "empty_batch"
                record.skip_reason = reason
                self._increment_skip(reason)
                if self.state is not None:
                    self.state.consecutive_no_real_update += 1
                return record

            if stats["nonfinite_loss"] or record.loss is None or not math.isfinite(record.loss):
                record.skip_reason = "nonfinite_loss"
                self._increment_skip("nonfinite_loss")
                if self.state is not None:
                    self.state.consecutive_no_real_update += 1
                return record
        else:
            with self.timer.phase(
                "current_logp", prompt_index=snapshot.prompt_index, mu_index=mu_index
            ) as cur_rec:
                current_scores = self.method_hooks.score_plan(
                    self.forward_logits_fn,
                    snapshot.plan,
                    microbatch_size=self.config.estimator.microbatch_size,
                )
                loss_out = self.method_hooks.compute_policy_loss(
                    current_scores,
                    snapshot.old_scores,
                    advantages_tensor,
                    clip_eps=self.config.optimization.clip_eps,
                    max_log_ratio=self.config.optimization.max_log_ratio,
                )
            phase_seconds["current_logp"] = float(cur_rec["seconds"])
            phase_vram["current_logp"] = cur_rec.get("peak_allocated_gib")

            record = StepRecord(
                run_id=self.run_id,
                estimator=self.config.estimator.name,
                prompt_index=snapshot.prompt_index,
                sample_id=snapshot.sample_id,
                prompt_seed=snapshot.prompt_seed,
                mu_index=mu_index,
                global_step=global_step,
                rewards=list(snapshot.reward_summary.rewards),
                parse_statuses=list(snapshot.reward_summary.parse_statuses),
                advantages=list(snapshot.reward_summary.advantages),
                has_signal=snapshot.reward_summary.has_signal,
                num_correct=snapshot.reward_summary.num_correct,
                num_parsed=snapshot.reward_summary.num_parsed,
                num_valid_completions=int(loss_out.num_valid_completions),
                num_empty_completions=int(loss_out.num_empty_completions),
                num_valid_positions=int(loss_out.num_valid_positions),
                scored_positions=scored_positions,
                old_logp_values=old_logp_values,
                old_logp_mean=old_logp_mean,
                old_logp_min=old_logp_min,
                old_logp_max=old_logp_max,
                loss=float(loss_out.loss.detach().item()),
                mean_ratio=float(loss_out.mean_ratio),
                min_ratio=float(loss_out.min_ratio),
                max_ratio=float(loss_out.max_ratio),
                clip_fraction=float(loss_out.clip_fraction),
                active_clip_fraction=float(loss_out.active_clip_fraction),
                lr=lr_before,
                phase_seconds=phase_seconds,
                phase_peak_vram_gib=phase_vram,
            )

            if not loss_out.has_valid_completions:
                reason = loss_out.skip_reason or "empty_batch"
                record.skip_reason = reason
                self._increment_skip(reason)
                if self.state is not None:
                    self.state.consecutive_no_real_update += 1
                return record

            if record.loss is None or not math.isfinite(record.loss):
                record.skip_reason = "nonfinite_loss"
                self._increment_skip("nonfinite_loss")
                if self.state is not None:
                    self.state.consecutive_no_real_update += 1
                return record

            with self.timer.phase(
                "backward", prompt_index=snapshot.prompt_index, mu_index=mu_index
            ) as bwd_rec:
                self.optimizer.zero_grad(set_to_none=True)
                if self.use_amp_fp16:
                    self.scaler.scale(loss_out.loss).backward()
                else:
                    loss_out.loss.backward()
            phase_seconds["backward"] = float(bwd_rec["seconds"])
            phase_vram["backward"] = bwd_rec.get("peak_allocated_gib")

        with self.timer.phase(
            "optimizer", prompt_index=snapshot.prompt_index, mu_index=mu_index
        ) as opt_rec:
            if self.use_amp_fp16:
                self.scaler.unscale_(self.optimizer)

            if trainable_params:
                grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                    trainable_params, self.config.optimization.max_grad_norm
                )
                grad_norm = float(grad_norm_tensor.detach().item())
            else:
                grad_norm = 0.0
            record.grad_norm_before_clip = grad_norm

            if self.use_amp_fp16:
                scale_before = float(self.scaler.get_scale())
                record.scaler_scale_before = scale_before
                self.scaler.step(self.optimizer)
                self.scaler.update()
                scale_after = float(self.scaler.get_scale())
                record.scaler_scale_after = scale_after
                skipped_by_scaler = (scale_after < scale_before) or (not math.isfinite(grad_norm))
                record.optimizer_skipped_by_scaler = skipped_by_scaler
                if not skipped_by_scaler:
                    self.scheduler.step()
            else:
                if not math.isfinite(grad_norm):
                    record.skip_reason = "nonfinite_grad"
                    self._increment_skip("nonfinite_grad")
                    self.optimizer.zero_grad(set_to_none=True)
                else:
                    self.optimizer.step()
                    self.scheduler.step()
        phase_seconds["optimizer"] = float(opt_rec["seconds"])
        phase_vram["optimizer"] = opt_rec.get("peak_allocated_gib")

        delta: ParamDelta = measure_param_delta(self.model, before_snapshot)
        record.max_abs_param_delta = delta.max_abs_delta
        record.l2_param_delta = delta.l2_delta
        record.num_changed_tensors = delta.num_changed_tensors

        if record.optimizer_skipped_by_scaler:
            record.skip_reason = "grad_scaler_skip"
            self._increment_skip("grad_scaler_skip")
        elif record.skip_reason is None and lr_before == 0.0:
            record.skip_reason = "zero_lr"
            self._increment_skip("zero_lr")
        elif record.skip_reason is None and (grad_norm <= 0.0 or not delta.changed):
            record.skip_reason = "no_param_change"
            self._increment_skip("no_param_change")

        record.is_real_update = bool(
            record.skip_reason is None
            and record.loss is not None
            and math.isfinite(record.loss)
            and record.grad_norm_before_clip is not None
            and math.isfinite(record.grad_norm_before_clip)
            and record.grad_norm_before_clip > 0.0
            and not record.optimizer_skipped_by_scaler
            and lr_before > 0.0
            and delta.changed
        )

        if self.state is not None:
            if record.is_real_update:
                self.state.real_update_steps += 1
                self.state.consecutive_no_real_update = 0
            else:
                self.state.consecutive_no_real_update += 1

        return record

    def train_prompt(self, prompt: PromptRecord, prompt_index: int) -> list[StepRecord]:
        """Execute rollout + ``mu_iterations`` reuse updates for one prompt."""
        snapshot, skip_record = self.build_rollout_snapshot(prompt, prompt_index)
        if skip_record is not None or snapshot is None:
            assert skip_record is not None
            _append_jsonl(self.metrics_path, skip_record.to_dict())
            return [skip_record]

        records: list[StepRecord] = []
        for mu_index in range(self.config.optimization.mu_iterations):
            rec = self.update_once(snapshot, mu_index)
            _append_jsonl(self.metrics_path, rec.to_dict())
            records.append(rec)
        return records

    def _should_checkpoint(self, prompts_since_save: int, last_save_time: float) -> bool:
        every_prompts = self.config.checkpoint.save_every_prompts
        every_minutes = self.config.checkpoint.save_every_minutes
        if every_prompts > 0 and prompts_since_save >= every_prompts:
            return True
        if every_minutes > 0 and (time.monotonic() - last_save_time) >= every_minutes * 60.0:
            return True
        return False

    def train(
        self,
        prompts: Sequence[PromptRecord],
        *,
        resume_from: str | Path | None = None,
        load_model_weights_on_resume: bool = True,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run grouped RL training over ``prompts`` with rollout-boundary checkpointing."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        prompt_ids_order = [p.sample_id for p in prompts]
        order_hash = compute_prompt_order_hash(prompt_ids_order)

        write_resolved_config(
            self.config,
            self.run_dir / "resolved_config.json",
            run_id=self.run_id,
            extra={
                "num_prompts": len(prompts),
                "prompt_order_sha256": order_hash,
                **(dict(extra_meta) if extra_meta else {}),
            },
        )

        resume_target = resume_from or self.config.run.resume_from
        if resume_target is not None:
            self.state = load_rollout_checkpoint(
                resume_target,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler if self.use_amp_fp16 else None,
                estimator_generator=self.estimator_generator,
                expected_prompt_order_hash=order_hash,
                expected_estimator=self.config.estimator.name,
                load_model_weights=load_model_weights_on_resume,
            )
        else:
            self.state = RolloutCheckpointState(
                run_id=self.run_id,
                estimator_name=self.config.estimator.name,
                seed=self.config.run.seed,
                prompt_order_sha256=order_hash,
            )

        start_index = self.state.next_prompt_index
        prompts_since_save = 0
        last_save_time = time.monotonic()
        stopped_early_reason: str | None = None
        last_checkpoint_path: Path | None = None
        all_step_records: list[StepRecord] = []

        for prompt_index in range(start_index, len(prompts)):
            prompt = prompts[prompt_index]
            step_records = self.train_prompt(prompt, prompt_index)
            all_step_records.extend(step_records)

            self.state.next_prompt_index = prompt_index + 1
            self.state.completed_prompt_ids.append(prompt.sample_id)
            prompts_since_save += 1

            if self._should_checkpoint(prompts_since_save, last_save_time):
                last_checkpoint_path = save_rollout_checkpoint(
                    self.checkpoint_root,
                    tag=f"step_{self.state.next_prompt_index:04d}",
                    model=self.model,
                    optimizer=self.optimizer,
                    state=self.state,
                    scheduler=self.scheduler,
                    scaler=self.scaler if self.use_amp_fp16 else None,
                    estimator_generator=self.estimator_generator,
                    extra_meta=extra_meta,
                )
                prompts_since_save = 0
                last_save_time = time.monotonic()

            no_sig_limit = self.config.checkpoint.stop_after_consecutive_no_signal
            if (
                no_sig_limit is not None
                and no_sig_limit > 0
                and self.state.consecutive_no_signal >= no_sig_limit
            ):
                stopped_early_reason = f"consecutive_no_signal>={no_sig_limit}"
                break

            no_upd_limit = self.config.checkpoint.stop_after_consecutive_no_real_update
            past_warmup = self.state.global_step >= self.config.optimization.warmup_steps
            if (
                no_upd_limit is not None
                and no_upd_limit > 0
                and past_warmup
                and self.state.consecutive_no_real_update >= no_upd_limit
            ):
                stopped_early_reason = f"consecutive_no_real_update>={no_upd_limit}"
                break

        if prompts_since_save > 0 or last_checkpoint_path is None:
            last_checkpoint_path = save_rollout_checkpoint(
                self.checkpoint_root,
                tag="final",
                model=self.model,
                optimizer=self.optimizer,
                state=self.state,
                scheduler=self.scheduler,
                scaler=self.scaler if self.use_amp_fp16 else None,
                estimator_generator=self.estimator_generator,
                extra_meta=extra_meta,
            )

        summary: dict[str, Any] = {
            "run_id": self.run_id,
            "estimator": self.config.estimator.name,
            "seed": self.config.run.seed,
            "total_prompts_configured": len(prompts),
            "prompts_completed": self.state.next_prompt_index,
            "total_prompts_seen": self.state.total_prompts_seen,
            "signal_groups": self.state.signal_groups,
            "signal_rate": (
                round(self.state.signal_groups / self.state.total_prompts_seen, 4)
                if self.state.total_prompts_seen > 0
                else 0.0
            ),
            "global_steps": self.state.global_step,
            "real_update_steps": self.state.real_update_steps,
            "skipped_counts": dict(self.state.skipped_counts),
            "stopped_early_reason": stopped_early_reason,
            "prompt_order_sha256": order_hash,
            "last_checkpoint": str(last_checkpoint_path),
            "metrics_path": str(self.metrics_path),
            "rollouts_path": str(self.rollouts_path) if self.config.run.log_rollouts else None,
            "timing": self.timer.summary(),
        }
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return summary
