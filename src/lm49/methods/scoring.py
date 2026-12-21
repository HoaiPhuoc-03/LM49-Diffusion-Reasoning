"""Functional scoring interface and microbatch profiling for shared trainer integration."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from lm49.methods.base import (
    MaskedEvaluationBatch,
    RolloutBatch,
    TokenLogProbEstimator,
    TokenScoreResult,
    extract_logits,
)
from lm49.methods.mean_field import MeanFieldEstimator
from lm49.methods.policy_loss import PolicyLossOutput
from lm49.methods.sampled_pkl import SampledPKLEstimator

ForwardLogitsFn = Callable[[torch.Tensor, torch.Tensor], Any]
ModelOrForward = Union[nn.Module, ForwardLogitsFn]


class _CallableForwardAdapter(nn.Module):
    """Wrap a plain ``forward_logits(input_ids, attention_mask)`` callable as an ``nn.Module``."""

    def __init__(self, forward_fn: ForwardLogitsFn) -> None:
        super().__init__()
        self._forward_fn = forward_fn

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
        return self._forward_fn(input_ids, attention_mask)


def _as_module(model_or_forward: ModelOrForward) -> nn.Module:
    if isinstance(model_or_forward, nn.Module):
        return model_or_forward
    if callable(model_or_forward):
        return _CallableForwardAdapter(model_or_forward)
    raise TypeError(
        f"Expected an nn.Module or callable forward_logits(input_ids, attention_mask), "
        f"got {type(model_or_forward)!r}"
    )


def _resolve_estimator(
    estimator_or_name: Union[str, TokenLogProbEstimator],
    estimator_kwargs: dict[str, Any],
) -> TokenLogProbEstimator:
    if isinstance(estimator_or_name, TokenLogProbEstimator):
        return estimator_or_name
    if isinstance(estimator_or_name, str):
        normalized = estimator_or_name.strip().lower()
        if normalized == "sampled_pkl":
            return SampledPKLEstimator(**estimator_kwargs)
        if normalized == "mean_field":
            kwargs = dict(estimator_kwargs)
            kwargs.pop("num_positions", None)
            return MeanFieldEstimator(**kwargs)
        raise ValueError(
            f"Unknown estimator {estimator_or_name!r}; expected 'sampled_pkl' or 'mean_field'."
        )
    raise TypeError(
        f"Expected estimator name or TokenLogProbEstimator instance, got {type(estimator_or_name)!r}"
    )


class _PlanScorer(TokenLogProbEstimator):
    """Stateless helper reusing ``TokenLogProbEstimator.score_prepared``."""

    def __init__(self, microbatch_size: Optional[int] = None) -> None:
        super().__init__(mask_token_id=0, microbatch_size=microbatch_size)

    def build_inputs(
        self,
        batch: RolloutBatch,
        generator: Optional[torch.Generator] = None,
    ) -> MaskedEvaluationBatch:
        raise NotImplementedError("_PlanScorer only evaluates pre-built MaskedEvaluationBatch plans.")


def build_plan(
    estimator_or_name: Union[str, TokenLogProbEstimator],
    batch: RolloutBatch,
    *,
    generator: Optional[torch.Generator] = None,
    **estimator_kwargs: Any,
) -> MaskedEvaluationBatch:
    """Build a reusable ``MaskedEvaluationBatch`` plan using an estimator or config name."""
    estimator = _resolve_estimator(estimator_or_name, estimator_kwargs)
    return estimator.build_inputs(batch, generator=generator)


def score_plan(
    model_or_forward_logits: ModelOrForward,
    plan: MaskedEvaluationBatch,
    *,
    microbatch_size: Optional[int] = None,
) -> TokenScoreResult:
    """Score a pre-built plan via either an ``nn.Module`` or a ``forward_logits`` callable."""
    module = _as_module(model_or_forward_logits)
    scorer = _PlanScorer(microbatch_size=microbatch_size)
    return scorer.score_prepared(module, plan, microbatch_size=microbatch_size)


@dataclass(frozen=True)
class MicrobatchProfile:
    """Latency, peak memory, and numerical difference for one microbatch size."""

    microbatch_size: Optional[int]
    num_rows: int
    num_scored_tokens: int
    elapsed_ms: float
    peak_mem_mib: float
    max_abs_logp_diff: float
    memory_backend: str


def measure_microbatch_profile(
    model_or_forward_logits: ModelOrForward,
    plan: MaskedEvaluationBatch,
    microbatch_sizes: Iterable[Optional[int]] = (None, 4, 2, 1),
) -> List[MicrobatchProfile]:
    """Compare latency, peak memory, and log-prob agreement across microbatch sizes."""
    device = plan.masked_input_ids.device
    use_cuda = device.type == "cuda" and torch.cuda.is_available()
    memory_backend = "cuda_max_allocated" if use_cuda else "cpu_tracemalloc"

    with torch.no_grad():
        ref_result = score_plan(model_or_forward_logits, plan, microbatch_size=None)
        ref_log_probs = ref_result.log_probs.detach()

    profiles: List[MicrobatchProfile] = []
    num_rows = int(plan.masked_input_ids.shape[0])
    num_scored_tokens = int(plan.positions.numel())

    for mb in microbatch_sizes:
        if mb is not None and mb < 1:
            raise ValueError(f"microbatch_size must be >= 1 or None, got {mb}")

        if use_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                res = score_plan(model_or_forward_logits, plan, microbatch_size=mb)
            torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            peak_mem_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        else:
            tracemalloc.start()
            t0 = time.perf_counter()
            with torch.no_grad():
                res = score_plan(model_or_forward_logits, plan, microbatch_size=mb)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mem_mib = float(peak_bytes) / (1024.0 * 1024.0)

        if ref_log_probs.numel() == 0:
            max_diff = 0.0
        else:
            max_diff = float((res.log_probs.detach() - ref_log_probs).abs().max().item())

        profiles.append(
            MicrobatchProfile(
                microbatch_size=mb,
                num_rows=num_rows,
                num_scored_tokens=num_scored_tokens,
                elapsed_ms=elapsed_ms,
                peak_mem_mib=peak_mem_mib,
                max_abs_logp_diff=max_diff,
                memory_backend=memory_backend,
            )
        )

    return profiles


def summarize_token_scores(
    scores: TokenScoreResult,
    *,
    near_certain_threshold: float = 0.99,
) -> dict[str, Any]:
    """Summarize per-position log-probabilities and near-certainty rate for E5/train diagnostics.

    Addresses the E5 observation (``E5_AND_RUNTIME.md`` §4.4 & §7) that tiny Sampled PKL
    gradients with ``K=1`` may arise when sampled positions already have ``p ~= 1``.
    """
    if not (0.0 <= near_certain_threshold <= 1.0):
        raise ValueError(
            f"near_certain_threshold must lie in [0, 1], got {near_certain_threshold}"
        )

    num_pos = int(scores.log_probs.numel())
    if num_pos == 0:
        return {
            "num_scored_positions": 0,
            "completion_ids": [],
            "positions": [],
            "targets": [],
            "log_probs": [],
            "probs": [],
            "mean_log_prob": None,
            "min_log_prob": None,
            "max_log_prob": None,
            "mean_prob": None,
            "min_prob": None,
            "max_prob": None,
            "near_certain_threshold": float(near_certain_threshold),
            "near_certain_fraction": 0.0,
        }

    lp = scores.log_probs.detach().to(dtype=torch.float32, device="cpu")
    probs = torch.exp(lp)
    near_certain = probs >= float(near_certain_threshold)
    return {
        "num_scored_positions": num_pos,
        "completion_ids": [int(x) for x in scores.completion_ids.detach().cpu().tolist()],
        "positions": [int(x) for x in scores.positions.detach().cpu().tolist()],
        "targets": [int(x) for x in scores.targets.detach().cpu().tolist()],
        "log_probs": [float(x) for x in lp.tolist()],
        "probs": [float(x) for x in probs.tolist()],
        "mean_log_prob": float(lp.mean().item()),
        "min_log_prob": float(lp.min().item()),
        "max_log_prob": float(lp.max().item()),
        "mean_prob": float(probs.mean().item()),
        "min_prob": float(probs.min().item()),
        "max_prob": float(probs.max().item()),
        "near_certain_threshold": float(near_certain_threshold),
        "near_certain_fraction": float(near_certain.float().mean().item()),
    }


def accumulate_policy_loss_microbatched(
    model_or_forward_logits: ModelOrForward,
    plan: MaskedEvaluationBatch,
    old_scores: TokenScoreResult,
    advantages: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    microbatch_size: Optional[int] = None,
    valid_pos_mask: Optional[torch.Tensor] = None,
    max_log_ratio: Optional[float] = 20.0,
    scaler: Optional[Any] = None,
) -> PolicyLossOutput:
    """Compute exact two-level clipped policy loss and accumulate gradients per microbatch.

    Frees activations after each microbatch backward pass so Sampled PKL can raise ``K``
    (e.g., ``K=4`` or ``8``) within the same peak VRAM measured at ``microbatch_size=2``
    on Kaggle T4.
    """
    if plan.num_completions != old_scores.num_completions:
        raise ValueError(
            f"num_completions mismatch: {plan.num_completions} vs {old_scores.num_completions}"
        )
    if plan.completion_ids.shape != old_scores.completion_ids.shape or not torch.equal(
        plan.completion_ids, old_scores.completion_ids
    ):
        raise ValueError("plan and old_scores have mismatched completion_ids.")
    if not torch.equal(plan.positions, old_scores.positions):
        raise ValueError("plan and old_scores have mismatched positions.")
    if not torch.equal(plan.targets, old_scores.targets):
        raise ValueError("plan and old_scores have mismatched targets.")
    if advantages.ndim != 1:
        raise ValueError(f"advantages must be 1D (B,), got shape {tuple(advantages.shape)}")
    if clip_eps < 0.0:
        raise ValueError(f"clip_eps must be >= 0, got {clip_eps}")
    if max_log_ratio is not None and max_log_ratio <= 0.0:
        raise ValueError(f"max_log_ratio must be > 0 when set, got {max_log_ratio}")
    if microbatch_size is not None and microbatch_size < 1:
        raise ValueError(f"microbatch_size must be >= 1, got {microbatch_size}")

    device = plan.masked_input_ids.device
    num_entries = int(plan.positions.numel())
    num_rows = int(plan.masked_input_ids.shape[0])
    total_completions = int(plan.num_completions)

    if valid_pos_mask is not None:
        if valid_pos_mask.shape != plan.positions.shape:
            raise ValueError(
                f"valid_pos_mask shape {tuple(valid_pos_mask.shape)} must match "
                f"positions shape {tuple(plan.positions.shape)}"
            )
        is_active = valid_pos_mask.to(device=device).bool()
    else:
        is_active = torch.ones(num_entries, dtype=torch.bool, device=device)

    active_indices = torch.nonzero(is_active, as_tuple=False).squeeze(-1)
    num_valid_positions = int(active_indices.numel())
    if num_valid_positions == 0 or num_rows == 0:
        return PolicyLossOutput(
            loss=torch.zeros((), dtype=torch.float32, device=device),
            per_position_ratio=torch.empty((0,), dtype=torch.float32, device=device),
            per_position_loss=torch.empty((0,), dtype=torch.float32, device=device),
            per_completion_loss=torch.empty((0,), dtype=torch.float32, device=device),
            valid_completion_ids=torch.empty((0,), dtype=torch.long, device=device),
            num_valid_completions=0,
            num_empty_completions=total_completions,
            num_valid_positions=0,
            has_valid_completions=False,
            skip_reason="empty_batch",
            mean_ratio=0.0,
            min_ratio=0.0,
            max_ratio=0.0,
            clip_fraction=0.0,
            active_clip_fraction=0.0,
        )

    active_comp_ids = plan.completion_ids[active_indices].to(device=device, dtype=torch.long)
    min_id = int(active_comp_ids.min().item())
    max_id = int(active_comp_ids.max().item())
    if min_id < 0 or max_id >= advantages.shape[0]:
        raise ValueError(
            f"completion_ids values must lie in [0, {advantages.shape[0] - 1}], "
            f"got range [{min_id}, {max_id}]"
        )

    unique_ids, inverse = torch.unique(active_comp_ids, sorted=True, return_inverse=True)
    num_valid_completions = int(unique_ids.numel())
    if num_valid_completions > total_completions:
        raise ValueError(
            f"Found {num_valid_completions} unique valid completions, exceeding "
            f"num_completions={total_completions}"
        )

    counts = torch.bincount(inverse, minlength=num_valid_completions).to(torch.float32)
    weights_active = 1.0 / (float(num_valid_completions) * counts[inverse])

    active_pos_in_compact = torch.full((num_entries,), -1, dtype=torch.long, device=device)
    active_pos_in_compact[active_indices] = torch.arange(num_valid_positions, device=device)

    advantages_det = advantages.detach().to(device=device, dtype=torch.float32)
    old_log_probs_det = old_scores.log_probs.detach().to(device=device, dtype=torch.float32)

    module = _as_module(model_or_forward_logits)
    chunk_size = num_rows if microbatch_size is None else int(microbatch_size)

    compact_chunks: List[torch.Tensor] = []
    ratio_chunks: List[torch.Tensor] = []
    loss_chunks: List[torch.Tensor] = []
    active_clip_chunks: List[torch.Tensor] = []

    for start in range(0, num_rows, chunk_size):
        end = min(num_rows, start + chunk_size)
        chunk_entry_mask = (plan.row_indices >= start) & (plan.row_indices < end) & is_active
        if not bool(chunk_entry_mask.any().item()):
            continue

        chunk_entry_idx = torch.nonzero(chunk_entry_mask, as_tuple=False).squeeze(-1)
        compact_idx = active_pos_in_compact[chunk_entry_idx]

        mb_input_ids = plan.masked_input_ids[start:end]
        mb_attention_mask = plan.attention_mask[start:end]
        logits = extract_logits(module(input_ids=mb_input_ids, attention_mask=mb_attention_mask))

        local_rows = plan.row_indices[chunk_entry_idx] - start
        local_positions = plan.positions[chunk_entry_idx]
        local_targets = plan.targets[chunk_entry_idx]

        sel_logits = logits[local_rows, local_positions, :].to(torch.float32)
        mb_log_probs = F.log_softmax(sel_logits, dim=-1).gather(
            -1, local_targets.unsqueeze(-1)
        ).squeeze(-1)

        mb_old_lp = old_log_probs_det[chunk_entry_idx]
        mb_log_ratio = mb_log_probs - mb_old_lp
        if max_log_ratio is not None:
            mb_log_ratio = torch.clamp(mb_log_ratio, min=-max_log_ratio, max=max_log_ratio)
        mb_ratio = torch.exp(mb_log_ratio)

        mb_adv = advantages_det[plan.completion_ids[chunk_entry_idx]]
        mb_unclipped = mb_ratio * mb_adv
        mb_clipped = torch.clamp(mb_ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
        mb_per_pos_loss = -torch.minimum(mb_unclipped, mb_clipped)

        mb_weights = weights_active[compact_idx]
        mb_loss = (mb_per_pos_loss * mb_weights).sum()

        if mb_loss.requires_grad:
            if scaler is not None:
                scaler.scale(mb_loss).backward()
            else:
                mb_loss.backward()

        compact_chunks.append(compact_idx.detach())
        ratio_chunks.append(mb_ratio.detach())
        loss_chunks.append(mb_per_pos_loss.detach())
        active_clip_chunks.append((mb_clipped < mb_unclipped).detach())

        del logits, sel_logits, mb_log_probs, mb_loss

    concat_compact = torch.cat(compact_chunks, dim=0)
    concat_ratio = torch.cat(ratio_chunks, dim=0)
    concat_loss = torch.cat(loss_chunks, dim=0)
    concat_active_clip = torch.cat(active_clip_chunks, dim=0)

    expected_order = torch.arange(num_valid_positions, device=device)
    if not torch.equal(concat_compact, expected_order):
        reorder = torch.argsort(concat_compact)
        concat_ratio = concat_ratio.index_select(0, reorder)
        concat_loss = concat_loss.index_select(0, reorder)
        concat_active_clip = concat_active_clip.index_select(0, reorder)

    sum_per_comp = torch.zeros(num_valid_completions, dtype=torch.float32, device=device)
    sum_per_comp = sum_per_comp.scatter_add(0, inverse, concat_loss)
    per_completion_loss = sum_per_comp / counts
    total_loss = per_completion_loss.mean()

    outside_bounds = (concat_ratio < 1.0 - clip_eps) | (concat_ratio > 1.0 + clip_eps)
    return PolicyLossOutput(
        loss=total_loss,
        per_position_ratio=concat_ratio,
        per_position_loss=concat_loss,
        per_completion_loss=per_completion_loss,
        valid_completion_ids=unique_ids,
        num_valid_completions=num_valid_completions,
        num_empty_completions=total_completions - num_valid_completions,
        num_valid_positions=num_valid_positions,
        has_valid_completions=True,
        skip_reason=None,
        mean_ratio=float(concat_ratio.mean().item()),
        min_ratio=float(concat_ratio.min().item()),
        max_ratio=float(concat_ratio.max().item()),
        clip_fraction=float(outside_bounds.float().mean().item()),
        active_clip_fraction=float(concat_active_clip.float().mean().item()),
    )
