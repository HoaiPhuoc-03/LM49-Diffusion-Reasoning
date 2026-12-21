"""Clipped policy loss with completion-level then batch-level averaging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from lm49.methods.base import TokenScoreResult


@dataclass(frozen=True)
class PolicyLossOutput:
    """Loss tensor, per-position/completion breakdowns, and clipping diagnostics."""

    loss: torch.Tensor
    per_position_ratio: torch.Tensor
    per_position_loss: torch.Tensor
    per_completion_loss: torch.Tensor
    valid_completion_ids: torch.Tensor
    num_valid_completions: int
    num_empty_completions: int
    num_valid_positions: int
    has_valid_completions: bool
    skip_reason: Optional[str]
    mean_ratio: float
    min_ratio: float
    max_ratio: float
    clip_fraction: float
    active_clip_fraction: float


def compute_clipped_policy_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    completion_ids: torch.Tensor,
    clip_eps: float = 0.2,
    valid_pos_mask: Optional[torch.Tensor] = None,
    num_completions: Optional[int] = None,
    max_log_ratio: Optional[float] = 20.0,
) -> PolicyLossOutput:
    """Compute PPO/GRPO-style clipped policy loss averaged per completion, then across completions.

    Args:
        log_probs: Current policy token log-probs of shape ``(N,)``.
        old_log_probs: Rollout-snapshot policy token log-probs of shape ``(N,)``.
        advantages: Per-completion advantages of shape ``(B,)``.
        completion_ids: Completion index in ``0..B-1`` for each scored token, shape ``(N,)``.
        clip_eps: Symmetric clipping threshold ``epsilon >= 0``.
        valid_pos_mask: Optional boolean mask of shape ``(N,)`` selecting valid positions.
        num_completions: Optional total completion count ``B`` (defaults to ``advantages.shape[0]``).
        max_log_ratio: Optional clamp magnitude on ``log_probs - old_log_probs`` before ``exp``.
    """
    if log_probs.ndim != 1:
        raise ValueError(f"log_probs must be 1D, got shape {tuple(log_probs.shape)}")
    if old_log_probs.shape != log_probs.shape:
        raise ValueError(
            f"old_log_probs shape {tuple(old_log_probs.shape)} must match "
            f"log_probs shape {tuple(log_probs.shape)}"
        )
    if completion_ids.shape != log_probs.shape:
        raise ValueError(
            f"completion_ids shape {tuple(completion_ids.shape)} must match "
            f"log_probs shape {tuple(log_probs.shape)}"
        )
    if advantages.ndim != 1:
        raise ValueError(f"advantages must be 1D (B,), got shape {tuple(advantages.shape)}")
    if clip_eps < 0.0:
        raise ValueError(f"clip_eps must be >= 0, got {clip_eps}")
    if max_log_ratio is not None and max_log_ratio <= 0.0:
        raise ValueError(f"max_log_ratio must be > 0 when set, got {max_log_ratio}")

    total_completions = int(advantages.shape[0]) if num_completions is None else int(num_completions)
    if total_completions < 0:
        raise ValueError(f"num_completions must be >= 0, got {total_completions}")

    device = log_probs.device
    if valid_pos_mask is not None:
        if valid_pos_mask.shape != log_probs.shape:
            raise ValueError(
                f"valid_pos_mask shape {tuple(valid_pos_mask.shape)} must match "
                f"log_probs shape {tuple(log_probs.shape)}"
            )
        mask = valid_pos_mask.to(device=device).bool()
        active_log_probs = log_probs[mask]
        active_old_log_probs = old_log_probs[mask]
        active_completion_ids = completion_ids[mask].to(device=device, dtype=torch.long)
    else:
        active_log_probs = log_probs
        active_old_log_probs = old_log_probs
        active_completion_ids = completion_ids.to(device=device, dtype=torch.long)

    num_valid_positions = int(active_log_probs.numel())
    if num_valid_positions == 0:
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

    min_id = int(active_completion_ids.min().item())
    max_id = int(active_completion_ids.max().item())
    if min_id < 0 or max_id >= advantages.shape[0]:
        raise ValueError(
            f"completion_ids values must lie in [0, {advantages.shape[0] - 1}], "
            f"got range [{min_id}, {max_id}]"
        )

    log_ratio = active_log_probs.to(torch.float32) - active_old_log_probs.detach().to(torch.float32)
    if max_log_ratio is not None:
        log_ratio = torch.clamp(log_ratio, min=-max_log_ratio, max=max_log_ratio)
    ratio = torch.exp(log_ratio)

    adv = advantages.detach().to(device=device, dtype=torch.float32)[active_completion_ids]
    unclipped = ratio * adv
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    clipped = clipped_ratio * adv
    per_pos_loss = -torch.minimum(unclipped, clipped)

    unique_ids, inverse = torch.unique(active_completion_ids, sorted=True, return_inverse=True)
    num_valid_completions = int(unique_ids.numel())
    if num_valid_completions > total_completions:
        raise ValueError(
            f"Found {num_valid_completions} unique valid completions, exceeding "
            f"num_completions={total_completions}"
        )

    sum_per_comp = torch.zeros(num_valid_completions, dtype=per_pos_loss.dtype, device=device)
    sum_per_comp = sum_per_comp.scatter_add(0, inverse, per_pos_loss)
    counts = torch.bincount(inverse, minlength=num_valid_completions).to(per_pos_loss.dtype)
    per_completion_loss = sum_per_comp / counts
    loss = per_completion_loss.mean()

    with torch.no_grad():
        outside_bounds = (ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)
        actively_clipped = clipped < unclipped
        mean_ratio = float(ratio.mean().item())
        min_ratio = float(ratio.min().item())
        max_ratio = float(ratio.max().item())
        clip_fraction = float(outside_bounds.float().mean().item())
        active_clip_fraction = float(actively_clipped.float().mean().item())

    return PolicyLossOutput(
        loss=loss,
        per_position_ratio=ratio,
        per_position_loss=per_pos_loss,
        per_completion_loss=per_completion_loss,
        valid_completion_ids=unique_ids,
        num_valid_completions=num_valid_completions,
        num_empty_completions=total_completions - num_valid_completions,
        num_valid_positions=num_valid_positions,
        has_valid_completions=True,
        skip_reason=None,
        mean_ratio=mean_ratio,
        min_ratio=min_ratio,
        max_ratio=max_ratio,
        clip_fraction=clip_fraction,
        active_clip_fraction=active_clip_fraction,
    )


def compute_policy_loss_from_scores(
    current_scores: TokenScoreResult,
    old_scores: TokenScoreResult,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    valid_pos_mask: Optional[torch.Tensor] = None,
    max_log_ratio: Optional[float] = 20.0,
) -> PolicyLossOutput:
    """Compute clipped policy loss after verifying rollout-score alignment."""
    if current_scores.num_completions != old_scores.num_completions:
        raise ValueError(
            f"num_completions mismatch: {current_scores.num_completions} vs "
            f"{old_scores.num_completions}"
        )
    if current_scores.completion_ids.shape != old_scores.completion_ids.shape or not torch.equal(
        current_scores.completion_ids, old_scores.completion_ids
    ):
        raise ValueError("current_scores and old_scores have mismatched completion_ids.")
    if not torch.equal(current_scores.positions, old_scores.positions):
        raise ValueError("current_scores and old_scores have mismatched positions.")
    if not torch.equal(current_scores.targets, old_scores.targets):
        raise ValueError("current_scores and old_scores have mismatched targets.")

    return compute_clipped_policy_loss(
        log_probs=current_scores.log_probs,
        old_log_probs=old_scores.log_probs,
        advantages=advantages,
        completion_ids=current_scores.completion_ids,
        clip_eps=clip_eps,
        valid_pos_mask=valid_pos_mask,
        num_completions=current_scores.num_completions,
        max_log_ratio=max_log_ratio,
    )
