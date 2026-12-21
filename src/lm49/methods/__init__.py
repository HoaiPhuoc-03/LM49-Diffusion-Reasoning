"""Training objectives and token log-probability estimators."""

from __future__ import annotations

from typing import Any

from lm49.methods.base import (
    MaskedEvaluationBatch,
    RolloutBatch,
    TokenLogProbEstimator,
    TokenScoreResult,
    compute_valid_completion_mask,
    extract_logits,
)
from lm49.methods.mean_field import MeanFieldEstimator
from lm49.methods.policy_loss import (
    PolicyLossOutput,
    compute_clipped_policy_loss,
    compute_policy_loss_from_scores,
)
from lm49.methods.sampled_pkl import SampledPKLEstimator
from lm49.methods.scoring import (
    MicrobatchProfile,
    accumulate_policy_loss_microbatched,
    build_plan,
    measure_microbatch_profile,
    score_plan,
    summarize_token_scores,
)

# Alias matching docs/phase_2/07_IMPLEMENTATION_SPEC.md integration contract.
compute_policy_loss = compute_clipped_policy_loss


def build_estimator(name: str, **kwargs: Any) -> TokenLogProbEstimator:
    """Construct a token log-prob estimator by config name (``sampled_pkl`` or ``mean_field``)."""
    normalized = name.strip().lower()
    if normalized == "sampled_pkl":
        return SampledPKLEstimator(**kwargs)
    if normalized == "mean_field":
        kwargs.pop("num_positions", None)
        return MeanFieldEstimator(**kwargs)
    raise ValueError(
        f"Unknown estimator {name!r}; expected 'sampled_pkl' or 'mean_field'."
    )


__all__ = [
    "MaskedEvaluationBatch",
    "MeanFieldEstimator",
    "MicrobatchProfile",
    "PolicyLossOutput",
    "RolloutBatch",
    "SampledPKLEstimator",
    "TokenLogProbEstimator",
    "TokenScoreResult",
    "accumulate_policy_loss_microbatched",
    "build_estimator",
    "build_plan",
    "compute_clipped_policy_loss",
    "compute_policy_loss",
    "compute_policy_loss_from_scores",
    "compute_valid_completion_mask",
    "extract_logits",
    "measure_microbatch_profile",
    "score_plan",
    "summarize_token_scores",
]
