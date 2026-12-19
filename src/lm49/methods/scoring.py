"""Functional scoring interface and microbatch profiling for shared trainer integration."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Union

import torch
import torch.nn as nn

from lm49.methods.base import (
    MaskedEvaluationBatch,
    RolloutBatch,
    TokenLogProbEstimator,
    TokenScoreResult,
)
from lm49.methods.mean_field import MeanFieldEstimator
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
