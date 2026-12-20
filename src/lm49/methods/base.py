"""Shared interfaces and masking utilities for token log-prob estimators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class RolloutBatch:
    """Batch of prompt-completion rollouts to be scored by an estimator.

    Attributes:
        input_ids: Token IDs of shape ``(B, S)`` with dtype ``torch.long``.
        attention_mask: Mask of shape ``(B, S)`` where True/1 marks non-padding tokens.
        prompt_lengths: Optional prompt token lengths of shape ``(B,)``.
        prompt_mask: Optional mask of shape ``(B, S)`` marking prompt tokens.
        completion_mask: Optional mask of shape ``(B, S)`` marking completion content.
        completion_ids: Optional completion IDs of shape ``(B,)`` (defaults to ``0..B-1``).
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_lengths: Optional[torch.Tensor] = None
    prompt_mask: Optional[torch.Tensor] = None
    completion_mask: Optional[torch.Tensor] = None
    completion_ids: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class MaskedEvaluationBatch:
    """Prepared masked inputs and metadata mapping logits to scored token targets.

    Attributes:
        masked_input_ids: Masked sequences of shape ``(M, S)``.
        attention_mask: Attention mask of shape ``(M, S)``.
        row_indices: Row index in ``masked_input_ids`` for each scored entry, shape ``(N,)``.
        completion_ids: Completion ID for each scored entry, shape ``(N,)``.
        positions: Absolute sequence position (``0..S-1``) for each scored entry, shape ``(N,)``.
        targets: Original unmasked target token ID for each scored entry, shape ``(N,)``.
        num_completions: Total number of completions ``B`` in the source rollout batch.
        valid_completion_mask: Boolean mask of shape ``(B,)`` indicating completions with ``L_b > 0``.
        num_empty_completions: Count of completions with zero valid content tokens.
        valid_token_counts: Count ``L_b`` of valid content tokens per completion, shape ``(B,)``.
    """

    masked_input_ids: torch.Tensor
    attention_mask: torch.Tensor
    row_indices: torch.Tensor
    completion_ids: torch.Tensor
    positions: torch.Tensor
    targets: torch.Tensor
    num_completions: int
    valid_completion_mask: torch.Tensor
    num_empty_completions: int
    valid_token_counts: torch.Tensor


@dataclass(frozen=True)
class TokenScoreResult:
    """Log-probabilities and alignment metadata returned by a token estimator."""

    completion_ids: torch.Tensor
    positions: torch.Tensor
    targets: torch.Tensor
    log_probs: torch.Tensor
    num_completions: int
    valid_completion_mask: torch.Tensor
    num_empty_completions: int
    eval_batch: MaskedEvaluationBatch


def resolve_completion_ids(batch: RolloutBatch) -> torch.Tensor:
    """Return validated completion IDs of shape ``(B,)``."""
    batch_size = batch.input_ids.shape[0]
    if batch.completion_ids is None:
        return torch.arange(batch_size, dtype=torch.long, device=batch.input_ids.device)
    if batch.completion_ids.ndim != 1 or batch.completion_ids.shape[0] != batch_size:
        raise ValueError(
            f"completion_ids must have shape ({batch_size},), got {tuple(batch.completion_ids.shape)}"
        )
    return batch.completion_ids.to(dtype=torch.long, device=batch.input_ids.device)


def compute_valid_completion_mask(
    batch: RolloutBatch,
    mask_token_id: int,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    special_token_ids: Optional[Iterable[int]] = None,
) -> torch.Tensor:
    """Compute a boolean mask of valid scorable completion content tokens.

    Excludes prompt tokens, padding, ``mask_token_id``, ``eos_token_id``,
    ``pad_token_id``, and any additional ``special_token_ids``.
    """
    if batch.input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 2D (B, S), got shape {tuple(batch.input_ids.shape)}")
    if batch.attention_mask.shape != batch.input_ids.shape:
        raise ValueError(
            f"attention_mask shape {tuple(batch.attention_mask.shape)} must match "
            f"input_ids shape {tuple(batch.input_ids.shape)}"
        )
    if (
        batch.prompt_lengths is None
        and batch.prompt_mask is None
        and batch.completion_mask is None
    ):
        raise ValueError(
            "At least one of prompt_lengths, prompt_mask, or completion_mask must be provided."
        )

    batch_size, seq_len = batch.input_ids.shape
    device = batch.input_ids.device
    valid = batch.attention_mask.to(device=device).bool().clone()

    if batch.prompt_mask is not None:
        if batch.prompt_mask.shape != batch.input_ids.shape:
            raise ValueError(
                f"prompt_mask shape {tuple(batch.prompt_mask.shape)} must match "
                f"input_ids shape {tuple(batch.input_ids.shape)}"
            )
        valid &= ~batch.prompt_mask.to(device=device).bool()

    if batch.prompt_lengths is not None:
        if batch.prompt_lengths.ndim != 1 or batch.prompt_lengths.shape[0] != batch_size:
            raise ValueError(
                f"prompt_lengths must have shape ({batch_size},), got "
                f"{tuple(batch.prompt_lengths.shape)}"
            )
        pos_idx = torch.arange(seq_len, device=device).unsqueeze(0)
        valid &= pos_idx >= batch.prompt_lengths.to(device=device, dtype=torch.long).unsqueeze(1)

    if batch.completion_mask is not None:
        if batch.completion_mask.shape != batch.input_ids.shape:
            raise ValueError(
                f"completion_mask shape {tuple(batch.completion_mask.shape)} must match "
                f"input_ids shape {tuple(batch.input_ids.shape)}"
            )
        valid &= batch.completion_mask.to(device=device).bool()

    excluded_ids = {int(mask_token_id)}
    if eos_token_id is not None:
        excluded_ids.add(int(eos_token_id))
    if pad_token_id is not None:
        excluded_ids.add(int(pad_token_id))
    if special_token_ids is not None:
        excluded_ids.update(int(tok_id) for tok_id in special_token_ids)

    if excluded_ids:
        excluded_tensor = torch.tensor(sorted(excluded_ids), dtype=batch.input_ids.dtype, device=device)
        valid &= ~torch.isin(batch.input_ids, excluded_tensor)

    return valid


def extract_logits(model_output: Any) -> torch.Tensor:
    """Extract logits tensor ``(B, S, V)`` from common model output types."""
    if isinstance(model_output, torch.Tensor):
        logits = model_output
    elif hasattr(model_output, "logits"):
        logits = model_output.logits
    elif isinstance(model_output, (tuple, list)) and model_output and isinstance(model_output[0], torch.Tensor):
        logits = model_output[0]
    else:
        raise TypeError(f"Unsupported model output type for logits extraction: {type(model_output)!r}")

    if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
        raise TypeError(f"Extracted logits must be a 3D tensor (B, S, V), got {type(logits)!r}")
    return logits


def empty_evaluation_batch(
    batch: RolloutBatch,
    valid_token_counts: torch.Tensor,
) -> MaskedEvaluationBatch:
    """Create an empty ``MaskedEvaluationBatch`` preserving device and dtypes."""
    batch_size, seq_len = batch.input_ids.shape
    device = batch.input_ids.device
    valid_completion_mask = valid_token_counts > 0
    return MaskedEvaluationBatch(
        masked_input_ids=torch.empty((0, seq_len), dtype=batch.input_ids.dtype, device=device),
        attention_mask=torch.empty((0, seq_len), dtype=batch.attention_mask.dtype, device=device),
        row_indices=torch.empty((0,), dtype=torch.long, device=device),
        completion_ids=torch.empty((0,), dtype=torch.long, device=device),
        positions=torch.empty((0,), dtype=torch.long, device=device),
        targets=torch.empty((0,), dtype=batch.input_ids.dtype, device=device),
        num_completions=batch_size,
        valid_completion_mask=valid_completion_mask,
        num_empty_completions=int((~valid_completion_mask).sum().item()),
        valid_token_counts=valid_token_counts,
    )


class TokenLogProbEstimator(ABC):
    """Base interface for masked-diffusion token log-probability estimators."""

    def __init__(
        self,
        mask_token_id: int,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        special_token_ids: Optional[Iterable[int]] = None,
        microbatch_size: Optional[int] = None,
    ) -> None:
        if microbatch_size is not None and microbatch_size < 1:
            raise ValueError(f"microbatch_size must be >= 1, got {microbatch_size}")
        self.mask_token_id = int(mask_token_id)
        self.eos_token_id = None if eos_token_id is None else int(eos_token_id)
        self.pad_token_id = None if pad_token_id is None else int(pad_token_id)
        self.special_token_ids = (
            tuple(int(tok_id) for tok_id in special_token_ids)
            if special_token_ids is not None
            else ()
        )
        self.microbatch_size = microbatch_size

    @abstractmethod
    def build_inputs(
        self,
        batch: RolloutBatch,
        generator: Optional[torch.Generator] = None,
    ) -> MaskedEvaluationBatch:
        """Construct masked model inputs and alignment metadata from a rollout batch."""

    def score_prepared(
        self,
        model: nn.Module,
        eval_batch: MaskedEvaluationBatch,
        microbatch_size: Optional[int] = None,
    ) -> TokenScoreResult:
        """Evaluate ``model`` on a prepared ``MaskedEvaluationBatch`` and extract target log-probs."""
        num_entries = eval_batch.positions.numel()
        num_rows = eval_batch.masked_input_ids.shape[0]
        device = eval_batch.masked_input_ids.device

        if num_entries == 0 or num_rows == 0:
            return TokenScoreResult(
                completion_ids=eval_batch.completion_ids,
                positions=eval_batch.positions,
                targets=eval_batch.targets,
                log_probs=torch.empty((0,), dtype=torch.float32, device=device),
                num_completions=eval_batch.num_completions,
                valid_completion_mask=eval_batch.valid_completion_mask,
                num_empty_completions=eval_batch.num_empty_completions,
                eval_batch=eval_batch,
            )

        chunk_size = microbatch_size if microbatch_size is not None else self.microbatch_size
        if chunk_size is None:
            chunk_size = num_rows
        if chunk_size < 1:
            raise ValueError(f"microbatch_size must be >= 1, got {chunk_size}")

        log_prob_chunks: List[torch.Tensor] = []
        entry_index_chunks: List[torch.Tensor] = []

        for start in range(0, num_rows, chunk_size):
            end = min(num_rows, start + chunk_size)
            entry_mask = (eval_batch.row_indices >= start) & (eval_batch.row_indices < end)
            if not bool(entry_mask.any().item()):
                continue

            mb_input_ids = eval_batch.masked_input_ids[start:end]
            mb_attention_mask = eval_batch.attention_mask[start:end]
            logits = extract_logits(model(input_ids=mb_input_ids, attention_mask=mb_attention_mask))

            entry_indices = torch.nonzero(entry_mask, as_tuple=False).squeeze(-1)
            local_rows = eval_batch.row_indices[entry_indices] - start
            local_positions = eval_batch.positions[entry_indices]
            local_targets = eval_batch.targets[entry_indices]

            selected_logits = logits[local_rows, local_positions, :].to(torch.float32)
            log_softmax_probs = F.log_softmax(selected_logits, dim=-1)
            gathered_log_probs = log_softmax_probs.gather(-1, local_targets.unsqueeze(-1)).squeeze(-1)

            log_prob_chunks.append(gathered_log_probs)
            entry_index_chunks.append(entry_indices)

        concat_log_probs = torch.cat(log_prob_chunks, dim=0)
        concat_indices = torch.cat(entry_index_chunks, dim=0)
        expected_order = torch.arange(num_entries, device=concat_indices.device)
        if not torch.equal(concat_indices, expected_order):
            reorder = torch.argsort(concat_indices)
            concat_log_probs = concat_log_probs.index_select(0, reorder)

        return TokenScoreResult(
            completion_ids=eval_batch.completion_ids,
            positions=eval_batch.positions,
            targets=eval_batch.targets,
            log_probs=concat_log_probs,
            num_completions=eval_batch.num_completions,
            valid_completion_mask=eval_batch.valid_completion_mask,
            num_empty_completions=eval_batch.num_empty_completions,
            eval_batch=eval_batch,
        )

    def score(
        self,
        model: nn.Module,
        batch: RolloutBatch,
        generator: Optional[torch.Generator] = None,
        microbatch_size: Optional[int] = None,
    ) -> TokenScoreResult:
        """Build masked inputs for ``batch`` and evaluate target log-probabilities."""
        eval_batch = self.build_inputs(batch, generator=generator)
        return self.score_prepared(model, eval_batch, microbatch_size=microbatch_size)
