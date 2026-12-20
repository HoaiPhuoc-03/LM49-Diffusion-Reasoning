"""Sampled-position Pseudo-Likelihood (Sampled PKL) token log-prob estimator."""

from __future__ import annotations

from typing import Iterable, List, Optional

import torch

from lm49.methods.base import (
    MaskedEvaluationBatch,
    RolloutBatch,
    TokenLogProbEstimator,
    compute_valid_completion_mask,
    empty_evaluation_batch,
    resolve_completion_ids,
)


class SampledPKLEstimator(TokenLogProbEstimator):
    """Estimate single-token conditionals by masking one sampled position per copy.

    For each completion with ``L`` valid content tokens, uniformly samples
    ``min(num_positions, L)`` distinct positions without replacement and creates one
    input copy per sampled position where only that single token is replaced with
    ``mask_token_id``.
    """

    def __init__(
        self,
        mask_token_id: int,
        num_positions: int,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        special_token_ids: Optional[Iterable[int]] = None,
        microbatch_size: Optional[int] = None,
    ) -> None:
        super().__init__(
            mask_token_id=mask_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            special_token_ids=special_token_ids,
            microbatch_size=microbatch_size,
        )
        if num_positions < 1:
            raise ValueError(f"num_positions must be >= 1, got {num_positions}")
        self.num_positions = int(num_positions)

    def build_inputs(
        self,
        batch: RolloutBatch,
        generator: Optional[torch.Generator] = None,
    ) -> MaskedEvaluationBatch:
        """Create one single-token-masked copy per uniformly sampled valid position."""
        valid_mask = compute_valid_completion_mask(
            batch=batch,
            mask_token_id=self.mask_token_id,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            special_token_ids=self.special_token_ids,
        )
        completion_ids_per_item = resolve_completion_ids(batch)
        valid_token_counts = valid_mask.sum(dim=1, dtype=torch.long)
        valid_completion_mask = valid_token_counts > 0

        batch_size = batch.input_ids.shape[0]
        device = batch.input_ids.device

        masked_rows: List[torch.Tensor] = []
        attn_rows: List[torch.Tensor] = []
        row_indices: List[int] = []
        entry_completion_ids: List[torch.Tensor] = []
        positions: List[torch.Tensor] = []
        targets: List[torch.Tensor] = []

        gen_device = generator.device if generator is not None else torch.device("cpu")

        for b in range(batch_size):
            valid_pos = torch.nonzero(valid_mask[b], as_tuple=False).squeeze(-1)
            length = valid_pos.numel()
            if length == 0:
                continue

            m = min(self.num_positions, length)
            if m == length:
                sampled_pos = valid_pos
            else:
                perm = torch.randperm(length, generator=generator, device=gen_device)[:m]
                sampled_pos = torch.sort(valid_pos.index_select(0, perm.to(device=device))).values

            comp_id = completion_ids_per_item[b]
            for pos in sampled_pos:
                row_idx = len(masked_rows)
                seq = batch.input_ids[b].clone()
                seq[pos] = self.mask_token_id
                masked_rows.append(seq)
                attn_rows.append(batch.attention_mask[b])
                row_indices.append(row_idx)
                entry_completion_ids.append(comp_id)
                positions.append(pos)
                targets.append(batch.input_ids[b, pos])

        if not masked_rows:
            return empty_evaluation_batch(batch, valid_token_counts)

        return MaskedEvaluationBatch(
            masked_input_ids=torch.stack(masked_rows, dim=0),
            attention_mask=torch.stack(attn_rows, dim=0),
            row_indices=torch.tensor(row_indices, dtype=torch.long, device=device),
            completion_ids=torch.stack(entry_completion_ids, dim=0),
            positions=torch.stack(positions, dim=0),
            targets=torch.stack(targets, dim=0),
            num_completions=batch_size,
            valid_completion_mask=valid_completion_mask,
            num_empty_completions=int((~valid_completion_mask).sum().item()),
            valid_token_counts=valid_token_counts,
        )
