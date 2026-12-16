"""One-step mean-field token log-probability estimator (Adapted Diffu-GRPO)."""

from __future__ import annotations

from typing import List, Optional

import torch

from lm49.methods.base import (
    MaskedEvaluationBatch,
    RolloutBatch,
    TokenLogProbEstimator,
    compute_valid_completion_mask,
    empty_evaluation_batch,
    resolve_completion_ids,
)


class MeanFieldEstimator(TokenLogProbEstimator):
    """Evaluate all valid completion tokens in a single fully masked forward input.

    Masks all valid completion content tokens simultaneously in one input copy per
    valid completion while leaving prompt, padding, EOS, and special tokens unmasked.
    """

    def build_inputs(
        self,
        batch: RolloutBatch,
        generator: Optional[torch.Generator] = None,
    ) -> MaskedEvaluationBatch:
        """Create one input copy per valid completion with all content tokens masked."""
        del generator  # Mean-field is deterministic; kept for interface parity.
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
        row_indices: List[torch.Tensor] = []
        entry_completion_ids: List[torch.Tensor] = []
        positions: List[torch.Tensor] = []
        targets: List[torch.Tensor] = []

        for b in range(batch_size):
            valid_pos = torch.nonzero(valid_mask[b], as_tuple=False).squeeze(-1)
            length = valid_pos.numel()
            if length == 0:
                continue

            row_idx = len(masked_rows)
            seq = batch.input_ids[b].clone()
            seq[valid_pos] = self.mask_token_id
            masked_rows.append(seq)
            attn_rows.append(batch.attention_mask[b])

            row_indices.append(torch.full((length,), row_idx, dtype=torch.long, device=device))
            entry_completion_ids.append(completion_ids_per_item[b].expand(length))
            positions.append(valid_pos)
            targets.append(batch.input_ids[b, valid_pos])

        if not masked_rows:
            return empty_evaluation_batch(batch, valid_token_counts)

        return MaskedEvaluationBatch(
            masked_input_ids=torch.stack(masked_rows, dim=0),
            attention_mask=torch.stack(attn_rows, dim=0),
            row_indices=torch.cat(row_indices, dim=0),
            completion_ids=torch.cat(entry_completion_ids, dim=0),
            positions=torch.cat(positions, dim=0),
            targets=torch.cat(targets, dim=0),
            num_completions=batch_size,
            valid_completion_mask=valid_completion_mask,
            num_empty_completions=int((~valid_completion_mask).sum().item()),
            valid_token_counts=valid_token_counts,
        )
