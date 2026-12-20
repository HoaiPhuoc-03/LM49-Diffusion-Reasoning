"""Block-wise masked-diffusion sampling for LLaDA, one completion at a time.

Ported from the LLaDA/d1 sampler (d1 ``diffu_grpo_trainer.generate`` at faf85d6) with two changes:

1. Gumbel noise is computed in float64, as in the official LLaDA sampler. d1 casts logits to
   the model dtype first; with float16 on a T4, ``exp(logit)`` overflows to ``inf`` once a logit
   exceeds about 11.09, so several tokens tie at ``inf`` and ``argmax`` always takes the lowest ID.
2. Only the logits from the end of the prompt to the end of the current block are used. d1 also
   excludes later blocks, and the prompt may not contain the mask token, so greedy decoding is
   unchanged. Earlier blocks stay in the window because the sampler can pick the mask token
   itself; d1 refills such leftover positions in later blocks, and so does this port.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

from lm49.models.llada import forward_logits as llada_forward_logits

LogitsFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class Completion:
    """One sampled completion of a prompt.

    ``token_ids`` always has ``gen_length`` entries, including the end-of-turn and EOS
    filler tokens. ``content_mask`` is True from the start up to, not including, the first
    end token (``<|eot_id|>`` or ``<|endoftext|>``); unfilled mask tokens are False too.
    ``text`` decodes only the content tokens.
    """

    completion_id: int
    text: str
    token_ids: list[int]
    content_mask: list[bool]
    stats: dict[str, Any] = field(default_factory=dict)


def check_generation_config(gen_cfg: Mapping[str, Any]) -> tuple[int, int]:
    """Return (number of blocks, steps per block) or raise if the settings do not divide evenly."""
    gen_length, steps, block_length = gen_cfg["gen_length"], gen_cfg["steps"], gen_cfg["block_length"]
    if min(gen_length, steps, block_length) < 1:
        raise ValueError("gen_length, steps and block_length must be positive")
    if gen_length % block_length:
        raise ValueError(f"gen_length {gen_length} is not a multiple of block_length {block_length}")
    num_blocks = gen_length // block_length
    if steps % num_blocks:
        raise ValueError(f"steps {steps} is not a multiple of the number of blocks {num_blocks}")
    if gen_cfg["temperature"] < 0:
        raise ValueError("temperature must be >= 0")
    if gen_cfg["remasking"] not in ("low_confidence", "random"):
        raise ValueError(f"unsupported remasking {gen_cfg['remasking']!r}")
    return num_blocks, steps // num_blocks


def num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """Split the masked positions of each row evenly over ``steps`` (earlier steps get the remainder)."""
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    counts = base.expand(-1, steps).clone()
    counts[torch.arange(steps, device=mask_index.device).unsqueeze(0) < remainder] += 1
    return counts.to(torch.int64)


def add_gumbel_noise(logits: torch.Tensor, temperature: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """LLaDA's Gumbel-max trick in float64; ``argmax`` of the result samples a token."""
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand(logits.shape, dtype=torch.float64, device=logits.device, generator=generator)
    return logits.exp() / (-torch.log(noise)) ** temperature


# no_grad, not inference_mode: LLaDA caches rotary tables on first use, and an inference tensor
# in that cache breaks the later backward pass ("Inference tensors cannot be saved for backward").
@torch.no_grad()
def denoise(
    logits_fn: LogitsFn,
    prompt_ids: torch.Tensor,
    gen_cfg: Mapping[str, Any],
    mask_id: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Fill ``gen_length`` masked positions after ``prompt_ids`` (shape ``(B, P)``); returns ``(B, P + L)``."""
    num_blocks, steps_per_block = check_generation_config(gen_cfg)
    block_length, temperature = gen_cfg["block_length"], gen_cfg["temperature"]
    batch, prompt_len = prompt_ids.shape
    if bool((prompt_ids == mask_id).any()):
        raise ValueError("prompt_ids contain the mask token")
    x = torch.full((batch, prompt_len + gen_cfg["gen_length"]), mask_id, dtype=torch.long, device=prompt_ids.device)
    x[:, :prompt_len] = prompt_ids
    attention_mask = torch.ones_like(x)

    for block in range(num_blocks):
        start = prompt_len + block * block_length
        end = start + block_length
        counts = num_transfer_tokens(x[:, start:end] == mask_id, steps_per_block)
        for step in range(steps_per_block):
            window_masked = x[:, prompt_len:end] == mask_id
            logits = logits_fn(x, attention_mask)[:, prompt_len:end, :]
            x0 = torch.argmax(add_gumbel_noise(logits, temperature, generator), dim=-1)
            if gen_cfg["remasking"] == "low_confidence":
                probs = F.softmax(logits.float(), dim=-1)
                x0_p = torch.gather(probs, -1, x0.unsqueeze(-1)).squeeze(-1)
            else:
                x0_p = torch.rand(x0.shape, device=x0.device, generator=generator)
            confidence = torch.where(window_masked, x0_p, torch.full_like(x0_p, float("-inf")))
            transfer = torch.zeros_like(window_masked)
            for row in range(batch):
                k = int(counts[row, step])
                if k > 0:
                    transfer[row, torch.topk(confidence[row], k=k).indices] = True
            x[:, prompt_len:end] = torch.where(transfer, x0, x[:, prompt_len:end])
    return x


def content_mask(token_ids: Sequence[int], end_ids: Sequence[int], mask_id: int) -> tuple[list[bool], int | None]:
    """Mark content tokens; return the mask and the index of the first end token (None if absent)."""
    end_set = set(end_ids)
    end_index = next((i for i, token in enumerate(token_ids) if token in end_set), None)
    limit = len(token_ids) if end_index is None else end_index
    return [i < limit and token != mask_id for i, token in enumerate(token_ids)], end_index


def generate_group(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    group_size: int,
    gen_cfg: Mapping[str, Any],
    tokens: Mapping[str, Any],
    seed: int,
    logits_fn: LogitsFn | None = None,
) -> list[Completion]:
    """Sample ``group_size`` completions for one prompt, one at a time.

    Completion ``i`` uses its own generator seeded with ``seed * 1000 + i`` so any completion
    can be regenerated alone. Callers must pass a different ``seed`` for each prompt and step,
    derived from (base seed, step, sample_id): with one seed for every prompt, all prompts reuse
    the same noise sequence. A derived seed also lets a resumed run regenerate the same rollout.
    The model is switched to eval mode (no LoRA dropout) and back.
    ``logits_fn`` defaults to ``partial(llada.forward_logits, model)``.
    """
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids must not be empty")
    logits_fn = logits_fn or partial(llada_forward_logits, model)
    device = next(model.parameters()).device
    prompt = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    mask_id = tokens["mask_id"]
    end_ids = (tokens["eot_id"], tokens["eos_id"])
    was_training = model.training
    model.eval()
    completions = []
    try:
        for completion_id in range(group_size):
            generator = torch.Generator(device=device).manual_seed(seed * 1000 + completion_id)
            started = time.perf_counter()
            sequence = denoise(logits_fn, prompt, gen_cfg, mask_id, generator)
            seconds = time.perf_counter() - started
            token_ids = sequence[0, len(prompt_ids):].tolist()
            mask, end_index = content_mask(token_ids, end_ids, mask_id)
            content = [token for token, keep in zip(token_ids, mask) if keep]
            completions.append(
                Completion(
                    completion_id=completion_id,
                    text=tokenizer.decode(content, skip_special_tokens=True),
                    token_ids=token_ids,
                    content_mask=mask,
                    stats={
                        "seconds": round(seconds, 3),
                        "content_tokens": len(content),
                        "end_index": end_index,
                        "hit_length_budget": end_index is None,
                        "leftover_masks": sum(token == mask_id for token in token_ids),
                        "seed": seed * 1000 + completion_id,
                    },
                )
            )
    finally:
        model.train(was_training)
    return completions
