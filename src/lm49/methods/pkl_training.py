"""Sampled PKL training, LoRA adapter persistence, and reload verification."""

from __future__ import annotations

import hashlib
import json
import math
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from lm49.evaluation.evaluate_math import evaluate_records
from lm49.methods.base import RolloutBatch
from lm49.methods.gsm8k_data import (
    DEFAULT_PREPARED_DIR,
    GSM8KExample,
    format_gsm8k_prompt,
    load_gsm8k_manifest,
    load_gsm8k_split,
    verify_train_dev_disjoint,
)
from lm49.methods.policy_loss import compute_policy_loss_from_scores
from lm49.methods.scoring import build_plan, score_plan
from lm49.training.rewards import math_reward


def group_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute group-normalized GRPO advantage; uniform groups receive zero."""
    rewards_f = rewards.to(torch.float32)
    if rewards_f.numel() <= 1:
        return torch.zeros_like(rewards_f)
    mean = rewards_f.mean()
    std = rewards_f.std(unbiased=True)
    if float(std.item()) < eps:
        return torch.zeros_like(rewards_f)
    return (rewards_f - mean) / (std + eps)


class ByteTokenizer:
    """Deterministic UTF-8 byte tokenizer for self-contained CPU verification."""

    PAD_ID = 256
    EOS_ID = 257
    BOS_ID = 258
    MASK_ID = 259
    VOCAB_SIZE = 260

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        max_len: Optional[int] = None,
    ) -> List[int]:
        ids = list(text.encode("utf-8"))
        if max_len is not None:
            reserve = int(add_bos) + int(add_eos)
            keep = max(0, max_len - reserve)
            ids = ids[:keep]
        if add_bos:
            ids = [self.BOS_ID] + ids
        if add_eos:
            ids = ids + [self.EOS_ID]
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special: bool = True) -> str:
        raw = bytearray()
        for tid in token_ids:
            val = int(tid)
            if 0 <= val <= 255:
                raw.append(val)
            elif not skip_special and val == self.EOS_ID:
                break
        return raw.decode("utf-8", errors="ignore")


class LoRALinear(nn.Module):
    """Frozen linear projection augmented with a trainable low-rank LoRA adapter."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")
        self.base = nn.Linear(in_features, out_features, bias=bias)
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.lora_a = nn.Parameter(torch.empty(self.rank, in_features))
        self.lora_b = nn.Parameter(torch.zeros(out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return base_out + lora_out


class _LoRASelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, lora_rank: int, lora_alpha: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = LoRALinear(d_model, d_model, rank=lora_rank, alpha=lora_alpha)
        self.k_proj = LoRALinear(d_model, d_model, rank=lora_rank, alpha=lora_alpha)
        self.v_proj = LoRALinear(d_model, d_model, rank=lora_rank, alpha=lora_alpha)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        for param in self.out_proj.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Mask padding keys strictly so padding never leaks into non-padding tokens.
        key_valid = attention_mask.bool().unsqueeze(1).unsqueeze(2)  # (B, 1, 1, S)
        # Ensure completely padded rows remain finite by keeping position 0 unmasked inside softmax,
        # then zeroing the padded query outputs immediately after.
        all_pad_rows = ~attention_mask.bool().any(dim=1)
        if bool(all_pad_rows.any().item()):
            key_valid = key_valid.clone()
            key_valid[all_pad_rows, :, :, 0] = True
        scores = scores.masked_fill(~key_valid, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = torch.matmul(weights, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        out = self.out_proj(out)
        return out * attention_mask.to(dtype=out.dtype).unsqueeze(-1)


class _LoRATransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, lora_rank: int, lora_alpha: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = _LoRASelfAttention(d_model, n_heads, lora_rank, lora_alpha)
        self.ln2 = nn.LayerNorm(d_model)
        self.up_proj = LoRALinear(d_model, 2 * d_model, rank=lora_rank, alpha=lora_alpha)
        self.down_proj = nn.Linear(2 * d_model, d_model, bias=False)
        for p in list(self.ln1.parameters()) + list(self.ln2.parameters()) + list(self.down_proj.parameters()):
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attention_mask)
        mlp_out = self.down_proj(F.gelu(self.up_proj(self.ln2(x))))
        x = x + mlp_out * attention_mask.to(dtype=mlp_out.dtype).unsqueeze(-1)
        return x


class TinyLoRAMaskedDiffusionLM(nn.Module):
    """2-layer bidirectional Transformer with frozen base and LoRA on q/k/v/up projections."""

    def __init__(
        self,
        vocab_size: int = ByteTokenizer.VOCAB_SIZE,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        max_len: int = 512,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        mask_token_id: int = ByteTokenizer.MASK_ID,
    ) -> None:
        super().__init__()
        self.config = {
            "vocab_size": int(vocab_size),
            "d_model": int(d_model),
            "n_heads": int(n_heads),
            "n_layers": int(n_layers),
            "max_len": int(max_len),
            "lora_rank": int(lora_rank),
            "lora_alpha": float(lora_alpha),
            "mask_token_id": int(mask_token_id),
            "target_modules": ["q_proj", "k_proj", "v_proj", "up_proj"],
        }
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.mask_token_id = int(mask_token_id)

        self.token_emb = nn.Embedding(self.vocab_size, d_model)
        self.pos_emb = nn.Embedding(self.max_len, d_model)
        self.blocks = nn.ModuleList(
            [_LoRATransformerBlock(d_model, n_heads, lora_rank, lora_alpha) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, self.vocab_size, bias=False)

        for p in (
            list(self.token_emb.parameters())
            + list(self.pos_emb.parameters())
            + list(self.ln_f.parameters())
            + list(self.lm_head.parameters())
        ):
            p.requires_grad_(False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len={self.max_len}")
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_len), dtype=torch.bool, device=input_ids.device)
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        h = self.token_emb(input_ids) + self.pos_emb(pos_ids)
        for block in self.blocks:
            h = block(h, attention_mask)
        return self.lm_head(self.ln_f(h))

    @torch.no_grad()
    def generate_completion(
        self,
        prompt_ids: Sequence[int],
        *,
        gen_len: int = 24,
        num_steps: int = 4,
        temperature: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> List[int]:
        """Generate a fixed-length completion via iterative masked-diffusion denoising."""
        device = self.token_emb.weight.device
        prompt_list = list(prompt_ids)
        if len(prompt_list) + gen_len > self.max_len:
            prompt_list = prompt_list[-(self.max_len - gen_len) :]
        prompt_len = len(prompt_list)

        prompt_t = torch.tensor([prompt_list], dtype=torch.long, device=device)
        y = torch.full((1, gen_len), self.mask_token_id, dtype=torch.long, device=device)
        attn_mask = torch.ones((1, prompt_len + gen_len), dtype=torch.bool, device=device)

        gen_device = generator.device if generator is not None else torch.device("cpu")
        order = torch.randperm(gen_len, generator=generator, device=gen_device).tolist()
        chunk_size = max(1, math.ceil(gen_len / max(1, num_steps)))

        for step_idx in range(max(1, num_steps)):
            start = step_idx * chunk_size
            end = min(gen_len, (step_idx + 1) * chunk_size)
            if start >= end:
                break
            seq = torch.cat([prompt_t, y], dim=1)
            logits = self.forward(seq, attention_mask=attn_mask)[0, prompt_len : prompt_len + gen_len, :]
            # Sample strictly from non-mask tokens (allow bytes + EOS for clean stopping).
            vocab_limit = min(self.mask_token_id, self.vocab_size)
            scaled = logits[:, :vocab_limit] / max(temperature, 1e-5)
            probs = F.softmax(scaled, dim=-1)
            for pos in order[start:end]:
                sampled = torch.multinomial(probs[pos], num_samples=1, generator=generator)
                y[0, pos] = sampled.to(device=device)

        return y[0].tolist()


def get_lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    return [p for name, p in model.named_parameters() if ("lora_a" in name or "lora_b" in name)]


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
        if ("lora_a" in name or "lora_b" in name)
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_lora_adapter(
    model: TinyLoRAMaskedDiffusionLM,
    output_dir: Path | str,
    run_metadata: Dict[str, Any],
) -> Path:
    """Persist LoRA weights, config, and run metadata with SHA-256 digest."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights_path = out / "adapter_weights.pt"
    config_path = out / "adapter_config.json"
    meta_path = out / "run_metadata.json"

    torch.save(get_lora_state_dict(model), weights_path)
    digest = _sha256_file(weights_path)

    with config_path.open("w", encoding="utf-8") as f:
        json.dump(model.config, f, indent=2, ensure_ascii=False)

    meta_payload = dict(run_metadata)
    meta_payload["adapter_sha256"] = digest
    meta_payload["adapter_weights_file"] = weights_path.name
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2, ensure_ascii=False)

    return out


def load_lora_adapter(model: nn.Module, adapter_dir: Path | str) -> Dict[str, Any]:
    """Load saved LoRA weights into a clean base model and verify SHA-256."""
    ad_dir = Path(adapter_dir)
    weights_path = ad_dir / "adapter_weights.pt"
    meta_path = ad_dir / "run_metadata.json"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Adapter weights not found: {weights_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Adapter metadata not found: {meta_path}")

    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    expected_sha = metadata.get("adapter_sha256")
    actual_sha = _sha256_file(weights_path)
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(f"Adapter SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

    lora_state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model_params = dict(model.named_parameters())
    missing = [k for k in lora_state if k not in model_params]
    if missing:
        raise ValueError(f"Adapter keys missing from target model: {missing[:5]}")

    with torch.no_grad():
        for name, tensor in lora_state.items():
            model_params[name].copy_(tensor.to(device=model_params[name].device, dtype=model_params[name].dtype))

    return metadata


def verify_adapter_reload(
    base_state_dict: Dict[str, torch.Tensor],
    model_config: Dict[str, Any],
    adapter_dir: Path | str,
    expected_logits: torch.Tensor,
    sample_input_ids: torch.Tensor,
    sample_attention_mask: torch.Tensor,
    *,
    expected_run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Reload adapter into a fresh clean base model and assert exact logit parity."""
    fresh = TinyLoRAMaskedDiffusionLM(
        vocab_size=model_config["vocab_size"],
        d_model=model_config["d_model"],
        n_heads=model_config["n_heads"],
        n_layers=model_config["n_layers"],
        max_len=model_config["max_len"],
        lora_rank=model_config["lora_rank"],
        lora_alpha=model_config["lora_alpha"],
        mask_token_id=model_config["mask_token_id"],
    )
    fresh.load_state_dict(base_state_dict, strict=True)
    metadata = load_lora_adapter(fresh, adapter_dir)
    if expected_run_id is not None and metadata.get("run_id") != expected_run_id:
        raise ValueError(
            f"Reloaded run_id mismatch: expected {expected_run_id!r}, got {metadata.get('run_id')!r}"
        )

    fresh.eval()
    with torch.no_grad():
        reloaded_logits = fresh(sample_input_ids, attention_mask=sample_attention_mask)
        max_diff = float((reloaded_logits - expected_logits).abs().max().item())

    return {
        "passed": max_diff < 1e-6,
        "run_id": metadata.get("run_id"),
        "adapter_sha256": metadata.get("adapter_sha256"),
        "max_abs_logit_diff": max_diff,
    }


def _pack_rollout_batch(
    prompt_ids: Sequence[int],
    completions: Sequence[Sequence[int]],
    pad_token_id: int,
) -> RolloutBatch:
    batch_size = len(completions)
    prompt_len = len(prompt_ids)
    max_seq_len = prompt_len + max(len(c) for c in completions)
    input_ids = torch.full((batch_size, max_seq_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.long)
    prompt_lengths = torch.full((batch_size,), prompt_len, dtype=torch.long)

    for b, comp in enumerate(completions):
        seq = list(prompt_ids) + list(comp)
        input_ids[b, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[b, : len(seq)] = 1

    return RolloutBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        prompt_lengths=prompt_lengths,
    )


def _evaluate_dev_split(
    model: TinyLoRAMaskedDiffusionLM,
    tokenizer: ByteTokenizer,
    dev_examples: Sequence[GSM8KExample],
    *,
    max_prompt_len: int,
    gen_len: int,
    num_steps: int,
    seed: int,
) -> Dict[str, Any]:
    model.eval()
    records = []
    for idx, ex in enumerate(dev_examples):
        prompt_text = format_gsm8k_prompt(ex.question)
        prompt_ids = tokenizer.encode(prompt_text, add_bos=True, max_len=max_prompt_len)
        gen = torch.Generator().manual_seed(seed + idx)
        comp_ids = model.generate_completion(
            prompt_ids, gen_len=gen_len, num_steps=num_steps, generator=gen
        )
        comp_text = tokenizer.decode(comp_ids, skip_special=True)
        records.append(
            {
                "id": ex.sample_id,
                "reference": ex.reference,
                "prediction": comp_text,
            }
        )
    return evaluate_records(records)


def _paired_comparison(base_items: Sequence[Dict[str, Any]], pkl_items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    base_map = {item["id"]: bool(item["correct"]) for item in base_items}
    pkl_map = {item["id"]: bool(item["correct"]) for item in pkl_items}
    ids = sorted(set(base_map) | set(pkl_map))
    if set(base_map) != set(pkl_map):
        raise ValueError("Base and Sampled PKL dev evaluations do not share identical ID sets.")
    both_correct = sum(1 for i in ids if base_map[i] and pkl_map[i])
    both_wrong = sum(1 for i in ids if not base_map[i] and not pkl_map[i])
    fixed = sum(1 for i in ids if not base_map[i] and pkl_map[i])
    regressed = sum(1 for i in ids if base_map[i] and not pkl_map[i])
    total = len(ids)
    delta_pp = 100.0 * (fixed - regressed) / total if total else 0.0
    return {
        "total_ids": total,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "wrong_to_right_fixed": fixed,
        "right_to_wrong_regressed": regressed,
        "delta_percentage_points": delta_pp,
    }


@dataclass
class SampledPKLPilotConfig:
    run_id: str = "pkl_cpu_pilot"
    seed: int = 42
    num_prompts: int = 8
    group_size: int = 2
    num_positions: int = 1
    mu: int = 2
    clip_eps: float = 0.2
    kl_coef: float = 0.0
    weight_decay: float = 0.0
    learning_rate: float = 1e-3
    microbatch_size: Optional[int] = 2
    max_prompt_len: int = 192
    gen_len: int = 24
    denoise_steps: int = 4
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    lora_rank: int = 8
    lora_alpha: float = 16.0
    verify_reload: bool = True


def run_sampled_pkl_cpu_pilot(
    config: SampledPKLPilotConfig,
    *,
    dataset_dir: Path | str = DEFAULT_PREPARED_DIR,
    output_root: Path | str = "outputs/sampled_pkl",
) -> Dict[str, Any]:
    """Run Sampled PKL pilot on real prepared GSM8K data and save adapter + logs."""
    torch.manual_seed(config.seed)
    manifest = load_gsm8k_manifest(dataset_dir)
    train_examples = load_gsm8k_split("train", dataset_dir=dataset_dir, limit=config.num_prompts)
    dev_examples = load_gsm8k_split("dev", dataset_dir=dataset_dir)
    verify_train_dev_disjoint(train_examples, dev_examples)

    tokenizer = ByteTokenizer()
    max_len = config.max_prompt_len + config.gen_len
    model = TinyLoRAMaskedDiffusionLM(
        vocab_size=tokenizer.VOCAB_SIZE,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        max_len=max_len,
        lora_rank=config.lora_rank,
        lora_alpha=config.lora_alpha,
        mask_token_id=tokenizer.MASK_ID,
    )
    base_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    trainable_params = get_lora_parameters(model)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_param_count = sum(p.numel() for p in trainable_params)

    base_dev_eval = _evaluate_dev_split(
        model,
        tokenizer,
        dev_examples,
        max_prompt_len=config.max_prompt_len,
        gen_len=config.gen_len,
        num_steps=config.denoise_steps,
        seed=config.seed + 1000,
    )

    optimizer = torch.optim.AdamW(
        trainable_params, lr=config.learning_rate, weight_decay=config.weight_decay
    )

    run_dir = Path(output_root) / config.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.jsonl"

    signal_groups = 0
    uniform_groups = 0
    real_updates = 0
    step_logs: List[Dict[str, Any]] = []

    tracemalloc.start()
    train_t0 = time.perf_counter()

    with log_path.open("w", encoding="utf-8") as log_file:
        for step_idx, ex in enumerate(train_examples):
            prompt_text = format_gsm8k_prompt(ex.question)
            prompt_ids = tokenizer.encode(prompt_text, add_bos=True, max_len=config.max_prompt_len)

            t_roll = time.perf_counter()
            model.eval()
            completions: List[List[int]] = []
            completion_texts: List[str] = []
            rewards_list: List[int] = []
            for g_idx in range(config.group_size):
                gen = torch.Generator().manual_seed(config.seed * 100 + step_idx * 10 + g_idx)
                comp_ids = model.generate_completion(
                    prompt_ids,
                    gen_len=config.gen_len,
                    num_steps=config.denoise_steps,
                    generator=gen,
                )
                comp_text = tokenizer.decode(comp_ids, skip_special=True)
                completions.append(comp_ids)
                completion_texts.append(comp_text)
                rewards_list.append(math_reward(comp_text, ex.reference))
            rollout_ms = (time.perf_counter() - t_roll) * 1000.0

            rewards = torch.tensor(rewards_list, dtype=torch.float32)
            advantages = group_advantages(rewards)
            has_signal = len(set(rewards_list)) > 1
            if has_signal:
                signal_groups += 1
            else:
                uniform_groups += 1

            batch = _pack_rollout_batch(prompt_ids, completions, tokenizer.PAD_ID)
            plan_gen = torch.Generator().manual_seed(config.seed * 1000 + step_idx)
            plan = build_plan(
                "sampled_pkl",
                batch,
                generator=plan_gen,
                mask_token_id=tokenizer.MASK_ID,
                num_positions=config.num_positions,
                eos_token_id=tokenizer.EOS_ID,
                pad_token_id=tokenizer.PAD_ID,
            )

            t_score = time.perf_counter()
            with torch.no_grad():
                old_scores = score_plan(model, plan, microbatch_size=config.microbatch_size)
            scoring_ms = (time.perf_counter() - t_score) * 1000.0

            for epoch in range(config.mu):
                t_upd = time.perf_counter()
                model.train()
                optimizer.zero_grad()
                current_scores = score_plan(model, plan, microbatch_size=config.microbatch_size)
                loss_out = compute_policy_loss_from_scores(
                    current_scores, old_scores, advantages, clip_eps=config.clip_eps
                )

                grad_norm = 0.0
                adapter_delta_l2 = 0.0
                real_update = False

                if loss_out.has_valid_completions:
                    prev_lora = [p.detach().clone() for p in trainable_params]
                    loss_out.loss.backward()
                    grad_sq = sum(
                        float(p.grad.detach().pow(2).sum().item())
                        for p in trainable_params
                        if p.grad is not None
                    )
                    grad_norm = math.sqrt(grad_sq)
                    optimizer.step()
                    delta_sq = sum(
                        float((p.detach() - prev).pow(2).sum().item())
                        for p, prev in zip(trainable_params, prev_lora)
                    )
                    adapter_delta_l2 = math.sqrt(delta_sq)
                    real_update = adapter_delta_l2 > 0.0
                    if real_update:
                        real_updates += 1

                update_ms = (time.perf_counter() - t_upd) * 1000.0
                _, peak_bytes = tracemalloc.get_traced_memory()
                record = {
                    "run_id": config.run_id,
                    "step": step_idx,
                    "epoch": epoch,
                    "sample_id": ex.sample_id,
                    "rewards": rewards_list,
                    "advantages": [float(a) for a in advantages.tolist()],
                    "has_signal": has_signal,
                    "loss": float(loss_out.loss.item()),
                    "mean_ratio": loss_out.mean_ratio,
                    "clip_fraction": loss_out.clip_fraction,
                    "active_clip_fraction": loss_out.active_clip_fraction,
                    "num_valid_completions": loss_out.num_valid_completions,
                    "num_empty_completions": loss_out.num_empty_completions,
                    "skip_reason": loss_out.skip_reason,
                    "grad_norm": grad_norm,
                    "adapter_delta_l2": adapter_delta_l2,
                    "real_update": real_update,
                    "rollout_ms": rollout_ms if epoch == 0 else 0.0,
                    "scoring_ms": scoring_ms if epoch == 0 else 0.0,
                    "update_ms": update_ms,
                    "peak_mem_mib": float(peak_bytes) / (1024.0 * 1024.0),
                }
                step_logs.append(record)
                log_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    total_train_seconds = time.perf_counter() - train_t0
    _, peak_train_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    run_metadata = {
        "run_id": config.run_id,
        "backend": "tiny_lora_cpu",
        "estimator": "sampled_pkl",
        "dataset": manifest.get("dataset"),
        "dataset_config": manifest.get("config"),
        "dataset_commit": manifest.get("dataset_commit"),
        "train_split_count_used": len(train_examples),
        "dev_split_count": len(dev_examples),
        "seed": config.seed,
        "config": asdict(config),
        "total_params": total_params,
        "trainable_params": trainable_param_count,
        "signal_groups": signal_groups,
        "uniform_groups": uniform_groups,
        "real_updates": real_updates,
        "total_train_seconds": total_train_seconds,
        "peak_mem_mib": float(peak_train_bytes) / (1024.0 * 1024.0),
    }

    adapter_dir = save_lora_adapter(model, run_dir / "adapter", run_metadata)

    reload_check: Optional[Dict[str, Any]] = None
    if config.verify_reload:
        probe_ids = torch.tensor([[tokenizer.BOS_ID, 65, 66, tokenizer.MASK_ID]], dtype=torch.long)
        probe_mask = torch.ones_like(probe_ids)
        model.eval()
        with torch.no_grad():
            expected_logits = model(probe_ids, attention_mask=probe_mask)
        reload_check = verify_adapter_reload(
            base_state_dict=base_state_dict,
            model_config=model.config,
            adapter_dir=adapter_dir,
            expected_logits=expected_logits,
            sample_input_ids=probe_ids,
            sample_attention_mask=probe_mask,
            expected_run_id=config.run_id,
        )

    pkl_dev_eval = _evaluate_dev_split(
        model,
        tokenizer,
        dev_examples,
        max_prompt_len=config.max_prompt_len,
        gen_len=config.gen_len,
        num_steps=config.denoise_steps,
        seed=config.seed + 1000,
    )
    paired = _paired_comparison(base_dev_eval["items"], pkl_dev_eval["items"])

    for filename, payload in (
        ("base_dev_predictions.jsonl", base_dev_eval["items"]),
        ("pkl_dev_predictions.jsonl", pkl_dev_eval["items"]),
    ):
        with (run_dir / filename).open("w", encoding="utf-8") as f:
            for item in payload:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with (run_dir / "dev_paired_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(paired, f, indent=2, ensure_ascii=False)

    summary = {
        **run_metadata,
        "adapter_dir": str(adapter_dir),
        "log_path": str(log_path),
        "reload_check": reload_check,
        "base_dev_accuracy": base_dev_eval["accuracy"],
        "base_dev_parse_rate": base_dev_eval["prediction_parse_rate"],
        "pkl_dev_accuracy": pkl_dev_eval["accuracy"],
        "pkl_dev_parse_rate": pkl_dev_eval["prediction_parse_rate"],
        "paired_dev_comparison": paired,
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def run_sampled_pkl_llada_gpu(
    config: Dict[str, Any],
    *,
    dataset_dir: Path | str = DEFAULT_PREPARED_DIR,
    output_root: Path | str = "outputs/sampled_pkl",
) -> Dict[str, Any]:
    """Production Kaggle T4 GPU entry point for ``GSAI-ML/LLaDA-8B-Instruct`` Sampled PKL."""
    del dataset_dir, output_root, config
    missing = []
    if not torch.cuda.is_available():
        missing.append("CUDA GPU")
    for pkg in ("transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        raise RuntimeError(
            "LLaDA-8B-Instruct NF4 GPU training cannot run in this environment; missing: "
            + ", ".join(missing)
            + ". Run this command on Kaggle T4 with `requirements-gpu.txt` installed, "
            "or pass `--backend tiny_lora` for CPU verification on prepared GSM8K data."
        )
    raise RuntimeError(
        "GPU backend dependencies are installed, but shared trainer/model hooks from "
        "`src/lm49/models/llada.py` and `src/lm49/training/trainer.py` are not present on this branch."
    )
