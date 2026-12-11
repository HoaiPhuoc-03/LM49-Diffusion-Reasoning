"""Proof-of-Concept verification for PADRE (Shankar, EACL 2026).

This self-contained CPU PoC verifies:
1. Exact discrete-space mathematical identities (Eqs. 2-3, 4-11, 17-20, 26-30, Theorem 1),
   partition-free score-function gradient equivalence, convergence to the exact RLHF
   Boltzmann optimum without Z, and Monte-Carlo index sampling unbiasedness.
2. Masked Diffusion Transformer augmented-sequence attention mask (Sec. 4.4):
   1-layer exactness, 2-layer leakage, PKL-U interpolation between d1 and full PKL (Eq. 31),
   and PKL-T trajectory-based zero-leakage multi-layer masking (Eqs. 32-33).
3. GRPO advantage normalization (Eq. 1), prompt perturbation (Sec. 4.4 / 9.1),
   Eq. 14 surrogate objective + conditional KL, and real Algorithm 1 training steps
   on CPU for d1, PKL, PKL+, PKL-MC, PKL-U, and PKL-T.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int = 42) -> None:
    """Set deterministic PyTorch random seed on CPU."""
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Part 1: Exact Discrete Sequence Space Verification (V^L)
# ---------------------------------------------------------------------------


def enumerate_sequences(vocab_size: int, seq_len: int) -> torch.Tensor:
    """Enumerate all V^L sequences in lexicographical order."""
    seqs = list(itertools.product(range(vocab_size), repeat=seq_len))
    return torch.tensor(seqs, dtype=torch.long)


def exact_single_token_conditionals(
    probs: torch.Tensor, vocab_size: int, seq_len: int
) -> torch.Tensor:
    """Compute exact p(y^i | y^{-i}) for every sequence y and position i.

    Args:
        probs: Tensor of shape (V^L,) representing a strictly positive joint
            distribution over sequences ordered lexicographically.
        vocab_size: Vocabulary size V.
        seq_len: Sequence length L.

    Returns:
        Tensor of shape (V^L, L) where entry (idx, i) is p(y^i | y^{-i}).
    """
    grid = probs.view(*([vocab_size] * seq_len))
    conditionals = []
    for i in range(seq_len):
        marginal_minus_i = grid.sum(dim=i, keepdim=True)
        cond_i = grid / marginal_minus_i
        conditionals.append(cond_i.reshape(-1))
    return torch.stack(conditionals, dim=-1)


def exact_conditional_tilted_target(
    pi_ref_probs: torch.Tensor,
    rewards: torch.Tensor,
    beta: float,
    vocab_size: int,
    seq_len: int,
) -> torch.Tensor:
    """Compute normalized q(y^i | y^{-i}) via Eq. 11 exponential tilting."""
    pi_ref_cond = exact_single_token_conditionals(pi_ref_probs, vocab_size, seq_len)
    unnorm = (pi_ref_cond * torch.exp(rewards.unsqueeze(-1) / beta)).view(
        *([vocab_size] * seq_len), seq_len
    )
    z_minus_i_list = []
    for i in range(seq_len):
        slice_i = unnorm[..., i]
        denom = slice_i.sum(dim=i, keepdim=True)
        z_minus_i_list.append((slice_i / denom).reshape(-1))
    return torch.stack(z_minus_i_list, dim=-1)


def compute_unweighted_conditional_kl(
    p_cond: torch.Tensor, q_cond: torch.Tensor, vocab_size: int, seq_len: int
) -> torch.Tensor:
    """Compute Eq. 4: sum_{i=1}^L sum_{y^{-i}} KL(p(y^i|y^{-i}) || q(y^i|y^{-i}))."""
    p_grid = p_cond.view(*([vocab_size] * seq_len), seq_len)
    q_grid = q_cond.view(*([vocab_size] * seq_len), seq_len)
    total = torch.zeros((), dtype=p_cond.dtype)
    for i in range(seq_len):
        p_i = p_grid[..., i]
        q_i = q_grid[..., i]
        kl_all = p_i * (torch.log(p_i) - torch.log(q_i))
        # Summing over y^i gives KL per y^{-i}, then summing over y^{-i} sums everything.
        total = total + kl_all.sum()
    return total


def compute_weighted_conditional_kl(
    p_probs: torch.Tensor, p_cond: torch.Tensor, q_cond: torch.Tensor
) -> torch.Tensor:
    """Compute Eq. 5: sum_y sum_i p(y^{-i}) KL(p(y^i|y^{-i}) || q(y^i|y^{-i}))."""
    # By law of total expectation (Eqs. 5-9), p(y^{-i}) * p(y^i|y^{-i}) = p(y).
    return (p_probs.unsqueeze(-1) * (torch.log(p_cond) - torch.log(q_cond))).sum()


def compute_j_pkl(
    p_probs: torch.Tensor, p_cond: torch.Tensor, q_cond: torch.Tensor
) -> torch.Tensor:
    """Compute Eq. 10: E_{y ~ pi_theta}[sum_{i=1}^L (log pi_theta(y^i|y^{-i}) - log q(y^i|y^{-i}))]."""
    per_seq = (torch.log(p_cond) - torch.log(q_cond)).sum(dim=-1)
    return (p_probs * per_seq).sum()


def compute_stopgrad_weighted_kl_loss(
    theta: torch.Tensor,
    q_cond: torch.Tensor,
    vocab_size: int,
    seq_len: int,
) -> torch.Tensor:
    """Compute Eq. 17: sum_i E^{no-grad}_{y^{-i} ~ pi_theta}[KL(pi_theta(y^i|y^{-i}) || q(y^i|y^{-i}))]."""
    p_probs = F.softmax(theta, dim=0)
    p_cond = exact_single_token_conditionals(p_probs, vocab_size, seq_len)
    p_grid = p_probs.view(*([vocab_size] * seq_len))
    p_cond_grid = p_cond.view(*([vocab_size] * seq_len), seq_len)
    q_cond_grid = q_cond.view(*([vocab_size] * seq_len), seq_len)

    total = torch.zeros((), dtype=theta.dtype)
    for i in range(seq_len):
        p_minus_i = p_grid.sum(dim=i, keepdim=True).detach()
        p_i = p_cond_grid[..., i]
        q_i = q_cond_grid[..., i]
        kl_term = p_i * (torch.log(p_i) - torch.log(q_i))
        total = total + (p_minus_i * kl_term).sum()
    return total


def compute_eq20_partition_free_gradient(
    theta: torch.Tensor,
    pi_ref_cond: torch.Tensor,
    rewards: torch.Tensor,
    beta: float,
    vocab_size: int,
    seq_len: int,
    indices: Optional[Sequence[int]] = None,
    scale: float = 1.0,
) -> torch.Tensor:
    """Compute Eq. 20 score-function gradient without Z or Z(y^{-i}).

    Uses surrogate differentiation so autograd evaluates:
    sum_{i in indices} E^{no-grad}_{y^{-i}} E_{y^i ~ sg(pi_theta(.|y^{-i}))}[
        grad_theta log pi_theta(y^i|y^{-i}) * (log pi_theta(y^i|y^{-i}) - log pi_ref(y^i|y^{-i}) - r(y)/beta)
    ].
    """
    p_probs = F.softmax(theta, dim=0)
    p_cond = exact_single_token_conditionals(p_probs, vocab_size, seq_len)
    if indices is None:
        indices = list(range(seq_len))

    p_cond_sel = p_cond[:, indices]
    ref_cond_sel = pi_ref_cond[:, indices]
    rewards_exp = rewards.unsqueeze(-1).expand(-1, len(indices))

    with torch.no_grad():
        weights = p_probs.unsqueeze(-1) * (
            torch.log(p_cond_sel) - torch.log(ref_cond_sel) - rewards_exp / beta
        )

    surrogate = scale * (weights * torch.log(p_cond_sel)).sum()
    (grad,) = torch.autograd.grad(surrogate, theta, create_graph=False)
    return grad


@dataclass
class DiscreteVerificationResult:
    rlhf_kl_eq_max_diff: float
    cond_tilting_eq11_max_diff: float
    eq5_vs_eq10_diff: float
    eq4_at_optimum: float
    eq5_at_optimum: float
    eq4_away_from_optimum: float
    eq5_away_from_optimum: float
    eq17_vs_eq20_grad_max_diff: float
    final_kl_to_q: float
    final_tv_max_prob_diff: float
    mc_index_grad_max_diff: float
    mc_index_grad_l2_rel_err: float


def verify_exact_discrete_identities(seed: int = 42) -> DiscreteVerificationResult:
    """Run all exact discrete sequence space checks (V=3, L=3, 27 sequences)."""
    set_seed(seed)
    vocab_size, seq_len = 3, 3
    num_seqs = vocab_size**seq_len
    beta = 0.5

    phi_ref = torch.randn(num_seqs, dtype=torch.float64) * 0.6
    pi_ref_probs = F.softmax(phi_ref, dim=0)
    rewards = torch.randn(num_seqs, dtype=torch.float64) * 0.8

    # Check 1A: Eqs. 2-3 & Eqs. 26-30
    q_tilde = pi_ref_probs * torch.exp(rewards / beta)
    Z = q_tilde.sum()
    q_probs = q_tilde / Z

    theta_probe = (phi_ref + torch.randn(num_seqs, dtype=torch.float64) * 0.4)
    p_probe = F.softmax(theta_probe, dim=0)

    j_beta = (p_probe * rewards).sum() - beta * (
        p_probe * (torch.log(p_probe) - torch.log(pi_ref_probs))
    ).sum()
    kl_p_q = (p_probe * (torch.log(p_probe) - torch.log(q_probs))).sum()
    # Note: Eq. 30 in the paper prints "+ log Z" due to a sign typo; expanding
    # log q = log pi_ref + r/beta - log Z gives J_beta = -beta * (KL(pi||q) - log Z).
    rhs_exact = -beta * (kl_p_q - torch.log(Z))
    rlhf_kl_eq_max_diff = float(torch.abs(j_beta - rhs_exact).item())

    # Check 1B: Eq. 11 conditional tilting
    q_cond_from_joint = exact_single_token_conditionals(q_probs, vocab_size, seq_len)
    q_cond_from_tilt = exact_conditional_tilted_target(
        pi_ref_probs, rewards, beta, vocab_size, seq_len
    )
    cond_tilting_eq11_max_diff = float(
        torch.max(torch.abs(q_cond_from_joint - q_cond_from_tilt)).item()
    )

    # Check 1C: Eqs. 4, 5, 10 & Theorem 1
    p_probe_cond = exact_single_token_conditionals(p_probe, vocab_size, seq_len)
    eq4_away = float(
        compute_unweighted_conditional_kl(
            p_probe_cond, q_cond_from_joint, vocab_size, seq_len
        ).item()
    )
    eq5_away = float(
        compute_weighted_conditional_kl(
            p_probe, p_probe_cond, q_cond_from_joint
        ).item()
    )
    eq10_away = float(compute_j_pkl(p_probe, p_probe_cond, q_cond_from_joint).item())
    eq5_vs_eq10_diff = abs(eq5_away - eq10_away)

    eq4_opt = float(
        compute_unweighted_conditional_kl(
            q_cond_from_joint, q_cond_from_joint, vocab_size, seq_len
        ).item()
    )
    eq5_opt = float(
        compute_weighted_conditional_kl(
            q_probs, q_cond_from_joint, q_cond_from_joint
        ).item()
    )

    # Check 1D: Eqs. 17-20 score-function gradient & partition cancellation
    theta_grad = theta_probe.clone().detach().requires_grad_(True)
    loss_eq17 = compute_stopgrad_weighted_kl_loss(
        theta_grad, q_cond_from_joint, vocab_size, seq_len
    )
    (grad_eq17,) = torch.autograd.grad(loss_eq17, theta_grad)

    pi_ref_cond = exact_single_token_conditionals(pi_ref_probs, vocab_size, seq_len)
    grad_eq20 = compute_eq20_partition_free_gradient(
        theta_grad, pi_ref_cond, rewards, beta, vocab_size, seq_len
    )
    eq17_vs_eq20_grad_max_diff = float(torch.max(torch.abs(grad_eq17 - grad_eq20)).item())

    # Check 1E: Optimize using partition-free Eq. 20 gradient from pi_ref
    theta_opt = phi_ref.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([theta_opt], lr=0.05)
    for _ in range(600):
        optimizer.zero_grad()
        g = compute_eq20_partition_free_gradient(
            theta_opt, pi_ref_cond, rewards, beta, vocab_size, seq_len
        )
        theta_opt.grad = g
        optimizer.step()

    with torch.no_grad():
        p_final = F.softmax(theta_opt, dim=0)
        final_kl_to_q = float(
            (p_final * (torch.log(p_final) - torch.log(q_probs))).sum().item()
        )
        final_tv_max_prob_diff = float(torch.max(torch.abs(p_final - q_probs)).item())

    # Check 1F: Monte-Carlo index sampling unbiasedness (2000 draws)
    per_index_grads = [
        compute_eq20_partition_free_gradient(
            theta_grad,
            pi_ref_cond,
            rewards,
            beta,
            vocab_size,
            seq_len,
            indices=[idx],
            scale=float(seq_len),
        )
        for idx in range(seq_len)
    ]
    n_mc = 2000
    sampled_indices = torch.randint(0, seq_len, (n_mc,))
    counts = torch.bincount(sampled_indices, minlength=seq_len).to(torch.float64) / n_mc
    mc_grad = sum(counts[idx] * per_index_grads[idx] for idx in range(seq_len))
    mc_index_grad_max_diff = float(torch.max(torch.abs(mc_grad - grad_eq20)).item())
    mc_index_grad_l2_rel_err = float(
        (torch.linalg.norm(mc_grad - grad_eq20) / torch.linalg.norm(grad_eq20)).item()
    )

    return DiscreteVerificationResult(
        rlhf_kl_eq_max_diff=rlhf_kl_eq_max_diff,
        cond_tilting_eq11_max_diff=cond_tilting_eq11_max_diff,
        eq5_vs_eq10_diff=eq5_vs_eq10_diff,
        eq4_at_optimum=eq4_opt,
        eq5_at_optimum=eq5_opt,
        eq4_away_from_optimum=eq4_away,
        eq5_away_from_optimum=eq5_away,
        eq17_vs_eq20_grad_max_diff=eq17_vs_eq20_grad_max_diff,
        final_kl_to_q=final_kl_to_q,
        final_tv_max_prob_diff=final_tv_max_prob_diff,
        mc_index_grad_max_diff=mc_index_grad_max_diff,
        mc_index_grad_l2_rel_err=mc_index_grad_l2_rel_err,
    )


# ---------------------------------------------------------------------------
# Part 2: Minimal Masked Diffusion Transformer & Attention Mask Verification
# ---------------------------------------------------------------------------


class MultiHeadSelfAttention(nn.Module):
    """Explicit multi-head self-attention accepting a boolean (S, S) mask."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """Apply masked self-attention.

        Args:
            x: (B, S, D)
            attn_mask: Boolean mask (S, S) where True allows attention.
        """
        B, S, D = x.shape
        qkv = self.qkv(x).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, S, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~attn_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = torch.matmul(weights, v)
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attn_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyMaskedDiffusionTransformer(nn.Module):
    """Minimal masked diffusion transformer with explicit position IDs and mask."""

    def __init__(
        self,
        vocab_size: int = 16,
        mask_token_id: int = 15,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 1,
        max_len: int = 32,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_token_id = mask_token_id
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward_from_embeddings(
        self,
        tok_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass given precomputed token embeddings (useful for grad checks)."""
        B, S, _ = tok_embeds.shape
        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0).expand(B, S)
        h = tok_embeds + self.pos_emb(position_ids)
        if attn_mask is None:
            attn_mask = torch.ones((S, S), dtype=torch.bool, device=h.device)
        for blk in self.blocks:
            h = blk(h, attn_mask)
        return self.lm_head(self.ln_f(h))

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(S, device=input_ids.device)
        tok_embeds = self.token_emb(input_ids)
        return self.forward_from_embeddings(tok_embeds, position_ids, attn_mask)


def build_augmented_pkl_mask(prompt_len: int, gen_len: int) -> torch.Tensor:
    """Build attention mask M for x_tilde = x (+) y^{1:L} (+) m^{L+1:2L} (Sec. 4.4)."""
    K, L = prompt_len, gen_len
    total = K + 2 * L
    mask = torch.zeros((total, total), dtype=torch.bool)
    # Constraint (A): x and y^{1:L} attend among themselves, never to appended masks.
    mask[: K + L, : K + L] = True
    # Constraint (B): mask row K + L + i attends to x, y^{-i}, and self K + L + i.
    for i in range(L):
        row = K + L + i
        mask[row, :K] = True
        mask[row, K : K + L] = True
        mask[row, K + i] = False
        mask[row, row] = True
    return mask


def build_augmented_inputs(
    x: torch.Tensor, y: torch.Tensor, mask_token_id: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct x_tilde = x (+) y (+) [MASK]^L and tied position_ids."""
    B, K = x.shape
    L = y.shape[1]
    masks = torch.full((B, L), mask_token_id, dtype=torch.long, device=x.device)
    x_tilde = torch.cat([x, y, masks], dim=1)
    pos_x = torch.arange(K, device=x.device)
    pos_y = torch.arange(K, K + L, device=x.device)
    pos_ids = torch.cat([pos_x, pos_y, pos_y], dim=0)
    return x_tilde, pos_ids


def eval_full_pkl_log_probs(
    model: TinyMaskedDiffusionTransformer, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Evaluate exact single-token conditional log probs via L leave-one-out passes."""
    B, K = x.shape
    L = y.shape[1]
    out = []
    for i in range(L):
        y_masked = y.clone()
        y_masked[:, i] = model.mask_token_id
        seq = torch.cat([x, y_masked], dim=1)
        logits = model(seq)[:, K + i, :]
        log_probs = F.log_softmax(logits, dim=-1)
        tok_lp = log_probs.gather(-1, y[:, i : i + 1]).squeeze(-1)
        out.append(tok_lp)
    return torch.stack(out, dim=1)


def eval_d1_mean_field_log_probs(
    model: TinyMaskedDiffusionTransformer, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Evaluate d1 one-step mean-field log probs (all y positions masked)."""
    B, K = x.shape
    L = y.shape[1]
    y_all_masked = torch.full_like(y, model.mask_token_id)
    seq = torch.cat([x, y_all_masked], dim=1)
    logits = model(seq)[:, K : K + L, :]
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)


def eval_pkl_u_log_probs(
    model: TinyMaskedDiffusionTransformer,
    x: torch.Tensor,
    y: torch.Tensor,
    subset_u: Sequence[int],
) -> torch.Tensor:
    """Evaluate PKL-U block mean-field conditional log probs (Eq. 31) for j in subset_u."""
    K = x.shape[1]
    y_masked = y.clone()
    idx_tensor = torch.tensor(list(subset_u), dtype=torch.long, device=y.device)
    y_masked[:, idx_tensor] = model.mask_token_id
    seq = torch.cat([x, y_masked], dim=1)
    logits = model(seq)[:, K + idx_tensor, :]
    log_probs = F.log_softmax(logits, dim=-1)
    targets = y[:, idx_tensor].unsqueeze(-1)
    return log_probs.gather(-1, targets).squeeze(-1)


def build_pkl_t_mask(
    prompt_len: int, gen_len: int, unmask_steps: Sequence[int]
) -> torch.Tensor:
    """Build trajectory-aligned PKL-T mask over x (+) y^{1:L} (+) m^{L+1:2L}.

    unmask_steps[i] = t_i (higher t_i means unmasked earlier in reverse diffusion).
    U_i = {j : t_j > t_i} are tokens already unmasked strictly before step t_i.
    To enforce zero multi-layer leakage across arbitrary transformer depth, y^j in the
    completion block only attends to x and {y^k : t_k >= t_j} (and never to masks),
    while mask row L+i attends only to x, self L+i, and {y^j : j in U_i}.
    """
    K, L = prompt_len, gen_len
    total = K + 2 * L
    mask = torch.zeros((total, total), dtype=torch.bool)
    # Prompt tokens attend to prompt tokens only.
    mask[:K, :K] = True
    # Completion tokens y^j attend to x and {y^k : t_k >= t_j}.
    for j in range(L):
        mask[K + j, :K] = True
        for k in range(L):
            if unmask_steps[k] >= unmask_steps[j]:
                mask[K + j, K + k] = True
    # Mask row K+L+i attends to x, self K+L+i, and {y^j : t_j > t_i}.
    for i in range(L):
        row = K + L + i
        mask[row, :K] = True
        mask[row, row] = True
        for j in range(L):
            if unmask_steps[j] > unmask_steps[i]:
                mask[row, K + j] = True
    return mask


def eval_pkl_t_log_probs(
    model: TinyMaskedDiffusionTransformer,
    x: torch.Tensor,
    y: torch.Tensor,
    unmask_steps: Sequence[int],
) -> torch.Tensor:
    """Evaluate PKL-T trajectory-based conditional log probs (Eqs. 32-33)."""
    K, L = x.shape[1], y.shape[1]
    x_tilde, pos_ids = build_augmented_inputs(x, y, model.mask_token_id)
    attn_mask = build_pkl_t_mask(K, L, unmask_steps).to(x.device)
    logits = model(x_tilde, position_ids=pos_ids, attn_mask=attn_mask)[:, K + L :, :]
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)


@dataclass
class TransformerMaskVerificationResult:
    one_layer_aug_vs_exact_max_diff: float
    two_layer_aug_vs_exact_max_diff: float
    pkl_u_all_vs_d1_max_diff: float
    pkl_u_singleton_vs_full_pkl_max_diff: float
    pkl_t_two_layer_non_ui_max_grad: float
    pkl_t_two_layer_ui_max_grad: float


def verify_attention_mask_and_variants(
    seed: int = 42,
) -> TransformerMaskVerificationResult:
    """Verify augmented-sequence mask, multi-layer leakage, PKL-U, and PKL-T."""
    set_seed(seed)
    vocab_size, mask_id = 16, 15
    K, L = 4, 5
    x = torch.randint(0, vocab_size - 1, (2, K))
    y = torch.randint(0, vocab_size - 1, (2, L))

    # Check 2A: 1-layer exactness
    model_1l = TinyMaskedDiffusionTransformer(
        vocab_size=vocab_size, mask_token_id=mask_id, n_layers=1
    )
    model_1l.eval()
    with torch.no_grad():
        x_tilde, pos_ids = build_augmented_inputs(x, y, mask_id)
        aug_mask = build_augmented_pkl_mask(K, L)
        aug_logits_1l = model_1l(x_tilde, position_ids=pos_ids, attn_mask=aug_mask)[
            :, K + L :, :
        ]
        exact_logits_1l = []
        for i in range(L):
            y_m = y.clone()
            y_m[:, i] = mask_id
            seq = torch.cat([x, y_m], dim=1)
            exact_logits_1l.append(model_1l(seq)[:, K + i, :])
        exact_logits_1l_t = torch.stack(exact_logits_1l, dim=1)
        one_layer_diff = float(torch.max(torch.abs(aug_logits_1l - exact_logits_1l_t)).item())

    # Check 2B: 2-layer leakage demonstration
    model_2l = TinyMaskedDiffusionTransformer(
        vocab_size=vocab_size, mask_token_id=mask_id, n_layers=2
    )
    model_2l.eval()
    with torch.no_grad():
        aug_logits_2l = model_2l(x_tilde, position_ids=pos_ids, attn_mask=aug_mask)[
            :, K + L :, :
        ]
        exact_logits_2l = []
        for i in range(L):
            y_m = y.clone()
            y_m[:, i] = mask_id
            seq = torch.cat([x, y_m], dim=1)
            exact_logits_2l.append(model_2l(seq)[:, K + i, :])
        exact_logits_2l_t = torch.stack(exact_logits_2l, dim=1)
        two_layer_diff = float(torch.max(torch.abs(aug_logits_2l - exact_logits_2l_t)).item())

    # Check 2C: PKL-U interpolation identities (Eq. 31)
    with torch.no_grad():
        lp_d1 = eval_d1_mean_field_log_probs(model_2l, x, y)
        lp_pkl_u_all = eval_pkl_u_log_probs(model_2l, x, y, list(range(L)))
        pkl_u_all_vs_d1_max_diff = float(torch.max(torch.abs(lp_d1 - lp_pkl_u_all)).item())

        lp_full_pkl = eval_full_pkl_log_probs(model_2l, x, y)
        lp_pkl_u_singletons = torch.cat(
            [eval_pkl_u_log_probs(model_2l, x, y, [i]) for i in range(L)], dim=1
        )
        pkl_u_singleton_vs_full_pkl_max_diff = float(
            torch.max(torch.abs(lp_full_pkl - lp_pkl_u_singletons)).item()
        )

    # Check 2D: PKL-T zero-leakage gradient test in 2-layer transformer
    unmask_steps = [4, 2, 3, 1, 0]  # t_0 > t_2 > t_1 > t_3 > t_4
    pkl_t_mask = build_pkl_t_mask(K, L, unmask_steps)
    tok_embeds = model_2l.token_emb(x_tilde).detach().requires_grad_(True)
    logits_t = model_2l.forward_from_embeddings(tok_embeds, pos_ids, pkl_t_mask)

    non_ui_max_grad = 0.0
    ui_max_grad = 0.0
    for i in range(L):
        scalar_out = logits_t[0, K + L + i].sum()
        (grad_emb,) = torch.autograd.grad(scalar_out, tok_embeds, retain_graph=True)
        for j in range(L):
            grad_norm = float(torch.max(torch.abs(grad_emb[0, K + j])).item())
            if unmask_steps[j] > unmask_steps[i]:
                ui_max_grad = max(ui_max_grad, grad_norm)
            else:
                non_ui_max_grad = max(non_ui_max_grad, grad_norm)

    return TransformerMaskVerificationResult(
        one_layer_aug_vs_exact_max_diff=one_layer_diff,
        two_layer_aug_vs_exact_max_diff=two_layer_diff,
        pkl_u_all_vs_d1_max_diff=pkl_u_all_vs_d1_max_diff,
        pkl_u_singleton_vs_full_pkl_max_diff=pkl_u_singleton_vs_full_pkl_max_diff,
        pkl_t_two_layer_non_ui_max_grad=non_ui_max_grad,
        pkl_t_two_layer_ui_max_grad=ui_max_grad,
    )


# ---------------------------------------------------------------------------
# Part 3: GRPO Advantage, Prompt Perturbation, Eq. 14 & Algorithm 1 Step
# ---------------------------------------------------------------------------


def compute_grpo_advantage(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute group-normalized GRPO advantage (Eq. 1)."""
    if rewards.numel() <= 1:
        return torch.zeros_like(rewards)
    mean = rewards.mean()
    std = rewards.std(unbiased=True)
    if float(std.item()) < eps:
        return torch.zeros_like(rewards)
    return (rewards - mean) / (std + eps)


def perturb_prompt(
    x: torch.Tensor, mask_token_id: int, p_drop: float = 0.15
) -> torch.Tensor:
    """Independently mask prompt tokens with probability p_drop (Sec. 4.4 / 9.1)."""
    if p_drop <= 0.0:
        return x.clone()
    drop_mask = torch.rand(x.shape, device=x.device) < p_drop
    x_perturbed = x.clone()
    x_perturbed[drop_mask] = mask_token_id
    return x_perturbed


def compute_eq14_loss(
    logp_theta: torch.Tensor,
    logp_denom: torch.Tensor,
    logp_ref: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    beta: float = 0.04,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute negative Eq. 14 objective (to minimize via AdamW).

    Note: Eq. 14 in PADRE writes pi_ref in the importance ratio denominator (which
    equals pi_{theta_k} at initialization pi_theta <- pi_ref and in single-step updates
    from a reference snapshot). The KL penalty uses log(pi_theta / pi_ref) weighted by
    pi_theta at the sampled token position or forward KL proxy. Here we compute the
    exact token-level conditional ratio and non-negative conditional KL estimator.
    """
    log_ratio = torch.clamp(logp_theta - logp_denom.detach(), min=-10.0, max=10.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.unsqueeze(-1)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    surrogate = torch.minimum(unclipped, clipped)

    # Non-negative Schulman-style token-level KL estimator between pi_theta and pi_ref:
    # exp(logp_ref - logp_theta) - (logp_ref - logp_theta) - 1 >= 0.
    log_r_ref = torch.clamp(logp_ref.detach() - logp_theta, min=-10.0, max=10.0)
    kl_token = torch.exp(log_r_ref) - log_r_ref - 1.0

    objective = (surrogate - beta * kl_token).sum(dim=-1).mean()
    loss = -objective

    with torch.no_grad():
        clipped_frac = float(((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float().mean().item())
        mean_ratio = float(ratio.mean().item())
        mean_kl = float(kl_token.mean().item())
    return loss, {
        "mean_ratio": mean_ratio,
        "clipped_frac": clipped_frac,
        "mean_kl": mean_kl,
    }


@torch.no_grad()
def sample_masked_diffusion_completion(
    model: TinyMaskedDiffusionTransformer,
    x: torch.Tensor,
    gen_len: int,
    num_steps: int = 4,
) -> Tuple[torch.Tensor, List[int]]:
    """Sample completion y from [MASK]^L via iterative denoising, tracking unmask order."""
    B, K = x.shape
    device = x.device
    y = torch.full((B, gen_len), model.mask_token_id, dtype=torch.long, device=device)
    unmask_steps = [0] * gen_len

    positions = torch.randperm(gen_len).tolist()
    chunk_size = max(1, math.ceil(gen_len / num_steps))

    for step_idx in range(num_steps):
        t_val = num_steps - step_idx  # Higher t_val = unmasked earlier
        seq = torch.cat([x, y], dim=1)
        logits = model(seq)[:, K : K + gen_len, :]
        probs = F.softmax(logits[:, :, : model.mask_token_id], dim=-1)

        start = step_idx * chunk_size
        end = min(gen_len, (step_idx + 1) * chunk_size)
        for pos in positions[start:end]:
            sampled_tok = torch.multinomial(probs[:, pos, :], num_samples=1).squeeze(-1)
            y[:, pos] = sampled_tok
            unmask_steps[pos] = t_val

    return y, unmask_steps


def toy_composite_reward(x: torch.Tensor, y: torch.Tensor, special_format_tok: int = 0) -> torch.Tensor:
    """Composite format + correctness reward mimicking Sec. 5 methodology."""
    # Format reward: +0.5 if completion starts with format token 0.
    format_r = (y[:, 0] == special_format_tok).to(torch.float32) * 0.5
    # Correctness reward: +1.0 if token sum mod 3 matches prompt token sum mod 3.
    target_mod = x.sum(dim=-1) % 3
    pred_mod = y.sum(dim=-1) % 3
    correct_r = (pred_mod == target_mod).to(torch.float32) * 1.0
    return format_r + correct_r


@dataclass
class MethodTrainTrace:
    method: str
    losses: List[float]
    grad_norms: List[float]
    param_update_norms: List[float]
    kls: List[float]
    ms_per_step: float


def run_algorithm1_steps(
    method: str, num_steps: int = 5, seed: int = 42
) -> MethodTrainTrace:
    """Run real Algorithm 1 training steps on CPU for a given PADRE/baseline variant."""
    set_seed(seed)
    vocab_size, mask_id = 16, 15
    K, L, G = 4, 6, 4

    model = TinyMaskedDiffusionTransformer(
        vocab_size=vocab_size, mask_token_id=mask_id, d_model=32, n_heads=4, n_layers=2
    )
    ref_model = TinyMaskedDiffusionTransformer(
        vocab_size=vocab_size, mask_token_id=mask_id, d_model=32, n_heads=4, n_layers=2
    )
    ref_model.load_state_dict(model.state_dict())
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Paper optimizer setup (Sec. 9.1): AdamW with betas=(0.9, 0.99); scaled lr for tiny model
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, betas=(0.9, 0.99))

    losses: List[float] = []
    grad_norms: List[float] = []
    param_update_norms: List[float] = []
    kls: List[float] = []

    t0 = time.perf_counter()
    for _ in range(num_steps):
        x = torch.randint(0, vocab_size - 1, (1, K))
        x_rep = x.expand(G, K)

        model.eval()
        y_gen, unmask_steps = sample_masked_diffusion_completion(
            model, x_rep, gen_len=L, num_steps=3
        )
        rewards = toy_composite_reward(x_rep, y_gen)
        advantages = compute_grpo_advantage(rewards)

        p_drop = 0.15 if method == "PKL+" else 0.0
        x_eval = perturb_prompt(x_rep, mask_id, p_drop=p_drop)

        model.train()
        optimizer.zero_grad()

        if method == "d1":
            lp_theta = eval_d1_mean_field_log_probs(model, x_eval, y_gen)
            with torch.no_grad():
                lp_ref = eval_d1_mean_field_log_probs(ref_model, x_eval, y_gen)
        elif method in ("PKL", "PKL+"):
            lp_theta = eval_full_pkl_log_probs(model, x_eval, y_gen)
            with torch.no_grad():
                lp_ref = eval_full_pkl_log_probs(ref_model, x_eval, y_gen)
        elif method == "PKL-MC":
            idx = [int(torch.randint(0, L, (1,)).item())]
            lp_theta = eval_pkl_u_log_probs(model, x_eval, y_gen, idx) * float(L)
            with torch.no_grad():
                lp_ref = eval_pkl_u_log_probs(ref_model, x_eval, y_gen, idx) * float(L)
        elif method == "PKL-U":
            subset = torch.randperm(L)[:2].tolist()
            lp_theta = eval_pkl_u_log_probs(model, x_eval, y_gen, subset)
            with torch.no_grad():
                lp_ref = eval_pkl_u_log_probs(ref_model, x_eval, y_gen, subset)
        elif method == "PKL-T":
            lp_theta = eval_pkl_t_log_probs(model, x_eval, y_gen, unmask_steps)
            with torch.no_grad():
                lp_ref = eval_pkl_t_log_probs(ref_model, x_eval, y_gen, unmask_steps)
        else:
            raise ValueError(f"Unknown method: {method}")

        loss, diag = compute_eq14_loss(
            logp_theta=lp_theta,
            logp_denom=lp_ref,
            logp_ref=lp_ref,
            advantages=advantages,
            clip_eps=0.2,
            beta=0.04,
        )
        loss.backward()

        total_grad_sq = sum(
            float(p.grad.detach().pow(2).sum().item())
            for p in model.parameters()
            if p.grad is not None
        )
        grad_norm = math.sqrt(total_grad_sq)

        prev_params = [p.detach().clone() for p in model.parameters()]
        optimizer.step()
        update_sq = sum(
            float((p.detach() - prev).pow(2).sum().item())
            for p, prev in zip(model.parameters(), prev_params)
        )

        losses.append(float(loss.item()))
        grad_norms.append(grad_norm)
        param_update_norms.append(math.sqrt(update_sq))
        kls.append(diag["mean_kl"])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / num_steps
    return MethodTrainTrace(
        method=method,
        losses=losses,
        grad_norms=grad_norms,
        param_update_norms=param_update_norms,
        kls=kls,
        ms_per_step=elapsed_ms,
    )


def run_all_verifications() -> None:
    """Execute all PoC verifications and print structured results."""
    print("=" * 72)
    print("PADRE (Shankar, EACL 2026) - Proof-of-Concept Mathematical Verification")
    print("=" * 72)
    print(f"PyTorch: {torch.__version__} | Device: cpu | Seed: 42\n")

    disc = verify_exact_discrete_identities(seed=42)
    print("[Part 1] Exact Discrete Sequence Space (V=3, L=3, |V^L|=27, beta=0.5)")
    print(f"  1A. RLHF <-> KL(pi||q) identity max diff (Eqs. 28-30): {disc.rlhf_kl_eq_max_diff:.3e}")
    print(f"  1B. Conditional tilting max diff (Eq. 11):             {disc.cond_tilting_eq11_max_diff:.3e}")
    print(f"  1C. Weighted KL Eq.5 vs J_PKL Eq.10 diff:              {disc.eq5_vs_eq10_diff:.3e}")
    print(f"      Eq.4 at optimum={disc.eq4_at_optimum:.3e} | away={disc.eq4_away_from_optimum:.6f}")
    print(f"      Eq.5 at optimum={disc.eq5_at_optimum:.3e} | away={disc.eq5_away_from_optimum:.6f}")
    print(f"  1D. Eq.17 stop-grad KL vs Eq.20 no-Z grad max diff:    {disc.eq17_vs_eq20_grad_max_diff:.3e}")
    print(f"  1E. Final KL(pi_theta || q) after 600 steps:           {disc.final_kl_to_q:.3e}")
    print(f"      Final max |pi_theta(y) - q(y)|:                    {disc.final_tv_max_prob_diff:.3e}")
    print(f"  1F. MC index sampling (N=2000) grad max diff:          {disc.mc_index_grad_max_diff:.3e}")
    print(f"      MC index sampling rel L2 error:                    {disc.mc_index_grad_l2_rel_err:.3e}\n")

    mask_res = verify_attention_mask_and_variants(seed=42)
    print("[Part 2] Masked Diffusion Transformer & Attention Mask (Sec. 4.4, 9.2)")
    print(f"  2A. 1-layer augmented mask vs L passes max diff:       {mask_res.one_layer_aug_vs_exact_max_diff:.3e}")
    print(f"  2B. 2-layer augmented mask leakage max diff:           {mask_res.two_layer_aug_vs_exact_max_diff:.3e}")
    print(f"  2C. PKL-U (U=[0..L-1]) vs d1 max diff (Eq. 31):        {mask_res.pkl_u_all_vs_d1_max_diff:.3e}")
    print(f"      PKL-U (|U|=1) vs full PKL max diff (Eq. 31):       {mask_res.pkl_u_singleton_vs_full_pkl_max_diff:.3e}")
    print(f"  2D. PKL-T 2-layer non-U_i max grad (Eqs. 32-33):       {mask_res.pkl_t_two_layer_non_ui_max_grad:.3e}")
    print(f"      PKL-T 2-layer U_i max grad (active context):       {mask_res.pkl_t_two_layer_ui_max_grad:.3e}\n")

    set_seed(42)
    sample_x = torch.randint(0, 15, (1000, 10))
    perturbed = perturb_prompt(sample_x, mask_token_id=15, p_drop=0.15)
    emp_mask_rate = float((perturbed == 15).float().mean().item())
    adv = compute_grpo_advantage(torch.tensor([0.0, 1.0, 0.5, 1.5]))
    print("[Part 3] GRPO Advantage, Prompt Perturbation & Algorithm 1 (5 steps/method)")
    print(f"  3A. GRPO adv mean={adv.mean().item():.3e}, std={adv.std(unbiased=True).item():.6f}")
    print(f"  3B. Prompt perturbation (p_drop=0.15, 10k tokens) rate:  {emp_mask_rate:.4f}")

    for method in ["d1", "PKL", "PKL+", "PKL-MC", "PKL-U", "PKL-T"]:
        trace = run_algorithm1_steps(method, num_steps=5, seed=42)
        print(
            f"  3C. {trace.method:<6s} | step0_kl={trace.kls[0]:.2e} -> step4_kl={trace.kls[-1]:.3e}"
            f" | mean_grad_norm={sum(trace.grad_norms)/len(trace.grad_norms):.4f}"
            f" | mean_update_norm={sum(trace.param_update_norms)/len(trace.param_update_norms):.4f}"
            f" | {trace.ms_per_step:.2f} ms/step"
        )


if __name__ == "__main__":
    run_all_verifications()
