"""Pytest suite verifying PADRE mathematical identities and PoC implementation."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from padre_poc import (
    TinyMaskedDiffusionTransformer,
    compute_eq14_loss,
    compute_grpo_advantage,
    perturb_prompt,
    run_algorithm1_steps,
    set_seed,
    verify_attention_mask_and_variants,
    verify_exact_discrete_identities,
)


@pytest.fixture(scope="module")
def discrete_res():
    return verify_exact_discrete_identities(seed=42)


@pytest.fixture(scope="module")
def mask_res():
    return verify_attention_mask_and_variants(seed=42)


def test_rlhf_kl_equivalence_eq28_30(discrete_res):
    assert discrete_res.rlhf_kl_eq_max_diff < 1e-6


def test_conditional_tilting_eq11(discrete_res):
    assert discrete_res.cond_tilting_eq11_max_diff < 1e-6


def test_weighted_pkl_identity_and_theorem1_eq4_10(discrete_res):
    assert discrete_res.eq5_vs_eq10_diff < 1e-6
    assert abs(discrete_res.eq4_at_optimum) < 1e-12
    assert abs(discrete_res.eq5_at_optimum) < 1e-12
    assert discrete_res.eq4_away_from_optimum > 0.01
    assert discrete_res.eq5_away_from_optimum > 0.01


def test_score_function_gradient_and_partition_cancellation_eq17_20(discrete_res):
    assert discrete_res.eq17_vs_eq20_grad_max_diff < 1e-6


def test_pkl_optimization_converges_to_exact_rlhf_optimum(discrete_res):
    assert discrete_res.final_kl_to_q < 1e-5
    assert discrete_res.final_tv_max_prob_diff < 1e-3


def test_mc_index_sampling_unbiasedness(discrete_res):
    assert discrete_res.mc_index_grad_l2_rel_err < 0.05


def test_augmented_sequence_mask_exact_for_1_layer(mask_res):
    assert mask_res.one_layer_aug_vs_exact_max_diff < 1e-5


def test_augmented_sequence_mask_diverges_for_2_layers(mask_res):
    assert mask_res.two_layer_aug_vs_exact_max_diff > 1e-3


def test_pkl_u_interpolates_d1_and_full_pkl_eq31(mask_res):
    assert mask_res.pkl_u_all_vs_d1_max_diff < 1e-6
    assert mask_res.pkl_u_singleton_vs_full_pkl_max_diff < 1e-6


def test_pkl_t_zero_leakage_multilayer_eq32_33(mask_res):
    assert mask_res.pkl_t_two_layer_non_ui_max_grad == 0.0
    assert mask_res.pkl_t_two_layer_ui_max_grad > 1e-3


def test_grpo_advantage_normalization_eq1():
    adv = compute_grpo_advantage(torch.tensor([0.0, 1.0, 0.5, 1.5]))
    assert abs(float(adv.mean().item())) < 1e-6
    assert abs(float(adv.std(unbiased=True).item()) - 1.0) < 1e-5

    zero_var = compute_grpo_advantage(torch.tensor([1.0, 1.0, 1.0, 1.0]))
    assert torch.allclose(zero_var, torch.zeros(4))


def test_prompt_perturbation_rate():
    set_seed(42)
    x = torch.randint(0, 15, (1000, 10))
    unchanged = perturb_prompt(x, mask_token_id=15, p_drop=0.0)
    assert torch.equal(unchanged, x)

    perturbed = perturb_prompt(x, mask_token_id=15, p_drop=0.15)
    rate = float((perturbed == 15).float().mean().item())
    assert 0.135 <= rate <= 0.165


def test_eq14_clipping_and_kl_behavior():
    logp_ref = torch.tensor([[-1.0, -1.5, -2.0], [-1.2, -0.8, -1.7]])
    adv = torch.tensor([1.0, -1.0])

    loss_same, diag_same = compute_eq14_loss(
        logp_theta=logp_ref.clone().requires_grad_(True),
        logp_denom=logp_ref,
        logp_ref=logp_ref,
        advantages=adv,
        clip_eps=0.2,
        beta=0.04,
    )
    assert math.isfinite(float(loss_same.item()))
    assert abs(diag_same["mean_ratio"] - 1.0) < 1e-6
    assert diag_same["clipped_frac"] == 0.0
    assert abs(diag_same["mean_kl"]) < 1e-6

    # Shift logp_theta substantially so ratio exceeds [0.8, 1.2]
    logp_shifted = (logp_ref + 0.5).requires_grad_(True)
    loss_shift, diag_shift = compute_eq14_loss(
        logp_theta=logp_shifted,
        logp_denom=logp_ref,
        logp_ref=logp_ref,
        advantages=adv,
        clip_eps=0.2,
        beta=0.04,
    )
    assert math.isfinite(float(loss_shift.item()))
    assert diag_shift["clipped_frac"] == 1.0
    assert diag_shift["mean_kl"] > 0.0


@pytest.mark.parametrize("method", ["d1", "PKL", "PKL+", "PKL-MC", "PKL-U", "PKL-T"])
def test_algorithm1_real_training_steps_all_variants(method):
    trace = run_algorithm1_steps(method=method, num_steps=5, seed=42)
    assert len(trace.losses) == 5
    assert all(math.isfinite(v) for v in trace.losses)
    assert any(g > 0.0 for g in trace.grad_norms)
    assert any(u > 0.0 for u in trace.param_update_norms)
    assert trace.kls[0] == 0.0
    assert trace.kls[-1] > 0.0
