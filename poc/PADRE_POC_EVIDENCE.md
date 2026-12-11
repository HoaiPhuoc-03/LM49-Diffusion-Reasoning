# PADRE Proof-of-Concept Verification Evidence

**Owner:** Phong  
**Phase:** GĐ1 – Research & Design  
**Branch:** `phong/research/padre-review`  
**Primary Reference:** Shiv Shankar (2026), *PADRE: Pseudo-Likelihood Training for Reasoning Diffusion Language Models* (EACL 2026, pp. 5514–5529), [2026.eacl-long.257.pdf](file:///d:/Downloads/Personal%20Flies/School/NM_XLNNTN/Project_CK/LM49-Diffusion-Reasoning/docs/2026.eacl-long.257.pdf).  
**Related Files:** [padre_poc.py](file:///d:/Downloads/Personal%20Flies/School/NM_XLNNTN/Project_CK/LM49-Diffusion-Reasoning/poc/scripts/padre_poc.py), [test_padre_poc.py](file:///d:/Downloads/Personal%20Flies/School/NM_XLNNTN/Project_CK/LM49-Diffusion-Reasoning/poc/scripts/test_padre_poc.py).

## 1. Execution Environment

- **OS:** Windows (`win32`)
- **Python:** `3.14.0`
- **PyTorch:** `2.15.0+cpu` (`cuda: False`)
- **Pytest:** `9.2.0`
- **Random Seed:** `42` (deterministic CPU execution)

## 2. Reproduction Commands

```powershell
python poc/scripts/padre_poc.py
python -m pytest -v poc/scripts/test_padre_poc.py
```

## 3. Summary of Verified Mathematical Identities & Mechanisms

| Check | PADRE Reference | What Was Verified | Observed Result |
|---|---|---|---|
| **1A** | Sec. 4.1, Sec. 8.3 (Eqs. 2–3, 26–30) | $J_\beta(\pi_\theta) = \mathbb{E}[r] - \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) = -\beta(D_{\text{KL}}(\pi_\theta \| q) - \log Z)$ on $\mathcal{V}^L$ ($V=3, L=3, \beta=0.5$); notes minor sign typo (`+ log Z` printed in Eq. 30) does not affect optimization | Max abs diff: `1.180e-16` |
| **1B** | Sec. 4.2 (Eq. 11) | Conditional exponential tilting $q(y^i \mid y^{-i}) = \pi_{\text{ref}}(y^i \mid y^{-i})\exp(r(y)/\beta)/Z(y^{-i})$ matches $q(y)/q(y^{-i})$ | Max abs diff: `2.220e-16` |
| **1C** | Sec. 4.2 (Eqs. 4–10, Theorem 1) | Weighted conditional KL (Eq. 5) equals expectation $J_{\text{PKL}}$ (Eq. 10); both vanish at $\pi_\theta = q$ and are strictly positive away from $q$ | Eq. 5 vs Eq. 10 diff: `0.000e+00`; Eq. 4 opt=`0.000e+00` / away=`19.052117`; Eq. 5 opt=`0.000e+00` / away=`2.079748` |
| **1D** | Sec. 4.2 & Sec. 8.1 (Eqs. 13, 17–20) | Autograd gradient of stop-grad conditional KL (Eq. 17) equals Eq. 20 score-function gradient computed without $Z$ or $Z(y^{-i})$ | Max abs grad diff: `1.041e-16` |
| **1E** | Sec. 4.1–4.2 (Theorem 1 + Eq. 20) | Optimizing $\theta$ from $\pi_{\text{ref}}$ for 600 Adam steps using only the partition-free Eq. 20 gradient converges to exact RLHF Boltzmann optimum $q$ | Final $D_{\text{KL}}(\pi_\theta \| q) = 6.014\times 10^{-6}$; $\max_y |\pi_\theta(y)-q(y)| = 4.146\times 10^{-4}$ |
| **1F** | Sec. 4.4 & Sec. 10 (MC index sampling) | Uniform random position sampling $i \sim \text{Uniform}\{1,\dots,L\}$ scaled by $L$ ($N=2000$) yields an unbiased estimator of the full Eq. 20 gradient | Max abs diff: `2.107e-03`; rel $L_2$ error: `7.598e-03` |
| **2A** | Sec. 4.4 (Augmented sequence $\tilde{x}$ + mask $\mathcal{M}$) | Single-pass forward on $x \oplus y^{1:L} \oplus m^{L+1:2L}$ with tied `pos(L+i)=pos(i)` and Constraints (A)–(B) matches $L$ separate leave-one-out passes in a 1-layer Transformer | Max abs logit diff: `2.384e-07` |
| **2B** | Sec. 4.4 (Multi-layer caveat) | In a 2-layer Transformer, intermediate attention between $y^j$ and $y^i$ breaks exactness of the single-pass augmented mask | Max abs logit diff: `1.599e-02` |
| **2C** | Sec. 9.2 (Eq. 31, PKL-U) | PKL-U reduces identically to `d1` mean-field when $U=\{1,\dots,L\}$ and to full `PKL` when $|U|=1$ over all positions | vs `d1`: `0.000e+00`; vs full `PKL`: `0.000e+00` |
| **2D** | Sec. 4.4 & Sec. 9.2 (Eqs. 32–33, PKL-T) | Trajectory-aligned attention masking in a 2-layer Transformer enforces zero gradient leakage from $j \notin U_i$ (including $j=i$ and later-unmasked tokens) | Non-$U_i$ max grad: `0.000e+00`; active $U_i$ max grad: `3.883e-02` |
| **3A** | Sec. 2 (Eq. 1, GRPO advantage) | Group reward normalization yields mean `0` and std `1`, and safely outputs zeros when group variance is zero | Mean: `0.000e+00`; Std: `1.000000` |
| **3B** | Sec. 4.4 & Sec. 9.1 (Prompt perturbation) | Independent prompt token masking at $p_{\text{drop}}=0.15$ over 10,000 tokens matches target rate | Observed mask rate: `0.1551` |
| **3C** | Sec. 4.2, Alg. 1 (Eq. 14 training steps) | 5 real AdamW ($\beta_1=0.9, \beta_2=0.99$) steps of Algorithm 1 on a 2-layer `TinyMaskedDiffusionTransformer` ($K=4, L=6, G=4$) produce finite losses, non-zero updates, and growing KL from `0.0` | All 6 variants (`d1`, `PKL`, `PKL+`, `PKL-MC`, `PKL-U`, `PKL-T`) verified |

## 4. Verbatim Command Output

### 4.1 `python poc/scripts/padre_poc.py`

```text
========================================================================
PADRE (Shankar, EACL 2026) - Proof-of-Concept Mathematical Verification
========================================================================
PyTorch: 2.15.0+cpu | Device: cpu | Seed: 42

[Part 1] Exact Discrete Sequence Space (V=3, L=3, |V^L|=27, beta=0.5)
  1A. RLHF <-> KL(pi||q) identity max diff (Eqs. 28-30): 1.180e-16
  1B. Conditional tilting max diff (Eq. 11):             2.220e-16
  1C. Weighted KL Eq.5 vs J_PKL Eq.10 diff:              0.000e+00
      Eq.4 at optimum=0.000e+00 | away=19.052117
      Eq.5 at optimum=0.000e+00 | away=2.079748
  1D. Eq.17 stop-grad KL vs Eq.20 no-Z grad max diff:    1.041e-16
  1E. Final KL(pi_theta || q) after 600 steps:           6.014e-06
      Final max |pi_theta(y) - q(y)|:                    4.146e-04
  1F. MC index sampling (N=2000) grad max diff:          2.107e-03
      MC index sampling rel L2 error:                    7.598e-03

[Part 2] Masked Diffusion Transformer & Attention Mask (Sec. 4.4, 9.2)
  2A. 1-layer augmented mask vs L passes max diff:       2.384e-07
  2B. 2-layer augmented mask leakage max diff:           1.599e-02
  2C. PKL-U (U=[0..L-1]) vs d1 max diff (Eq. 31):        0.000e+00
      PKL-U (|U|=1) vs full PKL max diff (Eq. 31):       0.000e+00
  2D. PKL-T 2-layer non-U_i max grad (Eqs. 32-33):       0.000e+00
      PKL-T 2-layer U_i max grad (active context):       3.883e-02

[Part 3] GRPO Advantage, Prompt Perturbation & Algorithm 1 (5 steps/method)
  3A. GRPO adv mean=0.000e+00, std=1.000000
  3B. Prompt perturbation (p_drop=0.15, 10k tokens) rate:  0.1551
  3C. d1     | step0_kl=0.00e+00 -> step4_kl=1.889e-03 | mean_grad_norm=5.4776 | mean_update_norm=0.0319 | 13.70 ms/step
  3C. PKL    | step0_kl=0.00e+00 -> step4_kl=1.527e-03 | mean_grad_norm=5.4714 | mean_update_norm=0.0322 | 23.86 ms/step
  3C. PKL+   | step0_kl=0.00e+00 -> step4_kl=1.276e-03 | mean_grad_norm=4.1722 | mean_update_norm=0.0315 | 36.16 ms/step
  3C. PKL-MC | step0_kl=0.00e+00 -> step4_kl=7.239e-04 | mean_grad_norm=10.5251 | mean_update_norm=0.0320 | 17.48 ms/step
  3C. PKL-U  | step0_kl=0.00e+00 -> step4_kl=1.025e-03 | mean_grad_norm=2.2604 | mean_update_norm=0.0310 | 17.38 ms/step
  3C. PKL-T  | step0_kl=0.00e+00 -> step4_kl=1.418e-03 | mean_grad_norm=5.4986 | mean_update_norm=0.0322 | 18.81 ms/step
```

### 4.2 `python -m pytest -v poc/scripts/test_padre_poc.py`

```text
============================= test session starts =============================
platform win32 -- Python 3.14.0, pytest-9.2.0, pluggy-1.7.0 -- C:\Python314\python.exe
cachedir: .pytest_cache
rootdir: D:\Downloads\Personal Flies\School\NM_XLNNTN\Project_CK\LM49-Diffusion-Reasoning
configfile: pyproject.toml
plugins: anyio-4.13.0, platformdirs-4.14.5
collecting ... collected 19 items

poc/scripts/test_padre_poc.py::test_rlhf_kl_equivalence_eq28_30 PASSED   [  5%]
poc/scripts/test_padre_poc.py::test_conditional_tilting_eq11 PASSED      [ 10%]
poc/scripts/test_padre_poc.py::test_weighted_pkl_identity_and_theorem1_eq4_10 PASSED [ 15%]
poc/scripts/test_padre_poc.py::test_score_function_gradient_and_partition_cancellation_eq17_20 PASSED [ 21%]
poc/scripts/test_padre_poc.py::test_pkl_optimization_converges_to_exact_rlhf_optimum PASSED [ 26%]
poc/scripts/test_padre_poc.py::test_mc_index_sampling_unbiasedness PASSED [ 31%]
poc/scripts/test_padre_poc.py::test_augmented_sequence_mask_exact_for_1_layer PASSED [ 36%]
poc/scripts/test_padre_poc.py::test_augmented_sequence_mask_diverges_for_2_layers PASSED [ 42%]
poc/scripts/test_padre_poc.py::test_pkl_u_interpolates_d1_and_full_pkl_eq31 PASSED [ 47%]
poc/scripts/test_padre_poc.py::test_pkl_t_zero_leakage_multilayer_eq32_33 PASSED [ 52%]
poc/scripts/test_padre_poc.py::test_grpo_advantage_normalization_eq1 PASSED [ 57%]
poc/scripts/test_padre_poc.py::test_prompt_perturbation_rate PASSED      [ 63%]
poc/scripts/test_padre_poc.py::test_eq14_clipping_and_kl_behavior PASSED [ 68%]
poc/scripts/test_padre_poc.py::test_algorithm1_real_training_steps_all_variants[d1] PASSED [ 73%]
poc/scripts/test_padre_poc.py::test_algorithm1_real_training_steps_all_variants[PKL] PASSED [ 78%]
poc/scripts/test_padre_poc.py::test_algorithm1_real_training_steps_all_variants[PKL+] PASSED [ 84%]
poc/scripts/test_padre_poc.py::test_algorithm1_real_training_steps_all_variants[PKL-MC] PASSED [ 89%]
poc/scripts/test_padre_poc.py::test_algorithm1_real_training_steps_all_variants[PKL-U] PASSED [ 94%]
poc/scripts/test_padre_poc.py::test_algorithm1_real_training_steps_all_variants[PKL-T] PASSED [100%]

======================== 19 passed, 1 warning in 9.14s ========================
```

*(Warning is a benign deprecation notice from `anyio` `4.13.0` plugin for `pytest` 10 compatibility, unrelated to `test_padre_poc.py`.)*

## 5. Honest Scope Note

This PoC verifies PADRE's mathematical identities, score-function gradient cancellation, augmented-sequence attention mask behavior (1-layer vs. multi-layer), PKL-U/PKL-T conditional formulations, and real Algorithm 1 parameter updates on small synthetic discrete spaces and a 2-layer CPU transformer. It does **not** evaluate LLaDA-8B on GSM8K, MATH, MATH500, HumanEval, or MBPP (which require GPU/VRAM feasibility checks and Phase 2 training runs).
