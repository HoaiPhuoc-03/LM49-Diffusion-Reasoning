# METHOD_CHECKS — Method Implementation & Sampled PKL (Parts A, B & C)

**Owner:** Phong (`phong/feature/token-estimators`)  
**Dataset:** `openai/gsm8k` (`main`, commit `e53f048856ff4f594e959d75785d2c2d37b678ee`) from `src/lm49/datasets/gsm8k-main-prepared/`  
**Target GPU Model (E5 / Production):** `GSAI-ML/LLaDA-8B-Instruct` (`08b83a6feb34df1a6011b80c3c00c7563e963b07`, NF4 4-bit, FP16 compute, LoRA `r=32`, `alpha=64`, targets `q_proj`, `k_proj`, `v_proj`, `up_proj`)  
**Reference PoC Preserved:** `poc/scripts/padre_poc.py` (unmodified)

---

## 1. Formula & Implementation Checks (Part B)

All automated checks live in `tests/test_sampled_pkl.py`, `tests/test_mean_field.py`, `tests/test_policy_loss.py`, and `tests/test_phong_method_checks.py`.

| Check | Test / Module | Condition Verified | Observed Result |
| --- | --- | --- | --- |
| Explicit single-token masking parity (2-layer Transformer) | `test_explicit_single_token_masking_equivalence_2layer_transformer` | `SampledPKLEstimator` (`K >= L`) vs explicit leave-one-out loop on `TinyLoRAMaskedDiffusionLM` (`log_probs` and LoRA gradients) | PASS (`atol=1e-5`) |
| Mean-field parity & distinction | `test_mean_field_matches_explicit_all_masked_and_differs_from_pkl` | `MeanFieldEstimator` matches explicit all-completion masking and differs from leave-one-out `SampledPKLEstimator` when $L=3$ | PASS (`atol=1e-5`) |
| Known logits & target swap invariance | `test_known_logits_and_target_swap_invariance` | Log-prob matches `F.log_softmax(logits)[target]`; swapping target at masked position leaves masked input and logits unchanged | PASS (`atol=1e-6`) |
| Padding invariance (attention-masked 2-layer Transformer) | `test_padding_invariance_real_attention_transformer` | Right-padding (`attention_mask=0`) preserves `log_probs`, `policy_loss`, and LoRA gradients | PASS (`atol=1e-5`) |
| Empty completions & all-empty batch | `test_empty_completions_*` | Empty completions excluded and counted; all-empty batch skips forward pass and returns `has_valid_completions=False, skip_reason="empty_batch"` | PASS |
| Sampling bounds ($K < L$, $K = L$, $K > L$) | `test_uniform_distinct_sampling_when_k_less_than_l`, `test_single_token_masking_and_exclusions` | Samples $\min(K, L)$ distinct positions uniformly without replacement; excludes prompt, pad, EOS, mask, and special tokens (including `pad_token_id == eos_token_id`) | PASS |
| Clipping for both advantage signs | `test_ratio_and_clipping_for_both_advantage_signs` | Verifies $A > 0$ and $A < 0$ across $\rho < 1-\epsilon$, $1-\epsilon \le \rho \le 1+\epsilon$, and $\rho > 1+\epsilon$; checks active clip gradients are zero | PASS (`atol=1e-5`) |
| Two-level averaging | `test_two_level_averaging_gives_equal_weight_per_completion` | Equal weight per valid completion (lengths `1` and `3` average as `(1.0 + 5.0)/2 = 3.0`, not `4.0`) | PASS |
| **PKL-MC no-$L$-scaling regression** | `test_pkl_mc_no_length_scaling_regression_L4_ratio_1_1` | With $L=4$ and per-token ratio $1.1$ ($K \in \{1, 2\}$), pre-clipping ratio stays `1.1` (not $1.1^4 = 1.4641$) | PASS (`atol=1e-5`) |
| Rollout reuse, snapshot & LoRA gradients ($\mu = 2$) | `test_rollout_reuse_lora_snapshot_and_gradients` | Reuses exact `plan`, `positions`, `targets`, `old_logp`; epoch 0 gives `mean_ratio == 1.0`, frozen base has `grad=None`, LoRA updates; epoch 1 gives `ratio != 1.0` | PASS |
| Callable `forward_logits()` integration | `test_forward_logits_callable_and_microbatch_profile` | `score_plan(forward_logits, plan)` accepts a plain callable matching Thi's `forward_logits(input_ids, attention_mask)` contract | PASS |
| Prepared GSM8K integrity | `test_real_gsm8k_prepared_dataset_integrity` | Verifies `7453` train / `20` dev / `1319` test, commit SHA, zero train/dev overlap, and zero gold leakage in prompts | PASS |
| Adapter save/reload roundtrip | `test_cpu_pilot_training_and_adapter_reload_roundtrip` | Reloads adapter into clean base model; verifies SHA-256, `run_id`, and `max_abs_logit_diff == 0.0` | PASS |

> **Regression note on `poc/scripts/padre_poc.py`:** Line 844 of the Phase 1 PoC computes `eval_pkl_u_log_probs(...) * float(L)` to scale the Monte-Carlo surrogate sum. The Phase 1 PoC file is preserved unchanged for provenance. In Phase 2 production code (`src/lm49/methods/`), `log_probs` are **never** multiplied by $L$ before computing $\rho_i = \exp(\ell_{\theta, i} - \ell_{\mathrm{old}, i})$; instead, the regression test verifies that $L=4$ with true ratio $1.1$ produces $\rho_i = 1.1$.

### Microbatch Profiling (`measure_microbatch_profile`, CPU)

Measured on `TinyLoRAMaskedDiffusionLM` (`vocab_size=260, d_model=64, n_heads=4, n_layers=2, lora_rank=8`), batch of 4 sequences (length 64, prompt length 48), `SampledPKLEstimator` (`K=2`, 8 masked rows / 8 scored tokens):

| `microbatch_size` | Rows | Scored Tokens | Elapsed (ms) | Peak Memory (`cpu_tracemalloc`, MiB) | `max_abs_logp_diff` vs `None` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `None` (full) | 8 | 8 | 4.62 | 0.0063 | `0.000e+00` |
| `4` | 8 | 8 | 5.02 | 0.0079 | `4.768e-07` |
| `2` | 8 | 8 | 9.87 | 0.0094 | `4.768e-07` |
| `1` | 8 | 8 | 24.66 | 0.0126 | `4.768e-07` |

Log-probabilities agree across all microbatch sizes within single-precision floating-point noise ($\le 4.77 \times 10^{-7}$). On CPU, smaller microbatches add Python/dispatch overhead with negligible memory change; on Kaggle T4 (E5), `microbatch_size=1` or `2` trades minor forward-pass overhead for substantial peak activation VRAM savings and should be re-measured with `measure_microbatch_profile` on CUDA (`memory_backend='cuda_max_allocated'`).

---

## 2. Equations Actually Used (Part C)

Let prompt $x$ and completion $y = (y_1, \dots, y_T)$ be concatenated into a single sequence of length $S$, and let $\mathcal{V}(y) \subseteq \{0, \dots, S-1\}$ be the set of valid completion content positions excluding prompt, padding, EOS, `mask_token_id`, and special tokens, with $L = |\mathcal{V}(y)|$.

1. **Sampled PKL conditional log-probability:** Uniformly sample $m = \min(K, L)$ distinct positions $\mathcal{S}(y) \subseteq \mathcal{V}(y)$ without replacement. For each $i \in \mathcal{S}(y)$, form a **separate** copy masking **only** position $i$:
   $$\ell^{\mathrm{PKL}}_{\theta, i}(y \mid x) = \log \operatorname{softmax}\!\left(f_\theta\!\left(\tilde{s}^{(i)}\right)_i\right)_{y_i}, \qquad \tilde{s}^{(i)}_j = \begin{cases} \texttt{[MASK]} & j = i, \\ s_j & j \neq i. \end{cases}$$

2. **Mean-Field one-step conditional log-probability (Adapted Diffu-GRPO):** In a **single** copy per completion, mask all valid content positions simultaneously while keeping prompt, padding, EOS, and special tokens unmasked:
   $$\ell^{\mathrm{MF}}_{\theta, i}(y \mid x) = \log \operatorname{softmax}\!\left(f_\theta\!\left(\tilde{s}^{(\mathcal{V})}\right)_i\right)_{y_i}, \qquad \tilde{s}^{(\mathcal{V})}_j = \begin{cases} \texttt{[MASK]} & j \in \mathcal{V}(y), \\ s_j & j \notin \mathcal{V}(y). \end{cases}$$

3. **Group-normalized GRPO advantage:** For a group of $G$ rollouts with binary correctness rewards $r_1, \dots, r_G \in \{0, 1\}$ from `lm49.training.rewards.math_reward`:
   $$A_b = \begin{cases} 0 & \text{if } \operatorname{std}(r) < \varepsilon_{\mathrm{adv}}, \\ \dfrac{r_b - \bar{r}}{\operatorname{std}(r) + \varepsilon_{\mathrm{adv}}} & \text{otherwise.} \end{cases}$$

4. **Importance ratio (rollout snapshot $\theta_{\mathrm{old}}$) and clipped policy loss:** With $\ell_{\mathrm{old}, i}$ and $A_b$ detached, and optional log-ratio clamp for numerical stability:
   $$\rho_{b, i} = \exp\!\left(\operatorname{clamp}\!\left(\ell_{\theta, b, i} - \ell_{\mathrm{old}, b, i},\ -c,\ c\right)\right)$$
   $$\mathcal{L}_{b, i} = -\min\!\left(\rho_{b, i} A_b,\ \operatorname{clip}(\rho_{b, i},\ 1 - \epsilon,\ 1 + \epsilon) A_b\right)$$

5. **Two-level completion-then-batch mean:** Let $\mathcal{B}_+$ be completions with at least one valid scored position ($\mathcal{S}_b \neq \emptyset$):
   $$\mathcal{L}_{\mathrm{policy}} = \frac{1}{|\mathcal{B}_+|} \sum_{b \in \mathcal{B}_+} \left(\frac{1}{|\mathcal{S}_b|} \sum_{i \in \mathcal{S}_b} \mathcal{L}_{b, i}\right)$$
   Empty completions ($b \notin \mathcal{B}_+$) are counted and excluded; if $\mathcal{B}_+ = \emptyset$, the step is skipped (`skip_reason="empty_batch"`).

---

## 3. Two-Estimator Architecture Diagram

```mermaid
flowchart TD
    Prompt["GSM8K Train Prompt (no gold)"] --> Rollout["Rollout Group (G completions)"]
    Rollout --> Reward["math_reward (0/1) & group_advantages"]
    Rollout --> Batch["RolloutBatch (input_ids, attention_mask, prompt_lengths)"]
    Batch --> Filter["compute_valid_completion_mask (drop prompt/pad/EOS/mask/special)"]
    Filter --> Choice{"build_plan(estimator)"}
    Choice -->|"sampled_pkl"| PKL["SampledPKLEstimator: min(K,L) copies, 1 token masked per copy"]
    Choice -->|"mean_field"| MF["MeanFieldEstimator: 1 copy, all valid completion tokens masked"]
    PKL --> Plan["MaskedEvaluationBatch (row_indices, completion_ids, positions, targets)"]
    MF --> Plan
    Plan --> Old["score_plan(snapshot) -> old_logp (detached)"]
    Plan --> Cur["score_plan(current via forward_logits) -> current_logp"]
    Old --> Loss["compute_policy_loss_from_scores (ratio, clip, 2-level mean)"]
    Cur --> Loss
    Reward --> Loss
    Loss --> Update["Backward & LoRA Update (q/k/v/up_proj)"]
```

---

## 4. Differences from PADRE (Shankar, EACL 2026) and Limitations

| Dimension | PADRE (Shankar, EACL 2026) | LM49 Sampled PKL (Phase 2) |
| --- | --- | --- |
| Conditional masking | Augmented sequence $x \oplus y \oplus [\texttt{MASK}]^L$ with custom attention mask (exact at 1 layer; leaks at 2+ layers) | Explicit single-token masked copies (zero multi-layer leakage at arbitrary depth) |
| Importance-ratio denominator | Reference policy $\pi_{\mathrm{ref}}$ in Eq. (14) | Rollout snapshot $\pi_{\mathrm{old}}$ fixed across $\mu$ reuse steps |
| KL regularization | Conditional KL term ($\beta > 0$) | Optional frozen $\pi_{\mathrm{ref}}$ KL; set `kl_coef=0.0` and `weight_decay=0.0` in E5 to isolate reward gradient |
| Prompt perturbation | Random prompt token masking (`PKL+`, $p_{\mathrm{drop}} = 0.15$) | Disabled (`p_drop = 0.0`) so Sampled PKL and Adapted Diffu-GRPO share clean prompts |
| Length scaling | Full sum over $L$ positions (or $\times L$ MC scaling) | Two-level mean (per-completion mean, then batch mean); no $\times L$ multiplication before $\exp$ |
| Reward | Task-specific / composite | Binary numeric correctness (`lm49.training.rewards.math_reward`) |

**Limitations of this local run:**
- This machine has **CPU only** (`torch 2.15.0+cpu`, CUDA unavailable) and does not have `transformers`, `peft`, `bitsandbytes`, or `accelerate` installed.
- Therefore, the full `GSAI-ML/LLaDA-8B-Instruct` NF4/LoRA training run **must** be executed on Kaggle T4 (with Thi's `src/lm49/models/llada.py` and Phước's `src/lm49/training/trainer.py`). The CLI (`scripts/train_sampled_pkl.py --backend llada`) fails cleanly when GPU packages are absent and records the exact production config in `configs/sampled_pkl.yaml`.
- The CPU pilot below uses a tiny untrained 2-layer byte-level `TinyLoRAMaskedDiffusionLM` (`122,496` total / `9,216` trainable LoRA params) on real GSM8K examples to verify the complete data -> rollout -> reward -> `build_plan` -> `score_plan` -> `compute_policy_loss_from_scores` -> save/reload -> paired dev evaluation pipeline without fabricating any data or rewards.

---

## 5. Sampled PKL CPU Pilot, Adapter Handoff & Logs

**Command executed:**
```powershell
$env:PYTHONPATH="src"
python scripts/train_sampled_pkl.py --backend tiny_lora --num-prompts 8 --seed 42 --run-id pkl_cpu_pilot_20261220 --verify-reload
```

| Field | Value |
| --- | --- |
| `run_id` | `pkl_cpu_pilot_20261220` |
| `dataset` / `config` | `openai/gsm8k` / `main` |
| `dataset_commit` | `e53f048856ff4f594e959d75785d2c2d37b678ee` |
| `train_split_count_used` / `dev_split_count` | `8` / `20` (disjointness verified) |
| `seed` / `G` / `K` / `mu` / `clip_eps` | `42` / `2` / `1` / `2` / `0.2` |
| `total_params` / `trainable_params` (LoRA) | `122,496` / `9,216` (`q_proj`, `k_proj`, `v_proj`, `up_proj`) |
| `signal_groups` / `uniform_groups` / `real_updates` | `0` / `8` / `0` (honest zero signal from untrained random byte LM; uniform reward `0` yields advantage `0`) |
| `total_train_seconds` / `peak_mem_mib` | `0.592 s` / `0.200 MiB` (`cpu_tracemalloc`) |
| `adapter_dir` | `outputs/sampled_pkl/pkl_cpu_pilot_20261220/adapter` |
| `adapter_sha256` | `167d94409be6d27bba688bd198f2d9667bbdbd25e4aac10eae83faf6f977ea30` |
| `reload_check` (for Kiệt) | `passed=true`, `run_id` matched, `max_abs_logit_diff=0.0` |
| `base_dev_accuracy` / `pkl_dev_accuracy` | `0.0` (0/20) / `0.0` (0/20) |
| `dev_paired_comparison` | `both_correct=0, both_wrong=20, fixed=0, regressed=0, delta_pp=0.0` |

**Artifacts written:** `train_log.jsonl`, `summary.json`, `base_dev_predictions.jsonl`, `pkl_dev_predictions.jsonl`, `dev_paired_comparison.json`, and `adapter/{adapter_weights.pt, adapter_config.json, run_metadata.json}`.

**Production Kaggle T4 command (once Thi/Phước branches are merged on GPU):**
```bash
PYTHONPATH=src python scripts/train_sampled_pkl.py \
  --backend llada \
  --config configs/sampled_pkl.yaml \
  --dataset-dir src/lm49/datasets/gsm8k-main-prepared \
  --run-id pkl_llada_t4_s42
```

---

## 6. Cross-Reading of Real GSM8K Dev Examples

Because the untrained CPU pilot produces `0/20` parseable outputs (no reasoning signal yet), the qualitative error breakdown below uses the **real Base `LLaDA-8B-Instruct` E3 generations** evaluated directly against the pinned `src/lm49/datasets/gsm8k-main-prepared/dev.jsonl` references (20 dev IDs: `g128` vs `g256` token budgets):

- **Paired summary (`g128` vs `g256`):** `both_correct = 12`, `both_wrong = 1`, `fixed (wrong→right) = 5`, `regressed (right→wrong) = 2`, **`delta_pp = +15.0` pp** (`14/20 → 17/20`).

| Dev ID | Gold | `g128` Pred (OK?) | `g256` Pred (OK?) | Observed Error Category & Concrete Diagnosis |
| --- | ---: | --- | --- | --- |
| `main/train/665` | `24` | `14` (✗, `fmt_fail=True`, `src=boxed`) | `24` (✓, `src=answer_tag`) | **Reasoning/arithmetic omission + format error:** `g128` computes `3×2=6`, `50-6=34` (instead of `44`), yielding `14`, and outputs malformed `<>answer>`. `g256` corrects both arithmetic and tags. |
| `main/train/702` | `27` | `20` (✗, `fmt_fail=True`, `src=answer_tag_unclosed`) | `27` (✓, `src=answer_tag`) | **Double-counting + format error:** `g128` subtracts `$7` (`55-7=48`), computes `3×7=21`, then subtracts `7+21=28` from `48` (`=20`) and omits `</answer>`. `g256` computes `48-21=27` cleanly. |
| `main/train/957` | `240` | `12` (✗, `src=answer_tag`) | `60` (✗, `src=answer_tag`) | **Unit / rate conversion error (both wrong):** Both get `3×60=180` coals, but `g128` stops at `180/15=12` (number of 20-minute intervals, missing `×20`), while `g256` miscomputes `180 / (15 per 20 min)` as `120/20 = 60` minutes. |
| `main/train/3272` | `1800` | `2220` (✗, `fmt_fail=True`, `src=boxed`) | `1800` (✓, `src=answer_tag_unclosed`) | **Unit scaling error + tag noise:** `g128` subtracts `1` gal/**flush** from `75` gal/**day** (`74×30=2220`). `g256` correctly multiplies `1×15=15` (`60×30=1800`), though it emits `</answer>` before `<answer>`. |
| `main/train/4880` | `10` | `10` (✓, `src=answer_tag`) | `20` (✗, `src=answer_tag`) | **Lucky wrong reasoning vs misread constraint:** `g128` miscalculates total money as `1.25×20=25` yet outputs `10.00`. `g256` misreads "split an order of cheese fries" as each person buying fries (`3+5+8=16`, `×2=32`, giving cousin `$20`). |
| `main/train/5493` | `6` | `6` (✓, `fmt_fail=True`, `src=answer_tag_unclosed`) | `0` (✗, `src=answer_tag`) | **Simple arithmetic slip (regression):** `g128` computes `40-5=35` correctly (missing `</answer>`). `g256` writes `40-5=25`, propagating through `3/5×25=15` to `15-15=0`. |
| `main/train/6274` | `9474` | `9668` (✗, `src=answer_tag`) | `9474` (✓, `src=answer_tag`) | **Entity-attribute mix-up:** `g128` lists flower bed areas as `100, 120, 56, 56` (duplicating `56` instead of `100` for two `4×25` beds). `g256` enumerates `100+100+120+56=376` and gets `9474`. |
| `main/train/6404` | `10` | `12` (✗, `src=answer_tag`) | `10` (✓, `src=answer_tag`) | **Arithmetic slip:** `g128` computes `4×0.25` as `1.50` (`1.50+1.50=3.00 → 18/1.5=12`). `g256` computes `4×0.25=1.00` (`2.50×6=15 → 15/1.5=10`). |

These Base failure modes directly motivate Sampled PKL RL post-training on GSM8K: the parser extracts `40/40` responses without parser errors, while **arithmetic slips (`665`, `5493`, `6404`), unit/rate conversions (`957`, `3272`), and constraint misreads (`702`, `4880`, `6274`)** dominate the gap. Note that `main/train/4880` (`g128`) also illustrates reward hacking / lucky correctness under outcome-only binary rewards, which should be tracked during qualitative ACL error analysis with Kiệt.

---

## 7. Reproducibility Commands

```powershell
# All CPU unit & integration tests (44 tests)
$env:PYTHONPATH="src"
python -m unittest discover -s tests -v
python -m pytest tests -v

# Sampled PKL CPU pilot on real prepared GSM8K data + adapter reload verification
python scripts/train_sampled_pkl.py --backend tiny_lora --num-prompts 8 --seed 42 --run-id pkl_cpu_pilot_20261220 --verify-reload
```
