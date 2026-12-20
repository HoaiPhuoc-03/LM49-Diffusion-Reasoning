# METHOD_CHECKS — Method Implementation & Sampled PKL (Parts A, B & C)

**Owner:** Phong (`phong/feature/token-estimators`)  
**Dataset:** `openai/gsm8k` (`main`, GitHub `openai/grade-school-math` @ `3101c7d5072418e28b9008a6636bde82a006892c`; prepared SHA-256: train `8c14a7ca…4384496`, dev `8d5c4a45…0f70`, test `2f49381f…2c2a`; Drive manifest commit field `e53f048856ff4f594e959d75785d2c2d37b678ee`)  
**Model (E5 / Production):** `GSAI-ML/LLaDA-8B-Instruct` @ `08b83a6feb34df1a6011b80c3c00c7563e963b07` (NF4 4-bit, compute FP16, LoRA `r=32`, `alpha=64`, targets `q_proj`, `k_proj`, `v_proj`, `up_proj`, **41,943,040** trainable fp32 parameters)  
**Cross-Branch Sources Referenced:** `origin/thi/feature/llada-runtime` (`configs/model.yaml`, `src/lm49/models/{llada,generation}.py`, `docs/phase_2/E5_AND_RUNTIME.md`), `origin/phuoc/feature/e5-integration` (`configs/{e5,train}.yaml`, `src/lm49/training/trainer.py`), and Kaggle output bundle `outputs/phase2_e5_runtime_thi-20261220T181306Z-1-001/`  
**Reference PoC Preserved:** `poc/scripts/padre_poc.py` (unmodified)

> **Branch note:** This document and Phong's method code live on `phong/feature/token-estimators` (and are integrated into `phuoc/feature/e5-integration`). `origin/thi/feature/llada-runtime` holds only Thi's runtime/model files and does not contain `src/lm49/methods/` or `docs/phase_2/METHOD_CHECKS.md`.

---

## 1. CPU Formula & Unit Verification Matrix (Part B)

All automated checks live in `tests/test_sampled_pkl.py`, `tests/test_mean_field.py`, `tests/test_policy_loss.py`, and `tests/test_phong_method_checks.py`.

| Check | Test / Module | Condition Verified | Result |
| --- | --- | --- | --- |
| Explicit single-token masking parity (2-layer Transformer) | `test_explicit_single_token_masking_equivalence_2layer_transformer` | `SampledPKLEstimator` (`K >= L`) vs explicit leave-one-out loop on `TinyLoRAMaskedDiffusionLM` (`log_probs` and LoRA gradients) | PASS (`atol=1e-5`) |
| Mean-field parity & distinction | `test_mean_field_matches_explicit_all_masked_and_differs_from_pkl` | `MeanFieldEstimator` matches explicit all-completion masking and differs from leave-one-out `SampledPKLEstimator` when $L=3$ | PASS (`atol=1e-5`) |
| Known logits & target swap invariance | `test_known_logits_and_target_swap_invariance` | Log-prob matches `F.log_softmax(logits)[target]`; swapping target at masked position leaves masked input and logits unchanged | PASS (`atol=1e-6`) |
| Padding invariance (attention-masked 2-layer Transformer) | `test_padding_invariance_real_attention_transformer` | Right-padding (`attention_mask=0`) preserves `log_probs`, `policy_loss`, and LoRA gradients | PASS (`atol=1e-5`) |
| Empty completions & all-empty batch | `test_empty_completions_*` | Empty completions excluded and counted; all-empty batch skips forward pass and returns `has_valid_completions=False, skip_reason="empty_batch"` | PASS |
| Sampling bounds ($K < L$, $K = L$, $K > L$) | `test_uniform_distinct_sampling_when_k_less_than_l`, `test_single_token_masking_and_exclusions` | Samples $\min(K, L)$ distinct positions uniformly without replacement; excludes prompt, pad, EOS, mask, and special tokens (including shared `pad_token_id == eos_token_id`) | PASS |
| LLaDA special token IDs & `content_mask` parity | `test_llada_shared_eos_pad_and_eot_exclusion` | Exact IDs (`bos=126080, eos=pad=126081, eot=126348, mask=126336`) + `Completion.content_mask` give identical valid sets $\mathcal{V}(y)$ for both estimators | PASS |
| Clipping for both advantage signs | `test_ratio_and_clipping_for_both_advantage_signs` | Verifies $A > 0$ and $A < 0$ across $\rho < 1-\epsilon$, $1-\epsilon \le \rho \le 1+\epsilon$, and $\rho > 1+\epsilon$; active clip gradients are zero | PASS (`atol=1e-5`) |
| Two-level averaging | `test_two_level_averaging_gives_equal_weight_per_completion` | Equal weight per valid completion (lengths `1` and `3` average as `(1.0 + 5.0)/2 = 3.0`, not `4.0`) | PASS |
| **PKL-MC no-$L$-scaling regression** | `test_pkl_mc_no_length_scaling_regression_L4_ratio_1_1` | With $L=4$ and per-token ratio $1.1$ ($K \in \{1, 2\}$), pre-clipping ratio stays `1.1` (not $1.1^4 = 1.4641$) | PASS (`atol=1e-5`) |
| Rollout reuse, snapshot & LoRA gradients ($\mu = 2$) | `test_rollout_reuse_lora_snapshot_and_gradients` | Reuses exact `plan`, `positions`, `targets`, `old_logp`; epoch 0 gives `mean_ratio == 1.0`, frozen base has `grad=None`, LoRA updates; epoch 1 gives `ratio != 1.0` | PASS |
| Callable `forward_logits()` & microbatch profile | `test_forward_logits_callable_and_microbatch_profile` | `score_plan(forward_logits, plan)` accepts a plain callable matching Thi's `forward_logits(input_ids, attention_mask)` contract | PASS |
| Exact microbatched gradient accumulation | `test_accumulate_policy_loss_microbatched_exact_gradient_parity` | `K=4, G=2`, `microbatch_size in (1, 2)` matches full-batch `loss`, `per_position_ratio`, `per_completion_loss`, `clip_fraction`, `active_clip_fraction`, and every LoRA grad | PASS (`atol=1e-5`) |
| Microbatched empty & alignment guard | `test_accumulate_policy_loss_microbatched_empty_and_alignment_guard` | Empty batch skips forward (`skip_reason="empty_batch"`); mismatched `old_scores` raises `ValueError` | PASS |
| Per-position score diagnostics | `test_summarize_token_scores_diagnostics` | Reports `positions`, `targets`, `log_probs`, `probs`, summary stats, and `near_certain_fraction` (plus empty-result guard) | PASS |
| Near-certain gradient attenuation | `test_near_certain_conditional_gradient_attenuation` | Peaked conditional ($p \approx 0.99997$) yields $>1000\times$ smaller logit gradient norm than uniform conditional ($p = 1/16$) | PASS |
| Prepared GSM8K integrity | `test_real_gsm8k_prepared_dataset_integrity` | Verifies `7453` train / `20` dev / `1319` test, zero train/dev overlap, and zero gold leakage in prompts | PASS |
| Adapter save/reload roundtrip (CPU pilot) | `test_cpu_pilot_training_and_adapter_reload_roundtrip` | Reloads adapter into clean base model; verifies SHA-256, `run_id`, and `max_abs_logit_diff == 0.0` | PASS |

> **Regression note on `poc/scripts/padre_poc.py`:** Line 844 of the Phase 1 PoC computes `eval_pkl_u_log_probs(...) * float(L)` for the Monte-Carlo surrogate sum. The PoC file is preserved unchanged for provenance. In Phase 2 production code (`src/lm49/methods/`), `log_probs` are **never** multiplied by $L$ before computing $\rho_i = \exp(\ell_{\theta, i} - \ell_{\mathrm{old}, i})$.

### CPU Microbatch Profile (`measure_microbatch_profile`)

Measured on `TinyLoRAMaskedDiffusionLM` (`vocab_size=260, d_model=64, n_heads=4, n_layers=2, lora_rank=8`), 4 sequences (length 64, prompt 48), `SampledPKLEstimator` (`K=2`, 8 rows / 8 scored tokens):

| `microbatch_size` | Rows | Scored Tokens | Elapsed (ms) | Peak Memory (`cpu_tracemalloc`, MiB) | `max_abs_logp_diff` vs `None` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `None` (full) | 8 | 8 | 4.62 | 0.0063 | `0.000e+00` |
| `4` | 8 | 8 | 5.02 | 0.0079 | `4.768e-07` |
| `2` | 8 | 8 | 9.87 | 0.0094 | `4.768e-07` |
| `1` | 8 | 8 | 24.66 | 0.0126 | `4.768e-07` |

---

## 2. Kaggle 2× T4 Runtime Check, E5 Dual-Branch & Resume Evidence

All GPU numbers below are read directly from `outputs/phase2_e5_runtime_thi-20261220T181306Z-1-001/phase2_e5_runtime_thi/` (Kaggle 2× Tesla T4, 14.56 GiB usable per GPU, `seed=42`, UTC timestamps).

### 2.1 Run Provenance & Environment

| Folder / Run | Timestamp (UTC) | Code Commit | Summary |
| --- | --- | --- | --- |
| `1_runtime_check_20261220T070912Z` | 2026-12-20 07:09–07:22 | `thi/feature/llada-runtime` @ `e2c9952` | **5/5 PASS** (load `54.6 s`, `5.456 GiB`, `41,943,040` fp32 LoRA params, 3/3 E3 exact-text repro, rollout G=2, forward/backward `9.963 GiB`, cross-GPU adapter reload exact match) |
| `2_e5_20261220T112248Z` | 2026-12-20 11:22–11:44 | `phuoc/feature/e5-integration` @ `b503913`, notebook @ `a1e71dd` | **Both estimators PASS Master Design §5** (`e5_sampled_pkl_s42_20261220T112248Z` on GPU 0; `e5_mean_field_s42_20261220T112248Z` on GPU 1; 10 dev prompts) |
| `3_resume_20261220T125358Z` | 2026-12-20 12:53–13:07 | `phuoc/feature/e5-integration` @ `b503913`, notebook @ `45c255c` | **PASS** (`e5_resume_sampled_pkl_s42_20261220T125358Z` cut at `step_0007` on GPU 0 vs ref on GPU 1, 9 dev prompts; AdamW momentum restored) |

**Measured software stack:** Python `3.13.16`, `torch 2.11.0+cu130` (CUDA `13.0`), `transformers 4.49.0`, `peft 0.15.1`, `bitsandbytes 0.50.2`, `accelerate 1.4.0`, `huggingface_hub 0.36.2`.  
**E5 config (`resolved_config.json`):** `G=2`, `generation_batch_size=1`, `gen_length=128`, `steps=64`, `block_length=32`, `temperature=0.9`, `remasking=low_confidence`, `p_mask_prompt=0.0`, `K=1` (Sampled PKL), `mu_iterations=2`, `clip_eps=0.2`, `max_log_ratio=20.0`, `lr=3e-6`, `warmup_steps=0`, `weight_decay=0.0`, `kl_coef=0.0`, `max_grad_norm=1.0`, `advantage_ddof=0`, `advantage_eps=1e-4`, `lora_dropout_override=0.0`, `use_amp_fp16=true`.

### 2.2 Master Design §5 Verification Table (E5)

| Criterion | Sampled PKL (`GPU 0`) | Mean-Field / Adapted Diffu-GRPO (`GPU 1`) |
| --- | --- | --- |
| Mixed-reward group generated by model | **2/10** (prompts `6`, `8`; `signal_rate=0.2`) | **3/10** (prompts `6`, `7`, `8`; `signal_rate=0.3`) |
| Finite loss | **4/4** steps | **6/6** steps |
| Finite, non-zero grad before clip | **4/4** steps (`1.67e-5 – 4.76e-3`) | **5/6** steps (`2.78 – 4.46`); prompt `8, μ0` was `NaN` |
| Optimizer step updates LoRA weights | **4** real updates (`128–256` tensors changed) | **5** real updates (`1` `grad_scaler_skip`, `0` tensors changed on skipped step) |
| Rollout reuse ($\mu = 0, 1$) | `μ0` ratio `= 1.0`, `2` valid positions both epochs | `μ0` ratio `= 1.0`, `252` / `247` valid positions both epochs |
| Clipping when $\rho$ crosses $1 \pm \epsilon$ | Not triggered on GPU (`clip_fraction=0.0`); verified on CPU tests | Not triggered on GPU (`μ1` range `0.941–1.051`, `clip_fraction=0.0`); verified on CPU tests |
| Resource logs complete | YES (prompt SHA `1ce180f1…f129`) | YES (prompt SHA `1ce180f1…f129`) |

> **Scoring note (from `E5_AND_RUNTIME.md` §4.3):** Notebook `a1e71dd` originally flagged `mean_field` as failed because it required *every* step to be non-NaN. Master Design §5 requires *at least one* clean mixed-reward update; AMP FP16 `GradScaler` skipping a single NaN step (`65536 → 32768`) is expected behavior. Re-evaluating `metrics.jsonl` confirms **both** estimators pass.

### 2.3 Per-Step E5 Signal Updates (`metrics.jsonl`)

| Prompt, `μ` | Sample ID | Rewards (`PKL` / `MF`) | `PKL`: valid pos / `loss` / `mean_ratio` / `grad_norm` / `l2_Δ` / tensors | `MF`: valid pos / `loss` / `mean_ratio` `[min, max]` / `grad_norm` / `l2_Δ` / tensors |
| --- | --- | --- | --- | --- |
| `6, μ0` | `main/train/3272` | `[0, 1]` / `[0, 1]` | `2` / `0.0` / `1.0` / `4.48e-3` / `0.01350` / `128` | `252` / `0.0` / `1.0` / `3.132` / `0.01502` / `128` |
| `6, μ1` | `main/train/3272` | `[0, 1]` / `[0, 1]` | `2` / `-7.12e-6` / `0.999993` / `4.76e-3` / `0.01360` / `256` | `252` / `-4.70e-3` / `0.99919` `[0.941, 1.031]` / `2.783` / `0.01662` / `256` |
| `7, μ0` | `main/train/3365` | `[1, 1]` / `[1, 0]` | skipped (`uniform_reward`) | `252` / `0.0` / `1.0` / `3.595` / `0.01267` / `256` |
| `7, μ1` | `main/train/3365` | — / `[1, 0]` | — | `252` / `-4.87e-3` / `0.99853` `[0.946, 1.051]` / `3.574` / `0.01272` / `256` |
| `8, μ0` | `main/train/3833` | `[0, 1]` / `[0, 1]` | `2` / `0.0` / `1.0` / `1.67e-5` / `0.01034` / `256` | `247` / `0.0` / `1.0` / **`NaN` (skipped, scale `65536→32768`)** / `0.0` / `0` |
| `8, μ1` | `main/train/3833` | `[0, 1]` / `[0, 1]` | `2` / `0.0` / `1.0` / `1.67e-5` / `0.00837` / `256` | `247` / `0.0` / `1.0` / `4.459` / `0.01033` / `256` |

*Uniform-reward skipped prompts (both branches):* `0` (`641`, `[1,1]`), `1` (`665`, `[0,0]`), `2` (`702`, `[1,1]`), `3` (`957`, `[0,0]`), `4` (`1503`, `[1,1]`), `5` (`3229`, `[1,1]`), `9` (`3929`, `[1,1]`). On step `6, μ0`, only `128` LoRA tensors change because `lora_b` is initialized to `0`, making `∇lora_a = 0` until the first update.

### 2.4 Phase Timing & Peak VRAM (`summary.json`)

| Phase | Sampled PKL (`GPU 0`, 10 prompts) | Mean-Field (`GPU 1`, 10 prompts) | Peak VRAM (`PKL` / `MF`, GiB) |
| --- | ---: | ---: | ---: |
| `generate` | `735.99 s` (10×) | `690.17 s` (10×) | `6.679` / `6.683` |
| `reward` | `0.0059 s` (10×) | `0.0056 s` (10×) | `5.953` / `5.956` |
| `old_logp` | `1.630 s` (2×) | `2.249 s` (3×) | `6.187` / `6.310` |
| `current_logp` | `3.361 s` (4×) | `4.635 s` (6×) | **`9.641`** / **`9.870`** |
| `backward` | `3.484 s` (4×) | `5.218 s` (6×) | `9.508` / `9.700` |
| `optimizer` | `0.239 s` (4×) | `0.369 s` (6×) | `6.282` / `6.284` |
| **Share of wall time in `generate`** | **98.8%** | **98.2%** | Headroom: `~4.92` / `~4.69 GiB` |
| **Mean per prompt** | **`74.47 s`** | **`70.26 s`** | RAM min free (parallel): `26.1 / 31.35 GiB` |

*Budget implication:* At `59–74 s/prompt` (`E5_AND_RUNTIME.md` §6.2–6.3), **10 GPU hours** corresponds to roughly **480–600 prompts per branch** (expected `100–180` signal prompts at 20–30% signal rate). Because Kaggle T4×2 counts quota by session wall time, running Sampled PKL and Mean-Field in parallel consumes quota once.

### 2.5 Resume Verification (`3_resume_20261220T125358Z`, Cut After `step_0007`)

| Prompt, `μ` | Relative to Cut | Text / Reward Match | `grad_norm`: ref / resumed | `l2_param_delta`: ref / resumed |
| --- | --- | --- | --- | --- |
| `0–5` | Before cut (no signal) | Exact | — | `0.0` / `0.0` |
| `6, μ0` | Before cut | Exact | `4.399e-3` / `4.523e-3` | `0.013486` / `0.013487` |
| `6, μ1` | Before cut | Exact | `4.524e-3` / `4.721e-3` | `0.013574` / `0.013585` |
| `7` | After cut (no signal) | Exact | — | `0.0` / `0.0` |
| **`8, μ0`** | **First step after resume** | Exact | `1.653e-5` / `1.676e-5` | **`0.010321` / `0.010330`** (`0.1%` diff) |
| `8, μ1` | After cut | Exact | `1.655e-5` / `1.671e-5` | `0.008349` / `0.008358` |

Because prompt 8's gradient is `~270×` smaller than prompt 6's, the step magnitude at `8, μ0` is dominated by AdamW momentum carried from prompt 6 — matching the unbroken reference to **0.1%** confirms adapter and AdamW state restoration. Rollouts and rewards are reproducible; GPU gradient norms exhibit up to **2.8%** non-determinism across identical seeds (e.g., `6, μ0` loss diff `0.0`, norm `4.399e-3` vs `4.523e-3`).

---

## 3. Diagnosis of E5 Findings & Method Action Items (`E5_AND_RUNTIME.md` §7)

### 3.1 Small Sampled PKL ($K=1$) Gradients & Recommended Mitigation
- **Root cause:** For a softmax conditional $p_\theta(y_i \mid x, y_{-i})$, the gradient norm with respect to the logit vector $z$ obeys:
  $$\left\|\nabla_z \log p_\theta(y_i \mid x, y_{-i})\right\|_2 = \sqrt{\left(1 - p_{y_i}\right)^2 + \sum_{v \neq y_i} p_v^2} \;\le\; \sqrt{2}\left(1 - p_{y_i}\right).$$
  With $K=1$ and 126 content tokens (many deterministic Markdown/LaTeX/template tokens), a single uniformly drawn position often lands on a near-certain token ($p_{y_i} \approx 1$), driving $\|\nabla \ell_{\theta, i}\| \to 0$. In E5 prompt `8`, this dropped the gradient norm to `1.67e-5` (about `270×` below prompt `6`), so AdamW's adaptive update was carried by momentum from prompt `6` (`max_abs_param_delta = 2.93e-6 ≈ lr`) while leaving `mean_ratio = 1.0`.
- **Direct tooling added (this update):**
  1. `summarize_token_scores(scores, near_certain_threshold=0.99)` in `src/lm49/methods/scoring.py` records per-position `positions`, `targets`, `log_probs`, `probs`, and `near_certain_fraction` to test the near-certainty hypothesis directly on the next GPU run.
  2. `accumulate_policy_loss_microbatched(..., microbatch_size=2, scaler=scaler)` computes the exact same two-level clipped policy loss while freeing activations after each microbatch backward pass (verified to `atol=1e-5` gradient parity on CPU).
- **Recommended config for full training (`configs/sampled_pkl.yaml` → `llada_t4_k4`):** Raise **$K = 1 \to 4$** with **`microbatch_size=2`** and microbatched gradient accumulation. Since E5 already ran 2 rows (`1` per completion × `G=2`) in `9.641 GiB` and `~1.7 s` (`current_logp + backward`) per `μ`, raising to $K=4$ keeps peak VRAM near **`~9.64 GiB`** while adding only `~3×` scoring/backward time (`~13.6 s` per signal prompt, `< 4%` of total wall time given `~70 s` generation) and slashing near-certainty sampling variance.

### 3.2 End-Token (`<|eot_id|>` / `<|endoftext|>`) Exclusion Decision
Both `SampledPKLEstimator` and `MeanFieldEstimator` **exclude** prompt, padding, `<|eot_id|>` (`126348`), `<|endoftext|>` (`126081`), `<|mdm_mask|>` (`126336`), and `<|startoftext|>` (`126080`) from $\mathcal{V}(y)$. Keeping both estimators on identical `Completion.content_mask` token sets isolates the estimator difference (RQ2) without letting the 2–42 EOS filler tokens dilute per-completion mean loss. This intentionally differs from `d1`, which masks all padded completion tokens including trailing EOS.

### 3.3 Integration & Early-Stopping Notes
- **Unit-test assertion for Phước:** On GPU, Sampled PKL `μ1` moved `mean_ratio` by `7e-6` (prompt `6`) and `0.0` (prompt `8`). Integration tests checking "real update" should assert `l2_param_delta > 0` / `num_changed_tensors > 0` rather than `abs(mean_ratio - 1.0) > 1e-4`.
- **AMP stability:** Sampled PKL experienced **0/4** `GradScaler` skips vs **1/6** in Mean-Field (prompt `8, μ0`). Always log `optimizer_skipped_by_scaler` and consider a lower `init_scale` if mean-field skips recur.
- **Early stopping:** Concur with Thi (`E5_AND_RUNTIME.md` §6.4): disable or raise **both** `stop_after_consecutive_no_signal` and `stop_after_consecutive_no_real_update` (set to `null` in `llada_t4_k4`) because at a 20–30% signal rate, a 10-skip streak triggers prematurely with 68–97% probability within 128 prompts.

---

## 4. Equations Actually Implemented & Architecture Diagram

Let $\mathcal{V}(y) \subseteq \{0, \dots, S-1\}$ be the valid completion content positions (from `Completion.content_mask`, excluding prompt, padding, `<|startoftext|>`, `<|eot_id|>`, `<|endoftext|>`, and `<|mdm_mask|>`), with $L = |\mathcal{V}(y)|$.

1. **Sampled PKL conditional:** Sample $m = \min(K, L)$ distinct positions $\mathcal{S}(y) \subseteq \mathcal{V}(y)$ uniformly without replacement. Mask **one** token per input copy:
   $$\ell^{\mathrm{PKL}}_{\theta, i}(y \mid x) = \log \operatorname{softmax}\!\left(f_\theta\!\left(\tilde{s}^{(i)}\right)_i\right)_{y_i}, \qquad \tilde{s}^{(i)}_j = \begin{cases} \texttt{[MASK]} & j = i, \\ s_j & j \neq i. \end{cases}$$

2. **Mean-Field one-step conditional (Adapted Diffu-GRPO):** Mask **all** valid content tokens simultaneously in one copy per completion:
   $$\ell^{\mathrm{MF}}_{\theta, i}(y \mid x) = \log \operatorname{softmax}\!\left(f_\theta\!\left(\tilde{s}^{(\mathcal{V})}\right)_i\right)_{y_i}, \qquad \tilde{s}^{(\mathcal{V})}_j = \begin{cases} \texttt{[MASK]} & j \in \mathcal{V}(y), \\ s_j & j \notin \mathcal{V}(y). \end{cases}$$

3. **Group-normalized GRPO advantage** (`rewards` $r_b \in \{0,1\}$; E5 uses `ddof=0`, `eps=1e-4`; `pkl_training.group_advantages` supports `unbiased=True` for unit tests):
   $$A_b = \begin{cases} 0 & \text{if } \operatorname{std}(r) < \varepsilon_{\mathrm{adv}}, \\ \dfrac{r_b - \bar{r}}{\operatorname{std}(r) + \varepsilon_{\mathrm{adv}}} & \text{otherwise.} \end{cases}$$

4. **Rollout-snapshot ratio & clipped policy loss** (with $\ell_{\mathrm{old}, b, i}$ and $A_b$ detached; $c = 20.0$, $\epsilon = 0.2$):
   $$\rho_{b, i} = \exp\!\left(\operatorname{clamp}\!\left(\ell_{\theta, b, i} - \ell_{\mathrm{old}, b, i},\ -c,\ c\right)\right), \qquad \mathcal{L}_{b, i} = -\min\!\left(\rho_{b, i} A_b,\ \operatorname{clip}(\rho_{b, i},\ 1 - \epsilon,\ 1 + \epsilon) A_b\right).$$

5. **Two-level completion-then-batch mean & exact microbatch accumulation:**
   $$\mathcal{L}_{\mathrm{policy}} = \frac{1}{|\mathcal{B}_+|} \sum_{b \in \mathcal{B}_+} \left(\frac{1}{|\mathcal{S}_b|} \sum_{i \in \mathcal{S}_b} \mathcal{L}_{b, i}\right) = \sum_{m=1}^{M_{\mathrm{mb}}} \sum_{i \in \mathcal{C}_m} w_i\, \mathcal{L}_{b(i), i}, \qquad w_i = \frac{1}{|\mathcal{B}_+|\, |\mathcal{S}_{b(i)}|}.$$
   Empty completions ($b \notin \mathcal{B}_+$) are counted and excluded; if $\mathcal{B}_+ = \emptyset$, the step is skipped (`skip_reason="empty_batch"`).

```mermaid
flowchart TD
    Data["Kiet: build_prompt (GSM8K main, no gold)"] --> Gen["Thi: generate_group (LLaDA NF4, G=2, no_grad)"]
    Gen --> Rew["Phuoc: math_reward (0/1) & group_advantages"]
    Gen --> Pack["RolloutBatch (true-length attention_mask, content_mask)"]
    Pack --> Plan["Phong: build_plan(sampled_pkl | mean_field)"]
    Plan --> PKL["SampledPKLEstimator: min(K,L) copies, 1 mask/copy"]
    Plan --> MF["MeanFieldEstimator: 1 copy, all content masked"]
    PKL --> Old["Phong: score_plan(snapshot) -> old_logp + summarize_token_scores"]
    MF --> Old
    Old --> Step{"Memory mode"}
    Step -->|"full"| Full["score_plan(current) -> compute_policy_loss_from_scores -> backward"]
    Step -->|"microbatched"| MB["accumulate_policy_loss_microbatched (mb=2, per-chunk backward)"]
    Rew --> Full
    Rew --> MB
    Full --> Upd["Phuoc: GradScaler + clip + AdamW LoRA update (q/k/v/up_proj)"]
    MB --> Upd
```

---

## 5. Differences from PADRE, Adapted Diffu-GRPO vs d1, and Limitations

| Dimension | PADRE (Shankar, EACL 2026) | LM49 Sampled PKL | Adapted Diffu-GRPO (`mean_field`) | Original `d1` (GSM8K) |
| --- | --- | --- | --- | --- |
| Masking context | Augmented $x \oplus y \oplus [\texttt{MASK}]^L$ (leaks at 2+ layers) | Explicit single-token masked copies (zero leakage at any depth) | All content tokens masked in 1 pass | All completion tokens including trailing EOS masked |
| Prompt masking (`p_drop`) | `0.15` (`PKL+`) | `0.0` | `0.0` | `0.15` |
| Ratio denominator | Frozen $\pi_{\mathrm{ref}}$ (Eq. 14) | Rollout snapshot $\pi_{\mathrm{old}}$ | Rollout snapshot $\pi_{\mathrm{old}}$ | Rollout snapshot $\pi_{\mathrm{old}}$ |
| Reward / Advantage | Composite / task reward | Binary 0/1 / std-normalized | Binary 0/1 / std-normalized | 5-component (2.0 + format) / mean-centered |
| Length scaling | Sum over $L$ (or $\times L$ MC) | Two-level mean (no $\times L$) | Two-level mean | Sum / token mean |
| KL / WD / LoRA rank | $\beta > 0$ / AdamW / — | `0.0` / `0.0` / `r=32` (E5) | `0.0` / `0.0` / `r=32` (E5) | `0.04` / `0.1` / `r=128` |
| Precision / Hardware | — | FP16 + NF4 on T4 | FP16 + NF4 on T4 | BF16 on A100 |

**Current Deliverable Status & Limitations:**
- **Part A (Estimators & Policy Loss):** Complete and tested (49/49 CPU tests passing).
- **Part B (Formula Verification & E5 Integration):** Complete on both CPU and real Kaggle 2× T4 (`1_runtime_check`, `2_e5`, `3_resume` all PASS per Master Design §5).
- **Part C (Code, Logs, Method Docs, Error Analysis):** Complete on CPU pilot (`pkl_cpu_pilot_20261220`, reload verified `max_abs_logit_diff == 0.0`, `adapter_sha256=167d9440…ea30`) and E5 GPU smoke logs (`metrics.jsonl`, `rollouts.jsonl`, `summary.json`). **Remaining GPU execution:** full multi-hundred-prompt Sampled PKL training from clean Base and saving the final `.safetensors` LoRA adapter to Drive for Kiệt's held-out test evaluation (E5 verification zips intentionally drop files > 5 MiB).
- **Non-determinism & single seed:** E5 and resume used `seed=42` on 10 dev prompts; GPU gradient norms vary by up to 2.8% across identical-seed runs. Do not extrapolate accuracy claims from a single pilot seed.

---

## 6. Cross-Reading of Real E5 Rollouts & E3 Base Dev Examples

### 6.1 Real Kaggle T4 E5 Rollouts (`rollouts.jsonl`, 10 dev prompts, `G=2`, `temp=0.9`, `128` tokens)

- **19/20 completions are identical** between Sampled PKL and Mean-Field because both start from the same Base checkpoint and seed; they diverge only on prompt `7`, completion `1`, after prompt `6`'s updates.
- **Length/format:** `14/20` completions hit `end_index=126` (2 trailing `<|eot_id|><|endoftext|>` tokens), `2/20` lack `</answer>`, `18/20` parse cleanly, and **0** have leftover mask tokens.

| Prompt (`ID`) | Gold | `PKL` `[c0, c1]` (rewards) | `MF` `[c0, c1]` (rewards) | Concrete Error Diagnosis |
| --- | ---: | --- | --- | --- |
| `1` (`main/train/665`) | `24` | `14, 14` (`[0, 0]`) | `14, 14` (`[0, 0]`) | **Arithmetic slip + missing close tag:** Both compute `50 - 6 = 34` (instead of `44`), giving `34 - 20 = 14`; `c0` omits `</answer>`. |
| `3` (`main/train/957`) | `240` | `invalid, 44` (`[0, 0]`) | `invalid, 44` (`[0, 0]`) | **Strict-parser lost signal:** `c0` solves correctly (`12×20=240`) but outputs `\boxed{240} minutes.` inside `<answer>`, failing strict numeric-only parsing (`reward=0`). `c1` computes `240` in reasoning but outputs `\boxed{44}` (copy/hallucination slip). |
| `6` (`main/train/3272`) | `1800` | `invalid, 1800` (`[0, 1]`) | `invalid, 1800` (`[0, 1]`) | **Unit text + arithmetic:** `c0` outputs `\boxed{4500 \text{ gallons} of water in June}` (wrong value `4500` and extra text). `c1` reaches `1800` cleanly. |
| `7` (`main/train/3365`) | `66` | `66, 66` (`[1, 1]`) | `66, 6` (`[1, 0]`) | **Single branch divergence / final-answer slip:** In `MF` `c1`, reasoning finishes with `60 + 6 = 66 dollars` correctly, then writes `<answer>$6$</answer>` (dropping one digit and creating MF's third signal group). |
| `8` (`main/train/3833`) | `6` | `9, 6` (`[0, 1]`) | `9, 6` (`[0, 1]`) | **Clean arithmetic signal:** `c0` writes `0.7 × 20 = 11` (`20 - 11 = 9`); `c1` computes `0.70 × 20 = 14` (`20 - 14 = 6`). |

### 6.2 E3 Base Dev Paired Summary (`g128` vs `g256`, 20 dev IDs, `temp=0.0`)

`both_correct=12`, `both_wrong=1`, `fixed (wrong→right)=5`, `regressed (right→wrong)=2`, **`delta_pp = +15.0 pp`** (`14/20 → 17/20`). Dominant failure modes remain **arithmetic slips** (`665`, `5493`, `6404`), **unit/rate conversions** (`957`, `3272`), **constraint misreads / attribute mix-ups** (`702`, `4880`, `6274`), and **lucky wrong reasoning** under outcome-only binary rewards (`4880` `g128`: `$20×1.25=$25` yet outputs `10.00`).

---

## 7. English Method Notes & Citations for ACL Short Paper (GĐ3 Handoff)

> **Sampled-Position Pseudo-Likelihood (Sampled PKL).** For a masked diffusion language model $f_\theta$, prompt $x$, and rollout completion $y$ with valid content indices $\mathcal{V}(y)$ (excluding prompt, padding, BOS, EOT, EOS, and mask tokens), the exact leave-one-out pseudo-likelihood objective requires $L = |\mathcal{V}(y)|$ forward passes per sequence. Following the single-token conditional formulation of PADRE (Shankar, 2026) while avoiding multi-layer attention leakage from augmented sequences, *Sampled PKL* uniformly samples $m = \min(K, L)$ distinct positions $\mathcal{S}(y) \subseteq \mathcal{V}(y)$ without replacement and constructs one single-token-masked copy $\tilde{s}^{(i)}$ per position $i \in \mathcal{S}(y)$ to compute $\ell^{\mathrm{PKL}}_{\theta, i}(y \mid x) = \log \operatorname{softmax}(f_\theta(\tilde{s}^{(i)})_i)_{y_i}$. Our *Adapted Diffu-GRPO* baseline shares the identical interface, binary correctness reward, group-normalized advantage, rollout snapshot $\pi_{\mathrm{old}}$, and clean prompt ($p_{\mathrm{drop}} = 0$), differing only in evaluating all $i \in \mathcal{V}(y)$ simultaneously from a single fully masked completion (one-step mean-field approximation; cf. Zhao et al., 2025). We optimize the clipped surrogate objective $-\min(\rho_{b,i} A_b, \operatorname{clip}(\rho_{b,i}, 1-\epsilon, 1+\epsilon) A_b)$ averaged within each valid completion and then across valid completions, without multiplying log-probabilities by $L$ prior to exponentiation. On a single Tesla T4 GPU with NF4 quantization and rank-32 LoRA (`41.9M` trainable parameters), E5 verification confirms peak VRAM of `9.64 GiB` (Sampled PKL) and `9.87 GiB` (mean-field), with rollout generation dominating wall time (`98.2–98.8%`). We further note that small $K=1$ samples frequently land on near-certain tokens whose logit gradient scales as $O(1 - p_{y_i})$, motivating exact microbatched gradient accumulation over larger $K$ (e.g., $K=4$ at `microbatch_size=2`) within the same memory footprint.

**Citations:**
- Shankar, S. (2026). *Pseudo-Likelihood Training for Reasoning Diffusion Language Models (PADRE).* EACL 2026. <https://aclanthology.org/2026.eacl-long.257/>
- Zhao, S., et al. (2025). *d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning.* arXiv:2504.12216. <https://arxiv.org/abs/2504.12216>
- Nie, S., et al. (2025). *Large Language Diffusion Models (LLaDA-8B-Instruct).* <https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct>
- Cobbe, K., et al. (2021). *Training Verifiers to Solve Math Word Problems (GSM8K).* <https://huggingface.co/datasets/openai/gsm8k>

---

## 8. Reproducibility Commands

```powershell
# Full CPU unit & integration test suite (49 tests)
$env:PYTHONPATH="src"
python -m unittest discover -s tests -v
python -m pytest tests -v

# Sampled PKL CPU pilot on prepared GSM8K + SHA-256 adapter reload verification
python scripts/train_sampled_pkl.py --backend tiny_lora --num-prompts 8 --seed 42 --run-id pkl_cpu_pilot_20261220 --verify-reload
```
