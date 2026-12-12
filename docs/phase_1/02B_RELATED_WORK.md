# Related Work and Method Research

**Owner:** Kiệt  
**Phase:** GĐ1 – Research & Design  
**Status:** GĐ1 complete. The group approved the [Master Design](06_MASTER_DESIGN.md) on 12 December 2026. E5 verification is pending, and the group's GPU budget has yet to be finalized.

## 1. Scope and research question

LM49 studies whether pseudo-likelihood objectives can support reasoning-oriented post-training for masked diffusion language models (dLLMs). Unlike an autoregressive model, a masked dLLM generates through iterative denoising and does not expose a simple exact factorization of a complete answer into next-token probabilities. Policy-gradient methods therefore need either a likelihood estimator or an objective that avoids the full sequence likelihood.

This review compares training objectives, likelihood estimators, published reasoning results and implementation costs to explain the choice of methods for LM49.

## 2. Methods and evidence

| Method and source code | Training objective or estimator | Published reasoning accuracy | Compute and implementation | LM49 scope and feasibility |
|---|---|---|---|---|
| Masked SFT ([d1 paper][d1-paper], [code][d1-code]) | Supervised denoising loss on reasoning traces. | GSM8K 81.1%, MATH500 34.8% for the SFT-only row in [PADRE Table 1][padre-results]. | Requires preparing labeled reasoning traces and running a supervised training stage. | Optional extension for isolating the effect of supervised data. The LM49 baseline starts directly from LLaDA-8B-Instruct. |
| d1 and its diffu-GRPO stage ([paper][d1-paper], [code][d1-code]) | d1 combines masked SFT with critic-free RL. Its diffu-GRPO stage uses a one-step mean-field likelihood approximation. | GSM8K 82.1%, MATH500 40.2% for d1-LLaDA. The separate diffu-GRPO row reports 81.9% and 39.2%, respectively. [PADRE Table 1][padre-results] | Rollout generation plus likelihood estimation and RL updates. The full d1 recipe also incurs SFT cost. | LM49 uses **Adapted Diffu-GRPO** as its trained baseline. E4 demonstrated a diffu-GRPO LoRA update on one T4. [E4 evidence][e4] |
| PADRE PKL and PKL+ ([paper][padre-paper], [d1 code used in the paper][d1-code], [LM49 CPU PoC][pkl-poc]) | Score single-token conditionals. PKL+ also randomly masks prompt tokens during scoring. | PKL 85.6% / 40.9% and PKL+ 87.3% / 42.4% on GSM8K / MATH500. [PADRE Table 1][padre-results] | Explicit full PKL requires one masked input per eligible token. LM49 samples positions to reduce the number of inputs to score. | **Sampled PKL** is the main method. The small-model CPU PoC is complete. E5 verification on LLaDA-8B is pending. PKL+ is an extension. |
| PKL-U and PKL-T ([PADRE paper][padre-paper], [LM49 CPU PoC][pkl-poc]) | PKL-U approximates conditionals by masking a subset together. PKL-T conditions on positions already unmasked along the denoising trajectory. | PKL-U 83.6% / 41.9% and PKL-T 84.8% / 41.2% on GSM8K / MATH500. [PADRE Table 1][padre-results] | Both reduce scoring work compared with explicit full PKL. PKL-U needs a block mask. PKL-T needs the unmasking order and a trajectory-dependent attention mask. | PKL-U is the fallback if sampled PKL exceeds available resources and a matched run shows a compute benefit. PKL-T is an extension. GPU costs for these variants are unverified in LM49. |
| VRPO (LLaDA 1.5) ([paper][vrpo-paper], [evaluation code][vrpo-eval]) | Preference optimization with an ELBO-based likelihood estimate, Monte Carlo budget allocation and antithetic sampling. | GSM8K 83.3% versus 78.6% for the SFT-only predecessor. [LLaDA 1.5 Table 1][vrpo-paper] | Requires preference pairs and a separate training objective. Likelihood estimation uses multiple samples. The linked repository provides evaluation code. | Literature comparison. The preference signal and evaluation setup differ from LM49's online RL with correctness rewards. |
| wd1 ([ICLR 2026 paper][wd1-paper], [official code][wd1-code]) | Weighted log-likelihood with a single current-policy likelihood approximation. | GSM8K 82.3%, MATH500 39.0% for wd1. [PADRE Table 1][padre-results] | Avoids estimating a policy ratio for the objective. The authors report lower compute cost than d1 in their setup. | Literature comparison. LM49 has no wd1 T4 measurements. |
| AGRPO ([ICML 2026 paper](https://proceedings.mlr.press/v306/zhan26c.html), [code](https://github.com/probablyabot/agrpo)) | Monte Carlo policy-gradient estimate over individual denoising transitions. | 88.1% on GSM8K-Platinum at generation length 512. [AGRPO Table 1][agrpo-results] · [Evaluation details][agrpo-eval] | Requires scoring sampled denoising transitions. Its cost depends on rollouts and the Monte Carlo budget. | Literature comparison. LM49 has no AGRPO T4 measurements. The published GSM8K-Platinum test split and parser differ from the LM49 setup. |

### PADRE details

Under PADRE's full-support assumption, matching every single-token conditional determines the joint distribution. The practical objective samples model outputs and scores the conditional token terms. It approximates each conditional by masking its target token and reading the denoiser's output at that position. PKL-U and PKL-T reduce the cost of scoring multiple positions. PKL+ adds prompt-token masking during scoring. The accuracy figures in the table describe the paper's variants. LM49's Sampled PKL will have its own measurements under the group setup. [PADRE Sections 4.2–4.4][padre-paper] · [Detailed PADRE review](02A_PADRE_REVIEW.md)

The paper evaluates LLaDA-8B on math and code tasks. It sources the baseline results in Table 1 from prior literature. The published scores come from runs with differing training recipes, prompts, data or compute budgets, so LM49 will measure its own results under a common setup. The paper identifies principled scaling and limited task coverage as open issues. [PADRE Table 1 and Section 7][padre-results]

### d1 / diffu-GRPO details

d1's one-step mean-field estimator provides a relevant comparison for PADRE because it addresses the same likelihood bottleneck with a different approximation. On small test subsets, PADRE reports KL values of 2.87 on GSM8K and 3.15 on MATH500 between the reference joint distribution and the d1 approximation. For the PKL variants, it instead reports average KL between reference and approximate single-token conditionals. These measurements characterize error for different probability quantities. [PADRE Section 5 and Figure 2](https://aclanthology.org/2026.eacl-long.257.pdf#page=8)

### Other alternatives

VRPO reports LLaDA 1.5 gains over its SFT-only predecessor on GSM8K, HumanEval, and MBPP. It uses preference pairs, so comparing its training signal with LM49's online correctness rewards requires a different experimental setup. [LLaDA 1.5 Table 1][vrpo-paper]

The ICLR 2026 wd1 paper also reports results for wd1++, which applies weighting at individual denoising steps and achieves 84.5% on GSM8K and 44.2% on MATH500 after 20 RL training steps in the authors' setup. AGRPO evaluates denoising-step policy gradients across GSM8K-Platinum, MATH500, Countdown and Sudoku. These results motivate measuring the quality and compute trade-off under LM49's own conditions. [wd1 paper][wd1-paper] · [AGRPO experiments][agrpo-results]

## 3. Comparison approved in the Master Design

The group selected `GSAI-ML/LLaDA-8B-Instruct` and the English `main` configuration of `openai/gsm8k`. The experiment compares three checkpoints. [Master Design](06_MASTER_DESIGN.md)

1. **Base** uses the initial LLaDA-8B-Instruct checkpoint as the reference before LM49 post-training. Its comparison with Sampled PKL measures the change in exact-match accuracy after post-training.
2. **Adapted Diffu-GRPO** starts from the same checkpoint and applies a one-step mean-field estimator with the entire completion content masked. The LM49 baseline uses the shared RL loop directly, so it skips the separate masked SFT stage in the original d1 recipe.
3. **Sampled PKL** starts from the same checkpoint and estimates token conditionals on sampled completion positions. Each scored input masks only its target position.

The two trained methods share the binary correctness reward and use prompt masking probability `p=0`. Comparing these two runs measures how the estimator affects answer accuracy and training cost. Use matched training budgets and the same GPU type, and record the actual prompt, completion and update counts. See the [Master Design](06_MASTER_DESIGN.md) for the training protocol and [Solution Design](04_SOLUTION_DESIGN.md) for the objectives.

E4 provides the starting evidence for GPU feasibility. With rank-32 LoRA, 128-token completions, two updates per rollout and sequential generation, peak allocated VRAM was **9.59 GiB** for two completions per prompt and **12.89 GiB** for four. Both runs updated LoRA. The Master Design starts E5 at two completions per prompt and one sampled position per completion. The E5 run will measure the cost of Sampled PKL. [E4 evidence][e4] · [E5 protocol](06_MASTER_DESIGN.md#5-kiểm-tra-reward-và-e5)

## 4. Evaluation design

### Primary task and metrics

- **Dataset.** Use the 20 saved E3 dev IDs from the GSM8K `main` training split for pipeline checks. Exclude all dev IDs from training and reserve the test split for final evaluation. The reference number follows the `####` marker in each worked solution.
- **Primary metric.** Numeric Exact Match is the number of correct predictions divided by all evaluated IDs. Empty completions and parse failures count as incorrect. Report parse rate as the share of evaluated completions with an extractable numeric answer.
- **Efficiency.** Report GPU, peak VRAM, generation settings and wall time. Separate rollout time from log-probability computation and updates during training.
- **Qualitative analysis.** Compare errors by question ID and distinguish parsing, formatting, length-limit and reasoning or calculation failures.

### Fair-comparison controls

Use the same initial checkpoint for both trained methods. Select configurations and checkpoints on dev, then fix the test IDs with a recorded seed. For all three checkpoints, use the same test IDs, chat template, `<answer>` convention, decoding settings, denoising steps, generation length and shared answer scorer. Report actual seeds and any deviations from the matched setup.

## 5. Kiệt's initial evaluation PoC

Kiệt's initial CPU smoke test checks answer extraction, Numeric Exact Match and parse rate on three synthetic examples. It extracted **3/3** answers and scored **2/3** as correct, as expected. All **6 unit tests** passed. [Original smoke-test evidence](../../poc/RELATED_WORK_EVAL_SMOKE.md)

We scored the same 40 saved E3 completions with both parsers. These are 20 dev questions evaluated at two generation lengths. [E3 run and settings](05_FEASIBILITY_REPORT.md) · [Manual E3 answers][e3-manual]

| E3 generation limit | Initial PoC parsed | Initial PoC correct | Shared scorer parsed | Shared scorer correct |
|---|---:|---:|---:|---:|
| 128 tokens | 20/20 | 14/20 | 20/20 | 14/20 |
| 256 tokens | 19/20 | 16/20 | 20/20 | 17/20 |
| **Total** | **39/40** | **30/40** | **40/40** | **31/40** |

The difference comes from `g256:6404`. The initial PoC missed the correct `<answer>10</answer>`. Separate synthetic checks showed that it read `Final answer: 1/2` as `1` and used the last box when boxed answers disagreed.

GĐ2 uses the [shared numeric answer scorer](../../src/lm49/evaluation/math_answers.py) for both [reward](../../src/lm49/training/rewards.py) and [evaluation](../../src/lm49/evaluation/evaluate_math.py). It supports answer tags and fractions and rejects conflicting answers. On E3, both the reward and the evaluator agreed with the manual review on all **40/40** completions. That agreement measures scoring consistency, while **31/40** is the number of completions whose final answers match the reference. Reward integration during a training update is part of E5.

Run the initial PoC tests and synthetic fixture from the repository root. The [original evaluator](../../poc/evaluate_math.py) accepts JSONL with `id`, `reference` and `prediction` fields.

```powershell
python -m unittest poc.test_evaluate_math -v
python poc/evaluate_math.py poc/fixtures/related_work_eval_smoke.jsonl --output poc/results/related_work_eval_smoke.json
```

On Linux, run the shared scorer tests and the [E3 audit](../../poc/scripts/audit_e3_math.py) from the repository root with Python 3.10 or newer. The audit reads the E3 snapshot from Git commit `0e47f5a` and writes the per-completion report to `poc/results/e3_scoring_audit.json`.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_math_scoring.py' -v
PYTHONPATH=src python3 poc/scripts/audit_e3_math.py
```

## 6. Verification and experiment scale for GĐ2

- **E5 verification is pending.** Demonstrate at least one group of generated completions with mixed correctness rewards. Check that the loss and pre-clipping gradients are finite, the gradient norm is nonzero and an optimizer step changes at least one LoRA parameter. Record peak VRAM and wall time by phase. [Master Design, Section 5](06_MASTER_DESIGN.md#5-kiểm-tra-reward-và-e5)
- **The group's GPU budget has yet to be finalized.** Set the number of training prompts, optimizer updates and final test questions from the available GPU hours and E5 measurements. [Master Design, Section 6](06_MASTER_DESIGN.md#6-đánh-giá-ngân-sách-và-nghiệm-thu-gđ2)

## References

1. Shiv Shankar. 2026. [Pseudo-Likelihood Training for Reasoning Diffusion Language Models (PADRE)](https://aclanthology.org/2026.eacl-long.257/). EACL 2026.
2. Siyan Zhao, Devaansh Gupta, Qinqing Zheng, and Aditya Grover. 2025. [d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning](https://papers.nips.cc/paper_files/paper/2025/hash/52190a0362148d179f1cbd9080956872-Abstract-Conference.html). NeurIPS 2025. [Official code](https://github.com/dllm-reasoning/d1).
3. Fengqi Zhu et al. 2025. [LLaDA 1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models](https://arxiv.org/abs/2505.19223). [Official evaluation code][vrpo-eval].
4. Xiaohang Tang, Rares Dolga, Sangwoong Yoon, and Ilija Bogunovic. 2026. [wd1: Weighted Policy Optimization for Reasoning in Diffusion Language Models][wd1-paper]. ICLR 2026. [Official code][wd1-code].
5. Anthony Zhan. 2026. [Simple Policy Gradients for Reasoning with Diffusion Language Models](https://proceedings.mlr.press/v306/zhan26c.html). ICML 2026, PMLR 306.
6. Karl Cobbe et al. 2021. [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168). GSM8K.
7. [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k).

[d1-paper]: https://papers.nips.cc/paper_files/paper/2025/hash/52190a0362148d179f1cbd9080956872-Abstract-Conference.html
[d1-code]: https://github.com/dllm-reasoning/d1
[padre-paper]: https://aclanthology.org/2026.eacl-long.257/
[padre-results]: https://aclanthology.org/2026.eacl-long.257.pdf#page=9
[pkl-poc]: ../../poc/PADRE_POC_EVIDENCE.md
[e4]: https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning/blob/0e47f5a752b2999ad8e5c1d018ff58c7318bad81/poc/evidence/e4_run_20261211T0316Z/e4_summary.json
[e3-manual]: ../../poc/fixtures/e3_manual_answers.json
[vrpo-paper]: https://arxiv.org/html/2505.19223v2#S4.T1
[vrpo-eval]: https://github.com/ML-GSAI/LLaDA-1.5#evaluation
[wd1-paper]: https://proceedings.iclr.cc/paper_files/paper/2026/hash/f381114cf5aba4e45552869863deaaa7-Abstract-Conference.html
[wd1-code]: https://github.com/xiaohangt/wd1
[agrpo-results]: https://arxiv.org/html/2510.04019#S5.T1
[agrpo-eval]: https://arxiv.org/html/2510.04019#A2.SS3
