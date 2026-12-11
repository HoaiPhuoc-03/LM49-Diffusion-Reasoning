# Related Work and Method Research

**Owner:** Kiệt  
**Phase:** GĐ1 – Research & Design  
**Status:** Literature review and provisional recommendation. The team has not selected a final method, model, or dataset.

## 1. Scope and research question

LM49 studies whether pseudo-likelihood objectives can support reasoning-oriented post-training for masked diffusion language models (dLLMs). Unlike an autoregressive model, a masked dLLM generates through iterative denoising and does not expose a simple exact factorization of a complete answer into next-token probabilities. Policy-gradient methods therefore need either a likelihood estimator or an objective that avoids the full sequence likelihood.

This review compares methods relevant to that choice. It focuses on the learning objective, likelihood estimation, reported reasoning results, implementation burden, and what can be fairly tested by this project. It does not treat paper leaderboard scores as a controlled head-to-head comparison.

## 2. Methods and evidence

| Method | Main idea | Relevance to LM49 | Main caveat for our comparison |
|---|---|---|---|
| Masked SFT ([d1](https://papers.nips.cc/paper_files/paper/2025/hash/52190a0362148d179f1cbd9080956872-Abstract-Conference.html)) | Train on reasoning examples using the dLLM denoising loss. | A simple post-training reference; isolates gains from supervised reasoning data. | Needs labeled reasoning traces and does not test reward-based optimization. |
| d1 / diffu-GRPO ([paper](https://papers.nips.cc/paper_files/paper/2025/hash/52190a0362148d179f1cbd9080956872-Abstract-Conference.html), [code](https://github.com/dllm-reasoning/d1)) | A two-stage recipe: masked SFT followed by critic-free GRPO. Estimates sequence/token likelihood with a one-step mean-field approximation. | Strong, directly relevant baseline and has public code. | Its likelihood approximation may be biased; PADRE reports noticeable divergence from a more exact conditional calculation. Results depend on SFT and RL settings. |
| PADRE / PKL ([paper](https://aclanthology.org/2026.eacl-long.257/)) | Optimize pseudo-likelihood through token-level conditional distributions, avoiding the exact joint sequence likelihood. | Central reference method for LM49; provides a principled objective and several efficiency variants. | Practical conditional probabilities still rely on approximations. The paper identifies scaling and limited task coverage as limitations. |
| PKL-U / PKL-T ([PADRE](https://aclanthology.org/2026.eacl-long.257/)) | Faster block mean-field and trajectory-aligned variants of PKL. | Candidate trade-offs if full PKL is too expensive. | They introduce approximation choices; compare speed, accuracy, and error rather than assuming they preserve full PKL behavior. |
| VRPO (LLaDA 1.5) ([paper](https://arxiv.org/abs/2505.19223), [code/eval](https://github.com/ML-GSAI/LLaDA-1.5)) | Reduce variance in ELBO-based preference optimization using Monte Carlo budget allocation and antithetic sampling. | Relevant alternative for preference alignment and a useful comparison point in the literature. | It uses preference-pair supervision and a different optimization setup, so its published scores are not directly comparable to online reward-based PADRE/d1 runs. |
| wd1 ([ICLR 2026 paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f381114cf5aba4e45552869863deaaa7-Abstract-Conference.html)) | Weighted policy optimization using a single current-policy likelihood approximation. | Relevant efficiency-focused alternative; the paper compares against d1 and reports reduced runtime/FLOPs. | Still uses the d1-style likelihood approximation and changes the policy objective. Published setup uses LLaDA-8B; exact resource comparisons require matching runs. |
| AGRPO ([ICML 2026 paper](https://proceedings.mlr.press/v306/zhan26c.html), [code](https://github.com/probablyabot/agrpo)) | Optimize denoising-step transitions using a Monte Carlo policy-gradient estimate rather than a full-sequence surrogate. | Recent principled alternative that questions whether pseudo-likelihood is the only route. | A distinct objective and implementation; only include as an experimental baseline if the group can align model, data, and compute budgets. |

### PADRE details

PADRE motivates matching the model's single-token conditional distributions: under its stated full-support condition, matching all such conditionals implies matching the joint distribution ([PADRE, Sec. 4.2](https://aclanthology.org/2026.eacl-long.257/)). Its tractable pseudo-likelihood objective samples model outputs and scores the conditional token terms. For masked dLLMs, the paper estimates a conditional by masking a target token and using the denoiser's output. The paper then proposes PKL-U and PKL-T to reduce the cost of evaluating multiple conditionals; PKL+ adds prompt-token perturbation in training.

The paper evaluates LLaDA-8B on math and code tasks. On its math table, reported GSM8K / MATH500 accuracies include PKL 85.6 / 40.9, PKL-U 83.6 / 41.9, PKL-T 84.8 / 41.2, and PKL+ 87.3 / 42.4 ([PADRE, Table 1](https://aclanthology.org/2026.eacl-long.257/)). These figures are evidence that the variants merit study, not a claim that PKL+ will win in our setting: the table draws several comparison baselines from prior literature, and datasets, prompts, compute budgets, and training recipes must be aligned for a fair local comparison. The paper's own limitations section notes the unresolved challenge of principled scaling and its limited set of experiments ([PADRE, Sec. 7](https://aclanthology.org/2026.eacl-long.257/)).

### d1 / diffu-GRPO details

d1 combines masked supervised fine-tuning with critic-free policy-gradient updates (diffu-GRPO). Its authors release an implementation. PADRE's likelihood-estimator comparison reports KL values of 2.87 on GSM8K and 3.15 on MATH500 for the one-step d1 mean-field estimate in that analysis; the result cautions against treating that estimate as exact. This makes d1 a relevant baseline for comparison, not a strawman: it has demonstrated reasoning gains and a public training/evaluation codebase.

### Other alternatives

VRPO targets variance in ELBO-based preference optimization and reports LLaDA 1.5 gains over its SFT-only predecessor on GSM8K, HumanEval, and MBPP. This is informative but uses preference pairs, so it is not an apples-to-apples replacement for reward-based online RL unless the group also adopts comparable preference data.

wd1 reports an efficiency-oriented policy objective and evaluates on LLaDA-8B, including comparisons to d1/diffu-GRPO. Its authors report reduced computational cost; the ICLR 2026 version also presents wd1++ and reports results with a small number of RL updates. These claims motivate local resource measurement rather than assuming the same gains here. AGRPO instead estimates policy gradients over denoising transitions and reports math/reasoning improvements on tasks including GSM8K, Countdown, and Sudoku. Its motivation is directly relevant to PADRE's approximation trade-off; its training recipe and resource needs must be assessed before it is a practical project baseline.

## 3. Provisional comparison and recommendation

For the group's first controlled comparison, the most useful minimal set is:

1. **Untuned base/instruct checkpoint** as the reference point.
2. **d1/diffu-GRPO** as the primary post-training baseline because it is a direct masked-dLLM reasoning method with public code and is the baseline most directly analyzed by PADRE.
3. **One PADRE objective** (full PKL if it fits the compute budget; otherwise a named approximation such as PKL-U or PKL-T) as the method under study.
4. **Masked SFT-only** where data and time permit, to separate supervised-data gains from reward-optimization gains.

VRPO, wd1, and AGRPO should remain in the related-work comparison. Adding all of them to the first experiment would multiply implementation and compute work and would make attribution harder. AGRPO is the most useful additional candidate if the group decides the main research question should compare the theoretical status and compute cost of pseudo-likelihood against denoising-step policy gradients.

This is a provisional experimental plan, not the team's final method choice. The final model and whether PKL, PKL-U, PKL-T, or another method is feasible depend on Thi's model/GPU survey and the group's dataset and time constraints.

## 4. Evaluation proposal

### Primary task and metrics

- **Initial public candidate:** GSM8K test split for grade-school mathematical reasoning. Its answer field contains worked solutions ending in a `####` final-answer marker, which makes a small exact-match evaluator straightforward. The midterm dataset remains another candidate for the team to inspect; its format, split, license, and suitability have not yet been confirmed here.
- **Primary metric:** numeric exact-match accuracy after extracting the final answer. Report parse rate alongside accuracy so answer-format failures are visible.
- **Optional secondary tasks:** MATH-500 for harder mathematics; HumanEval/MBPP for code only if a safe, reproducible evaluation harness is available and the group chooses coding as an objective.
- **Efficiency:** report generation settings, number of denoising steps, sequence length, training/inference wall time, and GPU/VRAM use when those are measured. Do not infer resource requirements from paper scores alone.
- **Qualitative analysis:** inspect a fixed sample of errors and label extraction/format errors separately from reasoning errors.

### Fair-comparison controls

Use the same model checkpoint, data split, prompt template, answer parser, generation length, decoding settings, number of samples, and evaluation code for each method where possible. Keep training data separate from held-out evaluation data. State deviations where a paper's released setup cannot be reproduced. If compute permits, record multiple seeds or uncertainty; if not, label the result as a small pilot and avoid broad claims.

## 5. Small evaluation PoC

The accompanying PoC evaluates already-generated numeric answers; it does not load a model, download a dataset, execute generated code, or train a model. It checks final-answer extraction, exact numeric matching, and parse rate on a tiny synthetic fixture. Its output is a software smoke-test artifact, **not** an LM49 benchmark result.

Files:

- `poc/evaluate_math.py` — JSONL evaluator for records with `id`, `reference`, and `prediction` fields.
- `poc/test_evaluate_math.py` — standard-library unit tests for answer parsing and scoring.
- `poc/fixtures/related_work_eval_smoke.jsonl` — three synthetic examples.
- `poc/RELATED_WORK_EVAL_SMOKE.md` — recorded smoke-test commands and outcome.
- `poc/results/related_work_eval_smoke.json` — generated locally by the run command; follows the existing ignore rule for generated PoC results.

Run from the repository root:

```powershell
python -m unittest poc.test_evaluate_math -v
python poc/evaluate_math.py poc/fixtures/related_work_eval_smoke.jsonl --output poc/results/related_work_eval_smoke.json
```

## 6. Open decisions for the group

- Which masked dLLM checkpoint is feasible under the compute available to the team? (Technical/resource survey: Thi.)
- Does the midterm dataset contain reasoning questions and verifiable answers suitable for training or evaluation, and what are its license and split constraints? (Dataset survey: Thi; team to confirm with the instructor if needed.)
- Is the project's primary comparison online reward optimization (PADRE vs d1), or should a denoising-step method such as AGRPO also be implemented?
- Can the team match prompt, decoding, sample count, training budget, and evaluation split across methods?

## References

1. Shiv Shankar. 2026. [Pseudo-Likelihood Training for Reasoning Diffusion Language Models (PADRE)](https://aclanthology.org/2026.eacl-long.257/). EACL 2026.
2. Siyan Zhao, Devaansh Gupta, Qinqing Zheng, and Aditya Grover. 2025. [d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning](https://papers.nips.cc/paper_files/paper/2025/hash/52190a0362148d179f1cbd9080956872-Abstract-Conference.html). NeurIPS 2025. [Official code](https://github.com/dllm-reasoning/d1).
3. Fengqi Zhu et al. 2025. [LLaDA 1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models](https://arxiv.org/abs/2505.19223). [Official code and evaluation](https://github.com/ML-GSAI/LLaDA-1.5).
4. Xiaohang Tang, Rares Dolga, Sangwoong Yoon, and Ilija Bogunovic. 2026. [wd1: Weighted Policy Optimization for Reasoning in Diffusion Language Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f381114cf5aba4e45552869863deaaa7-Abstract-Conference.html). ICLR 2026.
5. Anthony Zhan. 2026. [Simple Policy Gradients for Reasoning with Diffusion Language Models](https://proceedings.mlr.press/v306/zhan26c.html). ICML 2026, PMLR 306.
6. Karl Cobbe et al. 2021. [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168). GSM8K.
7. [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k).
