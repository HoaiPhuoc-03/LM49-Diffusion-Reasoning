# LM49 – Diffusion Language Models for Reasoning

Natural Language Processing final project at the University of Science, VNU-HCM (HCMUS).

## Overview

**Topic LM49** investigates how pseudo-likelihood functions can be used to train diffusion language models for reasoning. These models generate an answer through multiple denoising steps, which makes the probability of the complete answer expensive to compute. Pseudo-likelihood uses the probability of each token conditioned on the rest of the answer to build a training objective.

We will compare sampled-position PKL and adapted diffu-GRPO on GSM8K, starting from LLaDA-8B-Instruct. We will evaluate both training methods against the initial checkpoint and report answer accuracy, training time, peak GPU memory and error patterns.

## Reference paper

Shiv Shankar (2026), *Pseudo-Likelihood Training for Reasoning Diffusion Language Models* (PADRE), EACL 2026. [Read the paper on ACL Anthology](https://aclanthology.org/2026.eacl-long.257/).

## Master plan

| Phase | Scope | Deliverable |
|---|---|---|
| 1 – Research & Design | Problem definition, method survey, feasibility and solution design | Master Design + PoC |
| 2 – Implementation, Experimentation & Analysis | Implementation, testing, training, evaluation and analysis | Source code + research results |
| 3 – Reporting & Finalization | ACL report, packaging and oral defense preparation | Final submission |

See [`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md) for details.

## Repository

- [`docs/`](docs/) holds research and design documents.
- [`poc/`](poc/) holds feasibility checks.
- [`src/lm49/`](src/lm49/) holds the project implementation.
- [`experiments/`](experiments/) holds experiment configurations and run instructions.
- [`report/`](report/) holds the final academic report.

**Current status** · The team agreed on the [Master Design](docs/phase_1/06_MASTER_DESIGN.md) on 12 December 2026, completing [Phase 1](docs/phase_1/README.md). Phase 2 starts with a sampled PKL training check on a T4 GPU (E5). The team will use the measured runtime and available GPU hours to set the experiment size.
