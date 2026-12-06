# LM49 – Diffusion Language Models for Reasoning

Natural Language Processing final project at the University of Science, VNU-HCM (HCMUS).

## Overview

**Topic LM49** investigates how pseudo-likelihood functions can be used to train diffusion language models for reasoning. These models generate an answer through multiple denoising steps, which makes the probability of the complete answer expensive to compute. Pseudo-likelihood uses the probability of each token conditioned on the rest of the answer to build a training objective.

The project aims to define a reasoning task, check whether a candidate method is feasible with the available compute, and compare it with a baseline. Evaluation will include both quantitative results and an analysis of correct and incorrect answers.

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

**Current status** · Project initialization. Model, dataset, and baseline selection will take place during Research & Design.
