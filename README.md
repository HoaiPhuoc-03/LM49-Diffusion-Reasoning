# LM49-Diffusion-Reasoning

**Status** · Project Initialization / Research & Design

- **Course** · Natural Language Processing final project, University of Science, VNU-HCM (HCMUS)
- **Topic LM49** · Training Diffusion Language Models for Reasoning Using Pseudo-Likelihood Functions
- **Final submission deadline** · 31 December 2026

## Project overview

LM49 investigates pseudo-likelihood-based training for reasoning in diffusion language models. The project spans problem definition, feasibility checks, implementation, controlled experiments, and an academic report.

## Problem statement

Estimating the probability of a complete response from a diffusion language model can require accounting for many denoising trajectories. This complicates training methods that rely on sequence likelihoods. The research problem is to design and evaluate a tractable training objective for reasoning that uses conditional token probabilities.

## Research objectives

- Define a reasoning task, its inputs and outputs, and an evaluation protocol.
- Assess whether candidate models and objectives can be implemented within the available compute budget.
- Evaluate the selected method against an appropriate baseline under comparable settings.
- Analyze aggregate performance and individual successes and failures.

## Reference paper

PADRE uses a pseudo-likelihood-based objective to align diffusion language models for reasoning. The paper is the starting point for the design and evaluation work. See [Shankar, EACL 2026](https://aclanthology.org/2026.eacl-long.257/).

## Master plan

| Phase | Focus | Deliverable |
| --- | --- | --- |
| 1. Research & Design | Define the problem, compare candidates, and validate feasibility | Master Design and proof of concept |
| 2. Implementation & Testing | Implement the selected method, baseline, and pipeline | Tested system |
| 3. Experiment & Analysis | Run controlled experiments and analyze results | Research results and analysis |
| 4. Documentation & Submission | Write the report, package the deliverables, and prepare for the oral defense | Final submission |

See the [master plan](docs/MASTER_PLAN.md) and [Phase 1 templates](docs/phase_1/README.md).

## Repository structure

| Path | Purpose |
| --- | --- |
| `.github/` | Issue and pull request templates |
| `configs/` | Versioned configuration files |
| `data/` | Local data layout and versioned dataset documentation |
| `docs/` | Research, design, and phase documentation |
| `references/` | Bibliographic references and source links |
| `src/lm49/` | Python package for the project implementation |
| `poc/` | Phase 1 feasibility scripts, notebooks, and evidence |
| `experiments/` | Experiment definitions and run instructions |
| `notebooks/` | Shared analysis notebooks |
| `scripts/` | Reusable command-line scripts |
| `tests/` | Test suite |
| `outputs/` | Local checkpoints, logs, results, and figures |
| `report/` | Academic report and submission materials |

See the [repository structure guide](docs/REPOSITORY_STRUCTURE.md) for placement rules.

## Getting started

With Git and Python 3, clone the repository, switch to the integration branch, and install the package skeleton in a virtual environment:

```bash
git clone https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning.git
cd LM49-Diffusion-Reasoning
git switch develop
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -c "import lm49"
```

The package has no runtime dependencies at initialization. Use [`.env.example`](.env.example) as a starting point when a local configuration file is needed.

## Contribution workflow

Create a task branch from `develop`, link it to an issue, and open a pull request back into `develop` for review. Use a reviewed pull request from `develop` to `main` to promote a stable version. See [CONTRIBUTING.md](CONTRIBUTING.md) for branch prefixes and commit conventions.

## Project status

The repository skeleton and Phase 1 templates are available. Phase 1 will evaluate candidate models, datasets, baselines, and methods before the team selects a design.

## References

- Shankar, S. (2026). [Pseudo-Likelihood Training for Reasoning Diffusion Language Models](https://aclanthology.org/2026.eacl-long.257/). EACL 2026, pp. 5514–5529.
