# Contributing to LM49

Start with an issue that describes the task and how to verify its completion. Use the research, implementation, experiment, or bug report template as applicable.

## Branch workflow

| Branch | Purpose |
| --- | --- |
| `main` | Stable version |
| `develop` | Integration branch |
| `research/*` | Research and design tasks |
| `feature/*` | Implementation tasks |
| `experiment/*` | Experiment tasks |
| `fix/*` | Bug fixes |
| `docs/*` | Documentation tasks |

Create a separate branch for each task. For example:

```bash
git switch develop
git pull --ff-only
git switch -c research/12-problem-definition
```

Push the task branch and open a pull request into `develop`. Link the issue, describe the changes, include verification evidence, and obtain a review before merging. Promote `develop` to `main` through a reviewed pull request. Direct commits to `main` are reserved for initialization. Keep existing branches and history intact. Force pushes and branch deletion are prohibited.

## Commit convention

Use the form `type: short imperative summary`.

```text
init: initialize project structure
docs: update research documentation
feat: implement new functionality
fix: resolve implementation issue
test: add unit tests
refactor: improve code structure
chore: update project configuration
exp: run controlled experiment
```

## What to include

- Cite reused papers, code, models, datasets, figures, and results.
- For experimental changes, include the configuration, the command to rerun the work, and links to measured results.
- Keep credentials, local datasets, checkpoints, caches, logs, and generated outputs outside Git. Commit small dataset metadata and preprocessing scripts where useful.
