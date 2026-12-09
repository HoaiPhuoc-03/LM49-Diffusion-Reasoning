# Related Work Evaluation PoC: Smoke Evidence

**Purpose:** verify that a tiny evaluation script can parse common numeric final answers and calculate exact-match accuracy. This is a synthetic software smoke test, not a model result or benchmark result.

## Commands run

```powershell
python -m unittest poc.test_evaluate_math -v
python poc/evaluate_math.py poc/fixtures/related_work_eval_smoke.jsonl --output poc/results/related_work_eval_smoke.json
```

## Observed outcome

- Unit tests: **6 passed**.
- Synthetic examples: **2 / 3** numeric exact matches.
- Prediction parse rate: **3 / 3 (100%)**.
- The generated JSON summary is at `poc/results/related_work_eval_smoke.json` locally. The repository's existing `.gitignore` excludes generated files under `poc/results/`; this note and the fixture keep the verification reproducible in the source repository.

The three fixture rows deliberately include two correct answers and one incorrect answer. They cover the expected scoring behavior only; they say nothing about any model's reasoning ability.
