# GĐ1 Evaluation PoC

This PoC checks a small numeric-answer evaluation path for reasoning generations. It does not load a model, download data, train, or run generated code.

From the repository root, run:

```powershell
python -m unittest poc.test_evaluate_math -v
python poc/evaluate_math.py poc/fixtures/related_work_eval_smoke.jsonl --output poc/results/related_work_eval_smoke.json
```

Input is JSONL with `id`, `reference`, and `prediction` string fields. References can use the GSM8K `####` marker; predictions may use that marker, `\\boxed{...}`, an explicit answer label, or a final standalone number. The evaluator reports numeric exact-match accuracy and prediction parse rate. It intentionally does not claim symbolic equivalence or support nonnumeric tasks.

`fixtures/related_work_eval_smoke.jsonl` contains synthetic examples only. `results/related_work_eval_smoke.json` is a parser/scoring smoke-test artifact, not a model result or benchmark result.
