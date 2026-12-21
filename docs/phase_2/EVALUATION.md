# GSM8K data and evaluation

## Dataset identity and splits

The project uses `openai/gsm8k`, configuration `main`, at dataset revision `main`. Pass `--dataset-commit <resolved-commit>` when the immutable upstream revision is known. The manifest always hashes the exact train, test, and E3 source files with SHA-256, so an export remains identifiable even if the upstream `main` alias later moves. Keep the downloaded source and large result files on Drive; commit only code, configuration, manifests, and small fixtures. `configs/data.yaml` records the split and stable ID policy.

The stable ID is `main/{split}/{source_index}`. The 20 train-row indices from the primary E3 run are a fixed development set. Exclude them from training. Keep the source test split for final evaluation. The preparation script checks that each saved E3 question and numeric gold answer match the supplied train row before writing the dev split.

Prepare from a local export of the official `main/train` split and the saved E3 generation file:

```powershell
python scripts/prepare_data.py `
  --train-jsonl <Drive-export-of-gsm8k-main-train.jsonl> `
  --e3-jsonl poc/evidence/run_20261211T0053Z/e3_generations_g128_s64_b32.json `
  --test-jsonl <Drive-export-of-gsm8k-main-test.jsonl> `
  --dataset-commit <resolved-upstream-commit> `
  --output-dir <Drive-output-folder>/gsm8k
```

Each source JSONL row must contain `question` and `answer`, in source order. The command writes `train.jsonl`, `dev.jsonl`, `test.jsonl`, and a manifest with excluded IDs and counts. `--test-jsonl` is optional for dev-only checks; provide it for final evaluation. Do not expose `answer` or `reference` to the prompt builder.

## Prompt and generation records

Use the E3 system prompt and tokenizer chat template, then append `<reasoning>`. The generation contract returns one record per sample with `id`, raw `prediction`, and `reference`. Store any additional raw completion, model/config, seed, and decoding metadata beside those fields so another member can reproduce scoring. Each run must contain each evaluation ID exactly once.

`src/lm49/datasets/gsm8k.py` provides stable IDs, input validation, JSONL helpers, and `build_prompt`. Passing Thi's tokenizer returns token IDs using its default special-token behavior; without it the function returns the prompt content for inspection. This tokenization path still needs a comparison against Thi's actual generation function.

## Scoring and paired comparison

`scripts/evaluate.py predictions.jsonl` uses the Phase 1 shared numeric scorer. It reports numeric exact match over all supplied IDs and parse rate separately. Invalid/missing predictions count as incorrect and remain in the denominator. Pass `--expected-ids <dev-or-test-ids.jsonl>` to reject a run that is missing any expected sample.

Compare at least two runs with:

```powershell
python scripts/compare_runs.py `
  Base=base.jsonl Adapted-Diffu-GRPO=adapted.jsonl Sampled-PKL=sampled.jsonl `
  --baseline Base `
  --expected-ids <Drive-export-of-eval-ids.jsonl> `
  --output comparison.json
```

The comparison rejects duplicate IDs, missing/extra IDs between runs, and differing references. Pass `--expected-ids` for final results to also detect IDs omitted by all runs. It reports metrics over the fixed ID set and preserves each raw completion in the per-ID table. Use identical IDs, prompt/chat template, parser, and generation settings for all three checkpoints.

With `--baseline Base`, the paired summary also counts both-correct, both-incorrect, corrected and regressed examples. The accuracy change in percentage points is `100 * (corrected - regressed) / N`. Generated runs carry provenance, and comparison rejects differing settings or mixed configurations. Inspect the per-ID table to select 6–10 errors and 2–3 illustrative examples for the report.

## Resumable generation

On the integrated branch with Thi's runtime and CUDA dependencies installed, use the same prepared dataset and seed for all runs. The following commands use the E3 evaluation preset in `configs/model.yaml`. Confirm the final evaluation scope and seed with the group before running the final comparison.

```powershell
python scripts/generate_evaluation.py --data <prepared-test.jsonl> --base --seed 42 --output <results>/base.jsonl
python scripts/generate_evaluation.py --data <prepared-test.jsonl> --adapter <final-adapted-dir> --seed 42 --output <results>/adapted.jsonl
python scripts/generate_evaluation.py --data <prepared-test.jsonl> --adapter <final-pkl-dir> --seed 42 --output <results>/sampled.jsonl
```

Rerun the same command to skip completed IDs. Each completed record is flushed to disk with its raw prediction, score, generation statistics, seed and run identity. The identity includes dataset content, model configuration, adapter file hashes and relevant code hashes. Use one writer per output file. A partial final JSONL line is rejected for manual recovery. Preserve the file and remove only the incomplete tail after checking it. Use a separate output file for each checkpoint.

## E5 handoff and verification limits

Thi's `docs/phase_2/E5_AND_RUNTIME.md` documents runtime, E5 and adapter reload results. The [shared outputs](https://drive.google.com/drive/folders/1oXfyv79UWSY1y9M0TFxr8ui1DAVUyECw) contain the rollout evidence. E5 adapters are smoke-test artifacts and must not be used as final checkpoints.

The strict scorer rejects `\boxed{240} minutes` when the answer is expected to be numeric alone. This can change whether a rollout group has mixed rewards. Agree on any parser change with Phước because training rewards use the same scorer. Until then, retain the shared scorer. Inspect mixed-reward E5 groups against the saved raw rollouts.

The CPU tests cover E3 scoring, simulated interruption and resume, configuration mismatch, duplicate IDs, and paired counts. Real LLaDA generation through the new evaluation CLI and the final three-checkpoint comparison still require the integrated runtime and GPU. No final accuracy claims can be made from these CPU checks.

## Current verification and remaining handoffs

The committed E3 artifacts include 20 train examples and both generation lengths. CPU scoring must reproduce 14/20 (70%) at 128 generated tokens and 17/20 (85%) at 256 tokens; both saved runs should have parse rate 20/20 (100%). These are pipeline checks, not final model claims.

The checked-in E3 JSON files do not contain the full 7,473-row source train split or test split. Obtain the pinned source export from the team's Drive before preparing full train/dev/test files. Thi's generation function and Phước's trainer integration are separate handoffs; this code only defines the prompt/data/evaluation boundary and will need an integration check when those branches arrive. Partial-generation resume and adapter reload are also not integrated or verified yet.
