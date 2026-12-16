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
  --expected-ids <Drive-export-of-eval-ids.jsonl> `
  --output comparison.json
```

The comparison rejects duplicate IDs, missing/extra IDs between runs, and differing references. Pass `--expected-ids` for final results to also detect IDs omitted by all runs. It reports metrics over the fixed ID set and preserves each raw completion in the per-ID table. Use identical IDs, prompt/chat template, parser, and generation settings for all three checkpoints.

## Current verification and remaining handoffs

The committed E3 artifacts include 20 train examples and both generation lengths. CPU scoring must reproduce 14/20 (70%) at 128 generated tokens and 17/20 (85%) at 256 tokens; both saved runs should have parse rate 20/20 (100%). These are pipeline checks, not final model claims.

The checked-in E3 JSON files do not contain the full 7,473-row source train split or test split. Obtain the pinned source export from the team's Drive before preparing full train/dev/test files. Thi's generation function and Phước's trainer integration are separate handoffs; this code only defines the prompt/data/evaluation boundary and will need an integration check when those branches arrive. Partial-generation resume and adapter reload are also not integrated or verified yet.
