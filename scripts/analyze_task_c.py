#!/usr/bin/env python3
"""Reproducible CPU analysis for LM49 Phase 2 Task C (200-sample GSM8K test eval).

Computes:
- Per-model accuracy, Wilson 95% CI, parse rate, parse-status and answer-source breakdowns,
  and generation cost statistics directly from saved JSONL prediction files.
- Independent CPU re-scoring check against stored `score` dicts using the shared math scorer.
- Paired 2x2 contingency tables, exact two-sided McNemar p-values, paired bootstrap 95% CIs,
  raw-text change rates, and transition decomposition (format/parse vs. reasoning transitions).

Example:
    PYTHONPATH=src python3 scripts/analyze_task_c.py \
        --base path/to/base.jsonl \
        --adapted path/to/adapted.jsonl \
        --sampled path/to/sampled.jsonl \
        --expected-ids path/to/test_200_seed42.jsonl \
        --output-json path/to/task_c_analysis.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from lm49.evaluation.generation import canonical_hash
from lm49.evaluation.math_answers import score_answer


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def wilson_ci(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact_p(corrected: int, regressed: int) -> float:
    n = corrected + regressed
    if n == 0:
        return 1.0
    k = min(corrected, regressed)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci_pp(
    y_base: list[int],
    y_cand: list[int],
    num_resamples: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(y_base)
    diffs = [c - b for b, c in zip(y_base, y_cand)]
    means: list[float] = []
    for _ in range(num_resamples):
        total = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append(100.0 * total / n)
    means.sort()
    lo_idx = int(0.025 * num_resamples)
    hi_idx = min(num_resamples - 1, int(0.975 * num_resamples))
    return means[lo_idx], means[hi_idx]


def summarize_run(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    rescore_mismatches = 0
    parse_status = Counter()
    answer_source = Counter()
    correct = 0
    ok_correct = 0

    for row in rows:
        res = score_answer(row["prediction"], row["reference"])
        stored = row["score"]
        pred_ok = res.prediction.status == "ok"
        if (
            res.correct != stored["correct"]
            or pred_ok != stored["parsed"]
            or res.prediction.status != stored["parse_status"]
            or res.prediction.source != stored["answer_source"]
        ):
            rescore_mismatches += 1
        parse_status[res.prediction.status] += 1
        answer_source[res.prediction.source or "none"] += 1
        if res.correct:
            correct += 1
            if pred_ok:
                ok_correct += 1

    ci_lo, ci_hi = wilson_ci(correct, n)
    ok_total = parse_status["ok"]
    total_seconds = sum(float(r["generation"]["seconds"]) for r in rows)
    avg_tokens = sum(int(r["generation"]["content_tokens"]) for r in rows) / n
    hit_budget = sum(1 for r in rows if r["generation"]["hit_length_budget"])
    leftover_masks = sum(int(r["generation"]["leftover_masks"]) for r in rows)
    adapter_info = rows[0]["run"]["config"].get("adapter_sha256")
    adapter_sha = (
        adapter_info.get("adapter_model.safetensors")
        if isinstance(adapter_info, dict)
        else None
    )

    return {
        "name": name,
        "examples": n,
        "correct": correct,
        "accuracy": round(correct / n, 6),
        "wilson_95_ci": [round(ci_lo, 6), round(ci_hi, 6)],
        "parse_ok": ok_total,
        "parse_rate": round(ok_total / n, 6),
        "accuracy_given_parse_ok": round(ok_correct / ok_total, 6) if ok_total else 0.0,
        "parse_status_counts": dict(parse_status),
        "answer_source_counts": dict(answer_source),
        "rescore_mismatches": rescore_mismatches,
        "avg_content_tokens": round(avg_tokens, 2),
        "hit_length_budget": hit_budget,
        "leftover_masks": leftover_masks,
        "total_eval_seconds": round(total_seconds, 2),
        "total_eval_hours": round(total_seconds / 3600.0, 4),
        "mean_seconds_per_example": round(total_seconds / n, 2),
        "dataset_sha256": rows[0]["run"]["dataset_sha256"],
        "run_sha256": rows[0]["run_sha256"],
        "adapter_safetensors_sha256": adapter_sha,
    }


def summarize_pair(
    base_name: str,
    base_rows: list[dict[str, Any]],
    cand_name: str,
    cand_rows: list[dict[str, Any]],
    bootstrap_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    ya = [1 if r["score"]["correct"] else 0 for r in base_rows]
    yb = [1 if r["score"]["correct"] else 0 for r in cand_rows]
    both_correct = sum(1 for a, b in zip(ya, yb) if a == 1 and b == 1)
    both_incorrect = sum(1 for a, b in zip(ya, yb) if a == 0 and b == 0)
    corrected = sum(1 for a, b in zip(ya, yb) if a == 0 and b == 1)
    regressed = sum(1 for a, b in zip(ya, yb) if a == 1 and b == 0)
    delta_pp = 100.0 * (corrected - regressed) / len(ya)

    # Decompose transitions by whether the failed side was a parse failure or parsed numeric error.
    corrected_from_parse_fail = 0
    corrected_from_numeric_error = 0
    regressed_to_parse_fail = 0
    regressed_to_numeric_error = 0
    for ra, rb in zip(base_rows, cand_rows):
        ca, cb = ra["score"]["correct"], rb["score"]["correct"]
        pa, pb = ra["score"]["parse_status"] == "ok", rb["score"]["parse_status"] == "ok"
        if not ca and cb:
            if not pa:
                corrected_from_parse_fail += 1
            else:
                corrected_from_numeric_error += 1
        elif ca and not cb:
            if not pb:
                regressed_to_parse_fail += 1
            else:
                regressed_to_numeric_error += 1

    raw_text_identical = sum(
        1 for ra, rb in zip(base_rows, cand_rows) if ra["prediction"] == rb["prediction"]
    )
    parsed_ans_identical = sum(
        1
        for ra, rb in zip(base_rows, cand_rows)
        if ra["score"]["prediction"] == rb["score"]["prediction"]
    )

    boot_lo, boot_hi = paired_bootstrap_ci_pp(
        ya, yb, num_resamples=bootstrap_resamples, seed=seed
    )
    return {
        "pair": f"{cand_name} vs {base_name}",
        "both_correct": both_correct,
        "both_incorrect": both_incorrect,
        "corrected": corrected,
        "regressed": regressed,
        "delta_pp": round(delta_pp, 4),
        "mcnemar_exact_p": round(mcnemar_exact_p(corrected, regressed), 6),
        "paired_bootstrap_95_ci_pp": [round(boot_lo, 4), round(boot_hi, 4)],
        "transition_breakdown": {
            "corrected_from_parse_fail": corrected_from_parse_fail,
            "corrected_from_numeric_error": corrected_from_numeric_error,
            "regressed_to_parse_fail": regressed_to_parse_fail,
            "regressed_to_numeric_error": regressed_to_numeric_error,
        },
        "raw_text_identical": raw_text_identical,
        "raw_text_changed": len(ya) - raw_text_identical,
        "raw_text_changed_rate": round((len(ya) - raw_text_identical) / len(ya), 6),
        "parsed_answer_identical": parsed_ans_identical,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze LM49 Task C 200-sample evaluation runs.")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--sampled", type=Path, required=True)
    parser.add_argument("--expected-ids", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    expected_rows = load_jsonl(args.expected_ids)
    expected_ids = [r["id"] for r in expected_rows]
    expected_raw_sha = hashlib.sha256(args.expected_ids.read_bytes()).hexdigest()
    expected_canon_sha = canonical_hash(expected_rows)

    runs = {
        "Base": load_jsonl(args.base),
        "Adapted-Diffu-GRPO": load_jsonl(args.adapted),
        "Sampled-PKL": load_jsonl(args.sampled),
    }

    for name, rows in runs.items():
        ids = [r["id"] for r in rows]
        if ids != expected_ids:
            raise ValueError(f"{name} IDs do not match expected IDs in exact order")
        if rows[0]["run"]["dataset_sha256"] != expected_canon_sha:
            raise ValueError(f"{name} dataset_sha256 does not match expected canonical hash")

    result = {
        "dataset": {
            "path": str(args.expected_ids),
            "examples": len(expected_rows),
            "raw_sha256": expected_raw_sha,
            "canonical_sha256": expected_canon_sha,
        },
        "runs": {name: summarize_run(name, rows) for name, rows in runs.items()},
        "paired": [
            summarize_pair("Base", runs["Base"], "Sampled-PKL", runs["Sampled-PKL"], args.bootstrap_resamples, args.seed),
            summarize_pair("Base", runs["Base"], "Adapted-Diffu-GRPO", runs["Adapted-Diffu-GRPO"], args.bootstrap_resamples, args.seed),
            summarize_pair("Adapted-Diffu-GRPO", runs["Adapted-Diffu-GRPO"], "Sampled-PKL", runs["Sampled-PKL"], args.bootstrap_resamples, args.seed),
        ],
    }

    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
