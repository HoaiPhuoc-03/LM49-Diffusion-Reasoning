"""Independent CPU audit & cross-lingual EN-50 vs. VI-50 transfer analysis for LM49."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_SRC = Path("/home/sv/Code/NLP-Final/src")
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from lm49.datasets.gsm8k import read_jsonl
from lm49.evaluation.evaluate_math import evaluate_records
from lm49.evaluation.math_answers import parse_prediction, score_answer

VI_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]",
    re.UNICODE,
)
ANSWER_TAG_RE = re.compile(r"<answer\s*>(.*?)(?:</answer\s*>|\Z)", re.I | re.S)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    a_correct: list[int], b_correct: list[int], *, n_boot: int = 10000, seed: int = 42
) -> tuple[float, float]:
    n = len(a_correct)
    diffs = [a - b for a, b in zip(a_correct, b_correct)]
    rng = random.Random(seed)
    samples = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        samples.append(100.0 * s / n)
    samples.sort()
    return (samples[int(0.025 * n_boot)], samples[int(0.975 * n_boot)])


def detect_reasoning_language(prediction: str) -> str:
    text = prediction.split("<|eot_id|>")[0].split("<|endoftext|>")[0]
    vi_chars = len(VI_DIACRITIC_RE.findall(text))
    words = max(len(text.split()), 1)
    vi_ratio = vi_chars / words
    if vi_ratio >= 0.25:
        return "vietnamese"
    if vi_chars >= 3:
        return "mixed"
    return "english_codeswitch"


def summarize_model(rows_by_id: dict[str, dict[str, Any]], ids: list[str]) -> dict[str, Any]:
    n = len(ids)
    rescore_mismatches = 0
    correct = 0
    parse_ok = 0
    statuses: dict[str, int] = {"ok": 0, "invalid": 0, "missing": 0, "conflict": 0}
    sources: dict[str, int] = {}
    langs: dict[str, int] = {"vietnamese": 0, "mixed": 0, "english_codeswitch": 0}
    prompt_toks: list[int] = []
    comp_lens: list[int] = []
    hit_ceiling_254 = 0
    leftover_masks = 0
    correct_value_inside_invalid_tag = 0

    for sid in ids:
        row = rows_by_id[sid]
        pred = row["prediction"]
        ref = row["reference"]
        re_scored = score_answer(pred, ref)
        saved = row["score"]
        if bool(re_scored.correct) != bool(saved["correct"]) or re_scored.prediction.status != saved["parse_status"]:
            rescore_mismatches += 1
        if re_scored.correct:
            correct += 1
        st = re_scored.prediction.status
        statuses[st] = statuses.get(st, 0) + 1
        if st == "ok":
            parse_ok += 1
        src = re_scored.prediction.source or "none"
        sources[src] = sources.get(src, 0) + 1
        langs[detect_reasoning_language(pred)] += 1
        gen = row.get("generation") or {}
        if gen.get("prompt_tokens") is not None:
            prompt_toks.append(int(gen["prompt_tokens"]))
        if gen.get("end_index") is not None:
            ei = int(gen["end_index"])
            comp_lens.append(ei)
            if ei >= 254:
                hit_ceiling_254 += 1
        if gen.get("leftover_masks"):
            leftover_masks += int(gen["leftover_masks"])
        # Check if invalid answer actually contained the exact gold number + trailing Vietnamese unit/text
        if st == "invalid":
            m = ANSWER_TAG_RE.search(pred)
            gold_str = str(re_scored.reference)
            if m and re.search(rf"(?<!\d){re.escape(gold_str)}(?!\d)", m.group(1).replace(",", "")):
                correct_value_inside_invalid_tag += 1

    lo, hi = wilson_ci(correct, n)
    return {
        "n": n,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / n, 2),
        "wilson_95_ci_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "parse_ok": parse_ok,
        "parse_rate_pct": round(100.0 * parse_ok / n, 2),
        "acc_given_parse_ok_pct": round(100.0 * correct / parse_ok, 2) if parse_ok else 0.0,
        "statuses": statuses,
        "sources": sources,
        "reasoning_languages": langs,
        "mean_prompt_tokens": round(statistics.mean(prompt_toks), 1) if prompt_toks else None,
        "mean_end_index": round(statistics.mean(comp_lens), 1) if comp_lens else None,
        "end_index_ge_254": hit_ceiling_254,
        "leftover_mask_tokens": leftover_masks,
        "rescore_mismatches": rescore_mismatches,
        "invalid_with_gold_inside_tag": correct_value_inside_invalid_tag,
    }


def paired_compare(
    a_by_id: dict[str, dict[str, Any]],
    b_by_id: dict[str, dict[str, Any]],
    ids: list[str],
) -> dict[str, Any]:
    both_ok = both_bad = a_only = b_only = 0
    a_only_parse = a_only_num = 0
    b_only_parse = b_only_num = 0
    raw_changed = 0
    a_vec, b_vec = [], []
    a_only_ids, b_only_ids = [], []
    for sid in ids:
        ra, rb = a_by_id[sid], b_by_id[sid]
        ca = int(bool(ra["score"]["correct"]))
        cb = int(bool(rb["score"]["correct"]))
        a_vec.append(ca)
        b_vec.append(cb)
        if ra["prediction"] != rb["prediction"]:
            raw_changed += 1
        if ca and cb:
            both_ok += 1
        elif (not ca) and (not cb):
            both_bad += 1
        elif ca and not cb:
            a_only += 1
            a_only_ids.append(sid)
            if rb["score"]["parse_status"] == "ok":
                a_only_num += 1
            else:
                a_only_parse += 1
        else:
            b_only += 1
            b_only_ids.append(sid)
            if ra["score"]["parse_status"] == "ok":
                b_only_num += 1
            else:
                b_only_parse += 1
    n = len(ids)
    delta_pp = 100.0 * (a_only - b_only) / n
    p_val = mcnemar_exact(a_only, b_only)
    ci_lo, ci_hi = paired_bootstrap_ci(a_vec, b_vec)
    return {
        "n": n,
        "both_correct": both_ok,
        "both_wrong": both_bad,
        "a_only_corrected": a_only,
        "a_only_parse": a_only_parse,
        "a_only_numeric": a_only_num,
        "b_only_regressed": b_only,
        "b_only_parse": b_only_parse,
        "b_only_numeric": b_only_num,
        "delta_pp": round(delta_pp, 2),
        "mcnemar_exact_p": round(p_val, 4),
        "bootstrap_95_ci_pp": [round(ci_lo, 2), round(ci_hi, 2)],
        "raw_text_changed": raw_changed,
        "raw_text_changed_pct": round(100.0 * raw_changed / n, 1),
        "a_only_ids": a_only_ids,
        "b_only_ids": b_only_ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vi-ids", type=Path, required=True)
    parser.add_argument("--vi-base", type=Path, required=True)
    parser.add_argument("--vi-adapted", type=Path, required=True)
    parser.add_argument("--vi-sampled", type=Path, required=True)
    parser.add_argument("--en-base", type=Path, required=True)
    parser.add_argument("--en-adapted", type=Path, required=True)
    parser.add_argument("--en-sampled", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    ids = [r["id"] for r in read_jsonl(args.vi_ids)]
    assert len(ids) == 50

    vi_runs = {
        "Base": {r["id"]: r for r in read_jsonl(args.vi_base)},
        "Adapted-Diffu-GRPO": {r["id"]: r for r in read_jsonl(args.vi_adapted)},
        "Sampled-PKL": {r["id"]: r for r in read_jsonl(args.vi_sampled)},
    }
    en_runs = {
        "Base": {r["id"]: r for r in read_jsonl(args.en_base)},
        "Adapted-Diffu-GRPO": {r["id"]: r for r in read_jsonl(args.en_adapted)},
        "Sampled-PKL": {r["id"]: r for r in read_jsonl(args.en_sampled)},
    }

    # Verify provenance parity across VI and EN
    prov = {}
    for name in ("Base", "Adapted-Diffu-GRPO", "Sampled-PKL"):
        v0 = vi_runs[name][ids[0]]["run"]
        e0 = en_runs[name][ids[0]]["run"]
        prov[name] = {
            "code_sha256_match_en": v0["config"]["code_sha256"] == e0["config"]["code_sha256"],
            "adapter_sha256_match_en": v0["config"]["adapter_sha256"] == e0["config"]["adapter_sha256"],
            "generation_match_en": v0["config"]["generation"] == e0["config"]["generation"],
            "vi_dataset_sha256": v0["dataset_sha256"],
        }

    report = {
        "n": len(ids),
        "provenance_parity": prov,
        "vi_50_summary": {k: summarize_model(v, ids) for k, v in vi_runs.items()},
        "en_50_summary": {k: summarize_model(v, ids) for k, v in en_runs.items()},
        "vi_50_paired": {
            "Sampled-PKL_vs_Base": paired_compare(vi_runs["Sampled-PKL"], vi_runs["Base"], ids),
            "Adapted-Diffu-GRPO_vs_Base": paired_compare(vi_runs["Adapted-Diffu-GRPO"], vi_runs["Base"], ids),
            "Sampled-PKL_vs_Adapted-Diffu-GRPO": paired_compare(vi_runs["Sampled-PKL"], vi_runs["Adapted-Diffu-GRPO"], ids),
        },
        "cross_lingual_vi_vs_en": {
            name: paired_compare(vi_runs[name], en_runs[name], ids)
            for name in ("Base", "Adapted-Diffu-GRPO", "Sampled-PKL")
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
