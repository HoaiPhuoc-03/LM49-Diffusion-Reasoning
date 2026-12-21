"""Save and resume one scored completion per evaluation ID."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from lm49.evaluation.evaluate_math import evaluate_records
from lm49.evaluation.paired import index_by_id


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sample_seed(seed: int, sample_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % (2**31)


def run_generation(
    records: Sequence[Mapping[str, Any]],
    output: Path,
    config: Mapping[str, Any],
    generate: Callable[[str, int], tuple[str, Mapping[str, Any]]],
    seed: int,
) -> int:
    """Append completed samples. The callback receives only the question and seed.

    Resume rejects mismatched runs and incomplete JSONL tails. Use one writer per file.
    """
    indexed = index_by_id(records, "evaluation dataset")
    if not indexed:
        raise ValueError("evaluation dataset is empty")
    for sample_id, row in indexed.items():
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"missing question for {sample_id}")
        evaluate_records([{"id": sample_id, "reference": row.get("reference", "")}])
    run = {"config": dict(config), "seed": seed, "dataset_sha256": canonical_hash(list(records))}
    run_hash = canonical_hash(run)
    completed: set[str] = set()
    if output.exists():
        with output.open(encoding="utf-8", newline="") as source:
            for line_number, line in enumerate(source, 1):
                if not line.endswith("\n"):
                    raise ValueError(f"incomplete JSONL tail at line {line_number}; preserve and repair the file before resuming")
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSON at output line {line_number}") from error
                if not isinstance(row, dict):
                    raise ValueError(f"output line {line_number} is not an object")
                sample_id = row.get("id")
                if sample_id not in indexed or sample_id in completed:
                    raise ValueError(f"unknown or duplicate output ID: {sample_id}")
                if row.get("run_sha256") != run_hash or row.get("reference") != indexed[sample_id]["reference"]:
                    raise ValueError(f"output run or reference mismatch for {sample_id}")
                completed.add(sample_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8", newline="\n") as destination:
        for sample_id, record in indexed.items():
            if sample_id in completed:
                continue
            item_seed = sample_seed(seed, sample_id)
            prediction, metadata = generate(record["question"], item_seed)
            if not isinstance(prediction, str):
                raise ValueError(f"generator returned non-text prediction for {sample_id}")
            scored = evaluate_records([{"id": sample_id, "reference": record["reference"], "prediction": prediction}])["items"][0]
            row = {"id": sample_id, "reference": record["reference"], "prediction": prediction,
                   "score": scored, "generation": dict(metadata), "sample_seed": item_seed,
                   "run": run, "run_sha256": run_hash}
            line = json.dumps(row, ensure_ascii=False).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
            destination.write(line + "\n")
            destination.flush()
            os.fsync(destination.fileno())
            completed.add(sample_id)
    return len(completed)
