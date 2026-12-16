"""Align and compare checkpoint predictions by stable dataset ID."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from lm49.evaluation.evaluate_math import evaluate_records


def index_by_id(records: Sequence[Mapping[str, Any]], run_name: str) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for index, record in enumerate(records, start=1):
        sample_id = str(record.get("id", ""))
        if not sample_id:
            raise ValueError(f"{run_name} record {index} has no id")
        if sample_id in indexed:
            raise ValueError(f"{run_name} has duplicate id {sample_id}")
        indexed[sample_id] = record
    return indexed


def verify_expected_ids(records: Sequence[Mapping[str, Any]], expected_ids: Sequence[str], run_name: str) -> None:
    actual = set(index_by_id(records, run_name))
    expected = set(expected_ids)
    if len(expected) != len(expected_ids) or not expected:
        raise ValueError("expected IDs must be a non-empty unique list")
    missing, extra = expected - actual, actual - expected
    if missing or extra:
        raise ValueError(f"{run_name} does not match expected IDs: missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}")


def compare_runs(
    runs: Mapping[str, Sequence[Mapping[str, Any]]],
    expected_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute metrics over the exact shared ID set, rejecting incomplete runs."""
    if len(runs) < 2:
        raise ValueError("comparison requires at least two runs")
    indexed = {name: index_by_id(rows, name) for name, rows in runs.items()}
    shared_ids = set(next(iter(indexed.values())))
    if not shared_ids:
        raise ValueError("comparison requires at least one sample")
    for name, records in indexed.items():
        ids = set(records)
        missing, extra = shared_ids - ids, ids - shared_ids
        if missing or extra:
            raise ValueError(
                f"{name} ID set differs: missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}"
            )
    if expected_ids is not None:
        expected_id_set = set(expected_ids)
        if len(expected_id_set) != len(expected_ids) or not expected_id_set:
            raise ValueError("expected IDs must be a non-empty unique list")
        missing, extra = expected_id_set - shared_ids, shared_ids - expected_id_set
        if missing or extra:
            raise ValueError(f"shared runs do not match expected IDs: missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}")

    results: dict[str, Any] = {}
    evaluated_by_run: dict[str, dict[str, Mapping[str, Any]]] = {}
    ordered_ids = sorted(shared_ids)
    for name, records in indexed.items():
        aligned = [records[sample_id] for sample_id in ordered_ids]
        results[name] = evaluate_records(aligned)
        evaluated_by_run[name] = {item["id"]: item for item in results[name]["items"]}

    rows = []
    for sample_id in ordered_ids:
        item: dict[str, Any] = {"id": sample_id}
        references = {str(records[sample_id].get("reference", "")) for records in indexed.values()}
        if len(references) != 1:
            raise ValueError(f"reference differs across runs for id {sample_id}")
        item["reference"] = references.pop()
        for name, records in indexed.items():
            evaluated = evaluated_by_run[name][sample_id]
            item[name] = {
                "prediction": records[sample_id].get("prediction", ""),
                "normalized_prediction": evaluated["prediction"],
                "parsed": evaluated["parsed"],
                "correct": evaluated["correct"],
            }
        rows.append(item)
    return {
        "metric": "numeric_exact_match",
        "examples": len(ordered_ids),
        "runs": {
            name: {
                "correct": result["correct"],
                "accuracy": result["accuracy"],
                "parse_rate": result["prediction_parse_rate"],
            }
            for name, result in results.items()
        },
        "items": rows,
    }
