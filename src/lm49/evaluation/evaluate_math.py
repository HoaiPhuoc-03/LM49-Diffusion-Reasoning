"""Evaluate final numeric answers in JSONL generations without loading a model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from lm49.evaluation.math_answers import score_answer


def evaluate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact match over every record and report parse rate separately."""
    items: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Record {index} must be a JSON object")
        sample_id = str(record.get("id", index))
        try:
            score = score_answer(record.get("prediction", ""), record.get("reference", ""))
        except ValueError as error:
            raise ValueError(f"Record {sample_id} has no parseable numeric reference") from error
        prediction = score.prediction
        items.append(
            {
                "id": sample_id,
                "reference": str(score.reference),
                "prediction": str(prediction.value) if prediction.value is not None else None,
                "parsed": prediction.status == "ok",
                "parse_status": prediction.status,
                "answer_source": prediction.source,
                "correct": score.correct,
            }
        )

    total = len(items)
    correct = sum(item["correct"] for item in items)
    parsed_predictions = sum(item["parsed"] for item in items)
    return {
        "metric": "numeric_exact_match",
        "examples": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "prediction_parse_rate": parsed_predictions / total if total else 0.0,
        "items": items,
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {line_number}: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number} must be a JSON object")
            records.append(row)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL with id, reference and prediction")
    parser.add_argument("--output", type=Path, help="Optional JSON results file")
    args = parser.parse_args()

    result = evaluate_records(read_jsonl(args.input))
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
