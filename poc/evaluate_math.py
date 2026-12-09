"""Evaluate final numeric answers in JSONL generations without loading a model."""

from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


_NUMBER = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_LABELED_RE = re.compile(
    rf"(?:final\s+answer|answer)\s*(?:is|:|=)?\s*\$?\s*({_NUMBER})",
    re.IGNORECASE,
)
_NUMBER_LINE_RE = re.compile(rf"^\s*\$?\s*({_NUMBER})\s*[.!]?\s*$")


def _canonical_number(value: str) -> str | None:
    cleaned = value.strip().replace(",", "").replace("$", "")
    try:
        number = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    if number == 0:
        return "0"
    return format(number.normalize(), "f")


def extract_final_answer(text: str) -> str | None:
    """Extract and normalize a numeric answer from common math answer formats.

    Supported formats include GSM8K's ``#### 42``, ``\\boxed{42}``,
    explicit ``Final answer: 42``/``The answer is 42`` labels, or a final
    standalone numeric line. Expressions and nonnumeric answers are rejected.
    """
    if not isinstance(text, str):
        return None

    if "####" in text:
        candidate = text.rsplit("####", maxsplit=1)[1].strip()
        match = _NUMBER_LINE_RE.fullmatch(candidate)
        return _canonical_number(match.group(1)) if match else None

    boxed = _BOXED_RE.findall(text)
    if boxed:
        return _canonical_number(boxed[-1])

    labeled = _LABELED_RE.findall(text)
    if labeled:
        return _canonical_number(labeled[-1])

    nonempty_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if nonempty_lines:
        match = _NUMBER_LINE_RE.fullmatch(nonempty_lines[-1])
        if match:
            return _canonical_number(match.group(1))
    return None


def evaluate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute numeric exact-match accuracy and prediction parse rate."""
    items: list[dict[str, Any]] = []
    correct = 0
    parsed_predictions = 0

    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Record {index} must be a JSON object")
        reference = extract_final_answer(record.get("reference", ""))
        if reference is None:
            raise ValueError(f"Record {index} has no parseable numeric reference")
        prediction = extract_final_answer(record.get("prediction", ""))
        parsed = prediction is not None
        parsed_predictions += int(parsed)
        is_correct = parsed and prediction == reference
        correct += int(is_correct)
        items.append(
            {
                "id": str(record.get("id", index)),
                "reference": reference,
                "prediction": prediction,
                "parsed": parsed,
                "correct": is_correct,
            }
        )

    total = len(items)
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
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object")
            records.append(row)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL with id/reference/prediction")
    parser.add_argument("--output", type=Path, help="Optional path for JSON results")
    args = parser.parse_args()

    result = evaluate_records(read_jsonl(args.input))
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
