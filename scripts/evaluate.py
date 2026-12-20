"""Score one JSONL prediction file with the shared GSM8K numeric scorer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lm49.evaluation.evaluate_math import evaluate_records, read_jsonl
from lm49.evaluation.paired import index_by_id, verify_expected_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="JSONL rows with id, reference, prediction")
    parser.add_argument("--expected-ids", type=Path, help="JSONL file containing the complete evaluation ID set")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = read_jsonl(args.predictions)
    index_by_id(records, args.predictions.stem)
    if args.expected_ids:
        expected_records = read_jsonl(args.expected_ids)
        verify_expected_ids(records, [str(row.get("id", "")) for row in expected_records], args.predictions.stem)
    result = evaluate_records(records)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
