"""Compare two or more checkpoint prediction JSONL files on identical IDs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lm49.datasets.gsm8k import read_jsonl
from lm49.evaluation.paired import compare_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="NAME=predictions.jsonl (at least two)")
    parser.add_argument("--expected-ids", type=Path, help="JSONL file containing the complete evaluation ID set")
    parser.add_argument("--baseline", help="Run name used for paired corrections and regressions")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    runs = {}
    for value in args.runs:
        if "=" not in value:
            parser.error(f"expected NAME=PATH, got {value!r}")
        name, filename = value.split("=", 1)
        if not name or name in runs:
            parser.error(f"run name is empty or repeated: {name!r}")
        runs[name] = read_jsonl(Path(filename))
    expected_ids = None
    if args.expected_ids:
        expected_ids = [str(row.get("id", "")) for row in read_jsonl(args.expected_ids)]
    result = compare_runs(runs, expected_ids, args.baseline)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
