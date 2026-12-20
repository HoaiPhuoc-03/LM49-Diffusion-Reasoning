"""Prepare GSM8K JSONL splits and exclude the fixed E3 dev IDs from training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lm49.datasets.gsm8k import from_source_row, read_jsonl, stable_id, write_jsonl
from lm49.evaluation.math_answers import score_answer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(
    source_path: Path,
    e3_path: Path,
    output_dir: Path,
    test_path: Path | None = None,
    dataset_commit: str | None = None,
) -> dict[str, int]:
    source_rows = read_jsonl(source_path)
    e3_rows = read_jsonl(e3_path)
    e3_by_index: dict[int, dict] = {}
    for row in e3_rows:
        index = row.get("dev_index")
        if not isinstance(index, int) or index < 0:
            raise ValueError("E3 rows must include a non-negative dev_index")
        if index in e3_by_index:
            raise ValueError(f"duplicate E3 train index: {index}")
        e3_by_index[index] = row

    dev: list[dict] = []
    for source_index, row in sorted(e3_by_index.items()):
        if source_index >= len(source_rows):
            raise ValueError(f"E3 source index {source_index} is outside the supplied train split")
        source = source_rows[source_index]
        e3_question = row.get("question")
        if source.get("question", "").strip() != str(e3_question).strip():
            raise ValueError(f"E3 question at source index {source_index} does not match the supplied train split")
        try:
            answer_match = score_answer(str(row.get("gold", "")), str(source.get("answer", ""))).correct
        except ValueError as error:
            raise ValueError(f"cannot compare E3 and source gold answer at train index {source_index}") from error
        if not answer_match:
            raise ValueError(f"E3 gold answer at train index {source_index} does not match the supplied train split")
        record = from_source_row(source, "train", source_index).to_dict()
        dev.append(record)

    e3_ids = {stable_id("train", index) for index in e3_by_index}
    train = [
        from_source_row(row, "train", index).to_dict()
        for index, row in enumerate(source_rows)
        if stable_id("train", index) not in e3_ids
    ]
    write_jsonl(output_dir / "train.jsonl", train)
    write_jsonl(output_dir / "dev.jsonl", dev)
    test_count = 0
    if test_path is not None:
        test_rows = read_jsonl(test_path)
        test = [from_source_row(row, "test", index).to_dict() for index, row in enumerate(test_rows)]
        write_jsonl(output_dir / "test.jsonl", test)
        test_count = len(test)
    prepared_hashes = {
        split: sha256_file(output_dir / f"{split}.jsonl")
        for split in ("train", "dev", "test")
        if (output_dir / f"{split}.jsonl").exists()
    }
    manifest = {
        "dataset": "openai/gsm8k",
        "config": "main",
        "revision": "main",
        "dataset_commit": dataset_commit,
        "source_train_file": source_path.name,
        "source_train_url": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
        "source_train_sha256": sha256_file(source_path),
        "source_test_file": test_path.name if test_path else None,
        "source_test_url": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl" if test_path else None,
        "source_test_sha256": sha256_file(test_path) if test_path else None,
        "e3_source_file": e3_path.name,
        "e3_source_sha256": sha256_file(e3_path),
        "excluded_train_ids": sorted(e3_ids),
        "counts": {"train": len(train), "dev": len(dev), "test": test_count},
        "prepared_sha256": prepared_hashes,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest["counts"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True, help="Raw GSM8K main/train JSONL")
    parser.add_argument("--e3-jsonl", type=Path, required=True, help="Saved E3 generation JSONL with dev_index and question")
    parser.add_argument("--test-jsonl", type=Path, help="Optional raw GSM8K main/test JSONL")
    parser.add_argument("--dataset-commit", help="Optional immutable upstream dataset commit SHA")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    counts = prepare(args.train_jsonl, args.e3_jsonl, args.output_dir, args.test_jsonl, args.dataset_commit)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
