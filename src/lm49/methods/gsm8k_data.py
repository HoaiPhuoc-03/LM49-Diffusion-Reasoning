"""Validated loader for the prepared GSM8K dataset in ``src/lm49/datasets/gsm8k-main-prepared``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

DEFAULT_PREPARED_DIR = Path(__file__).resolve().parents[1] / "datasets" / "gsm8k-main-prepared"

PROMPT_TEMPLATE = (
    "Solve the following math word problem step by step. "
    "Put only the final numeric answer inside <answer>...</answer> tags.\n\n"
    "Question: {question}\n"
    "Solution:\n"
)


@dataclass(frozen=True)
class GSM8KExample:
    """Single validated GSM8K record keeping ``reference`` separate from the prompt."""

    sample_id: str
    question: str
    reference: str
    split: str
    source_index: int
    dataset_commit: str


def load_gsm8k_manifest(dataset_dir: Path | str = DEFAULT_PREPARED_DIR) -> Dict:
    """Load and validate ``manifest.json`` from the prepared GSM8K directory."""
    manifest_path = Path(dataset_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"GSM8K manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    if "dataset_commit" not in manifest or "counts" not in manifest:
        raise ValueError(f"Invalid GSM8K manifest missing required keys: {manifest_path}")
    return manifest


def load_gsm8k_split(
    split: str,
    dataset_dir: Path | str = DEFAULT_PREPARED_DIR,
    limit: Optional[int] = None,
) -> List[GSM8KExample]:
    """Load a prepared GSM8K split (``train``, ``dev``, or ``test``) without modifying records."""
    if split not in ("train", "dev", "test"):
        raise ValueError(f"Unsupported split {split!r}; expected 'train', 'dev', or 'test'.")
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0 or None, got {limit}")

    base_dir = Path(dataset_dir)
    manifest = load_gsm8k_manifest(base_dir)
    dataset_commit = str(manifest["dataset_commit"])
    split_path = base_dir / f"{split}.jsonl"
    if not split_path.is_file():
        raise FileNotFoundError(f"GSM8K split file not found: {split_path}")

    examples: List[GSM8KExample] = []
    seen_ids = set()

    with split_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            sample_id = str(row.get("id", "")).strip()
            question = str(row.get("question", "")).strip()
            reference = str(row.get("reference", row.get("answer", ""))).strip()
            if not sample_id or not question or not reference:
                raise ValueError(
                    f"Malformed GSM8K record at {split_path}:{line_no}: empty id/question/reference."
                )
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate GSM8K sample id {sample_id!r} in {split_path}")
            seen_ids.add(sample_id)

            examples.append(
                GSM8KExample(
                    sample_id=sample_id,
                    question=question,
                    reference=reference,
                    split=split,
                    source_index=int(row.get("source_index", line_no - 1)),
                    dataset_commit=dataset_commit,
                )
            )
            if limit is not None and len(examples) >= limit:
                break

    return examples


def verify_train_dev_disjoint(
    train_examples: Iterable[GSM8KExample],
    dev_examples: Iterable[GSM8KExample],
) -> None:
    """Raise ``ValueError`` if any sample ID appears in both train and dev."""
    train_ids = {ex.sample_id for ex in train_examples}
    dev_ids = {ex.sample_id for ex in dev_examples}
    overlap = sorted(train_ids & dev_ids)
    if overlap:
        raise ValueError(f"Train/dev overlap detected ({len(overlap)} IDs): {overlap[:5]}")


def format_gsm8k_prompt(question: str) -> str:
    """Format a GSM8K question into the shared `<answer>` prompt without gold leakage."""
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("question must be non-empty.")
    return PROMPT_TEMPLATE.format(question=clean_question)
