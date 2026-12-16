"""GSM8K records, stable IDs, and the shared LLaDA evaluation prompt."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

GSM8K_DATASET_ID = "openai/gsm8k"
GSM8K_CONFIG = "main"
GSM8K_REVISION = "main"
GSM_SYSTEM_PROMPT = (
    "You are a math expert. You will be given a question to solve. Solve it step by step. "
    "Wrap the final answer in \\boxed{}. \n"
    "Respond in the following format:\n"
    "<reasoning>\n"
    "Your reasoning here\n"
    "</reasoning>\n"
    "<answer>\n"
    "\\boxed{...}\n"
    "</answer>"
)


@dataclass(frozen=True)
class GSM8KRecord:
    id: str
    question: str
    answer: str
    split: str
    source_index: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "answer": self.answer,
            "reference": self.answer,
            "dataset": GSM8K_DATASET_ID,
            "config": GSM8K_CONFIG,
            "revision": GSM8K_REVISION,
            "split": self.split,
            "source_index": self.source_index,
        }


def stable_id(split: str, source_index: int) -> str:
    """Return a split-qualified, source-row ID that remains stable across exports."""
    if not split or any(char.isspace() for char in split):
        raise ValueError("split must be a non-empty token")
    if source_index < 0:
        raise ValueError("source_index must be non-negative")
    return f"{GSM8K_CONFIG}/{split}/{source_index}"


def from_source_row(row: Mapping[str, Any], split: str, source_index: int) -> GSM8KRecord:
    question, answer = row.get("question"), row.get("answer")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"GSM8K {split} row {source_index} has no question")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"GSM8K {split} row {source_index} has no answer")
    return GSM8KRecord(stable_id(split, source_index), question.strip(), answer.strip(), split, source_index)


def records_from_rows(rows: Iterable[Mapping[str, Any]], split: str) -> list[GSM8KRecord]:
    records = [from_source_row(row, split, index) for index, row in enumerate(rows)]
    ensure_unique_ids(records)
    return records


def ensure_unique_ids(records: Iterable[GSM8KRecord | Mapping[str, Any]]) -> None:
    seen: set[str] = set()
    for record in records:
        sample_id = record.id if isinstance(record, GSM8KRecord) else str(record.get("id", ""))
        if not sample_id:
            raise ValueError("every dataset record must have a non-empty id")
        if sample_id in seen:
            raise ValueError(f"duplicate GSM8K id: {sample_id}")
        seen.add(sample_id)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    content = path.read_text(encoding="utf-8")
    if content.lstrip().startswith("["):
        try:
            values = json.loads(content)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON at {path}:{error.lineno}: {error.msg}") from error
        if not isinstance(values, list) or any(not isinstance(value, dict) for value in values):
            raise ValueError(f"expected a JSON array of objects in {path}")
        return values

    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON at {path}:{line_number}: {error.msg}") from error
        if not isinstance(value, dict):
            raise ValueError(f"expected a JSON object at {path}:{line_number}")
        rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            # U+2028/U+2029 are legal JSON string characters, but many line-oriented
            # tools treat them as line breaks. Escape them to keep one object per line.
            rendered = json.dumps(dict(row), ensure_ascii=False)
            rendered = rendered.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
            output.write(rendered + "\n")


def build_prompt(question: str, tokenizer: Any | None = None) -> str | list[int]:
    """Build the same answer-tagged chat prompt used for E3; optionally tokenize it."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if "<answer>" in question or "</answer>" in question:
        raise ValueError("question contains answer tags")
    messages = [{"role": "user", "content": f"{GSM_SYSTEM_PROMPT}\n\n{question.strip()}"}]
    if tokenizer is None:
        return f"{GSM_SYSTEM_PROMPT}\n\n{question.strip()}"
    rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False) + "<reasoning>"
    encoded = tokenizer(rendered)
    token_ids = encoded["input_ids"]
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    return list(token_ids)
