"""Compare the shared scorer and reward against manually transcribed E3 answers."""

from __future__ import annotations

import argparse
import json
import subprocess
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from lm49.evaluation.evaluate_math import evaluate_records
from lm49.training.rewards import math_reward

_ROOT = Path(__file__).resolve().parents[2]
_E3_COMMIT = "0e47f5a752b2999ad8e5c1d018ff58c7318bad81"
_E3_PATH = "poc/evidence/run_20261211T0053Z"
_STEPS_BY_LENGTH = {128: 64, 256: 128}


def audit_e3(destination: Path) -> bool:
    manual_path = _ROOT / "poc/fixtures/e3_manual_answers.json"
    manual = json.loads(manual_path.read_text(encoding="utf-8"))
    expected_answers = manual["answers_by_dev_id"]
    if len(expected_answers) != 20 or manual["generation_lengths"] != list(_STEPS_BY_LENGTH):
        raise ValueError("The manual audit fixture must describe 20 dev IDs at both E3 lengths")

    all_rows = []
    configurations = []
    gold_by_id: dict[str, Decimal] = {}
    for column, (length, steps) in enumerate(_STEPS_BY_LENGTH.items()):
        source = f"{_E3_PATH}/e3_generations_g{length}_s{steps}_b32.json"
        revision = f"{_E3_COMMIT}:{source}"
        content = subprocess.check_output(["git", "-C", str(_ROOT), "show", revision], text=True, encoding="utf-8")
        generations = json.loads(content, parse_float=Decimal)
        source_ids = [str(row["dev_index"]) for row in generations]
        if len(source_ids) != len(expected_answers) or set(source_ids) != set(expected_answers):
            raise ValueError(f"Manual fixture IDs do not match the E3 snapshot for length {length}")

        records = []
        for row, dev_id in zip(generations, source_ids, strict=True):
            if gold_by_id.setdefault(dev_id, row["gold"]) != row["gold"]:
                raise ValueError(f"E3 golds differ across configurations for dev ID {dev_id}")
            records.append(
                {
                    "id": f"g{length}:{dev_id}",
                    "reference": f"#### {row['gold']}",
                    "prediction": row["generation"],
                }
            )

        result = evaluate_records(records)
        configurations.append(
            {
                "source": source,
                "generation_length": length,
                **{key: result[key] for key in ("examples", "correct", "accuracy", "prediction_parse_rate")},
            }
        )
        for record, scored, original, dev_id in zip(records, result["items"], generations, source_ids, strict=True):
            manual_answer = Fraction(expected_answers[dev_id][column])
            manual_correct = manual_answer == Fraction(original["gold"])
            reward = math_reward(record["prediction"], record["reference"])
            agrees = (
                scored["prediction"] == str(manual_answer)
                and scored["correct"] == manual_correct
                and reward == int(manual_correct)
            )
            all_rows.append(
                {
                    **scored,
                    "manual_answer": str(manual_answer),
                    "manual_correct": manual_correct,
                    "reward": reward,
                    "e3_recorded_correct": original["correct"],
                    "e3_recorded_prediction": str(original["pred"]) if original["pred"] is not None else None,
                    "agrees_with_manual": agrees,
                }
            )

    mismatches = [row["id"] for row in all_rows if not row["agrees_with_manual"]]
    report = {
        "source_commit": _E3_COMMIT,
        "gold_source": "Numeric gold recorded in the E3 snapshot",
        "manual_fixture": "poc/fixtures/e3_manual_answers.json",
        "sample_count": len(all_rows),
        "parse_count": sum(row["parsed"] for row in all_rows),
        "correct_count": sum(row["correct"] for row in all_rows),
        "mismatches": mismatches,
        "configurations": configurations,
        "items": all_rows,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for config in configurations:
        print(
            f"Gen {config['generation_length']}: {config['correct']}/{config['examples']} exact matches, "
            f"{config['prediction_parse_rate']:.0%} parsed"
        )
    print(f"Reward and evaluator agree with manual labels on {len(all_rows) - len(mismatches)}/{len(all_rows)} rows")
    if mismatches:
        print(f"Mismatched sample IDs: {', '.join(mismatches)}")
    print(f"Report: {destination}")
    return not mismatches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_ROOT / "poc/results/e3_scoring_audit.json")
    args = parser.parse_args()
    return 0 if audit_e3(args.output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
