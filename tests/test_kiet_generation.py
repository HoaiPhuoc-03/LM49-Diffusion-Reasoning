"""CPU checks for resumable evaluation and paired outcomes."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from lm49.datasets.gsm8k import read_jsonl
from lm49.evaluation.generation import run_generation, sample_seed
from lm49.evaluation.paired import compare_runs


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"id": str(i), "question": f"Question {i}?", "reference": f"#### {i}"} for i in range(4)]

    def test_resume_after_interruption_and_reject_changed_config(self):
        calls = []

        def interrupted(question, seed):
            calls.append(question)
            if question == "Question 2?":
                raise RuntimeError("interrupted")
            return question.split()[1][:-1], {"seed": seed}

        with TemporaryDirectory() as directory:
            output = Path(directory) / "run.jsonl"
            with self.assertRaises(RuntimeError):
                run_generation(self.rows, output, {"adapter_sha256": None}, interrupted, 42)
            self.assertEqual(len(read_jsonl(output)), 2)
            calls.clear()
            def resumed(question, seed):
                calls.append(question)
                return question.split()[1][:-1], {"seed": seed}
            self.assertEqual(run_generation(self.rows, output, {"adapter_sha256": None}, resumed, 42), 4)
            self.assertEqual(calls, ["Question 2?", "Question 3?"])
            rows = read_jsonl(output)
            self.assertTrue(all(row["score"]["correct"] for row in rows))
            self.assertEqual(rows[2]["sample_seed"], sample_seed(42, "2"))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                run_generation(self.rows, output, {"adapter_sha256": "changed"}, resumed, 42)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                run_generation(self.rows[:-1], output, {"adapter_sha256": None}, resumed, 42)

    def test_reject_partial_tail_and_duplicate_ids(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "run.jsonl"
            output.write_text('{"id":', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete JSONL tail"):
                run_generation(self.rows, output, {}, lambda *_: ("0", {}), 42)
            output.unlink()
            run_generation(self.rows, output, {}, lambda *_: ("0", {}), 42)
            first = output.read_text(encoding="utf-8").splitlines()[0]
            with output.open("a", encoding="utf-8") as handle:
                handle.write(first + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                run_generation(self.rows, output, {}, lambda *_: ("0", {}), 42)

    def test_paired_transitions_and_configuration(self):
        def predictions(values, adapter):
            return [{"id": str(i), "reference": f"#### {i}", "prediction": value,
                     "run": {"config": {"adapter_sha256": adapter, "generation": {"steps": 128}}, "seed": 42}}
                    for i, value in enumerate(values)]
        base = predictions(["0", "1", "wrong", "wrong"], None)
        tuned = predictions(["0", "wrong", "2", "wrong"], {"weights": "abc"})
        result = compare_runs({"Base": base, "Tuned": tuned}, baseline="Base")
        self.assertEqual(result["paired"]["Tuned"], {"both_correct": 1, "both_incorrect": 1,
                         "corrected": 1, "regressed": 1, "delta_percentage_points": 0.0})
        tuned[0]["run"]["seed"] = 99
        with self.assertRaisesRegex(ValueError, "mixes run"):
            compare_runs({"Base": base, "Tuned": tuned}, baseline="Base")


if __name__ == "__main__":
    unittest.main()
