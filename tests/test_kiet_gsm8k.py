from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from lm49.datasets.gsm8k import build_prompt, from_source_row, read_jsonl, stable_id, write_jsonl
from lm49.evaluation.paired import compare_runs
from scripts.prepare_data import prepare

ROOT = Path(__file__).resolve().parents[1]
E3 = ROOT / "poc" / "evidence" / "run_20261211T0053Z"


class GSM8KDatasetTests(unittest.TestCase):
    def test_stable_ids_and_source_row_validation(self):
        self.assertEqual(stable_id("train", 641), "main/train/641")
        record = from_source_row({"question": "  1 + 1? ", "answer": "#### 2"}, "train", 7)
        self.assertEqual(record.id, "main/train/7")
        self.assertEqual(record.question, "1 + 1?")
        self.assertEqual(record.answer, "#### 2")
        with self.assertRaisesRegex(ValueError, "no answer"):
            from_source_row({"question": "1 + 1?"}, "train", 7)

    def test_prompt_excludes_reference_and_uses_answered_reasoning_format(self):
        prompt = build_prompt("How many apples?", tokenizer=None)
        self.assertIn("<reasoning>", prompt)
        self.assertIn("<answer>", prompt)
        self.assertNotIn("####", prompt)
        with self.assertRaisesRegex(ValueError, "answer tags"):
            build_prompt("<answer>2</answer>")

    def test_jsonl_writer_escapes_unicode_line_separators(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "rows.jsonl"
            write_jsonl(path, [{"question": "line one\u2028line two\u2029line three\nline four"}])
            physical_lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(physical_lines), 1)
            restored = json.loads(physical_lines[0])
            self.assertEqual(restored["question"], "line one\u2028line two\u2029line three\nline four")

    def test_e3_records_reproduce_saved_accuracy_and_parse_rate(self):
        expected = (("g128_s64_b32", 14, 0.70), ("g256_s128_b32", 17, 0.85))
        runs = {}
        for run_name, correct_count, expected_accuracy in expected:
            path = E3 / f"e3_generations_{run_name}.json"
            with path.open(encoding="utf-8") as source:
                e3_rows = json.load(source)
            rows = [
                {
                    "id": stable_id("train", row["dev_index"]),
                    "reference": str(row["gold"]),
                    "prediction": row["generation"],
                }
                for row in e3_rows
            ]
            runs[run_name] = rows
            self.assertEqual(len(rows), 20)
            self.assertEqual(sum(bool(row["correct"]) for row in e3_rows), correct_count)

        result = compare_runs(runs)
        self.assertEqual(result["examples"], 20)
        self.assertEqual(result["runs"]["g128_s64_b32"]["correct"], 14)
        self.assertEqual(result["runs"]["g128_s64_b32"]["accuracy"], 0.70)
        self.assertEqual(result["runs"]["g128_s64_b32"]["parse_rate"], 1.0)
        self.assertEqual(result["runs"]["g256_s128_b32"]["correct"], 17)
        self.assertEqual(result["runs"]["g256_s128_b32"]["accuracy"], 0.85)
        self.assertEqual(result["runs"]["g256_s128_b32"]["parse_rate"], 1.0)

    def test_prepare_data_excludes_e3_ids_and_keeps_test_split(self):
        e3_path = E3 / "e3_generations_g128_s64_b32.json"
        e3_rows = read_jsonl(e3_path)
        selected = e3_rows[0]
        source_rows = [
            {"question": f"Question {index}?", "answer": f"#### {index}"}
            for index in range(selected["dev_index"] + 1)
        ]
        source_rows[selected["dev_index"]] = {
            "question": selected["question"],
            "answer": f"#### {selected['gold']}",
        }
        with TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            train_path = temp / "train.jsonl"
            e3_source = temp / "e3.json"
            test_path = temp / "test.jsonl"
            train_path.write_text("\n".join(json.dumps(row) for row in source_rows), encoding="utf-8")
            e3_source.write_text(json.dumps([selected]), encoding="utf-8")
            test_path.write_text(json.dumps({"question": "Test?", "answer": "#### 1"}) + "\n", encoding="utf-8")

            counts = prepare(train_path, e3_source, temp / "out", test_path, "abc123")
            manifest = json.loads((temp / "out" / "manifest.json").read_text(encoding="utf-8"))
            prepared_dev = read_jsonl(temp / "out" / "dev.jsonl")
            prepared_train = read_jsonl(temp / "out" / "train.jsonl")
            prepared_test = read_jsonl(temp / "out" / "test.jsonl")

        self.assertEqual(counts, {"train": len(source_rows) - 1, "dev": 1, "test": 1})
        self.assertEqual(prepared_dev[0]["id"], stable_id("train", selected["dev_index"]))
        self.assertNotIn(prepared_dev[0]["id"], {row["id"] for row in prepared_train})
        self.assertEqual(prepared_test[0]["id"], "main/test/0")
        self.assertEqual(manifest["counts"], counts)
        self.assertEqual(len(manifest["source_train_sha256"]), 64)
        self.assertEqual(len(manifest["source_test_sha256"]), 64)
        self.assertEqual(len(manifest["e3_source_sha256"]), 64)
        self.assertEqual(manifest["dataset_commit"], "abc123")
        self.assertEqual(manifest["source_train_file"], "train.jsonl")
        self.assertNotIn("C:\\", json.dumps(manifest))
        self.assertEqual(set(manifest["prepared_sha256"]), {"train", "dev", "test"})

    def test_prepare_data_rejects_e3_gold_that_differs_from_source(self):
        e3_path = E3 / "e3_generations_g128_s64_b32.json"
        selected = read_jsonl(e3_path)[0]
        source_rows = [
            {"question": f"Question {index}?", "answer": f"#### {index}"}
            for index in range(selected["dev_index"] + 1)
        ]
        source_rows[selected["dev_index"]] = {
            "question": selected["question"],
            "answer": "#### -999",
        }
        with TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            train_path = temp / "train.jsonl"
            train_path.write_text("\n".join(json.dumps(row) for row in source_rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "E3 gold answer .* does not match"):
                prepare(train_path, e3_path, temp / "out")

    def test_comparison_rejects_missing_or_duplicate_ids(self):
        one = [{"id": "a", "reference": "#### 2", "prediction": "2"}]
        with self.assertRaisesRegex(ValueError, "ID set differs"):
            compare_runs({"base": one, "adapted": []})
        duplicate = one + one
        with self.assertRaisesRegex(ValueError, "duplicate id"):
            compare_runs({"base": duplicate, "adapted": duplicate})
        with self.assertRaisesRegex(ValueError, "has no id"):
            compare_runs({"base": [{"reference": "#### 2", "prediction": "2"}], "adapted": one})
        same_partial = [{"id": "a", "reference": "#### 2", "prediction": "2"}]
        with self.assertRaisesRegex(ValueError, "do not match expected IDs"):
            compare_runs({"base": same_partial, "adapted": same_partial}, ["a", "b"])


if __name__ == "__main__":
    unittest.main()
