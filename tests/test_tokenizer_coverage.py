"""Unit tests for the pure helpers of poc/scripts/check_tokenizer_coverage.py (no network, no real tokenizer)."""
import collections
import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "poc" / "scripts" / "check_tokenizer_coverage.py"
spec = importlib.util.spec_from_file_location("check_tokenizer_coverage", SCRIPT)
e0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e0)


class FakeTokenizer:
    """'文' and '碑' are single tokens; '記' splits into 2 byte tokens; '址' splits and does not round-trip."""

    VOCAB = {"文": [1], "碑": [2], "記": [3, 4], "址": [5, 6]}
    DECODE = {(1,): "文", (2,): "碑", (3, 4): "記", (5, 6): "��"}

    def encode(self, text):
        return self.VOCAB[text]

    def decode(self, ids):
        return self.DECODE[tuple(ids)]


class HanCoverageTest(unittest.TestCase):
    def setUp(self):
        self.tok = FakeTokenizer()
        self.counts = collections.Counter({"文": 5, "碑": 1, "記": 3, "址": 1})
        self.stats = e0.han_coverage(self.counts, self.tok.encode, self.tok.decode, top_k=10)

    def test_distinct_and_occurrence_shares(self):
        self.assertEqual(self.stats["distinct_chars"], 4)
        self.assertEqual(self.stats["char_occurrences"], 10)
        self.assertEqual(self.stats["pct_distinct_single_token"], 50.0)
        self.assertEqual(self.stats["pct_occurrences_single_token"], 60.0)

    def test_tokens_per_char(self):
        self.assertEqual(self.stats["mean_tokens_per_distinct_char"], 1.5)
        self.assertEqual(self.stats["mean_tokens_per_occurrence"], 1.4)  # (5*1 + 1*1 + 3*2 + 1*2) / 10
        self.assertEqual(self.stats["max_tokens_per_char"], 2)

    def test_roundtrip_and_top_split(self):
        self.assertEqual(self.stats["pct_distinct_roundtrip_mismatch"], 25.0)
        self.assertEqual(self.stats["roundtrip_mismatch_examples"], ["址"])
        self.assertEqual([d["char"] for d in self.stats["top_split_chars"]], ["記", "址"])

    def test_empty_corpus(self):
        stats = e0.han_coverage(collections.Counter(), self.tok.encode, self.tok.decode, top_k=5)
        self.assertEqual(stats["distinct_chars"], 0)
        self.assertIsNone(stats["pct_distinct_single_token"])


class HelperTest(unittest.TestCase):
    def test_split_label_counts_mask_as_one_token(self):
        self.assertEqual(e0.split_label("文[MASK]碑[MASK]"), ["文", "[MASK]", "碑", "[MASK]"])
        self.assertEqual(e0.split_label("[MASK][MASK]"), ["[MASK]", "[MASK]"])

    def test_is_han(self):
        self.assertTrue(e0.is_han("碑"))
        self.assertTrue(e0.is_han("\U00020000"))  # Extension B
        self.assertFalse(e0.is_han("，"))
        self.assertFalse(e0.is_han("a"))

    def test_chat_template_matches_llada(self):
        text = e0.render_llada_chat("\nhello\n", "<BOS>")
        self.assertEqual(text, "<BOS><|start_header_id|>user<|end_header_id|>\n\nhello<|eot_id|>"
                               "<|start_header_id|>assistant<|end_header_id|>\n\n")

    def test_length_stats(self):
        stats = e0.length_stats([10, 20, 30, 250], limit=200)
        self.assertEqual((stats["min"], stats["median"], stats["max"]), (10, 25.0, 250))
        self.assertEqual((stats["n_over_limit"], stats["pct_over_limit"]), (1, 25.0))
        self.assertEqual(e0.length_stats([]), {"n": 0})

    def test_question_numbers_ignore_separators(self):
        self.assertEqual(e0.question_numbers("Pay $1,000 for 3 items"), e0.question_numbers("Trả 1.000 đô cho 3 món"))
        self.assertEqual(e0.question_numbers("0.5 kg"), e0.question_numbers("0,5 kg"))
        self.assertNotEqual(e0.question_numbers("5 apples, 3 pears"), e0.question_numbers("5 quả táo"))

    def test_gsm_gold_and_same_number(self):
        self.assertEqual(e0.gsm_gold("step\n#### 1,000"), "1000")
        self.assertIsNone(e0.gsm_gold("no marker"))
        self.assertTrue(e0.same_number("72", "72.0"))
        self.assertFalse(e0.same_number("72", "70"))
        self.assertFalse(e0.same_number(None, "70"))


if __name__ == "__main__":
    unittest.main()
