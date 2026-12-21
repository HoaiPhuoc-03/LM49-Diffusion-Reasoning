"""CPU tests for lm49.models.llada (config, tokenizer check, logits, adapter metadata)."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from lm49.models.llada import (
    autocast_dtype,
    check_tokenizer,
    count_trainable,
    forward_logits,
    load_config,
    save_adapter,
    sha256_file,
    trainable_dtypes,
    validate_config,
)

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "model.yaml"


class FakeTokenizer:
    def __init__(self, ids, pad_token_id):
        self.ids = ids
        self.pad_token_id = pad_token_id

    def convert_tokens_to_ids(self, token):
        return self.ids.get(token)


class RecordingModel(torch.nn.Module):
    def __init__(self, vocab=11):
        super().__init__()
        self.linear = torch.nn.Linear(1, vocab)
        self.seen = {}

    def forward(self, input_ids=None, attention_mask=None):
        self.seen = {"input_ids": input_ids, "attention_mask": attention_mask}
        return self.linear(input_ids.unsqueeze(-1).float())


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(CONFIG)

    def test_repo_config_values(self):
        self.assertEqual(self.cfg["model"]["revision"], "08b83a6feb34df1a6011b80c3c00c7563e963b07")
        self.assertEqual(self.cfg["tokens"]["mask_id"], 126336)
        self.assertEqual(self.cfg["tokens"]["eos_id"], self.cfg["tokens"]["pad_id"])
        self.assertGreater(self.cfg["generation"]["train"]["temperature"], 0)

    def test_expected_lora_size_matches_llada_shapes(self):
        # Per layer: q, k, v are 4096 -> 4096 and up is 4096 -> 12288; LoRA adds r * (in + out) each; 32 layers.
        lora = self.cfg["lora"]
        self.assertEqual(sorted(lora["target_modules"]), ["k_proj", "q_proj", "up_proj", "v_proj"])
        per_rank = 32 * (3 * (4096 + 4096) + (4096 + 12288))
        self.assertEqual(lora["expected_trainable_params"], per_rank * lora["r"])

    def test_missing_keys_are_reported(self):
        broken = copy.deepcopy(self.cfg)
        del broken["tokens"]["eot_id"]
        del broken["generation"]["eval"]["steps"]
        with self.assertRaises(ValueError) as caught:
            validate_config(broken)
        self.assertIn("tokens.eot_id", str(caught.exception))
        self.assertIn("generation.eval.steps", str(caught.exception))

    def test_bad_dtype_is_rejected(self):
        broken = copy.deepcopy(self.cfg)
        broken["model"]["compute_dtype"] = "float8"
        with self.assertRaises(ValueError):
            validate_config(broken)


class TestTokenizerCheck(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(CONFIG)
        t = self.cfg["tokens"]
        self.ids = {t["bos_token"]: t["bos_id"], t["eos_token"]: t["eos_id"],
                    t["eot_token"]: t["eot_id"], t["mask_token"]: t["mask_id"]}

    def test_matching_tokenizer_passes(self):
        check_tokenizer(FakeTokenizer(self.ids, self.cfg["tokens"]["pad_id"]), self.cfg)

    def test_mismatch_is_reported(self):
        ids = dict(self.ids, **{self.cfg["tokens"]["eot_token"]: 1})
        with self.assertRaises(ValueError) as caught:
            check_tokenizer(FakeTokenizer(ids, None), self.cfg)
        self.assertIn("<|eot_id|>", str(caught.exception))
        self.assertIn("pad", str(caught.exception))


class TestForwardLogits(unittest.TestCase):
    def test_shape_and_attention_mask_passthrough(self):
        model = RecordingModel()
        ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
        mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
        logits = forward_logits(model, ids, mask)
        self.assertEqual(tuple(logits.shape), (2, 3, 11))
        self.assertTrue(torch.equal(model.seen["attention_mask"], mask))

    def test_output_object_with_logits(self):
        class Wrapped(RecordingModel):
            def forward(self, input_ids=None, attention_mask=None):
                return type("Out", (), {"logits": super().forward(input_ids, attention_mask)})()

        self.assertEqual(tuple(forward_logits(Wrapped(), torch.tensor([[1, 2]])).shape), (1, 2, 11))

    def test_wrong_shape_is_rejected(self):
        class Flat(RecordingModel):
            def forward(self, input_ids=None, attention_mask=None):
                return torch.zeros(input_ids.shape[0], 11)

        with self.assertRaises(ValueError):
            forward_logits(Flat(), torch.tensor([[1, 2]]))

    def test_autocast_dtype_follows_model_config(self):
        model = RecordingModel()
        self.assertEqual(autocast_dtype(model), torch.float16)  # no config: test doubles
        for value, expected in ((torch.bfloat16, torch.bfloat16), ("bfloat16", torch.bfloat16),
                                (torch.float16, torch.float16), (torch.float32, torch.float16)):
            model.config = type("Config", (), {"torch_dtype": value})()
            self.assertEqual(autocast_dtype(model), expected)

    def test_gradients_flow(self):
        model = RecordingModel()
        forward_logits(model, torch.tensor([[1, 2]])).sum().backward()
        self.assertIsNotNone(model.linear.weight.grad)


class TestParametersAndAdapter(unittest.TestCase):
    def test_count_and_dtypes_of_trainable(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
        model[0].requires_grad_(False)
        self.assertEqual(count_trainable(model), 3 * 2 + 2)
        self.assertEqual(trainable_dtypes(model), ["torch.float32"])

    def test_save_adapter_writes_meta_with_hashes(self):
        class FakePeft:
            def save_pretrained(self, out_dir):
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                (Path(out_dir) / "adapter_model.safetensors").write_bytes(b"weights")
                (Path(out_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "adapter"
            record = save_adapter(FakePeft(), out, {"step": 3, "seed": 42})
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["step"], 3)
            self.assertEqual(sorted(meta["files_sha256"]), ["adapter_config.json", "adapter_model.safetensors"])
            self.assertEqual(meta["files_sha256"]["adapter_model.safetensors"],
                             sha256_file(out / "adapter_model.safetensors"))
            self.assertIn("torch", record["libraries"])


class TestImportCost(unittest.TestCase):
    def test_import_does_not_load_gpu_libraries(self):
        code = (
            "import sys; import lm49.models.llada, lm49.models.generation, lm49.utils.gpu_metrics; "
            "print(sorted(m for m in ('transformers', 'peft', 'bitsandbytes') if m in sys.modules))"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                env={**__import__("os").environ, "PYTHONPATH": str(REPO / "src")})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
