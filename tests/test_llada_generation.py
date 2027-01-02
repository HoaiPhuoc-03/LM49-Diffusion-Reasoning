"""CPU tests for lm49.models.generation with small fake models (no LLaDA download)."""

import importlib.util
import unittest
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from lm49.models.generation import (
    Completion,
    add_gumbel_noise,
    check_generation_config,
    content_mask,
    denoise,
    generate_group,
    num_transfer_tokens,
)
from lm49.models.llada import forward_logits

MASK, EOT, EOS = 30, 28, 29
TOKENS = {"mask_id": MASK, "eot_id": EOT, "eos_id": EOS}
VOCAB = 32


def gen_cfg(gen_length=16, steps=8, block_length=8, temperature=0.0, remasking="low_confidence"):
    return {"gen_length": gen_length, "steps": steps, "block_length": block_length,
            "temperature": temperature, "remasking": remasking}


class ContextModel(torch.nn.Module):
    """Logits depend on every token in the sequence, so decoding order matters."""

    def __init__(self, seed=0, scale=1.0, max_len=64):
        super().__init__()
        torch.manual_seed(seed)
        self.embed = torch.nn.Embedding(VOCAB, 16)
        self.pos = torch.nn.Parameter(torch.randn(max_len, 16))
        self.out = torch.nn.Linear(32, VOCAB)
        self.scale = scale
        self.calls = 0

    def forward(self, input_ids=None, attention_mask=None):
        self.calls += 1
        h = self.embed(input_ids) + self.pos[: input_ids.shape[1]]
        context = h.mean(dim=1, keepdim=True).expand_as(h)
        return self.scale * self.out(torch.cat([h, context], dim=-1))


class FixedModel(torch.nn.Module):
    """Same logits at a position whatever the input: position j prefers ``targets[j]``."""

    def __init__(self, targets, prompt_len):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        table = torch.zeros(prompt_len + len(targets), VOCAB)
        for j, token in enumerate(targets):
            table[prompt_len + j, token] = 10.0 - 0.1 * j  # earlier positions are more confident
        self.register_buffer("table", table)

    def forward(self, input_ids=None, attention_mask=None):
        return self.table[: input_ids.shape[1]].unsqueeze(0).expand(input_ids.shape[0], -1, -1)


class CachingModel(ContextModel):
    """Builds a position table on the first call and reuses it, like LLaDA's rotary embedding cache."""

    def __init__(self, seed=0):
        super().__init__(seed=seed)
        self.cache = None

    def forward(self, input_ids=None, attention_mask=None):
        if self.cache is None:
            self.cache = torch.arange(64, dtype=torch.float32).unsqueeze(-1) / 64
        h = self.embed(input_ids) * self.cache[: input_ids.shape[1]]
        return self.out(torch.cat([h, h.mean(dim=1, keepdim=True).expand_as(h)], dim=-1))


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(i) for i in ids)


def d1_greedy_reference(model, prompt, cfg, mask_id):
    """d1's ``generate`` with temperature 0: full-sequence logits, positions past the block set to -inf."""
    gen_length, steps, block_length = cfg["gen_length"], cfg["steps"], cfg["block_length"]
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long)
    x[:, : prompt.shape[1]] = prompt
    num_blocks = gen_length // block_length
    steps_per_block = steps // num_blocks
    for b in range(num_blocks):
        start = prompt.shape[1] + b * block_length
        end = start + block_length
        counts = num_transfer_tokens(x[:, start:end] == mask_id, steps_per_block)
        for i in range(steps_per_block):
            mask_index = x == mask_id
            logits = model(input_ids=x)
            x0 = torch.argmax(logits, dim=-1)
            p = F.softmax(logits, dim=-1)
            x0_p = torch.gather(p, -1, x0.unsqueeze(-1)).squeeze(-1)
            x0_p[:, end:] = -np.inf
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, torch.tensor(-np.inf))
            _, select = torch.topk(confidence[0], k=int(counts[0, i]))
            x[0, select] = x0[0, select]
    return x


class TestScheduling(unittest.TestCase):
    def test_num_transfer_tokens_even_and_remainder(self):
        self.assertEqual(num_transfer_tokens(torch.ones(1, 32, dtype=torch.bool), 16).tolist(), [[2] * 16])
        self.assertEqual(num_transfer_tokens(torch.ones(1, 10, dtype=torch.bool), 4).tolist(), [[3, 3, 2, 2]])

    def test_config_must_divide_evenly(self):
        self.assertEqual(check_generation_config(gen_cfg(128, 64, 32)), (4, 16))
        with self.assertRaises(ValueError):
            check_generation_config(gen_cfg(gen_length=100, block_length=32))
        with self.assertRaises(ValueError):
            check_generation_config(gen_cfg(gen_length=16, steps=6, block_length=4))
        with self.assertRaises(ValueError):
            check_generation_config(gen_cfg(temperature=-0.1))
        with self.assertRaises(ValueError):
            check_generation_config(gen_cfg(remasking="top_k"))


class TestDenoise(unittest.TestCase):
    def test_greedy_matches_d1_reference(self):
        model = ContextModel(seed=1)
        prompt = torch.tensor([[1, 2, 3, 4, 5]])
        for cfg in (gen_cfg(16, 8, 8), gen_cfg(16, 16, 16), gen_cfg(16, 4, 4)):
            with self.subTest(cfg=cfg):
                ours = denoise(partial(forward_logits, model), prompt, cfg, MASK)
                self.assertTrue(torch.equal(ours, d1_greedy_reference(model, prompt, cfg, MASK)))

    def test_fills_every_position_and_keeps_prompt(self):
        model = ContextModel(seed=2)
        prompt = torch.tensor([[7, 8, 9]])
        out = denoise(partial(forward_logits, model), prompt, gen_cfg(16, 8, 8, temperature=1.0), MASK,
                      torch.Generator().manual_seed(0))
        self.assertEqual(tuple(out.shape), (1, 19))
        self.assertTrue(torch.equal(out[:, :3], prompt))
        self.assertEqual(int((out == MASK).sum()), 0)

    def test_prompt_with_mask_token_is_rejected(self):
        model = ContextModel(seed=3)
        with self.assertRaises(ValueError):
            denoise(partial(forward_logits, model), torch.tensor([[1, MASK]]), gen_cfg(), MASK)

    def test_one_forward_per_step(self):
        model = ContextModel(seed=3)
        denoise(partial(forward_logits, model), torch.tensor([[1, 2]]), gen_cfg(16, 8, 8), MASK)
        self.assertEqual(model.calls, 8)


class TestGumbelNoise(unittest.TestCase):
    """Two tokens with logits 20 and 19.9: both should be sampled at temperature 0.9."""

    def setUp(self):
        self.logits = torch.tensor([[[20.0, 19.9, -5.0, -5.0]]])

    def test_float64_noise_samples_both_top_tokens(self):
        generator = torch.Generator().manual_seed(0)
        picks = {int(torch.argmax(add_gumbel_noise(self.logits, 0.9, generator), dim=-1)) for _ in range(400)}
        self.assertEqual(picks, {0, 1})

    def test_d1_float16_noise_always_takes_lowest_id(self):
        # d1: logits.to(model.dtype).exp() / gumbel_noise with model.dtype == float16 on a T4.
        torch.manual_seed(0)
        picks = set()
        for _ in range(400):
            logits = self.logits.to(torch.float16)
            # Keep noise strictly below 1.0 in fp16 so -log(noise) > 0; both top exp() values still overflow to inf.
            noise = torch.rand_like(logits, dtype=torch.float32).clamp(1e-4, 0.999).to(torch.float16)
            picks.add(int(torch.argmax(logits.exp() / (-torch.log(noise)) ** 0.9, dim=-1)))
        self.assertEqual(picks, {0})

    def test_temperature_zero_is_identity(self):
        self.assertIs(add_gumbel_noise(self.logits, 0.0), self.logits)


class TestContentMask(unittest.TestCase):
    def test_cases(self):
        ends = (EOT, EOS)
        self.assertEqual(content_mask([5, 6, EOT, EOS, EOS], ends, MASK), ([True, True, False, False, False], 2))
        self.assertEqual(content_mask([5, EOS, EOS], ends, MASK), ([True, False, False], 1))
        self.assertEqual(content_mask([5, 6, 7], ends, MASK), ([True, True, True], None))
        self.assertEqual(content_mask([EOT, 5, 6], ends, MASK), ([False, False, False], 0))
        self.assertEqual(content_mask([5, MASK, 6], ends, MASK), ([True, False, True], None))
        self.assertEqual(content_mask([5, 6, EOT, 7], ends, MASK), ([True, True, False, False], 2))


class TestGenerateGroup(unittest.TestCase):
    def test_fields_and_end_token(self):
        targets = [11, 12, 13, EOT] + [EOS] * 12
        model = FixedModel(targets, prompt_len=3)
        group = generate_group(model, FakeTokenizer(), [1, 2, 3], 2, gen_cfg(16, 16, 16), TOKENS, seed=42)
        self.assertEqual([c.completion_id for c in group], [0, 1])
        for completion in group:
            self.assertIsInstance(completion, Completion)
            self.assertEqual(completion.token_ids, targets)
            self.assertEqual(completion.content_mask, [True] * 3 + [False] * 13)
            self.assertEqual(completion.text, "11 12 13")
            self.assertEqual(completion.stats["end_index"], 3)
            self.assertFalse(completion.stats["hit_length_budget"])
            self.assertEqual(completion.stats["leftover_masks"], 0)

    def test_seeds_reproduce_and_differ_across_completions(self):
        model = ContextModel(seed=4, scale=0.2)  # flat logits so samples vary
        cfg = gen_cfg(16, 8, 8, temperature=1.0)
        first = generate_group(model, FakeTokenizer(), [1, 2, 3], 3, cfg, TOKENS, seed=7)
        again = generate_group(model, FakeTokenizer(), [1, 2, 3], 3, cfg, TOKENS, seed=7)
        self.assertEqual([c.token_ids for c in first], [c.token_ids for c in again])
        self.assertEqual(len({tuple(c.token_ids) for c in first}), 3)

    def test_restores_training_mode(self):
        model = ContextModel(seed=5)
        model.train()
        generate_group(model, FakeTokenizer(), [1, 2], 1, gen_cfg(8, 8, 8), TOKENS, seed=0)
        self.assertTrue(model.training)
        model.eval()
        generate_group(model, FakeTokenizer(), [1, 2], 1, gen_cfg(8, 8, 8), TOKENS, seed=0)
        self.assertFalse(model.training)

    def test_backward_works_after_generation_fills_model_cache(self):
        # Tensors cached during sampling must stay usable for autograd (Kaggle runtime_check, 20/12).
        model = CachingModel(seed=8)
        group = generate_group(model, FakeTokenizer(), [1, 2, 3], 1, gen_cfg(8, 8, 8), TOKENS, seed=0)
        ids = torch.tensor([[1, 2, 3] + group[0].token_ids])
        loss = forward_logits(model, ids).float().logsumexp(-1).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(model.embed.weight.grad).all())

    def test_rejects_bad_arguments(self):
        model = ContextModel(seed=6)
        with self.assertRaises(ValueError):
            generate_group(model, FakeTokenizer(), [], 2, gen_cfg(), TOKENS, seed=0)
        with self.assertRaises(ValueError):
            generate_group(model, FakeTokenizer(), [1], 0, gen_cfg(), TOKENS, seed=0)


@unittest.skipUnless(importlib.util.find_spec("lm49.methods.scoring"), "Phong's estimators are not on this branch")
class TestPhongScoringContract(unittest.TestCase):
    """generate_group output + forward_logits must plug into Phong's build_plan/score_plan."""

    def test_sampled_pkl_and_mean_field_score_generated_completions(self):
        from lm49.methods.base import RolloutBatch
        from lm49.methods.scoring import build_plan, score_plan

        model = ContextModel(seed=8, scale=0.2)
        prompt = [1, 2, 3, 4]
        group = generate_group(model, FakeTokenizer(), prompt, 2, gen_cfg(16, 8, 8, temperature=1.0), TOKENS, seed=1)
        input_ids = torch.tensor([prompt + c.token_ids for c in group])
        completion_mask = torch.tensor([[False] * len(prompt) + c.content_mask for c in group])
        batch = RolloutBatch(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            prompt_lengths=torch.full((2,), len(prompt)),
            completion_mask=completion_mask,
        )
        for name, kwargs in (("sampled_pkl", {"num_positions": 1}), ("mean_field", {})):
            with self.subTest(estimator=name):
                plan = build_plan(name, batch, generator=torch.Generator().manual_seed(0), mask_token_id=MASK,
                                  eos_token_id=EOS, pad_token_id=EOS, special_token_ids=[EOT], **kwargs)
                result = score_plan(partial(forward_logits, model), plan, microbatch_size=1)
                self.assertTrue(torch.isfinite(result.log_probs).all())
                self.assertTrue((result.log_probs <= 0).all())


if __name__ == "__main__":
    unittest.main()
