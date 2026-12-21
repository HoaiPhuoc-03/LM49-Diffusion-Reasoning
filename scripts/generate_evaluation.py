"""Generate resumable GSM8K evaluation records with Thi's LLaDA runtime."""

from __future__ import annotations

import argparse
import hashlib
import inspect
from functools import partial
from pathlib import Path

from lm49.datasets.gsm8k import build_prompt, read_jsonl
from lm49.evaluation.generation import run_generation


def adapter_hash(directory: Path) -> dict[str, str]:
    files = [directory / "adapter_config.json"]
    weights = [directory / name for name in ("adapter_model.safetensors", "adapter_model.bin")]
    files.extend(path for path in weights if path.is_file())
    if len(files) < 2 or not files[0].is_file():
        raise ValueError("adapter directory must contain adapter_config.json and adapter_model.safetensors or adapter_model.bin")
    hashes = {}
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        hashes[path.name] = digest.hexdigest()
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared dev or test JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=Path("configs/model.yaml"))
    checkpoint = parser.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument("--base", action="store_true")
    checkpoint.add_argument("--adapter", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--max-prompt-tokens", type=int, help="Reject longer prompts instead of truncating")
    args = parser.parse_args()
    if args.max_prompt_tokens is not None and args.max_prompt_tokens < 1:
        parser.error("--max-prompt-tokens must be positive")
    try:
        import lm49.datasets.gsm8k as dataset_module
        import lm49.evaluation.generation as evaluation_module
        import lm49.evaluation.math_answers as scorer_module
        import lm49.models.generation as runtime_generation
        import lm49.models.llada as runtime_model
        from lm49.models.generation import generate_group
        from lm49.models.llada import forward_logits, load_config, load_llada
    except ImportError as error:
        raise SystemExit("Thi's runtime and its dependencies are required. Run from the integrated branch.") from error

    model_cfg = load_config(args.model_config)
    modules = (dataset_module, evaluation_module, scorer_module, runtime_generation, runtime_model)
    code_hashes = {module.__name__: hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()
                   for module in modules}
    identity = {"model_config": model_cfg, "adapter_sha256": adapter_hash(args.adapter) if args.adapter else None,
                "generation": model_cfg["generation"]["eval"], "max_prompt_tokens": args.max_prompt_tokens,
                "device": args.device, "group_size": 1, "code_sha256": code_hashes}
    records = read_jsonl(args.data)
    model, tokenizer, _ = load_llada(model_cfg, adapter_dir=args.adapter, trainable=False,
                                      device=args.device, cache_dir=args.cache_dir)

    def generate(question: str, seed: int):
        prompt_ids = build_prompt(question, tokenizer)
        if args.max_prompt_tokens is not None and len(prompt_ids) > args.max_prompt_tokens:
            raise ValueError(f"prompt has {len(prompt_ids)} tokens, exceeds configured limit")
        completions = generate_group(model=model, tokenizer=tokenizer, prompt_ids=prompt_ids, group_size=1,
                                     gen_cfg=model_cfg["generation"]["eval"], tokens=model_cfg["tokens"],
                                     seed=seed, logits_fn=partial(forward_logits, model))
        if len(completions) != 1:
            raise ValueError("expected exactly one completion")
        completion = completions[0]
        return completion.text, {"prompt_tokens": len(prompt_ids), **completion.stats}

    count = run_generation(records, args.output, identity, generate, args.seed)
    print(f"Saved {count} evaluation records to {args.output}")


if __name__ == "__main__":
    main()
