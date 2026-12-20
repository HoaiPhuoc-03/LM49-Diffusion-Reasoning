"""Load LLaDA-8B-Instruct with NF4 + LoRA and expose its logits for LM49.

GPU libraries (transformers, peft, bitsandbytes) are imported inside the functions
that need them, so CPU-only code and tests can import this module.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import torch

GIB = 1024**3
REQUIRED_KEYS = {
    "model": ("name", "revision", "quantization", "compute_dtype"),
    "tokens": ("bos_token", "bos_id", "eos_token", "eos_id", "pad_id", "eot_token", "eot_id", "mask_token", "mask_id"),
    "lora": ("r", "alpha", "dropout", "target_modules"),
    "generation": ("train", "eval"),
}
GENERATION_KEYS = ("gen_length", "steps", "block_length", "temperature", "remasking")
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
LIBRARIES = ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "huggingface_hub")


def load_config(path: str | Path) -> dict[str, Any]:
    """Read configs/model.yaml and check that every required key is present."""
    import yaml

    with Path(path).open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Mapping[str, Any]) -> None:
    missing = []
    for section, keys in REQUIRED_KEYS.items():
        values = cfg.get(section) if isinstance(cfg, Mapping) else None
        if not isinstance(values, Mapping):
            missing.append(section)
            continue
        missing.extend(f"{section}.{key}" for key in keys if key not in values)
    for preset in ("train", "eval"):
        values = (cfg.get("generation") or {}).get(preset) if isinstance(cfg, Mapping) else None
        if isinstance(values, Mapping):
            missing.extend(f"generation.{preset}.{key}" for key in GENERATION_KEYS if key not in values)
    if missing:
        raise ValueError(f"model config is missing: {', '.join(missing)}")
    if cfg["model"]["compute_dtype"] not in DTYPES:
        raise ValueError(f"unsupported compute_dtype {cfg['model']['compute_dtype']!r}")
    if cfg["model"]["quantization"] not in ("nf4_4bit", "none"):
        raise ValueError(f"unsupported quantization {cfg['model']['quantization']!r}")


def compute_dtype(cfg: Mapping[str, Any]) -> torch.dtype:
    return DTYPES[cfg["model"]["compute_dtype"]]


def check_tokenizer(tokenizer: Any, cfg: Mapping[str, Any]) -> None:
    """Fail if the special token IDs differ from the IDs written in the config."""
    tokens = cfg["tokens"]
    mismatches = []
    for name in ("bos", "eos", "eot", "mask"):
        actual = tokenizer.convert_tokens_to_ids(tokens[f"{name}_token"])
        if actual != tokens[f"{name}_id"]:
            mismatches.append(f"{tokens[f'{name}_token']}: tokenizer {actual}, config {tokens[f'{name}_id']}")
    # load_tokenizer sets pad = eos, so this catches a config whose pad_id is not the EOS ID.
    if tokenizer.pad_token_id != tokens["pad_id"]:
        mismatches.append(f"pad: tokenizer {tokenizer.pad_token_id}, config {tokens['pad_id']}")
    if mismatches:
        raise ValueError("tokenizer and config disagree: " + "; ".join(mismatches))


def load_tokenizer(cfg: Mapping[str, Any], cache_dir: str | Path | None = None) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["name"],
        revision=cfg["model"]["revision"],
        trust_remote_code=True,
        cache_dir=cache_dir,
    )
    tokenizer.pad_token = tokenizer.eos_token  # same as d1; EOS and PAD share an ID
    check_tokenizer(tokenizer, cfg)
    return tokenizer


def load_llada(
    cfg: Mapping[str, Any],
    adapter_dir: str | Path | None = None,
    trainable: bool = True,
    device: int = 0,
    cache_dir: str | Path | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load the pinned checkpoint on one GPU.

    - ``adapter_dir is None`` and ``trainable``: attach a new LoRA adapter (training).
    - ``adapter_dir`` given: load that adapter, trainable or frozen (resume or evaluation).
    - ``adapter_dir is None`` and not ``trainable``: frozen base model (Base evaluation).
    """
    from transformers import AutoModel, BitsAndBytesConfig

    if cfg["model"]["quantization"] == "nf4_4bit" and not torch.cuda.is_available():
        raise RuntimeError("NF4 loading needs a CUDA GPU; run this on Kaggle (see notebooks/phase2_kaggle.ipynb)")
    dtype = compute_dtype(cfg)
    started = time.perf_counter()
    tokenizer = load_tokenizer(cfg, cache_dir=cache_dir)  # cheap: wrong token IDs fail before the model load
    kwargs: dict[str, Any] = {
        "revision": cfg["model"]["revision"],
        "trust_remote_code": True,
        "torch_dtype": dtype,
        "cache_dir": cache_dir,
        "device_map": {"": device},
    }
    if cfg["model"]["quantization"] == "nf4_4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
        )
    model = AutoModel.from_pretrained(cfg["model"]["name"], **kwargs)
    model.config.use_cache = False
    set_activation_checkpointing(model, cfg["model"].get("activation_checkpointing"))

    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=trainable)
    elif trainable:
        from peft import LoraConfig, get_peft_model

        lora = cfg["lora"]
        model = get_peft_model(
            model,
            LoraConfig(
                r=lora["r"],
                lora_alpha=lora["alpha"],
                lora_dropout=lora["dropout"],
                target_modules=list(lora["target_modules"]),
                task_type="CAUSAL_LM",
            ),
        )
    if not trainable:
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    trainable_count = count_trainable(model)
    expected = cfg["lora"].get("expected_trainable_params")
    if trainable and adapter_dir is None and expected is not None and trainable_count != expected:
        raise ValueError(f"LoRA has {trainable_count} trainable parameters, config expects {expected}")
    info = {
        "model": cfg["model"]["name"],
        "revision": cfg["model"]["revision"],
        "adapter_dir": None if adapter_dir is None else str(adapter_dir),
        "trainable": trainable,
        "trainable_params": trainable_count,
        "trainable_dtypes": trainable_dtypes(model),
        "load_seconds": round(time.perf_counter() - started, 1),
        "allocated_after_load_gib": round(torch.cuda.memory_allocated(device) / GIB, 3),
        "gpu": torch.cuda.get_device_name(device),
        "libraries": library_versions(),
    }
    return model, tokenizer, info


def set_activation_checkpointing(model: Any, strategy: str | None) -> None:
    """Use LLaDA's own activation checkpointing (it has no Hugging Face flag). Untested on T4."""
    if strategy is None:
        return
    config_module = sys.modules[type(model.config).__module__]
    enum = config_module.ActivationCheckpointingStrategy[strategy]
    model.model.set_activation_checkpointing(enum)


def autocast_dtype(model: torch.nn.Module) -> torch.dtype:
    """Compute dtype the model was loaded with (``torch_dtype`` set from ``model.compute_dtype``).

    Falls back to float16 for models without a Hugging Face config, such as test doubles.
    """
    dtype = getattr(getattr(model, "config", None), "torch_dtype", None)
    if isinstance(dtype, str):
        dtype = DTYPES.get(dtype)
    return dtype if dtype in (torch.float16, torch.bfloat16) else torch.float16


def forward_logits(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Return logits ``(B, S, V)``; ``attention_mask`` uses 1 for tokens to keep.

    Use ``functools.partial(forward_logits, model)`` where a
    ``forward_logits(input_ids, attention_mask)`` callable is expected.
    ``dtype`` defaults to :func:`autocast_dtype` (autocast is only enabled on CUDA).
    """
    dtype = dtype or autocast_dtype(model)
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    with torch.autocast(device_type="cuda", dtype=dtype, enabled=device.type == "cuda"):
        output = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = output if isinstance(output, torch.Tensor) else output.logits
    if logits.ndim != 3 or logits.shape[:2] != input_ids.shape:
        raise ValueError(f"expected logits of shape {tuple(input_ids.shape)} + (V,), got {tuple(logits.shape)}")
    return logits


def count_trainable(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def trainable_dtypes(model: torch.nn.Module) -> list[str]:
    return sorted({str(parameter.dtype) for parameter in model.parameters() if parameter.requires_grad})


def save_adapter(model: Any, out_dir: str | Path, meta: Mapping[str, Any]) -> dict[str, Any]:
    """Save the LoRA adapter with a meta.json that records how it was produced."""
    out_dir = Path(out_dir)
    model.save_pretrained(str(out_dir))
    files = {
        path.name: sha256_file(path)
        for path in sorted(out_dir.iterdir())
        if path.is_file() and path.name != "meta.json"
    }
    record = {**meta, "files_sha256": files, "libraries": library_versions()}
    (out_dir / "meta.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return record


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    versions["cuda"] = torch.version.cuda
    return versions
