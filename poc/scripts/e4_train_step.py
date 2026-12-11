"""E4 (GPU): run a few real diffu-GRPO update steps with d1's own training entry point and record their cost.

d1's ``diffu_grpo_train.main`` runs unchanged (after poc/patches/d1_kaggle_t4.patch); this script only swaps
``DiffuGRPOTrainer`` for a subclass that times each phase and records memory, the fp16 GradScaler and how
much the LoRA weights moved. Every CLI argument goes to d1's own TrlParser, exactly as with
``diffu_grpo_train.py``.

Usage (inside the patched d1 checkout, one GPU visible):
    CUDA_VISIBLE_DEVICES=0 POC_E4_OUT=/path/e4_run.json POC_D1_DIR=/path/d1/diffu-grpo \
        python e4_train_step.py --config slurm_scripts/train.yaml --model_path ... --max_steps 4 ...

The result JSON is written even when the run fails (status "oom" or "error", with the phase it failed in).
"""
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import torch
from transformers import TrainerCallback

D1_DIR = Path(os.environ.get("POC_D1_DIR", ".")).resolve()
OUT_PATH = Path(os.environ.get("POC_E4_OUT", "e4_run.json"))
sys.path.insert(0, str(D1_DIR))

import diffu_grpo_train as d1_train  # noqa: E402  (d1 module, imported after sys.path is set)
from diffu_grpo_config import DiffuGRPOConfig  # noqa: E402
from diffu_grpo_trainer import DiffuGRPOTrainer  # noqa: E402
from trl import ModelConfig, TrlParser  # noqa: E402

T0 = time.perf_counter()
REC = {"status": "running", "argv": sys.argv[1:], "setup": {}, "phases": [], "steps": [], "logs": []}
STATE = {"step": None, "phase_stack": []}


def gb(n_bytes):
    return round(n_bytes / 1024**3, 3)


def save():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REC["wall_seconds"] = round(time.perf_counter() - T0, 2)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(REC, f, ensure_ascii=False, indent=2, default=str)


def timed_phase(name, fn, *args, **kwargs):
    """Run fn, recording wall time and the step's peak memory so far (peak is reset at each step start)."""
    STATE["phase_stack"].append(name)
    torch.cuda.synchronize()
    t = time.perf_counter()
    try:
        out = fn(*args, **kwargs)
        torch.cuda.synchronize()
    except BaseException:
        STATE.setdefault("failed_in", list(STATE["phase_stack"]))  # innermost failing phase, recorded once
        raise
    finally:
        STATE["phase_stack"].pop()
    event = {"step": STATE["step"], "phase": name, "seconds": round(time.perf_counter() - t, 3),
             "step_peak_allocated_so_far_gb": gb(torch.cuda.max_memory_allocated()),
             "allocated_after_gb": gb(torch.cuda.memory_allocated())}
    if isinstance(out, torch.Tensor) and out.is_floating_point():
        event["output_finite"] = bool(torch.isfinite(out).all())
    REC["phases"].append(event)
    return out


def trainable(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


class PocCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self.before = None
        self.t_step = None
        self.scale_before = None

    def _scale(self):
        scaler = getattr(self.trainer.accelerator, "scaler", None)
        return float(scaler.get_scale()) if scaler is not None else None

    def on_step_begin(self, args, state, control, **kwargs):
        STATE["step"] = state.global_step
        torch.cuda.reset_peak_memory_stats()
        self.before = {n: p.detach().to("cpu", copy=True) for n, p in trainable(self.trainer.model).items()}
        self.scale_before = self._scale()
        sched = self.trainer.lr_scheduler
        self.lr = float(sched.get_last_lr()[0]) if sched is not None else None
        self.t_step = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        seconds = time.perf_counter() - self.t_step
        max_delta = 0.0
        for n, p in trainable(self.trainer.model).items():
            d = (p.detach().float().cpu() - self.before[n].float()).abs().max().item()
            max_delta = max(max_delta, d)
        scale_after = self._scale()
        skipped = getattr(self.trainer.accelerator, "optimizer_step_was_skipped", None)
        REC["steps"].append({
            "global_step": state.global_step - 1,
            "seconds": round(seconds, 3),
            "lr": self.lr,
            "grad_scale_before": self.scale_before,
            "grad_scale_after": scale_after,
            "optimizer_step_was_skipped": skipped,
            "lora_max_abs_delta": max_delta,
            "step_peak_allocated_gb": gb(torch.cuda.max_memory_allocated()),
            "reserved_gb": gb(torch.cuda.memory_reserved()),
        })
        self.before = None
        save()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            REC["logs"].append({"global_step": state.global_step, **logs})


class PocTrainer(DiffuGRPOTrainer):
    """d1's trainer with timing/memory hooks; the training math is inherited unchanged."""

    def __init__(self, *args, **kwargs):
        REC["setup"]["model_loaded_after_seconds"] = round(time.perf_counter() - T0, 2)
        REC["setup"]["allocated_after_model_load_gb"] = gb(torch.cuda.memory_allocated())
        super().__init__(*args, **kwargs)
        params = trainable(self.model)
        REC["setup"]["trainable_params"] = sum(p.numel() for p in params.values())
        REC["setup"]["trainable_dtypes"] = sorted({str(p.dtype) for p in params.values()})
        REC["setup"]["allocated_after_trainer_init_gb"] = gb(torch.cuda.memory_allocated())
        self.add_callback(PocCallback(self))
        save()

    def generate(self, *args, **kwargs):
        return timed_phase("generate", super().generate, *args, **kwargs)

    def _get_per_token_logps(self, *args, **kwargs):
        name = "logps_grad" if torch.is_grad_enabled() else "logps_nograd"
        return timed_phase(name, super()._get_per_token_logps, *args, **kwargs)

    def training_step(self, *args, **kwargs):
        loss = timed_phase("training_step", super().training_step, *args, **kwargs)
        value = float(loss.detach().float().item())
        REC["phases"][-1]["loss"] = value
        REC["phases"][-1]["loss_finite"] = math.isfinite(value)
        return loss


def main():
    parser = TrlParser((DiffuGRPOConfig, ModelConfig))
    grpo_config, model_config = parser.parse_args_and_config()
    REC["setup"].update({
        "gpu": torch.cuda.get_device_name(0), "visible_gpus": torch.cuda.device_count(),
        "fp16": grpo_config.fp16, "bf16": grpo_config.bf16,
        "num_generations": grpo_config.num_generations, "num_iterations": grpo_config.num_iterations,
        "per_device_train_batch_size": grpo_config.per_device_train_batch_size,
        "generation_batch_size": grpo_config.generation_batch_size,
        "max_completion_length": grpo_config.max_completion_length, "diffusion_steps": grpo_config.diffusion_steps,
        "block_length": grpo_config.block_length, "max_steps": grpo_config.max_steps,
        "logps_chunk_size": getattr(grpo_config, "logps_chunk_size", None),
        "lora_r": model_config.lora_r, "lora_alpha": model_config.lora_alpha, "seed": grpo_config.seed,
    })
    torch.cuda.reset_peak_memory_stats()
    d1_train.DiffuGRPOTrainer = PocTrainer  # d1's main() looks the trainer class up in its module globals
    try:
        d1_train.main(grpo_config=grpo_config, model_config=model_config)
        REC["status"] = "ok"
    except torch.cuda.OutOfMemoryError as exc:
        REC.update(status="oom", error=repr(exc)[:2000], failed_in=STATE.get("failed_in", []),
                   failed_step=STATE["step"])
    except Exception as exc:  # recorded, then the process exits non-zero
        REC.update(status="error", error=repr(exc)[:2000], failed_in=STATE.get("failed_in", []),
                   failed_step=STATE["step"], traceback=traceback.format_exc()[-4000:])
    finally:
        REC["peak_allocated_gb_last_step_or_setup"] = gb(torch.cuda.max_memory_allocated())
        save()
    print(json.dumps({k: REC[k] for k in ("status", "setup", "steps")}, indent=1, default=str)[:6000])
    if REC["status"] == "error":
        sys.exit(1)


if __name__ == "__main__":
    main()
