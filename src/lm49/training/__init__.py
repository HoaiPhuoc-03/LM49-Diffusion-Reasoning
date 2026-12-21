"""Training pipelines, rewards, group advantages, and rollout checkpointing."""

from lm49.training.advantages import (
    GroupRewardSummary,
    evaluate_group_rewards,
    group_advantages,
)
from lm49.training.rewards import math_reward

__all__ = [
    "GroupRewardSummary",
    "evaluate_group_rewards",
    "group_advantages",
    "math_reward",
]

try:
    from lm49.training.checkpoint import (
        ParamDelta,
        RolloutCheckpointState,
        capture_rng_state,
        compute_prompt_order_hash,
        get_adapter_dir,
        load_rollout_checkpoint,
        measure_param_delta,
        resolve_checkpoint_dir,
        restore_rng_state,
        save_rollout_checkpoint,
        snapshot_trainable_params,
    )
    from lm49.training.trainer import (
        CompletionRecord,
        MethodHooks,
        PromptRecord,
        RLTrainer,
        RolloutSnapshot,
        StepRecord,
        build_lr_scheduler,
        coerce_completion,
        default_method_hooks,
        derive_prompt_seed,
        make_dummy_method_hooks,
        pack_rollout_batch,
    )
except ImportError:  # pragma: no cover - allow pure-Python reward/advantage imports without torch
    pass
else:
    __all__.extend(
        [
            "CompletionRecord",
            "MethodHooks",
            "ParamDelta",
            "PromptRecord",
            "RLTrainer",
            "RolloutCheckpointState",
            "RolloutSnapshot",
            "StepRecord",
            "build_lr_scheduler",
            "capture_rng_state",
            "coerce_completion",
            "compute_prompt_order_hash",
            "default_method_hooks",
            "derive_prompt_seed",
            "get_adapter_dir",
            "load_rollout_checkpoint",
            "make_dummy_method_hooks",
            "measure_param_delta",
            "pack_rollout_batch",
            "resolve_checkpoint_dir",
            "restore_rng_state",
            "save_rollout_checkpoint",
            "snapshot_trainable_params",
        ]
    )
