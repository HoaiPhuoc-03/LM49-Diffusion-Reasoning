"""Group reward evaluation and advantage normalization for LM49 RL rollouts."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from lm49.evaluation.math_answers import AnswerScore, score_answer
from lm49.training.rewards import math_reward


@dataclass(frozen=True)
class GroupRewardSummary:
    """Reward, parser diagnostics, and group-normalized advantages for one prompt rollout."""

    rewards: list[int]
    advantages: list[float]
    parse_statuses: list[str]
    predicted_values: list[str | None]
    sources: list[str | None]
    reference_value: str
    has_signal: bool
    num_correct: int
    num_parsed: int
    mean_reward: float
    std_reward: float


def group_advantages(
    rewards: Sequence[int | float],
    *,
    eps: float = 1e-4,
    ddof: int = 0,
) -> tuple[list[float], bool, float, float]:
    """Normalize rewards within one rollout group: ``(r_j - mean) / (std + eps)``.

    Homogeneous groups (all equal rewards) return exact zeros and ``has_signal=False``.
    Returns ``(advantages, has_signal, mean_reward, std_reward)``.
    """
    if len(rewards) == 0:
        raise ValueError("rewards must be non-empty")
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be positive and finite, got {eps}")
    if ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof}")

    values = [float(r) for r in rewards]
    if any(not math.isfinite(v) for v in values):
        raise ValueError("rewards must contain only finite numbers")

    n = len(values)
    mean = sum(values) / n
    if n == 1 or min(values) == max(values):
        return [0.0] * n, False, mean, 0.0

    denom_count = n - ddof
    variance = sum((v - mean) ** 2 for v in values) / denom_count
    std = math.sqrt(max(variance, 0.0))
    if std == 0.0:
        return [0.0] * n, False, mean, 0.0

    denom = std + eps
    advantages = [(v - mean) / denom for v in values]
    return advantages, True, mean, std


def evaluate_group_rewards(
    completions: Sequence[str],
    reference: str,
    *,
    eps: float = 1e-4,
    ddof: int = 0,
) -> GroupRewardSummary:
    """Score a group of completions against a single gold reference and normalize advantages.

    Uses the shared Phase 1 ``score_answer`` logic (identical to ``lm49.training.rewards``).
    Raises ``ValueError`` immediately if ``reference`` cannot be parsed as a valid numeric gold.
    """
    if len(completions) == 0:
        raise ValueError("completions must be non-empty")

    rewards = [math_reward(text, reference) for text in completions]
    scores: list[AnswerScore] = [score_answer(text, reference) for text in completions]
    parse_statuses = [score.prediction.status for score in scores]
    predicted_values = [
        None if score.prediction.value is None else str(score.prediction.value)
        for score in scores
    ]
    sources = [score.prediction.source for score in scores]
    reference_value = str(scores[0].reference)

    advantages, has_signal, mean_reward, std_reward = group_advantages(
        rewards, eps=eps, ddof=ddof
    )
    num_correct = sum(rewards)
    num_parsed = sum(1 for status in parse_statuses if status == "ok")

    return GroupRewardSummary(
        rewards=rewards,
        advantages=advantages,
        parse_statuses=parse_statuses,
        predicted_values=predicted_values,
        sources=sources,
        reference_value=reference_value,
        has_signal=has_signal,
        num_correct=num_correct,
        num_parsed=num_parsed,
        mean_reward=mean_reward,
        std_reward=std_reward,
    )
