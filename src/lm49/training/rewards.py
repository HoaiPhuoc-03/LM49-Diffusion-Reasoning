"""Binary correctness reward for math rollouts."""

from lm49.evaluation.math_answers import score_answer


def math_reward(completion: str, reference: str) -> int:
    """Give one point when the completion and reference have the same numeric answer."""
    return int(score_answer(completion, reference).correct)
