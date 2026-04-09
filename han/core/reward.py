from __future__ import annotations
from han.core.config import RewardConfig


def compute_reward(
    pass_rate: float,
    tokens_used: int,
    redundancy: float,
    config: RewardConfig,
) -> float:
    return (
        config.task_weight * pass_rate
        - config.cost_weight * tokens_used
        - config.redundancy_weight * redundancy
    )
