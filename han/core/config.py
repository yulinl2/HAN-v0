from __future__ import annotations
from dataclasses import dataclass, field
import yaml


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


@dataclass
class BudgetConfig:
    max_steps: int = 14
    max_tokens_per_step: int = 192


@dataclass
class RewardConfig:
    task_weight: float = 1.0
    cost_weight: float = 0.0005
    redundancy_weight: float = 0.1
    stability_weight: float = 0.1


@dataclass
class HANConfig:
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)


def parse_config(raw: dict) -> HANConfig:
    budget_raw = raw.get("budget", {})
    reward_raw = raw.get("reward", {})
    budget = BudgetConfig(
        max_steps=budget_raw.get("max_steps", 14),
        max_tokens_per_step=budget_raw.get("max_tokens_per_step", 192),
    )
    reward = RewardConfig(
        task_weight=reward_raw.get("task_weight", 1.0),
        cost_weight=reward_raw.get("cost_weight", 0.0005),
        redundancy_weight=reward_raw.get("redundancy_weight", 0.1),
        stability_weight=reward_raw.get("stability_weight", 0.1),
    )
    return HANConfig(budget=budget, reward=reward)
