from __future__ import annotations
from typing import List, Tuple


def select_top_k(
    population: List[dict],
    k: int,
    reward_key: str = "reward",
) -> List[dict]:
    """
    Select top-k individuals from a population by reward.
    Each individual is a dict with at least a reward_key field.
    """
    sorted_pop = sorted(population, key=lambda x: x.get(reward_key, 0.0), reverse=True)
    return sorted_pop[:k]


def tournament_select(population: List[dict], tournament_size: int = 3, reward_key: str = "reward") -> dict:
    """Tournament selection: pick the best out of a random subset."""
    import random
    contestants = random.sample(population, min(tournament_size, len(population)))
    return max(contestants, key=lambda x: x.get(reward_key, 0.0))
