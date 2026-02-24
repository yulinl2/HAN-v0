"""Tests for han.core.reward."""
import pytest
from han.core.reward import compute_reward
from han.core.config import RewardConfig


def test_reward_full_pass():
    cfg = RewardConfig(task_weight=1.0, cost_weight=0.0, redundancy_weight=0.0)
    r = compute_reward(pass_rate=1.0, tokens_used=0, redundancy=0.0, config=cfg)
    assert r == pytest.approx(1.0)


def test_reward_zero_pass():
    cfg = RewardConfig(task_weight=1.0, cost_weight=0.0, redundancy_weight=0.0)
    r = compute_reward(pass_rate=0.0, tokens_used=0, redundancy=0.0, config=cfg)
    assert r == pytest.approx(0.0)


def test_reward_token_cost():
    cfg = RewardConfig(task_weight=1.0, cost_weight=0.001, redundancy_weight=0.0)
    r = compute_reward(pass_rate=1.0, tokens_used=100, redundancy=0.0, config=cfg)
    assert r == pytest.approx(1.0 - 0.001 * 100)


def test_reward_redundancy_penalty():
    cfg = RewardConfig(task_weight=1.0, cost_weight=0.0, redundancy_weight=0.5)
    r = compute_reward(pass_rate=1.0, tokens_used=0, redundancy=0.4, config=cfg)
    assert r == pytest.approx(1.0 - 0.5 * 0.4)
