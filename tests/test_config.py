"""Tests for han.core.config."""
import os
import tempfile
import pytest
from han.core.config import load_config, parse_config, HANConfig, BudgetConfig, RewardConfig


def test_load_config(tmp_path):
    cfg_file = tmp_path / "env.yaml"
    cfg_file.write_text("budget:\n  max_steps: 5\nreward:\n  task_weight: 2.0\n")
    result = load_config(str(cfg_file))
    assert result["budget"]["max_steps"] == 5
    assert result["reward"]["task_weight"] == 2.0


def test_parse_config_defaults():
    config = parse_config({})
    assert config.budget.max_steps == 14
    assert config.budget.max_tokens_per_step == 192
    assert config.reward.task_weight == 1.0
    assert config.reward.cost_weight == 0.0005


def test_parse_config_custom():
    raw = {
        "budget": {"max_steps": 10, "max_tokens_per_step": 128},
        "reward": {"task_weight": 2.0, "cost_weight": 0.001},
    }
    config = parse_config(raw)
    assert config.budget.max_steps == 10
    assert config.reward.task_weight == 2.0


def test_parse_config_returns_hanconfig():
    config = parse_config({})
    assert isinstance(config, HANConfig)
    assert isinstance(config.budget, BudgetConfig)
    assert isinstance(config.reward, RewardConfig)
