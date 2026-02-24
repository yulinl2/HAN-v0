"""Tests for experiments/eval.py — evaluation harness."""
from __future__ import annotations
import sys
import os
import importlib.util

import pytest

# ---------------------------------------------------------------------------
# Import the eval module (not a package, lives under experiments/)
# ---------------------------------------------------------------------------

_EVAL_PATH = os.path.join(os.path.dirname(__file__), "..", "experiments", "eval.py")

def _load_eval():
    spec = importlib.util.spec_from_file_location("eval", os.path.abspath(_EVAL_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

eval_mod = _load_eval()


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

from han.atoms.base import AtomOutput
from han.core.config import parse_config
from han.core.graph import AtomGraph, DEFAULT_EDGES
from han.atoms.tester import TesterTool
from han.policies.router import RouterPolicy


class _MockAtom:
    """Returns a fixed code response so tests don't need an API key."""
    def __init__(self, role: str, response: str, intent: str = "summarize"):
        self.role = role
        self._response = response
        self._intent = intent

    def __call__(self, inbox, step=0):
        return AtomOutput(
            from_node=self.role,
            summary=self._response,
            intent=self._intent,
            cost_est=5,
        )


def _mock_atoms(code: str = "def add(a, b):\n    return a + b\n") -> dict:
    return {
        "Planner": _MockAtom("Planner", "Implement add function", intent="plan"),
        "Coder": _MockAtom("Coder", code, intent="code"),
        "Tester": TesterTool(),
    }


SIMPLE_TASKS = [
    {
        "name": "add",
        "spec": "Write add(a, b) that returns a+b.",
        "tests": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"],
    }
]


# ---------------------------------------------------------------------------
# Router variant tests
# ---------------------------------------------------------------------------

class TestFixedRouter:
    def test_returns_all_successors(self):
        graph = AtomGraph([("Planner", "Coder"), ("Planner", "Critic")])
        router = eval_mod.FixedRouter()
        output = AtomOutput(from_node="Planner", summary="x", intent="plan")
        targets = router(graph, output)
        assert set(targets) == {"Coder", "Critic"}

    def test_empty_when_no_successors(self):
        graph = AtomGraph([("Planner", "Coder")])
        router = eval_mod.FixedRouter()
        output = AtomOutput(from_node="Coder", summary="x", intent="code")
        assert router(graph, output) == []

    def test_update_is_noop(self):
        router = eval_mod.FixedRouter()
        router.update([("Planner", "Coder")], reward=1.0)  # should not raise


class TestRandomRouter:
    def test_returns_one_successor(self):
        graph = AtomGraph([("Planner", "Coder"), ("Planner", "Critic")])
        router = eval_mod.RandomRouter()
        output = AtomOutput(from_node="Planner", summary="x", intent="plan")
        for _ in range(20):
            targets = router(graph, output)
            assert len(targets) == 1
            assert targets[0] in {"Coder", "Critic"}

    def test_empty_when_no_successors(self):
        graph = AtomGraph([("Planner", "Coder")])
        router = eval_mod.RandomRouter()
        output = AtomOutput(from_node="Coder", summary="x", intent="code")
        assert router(graph, output) == []


class TestSingleAgentRouter:
    def test_planner_routes_to_coder(self):
        graph = AtomGraph(DEFAULT_EDGES)
        router = eval_mod.SingleAgentRouter()
        output = AtomOutput(from_node="Planner", summary="x", intent="plan")
        assert router(graph, output) == ["Coder"]

    def test_coder_routes_nowhere(self):
        graph = AtomGraph(DEFAULT_EDGES)
        router = eval_mod.SingleAgentRouter()
        output = AtomOutput(from_node="Coder", summary="x", intent="code")
        assert router(graph, output) == []


# ---------------------------------------------------------------------------
# Metrics tests
# ---------------------------------------------------------------------------

class TestComputeMetrics:
    def _results(self, pass_rates, tokens, steps):
        return [
            {"pass_rate": p, "tokens_used": t, "steps": s, "reward": p}
            for p, t, s in zip(pass_rates, tokens, steps)
        ]

    def test_pass_at_1_all_pass(self):
        r = eval_mod.compute_metrics(self._results([1.0, 1.0], [10, 20], [2, 3]))
        assert r["pass_at_1"] == pytest.approx(1.0)

    def test_pass_at_1_none_pass(self):
        r = eval_mod.compute_metrics(self._results([0.0, 0.0], [10, 20], [2, 3]))
        assert r["pass_at_1"] == pytest.approx(0.0)

    def test_mean_tokens(self):
        r = eval_mod.compute_metrics(self._results([0.5], [100], [4]))
        assert r["mean_tokens"] == pytest.approx(100.0)

    def test_mean_steps(self):
        r = eval_mod.compute_metrics(self._results([0.5, 0.5], [10, 10], [4, 6]))
        assert r["mean_steps"] == pytest.approx(5.0)

    def test_n_episodes(self):
        r = eval_mod.compute_metrics(self._results([1.0, 0.0, 0.5], [10, 10, 10], [2, 2, 2]))
        assert r["n_episodes"] == 3


# ---------------------------------------------------------------------------
# Task loading
# ---------------------------------------------------------------------------

class TestTaskLoader:
    def test_default_tasks_non_empty(self):
        tasks = eval_mod._default_tasks()
        assert len(tasks) >= 2
        for t in tasks:
            assert "spec" in t
            assert "tests" in t

    def test_load_tasks_from_dir(self, tmp_path):
        task = {"name": "test_task", "spec": "Write f()", "tests": ["assert True"]}
        task_file = tmp_path / "task1.yaml"
        import yaml
        task_file.write_text(yaml.dump(task))
        loaded = eval_mod.load_tasks(str(tmp_path))
        assert len(loaded) == 1
        assert loaded[0]["name"] == "test_task"


# ---------------------------------------------------------------------------
# print_summary smoke test
# ---------------------------------------------------------------------------

class TestPrintSummary:
    def test_does_not_raise(self, capsys):
        results = {
            "single": [{"pass_rate": 1.0, "tokens_used": 20, "steps": 2, "reward": 1.0}],
            "han": [{"pass_rate": 0.5, "tokens_used": 30, "steps": 3, "reward": 0.5}],
        }
        eval_mod.print_summary(results)
        captured = capsys.readouterr()
        assert "pass@1" in captured.out
        assert "single" in captured.out
        assert "han" in captured.out
