"""Integration tests for han.core.episode using mocked atoms."""
import pytest
from han.core.config import parse_config
from han.core.episode import Episode
from han.core.graph import AtomGraph
from han.atoms.base import AtomOutput
from han.atoms.tester import TesterTool
from han.policies.router import RouterPolicy
from han.policies.scheduler import SchedulerPolicy


class MockAtom:
    """Atom that returns a fixed response."""
    def __init__(self, role: str, response: str, intent: str = "summarize"):
        self.role = role
        self._response = response
        self._intent = intent

    def __call__(self, inbox, step=0):
        return AtomOutput(
            from_node=self.role,
            summary=self._response,
            intent=self._intent,
            cost_est=10,
        )


def make_demo_episode(coder_response: str = "def add(a, b):\n    return a + b\n"):
    config = parse_config({
        "budget": {"max_steps": 5},
        "reward": {"task_weight": 1.0, "cost_weight": 0.0, "redundancy_weight": 0.0},
    })
    graph = AtomGraph([
        ("Planner", "Coder"),
        ("Coder", "Critic"),
        ("Critic", "Coder"),
    ])
    atoms = {
        "Planner": MockAtom("Planner", "Step 1: implement add function", intent="plan"),
        "Coder": MockAtom("Coder", coder_response, intent="code"),
        "Tester": TesterTool(),
    }
    router = RouterPolicy(candidate_edges=graph.candidate_edges)
    scheduler = SchedulerPolicy(max_steps=5)
    return Episode(config=config, atoms=atoms, graph=graph, router=router, scheduler=scheduler)


def test_episode_run_returns_dict():
    ep = make_demo_episode()
    result = ep.run({
        "spec": "Write add function",
        "tests": ["assert add(1, 2) == 3"],
        "episode_id": "test-001",
    })
    assert "reward" in result
    assert "pass_rate" in result
    assert "tokens_used" in result
    assert "steps" in result
    assert "final_code" in result
    assert result["episode_id"] == "test-001"


def test_episode_pass_rate_when_code_correct():
    ep = make_demo_episode("def add(a, b):\n    return a + b\n")
    result = ep.run({
        "spec": "Write add function",
        "tests": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"],
        "episode_id": "test-pass",
    })
    assert result["pass_rate"] == pytest.approx(1.0)
    assert result["reward"] > 0


def test_episode_pass_rate_when_code_wrong():
    ep = make_demo_episode("def add(a, b):\n    return a - b\n")  # wrong
    result = ep.run({
        "spec": "Write add function",
        "tests": ["assert add(1, 2) == 3"],
        "episode_id": "test-fail",
    })
    assert result["pass_rate"] < 1.0


def test_episode_tokens_tracked():
    ep = make_demo_episode()
    result = ep.run({"spec": "test", "tests": [], "episode_id": "tok-test"})
    assert result["tokens_used"] >= 0
