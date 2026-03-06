"""Tests for han.policies.controller and han.core.organism."""
import pytest
from han.atoms.base import AtomOutput
from han.atoms.tester import TesterTool
from han.core.config import HANConfig, parse_config
from han.core.graph import AtomGraph, DEFAULT_EDGES
from han.core.organism import HANOrganism
from han.policies.controller import Controller
from han.policies.router import RouterPolicy
from han.policies.scheduler import SchedulerPolicy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class MockAtom:
    """Deterministic atom that returns a fixed response."""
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


def _make_controller() -> Controller:
    router = RouterPolicy(candidate_edges=DEFAULT_EDGES)
    scheduler = SchedulerPolicy(max_steps=5)
    return Controller(router=router, scheduler=scheduler)


# ---------------------------------------------------------------------------
# Controller tests
# ---------------------------------------------------------------------------

def test_controller_route_returns_list():
    ctrl = _make_controller()
    graph = AtomGraph(DEFAULT_EDGES)
    output = AtomOutput(from_node="Planner", summary="plan", intent="plan")
    targets = ctrl.route(graph, output)
    assert isinstance(targets, list)


def test_controller_choose_actor_returns_tuple():
    ctrl = _make_controller()
    graph = AtomGraph(DEFAULT_EDGES)
    inbox = {"Planner": [object()]}  # one pending message
    node, stop = ctrl.choose_actor(graph, inbox, step=1)
    assert isinstance(stop, bool)


def test_controller_choose_actor_stops_on_empty_inbox():
    ctrl = _make_controller()
    graph = AtomGraph(DEFAULT_EDGES)
    node, stop = ctrl.choose_actor(graph, {}, step=1)
    assert stop is True


def test_controller_update_propagates_to_router():
    ctrl = _make_controller()
    ctrl.update([("Planner", "Coder")], reward=1.0, steps_taken=3, pass_rate=1.0)
    idx = DEFAULT_EDGES.index(("Planner", "Coder"))
    assert ctrl.router._counts[idx] == 1


def test_controller_update_propagates_to_scheduler():
    ctrl = _make_controller()
    initial_bias = ctrl.scheduler._stop_bias
    ctrl.update([], reward=1.0, steps_taken=1, pass_rate=1.0)
    # High reward + few steps should lower stop bias
    assert ctrl.scheduler._stop_bias <= initial_bias


def test_controller_snapshot_structure():
    ctrl = _make_controller()
    snap = ctrl.snapshot()
    assert "router" in snap
    assert "scheduler" in snap
    assert "counts" in snap["router"]
    assert "stop_bias" in snap["scheduler"]


# ---------------------------------------------------------------------------
# HANOrganism tests
# ---------------------------------------------------------------------------

def test_organism_default_constructor():
    org = HANOrganism.default(log_dir="/tmp/han_test_logs")
    assert org.config is not None
    assert org.graph is not None
    assert org.controller is not None


def test_organism_from_config():
    config = HANConfig()
    org = HANOrganism.from_config(config, log_dir="/tmp/han_test_logs")
    assert isinstance(org.controller, Controller)


def test_organism_run_episode_returns_summary(tmp_path):
    """Run a full episode with mocked atoms; no real LLM calls."""
    config = parse_config({
        "budget": {"max_steps": 5},
        "reward": {"task_weight": 1.0, "cost_weight": 0.0, "redundancy_weight": 0.0},
    })
    graph = AtomGraph([("Planner", "Coder")])
    router = RouterPolicy(candidate_edges=graph.candidate_edges)
    scheduler = SchedulerPolicy(max_steps=5)
    controller = Controller(router=router, scheduler=scheduler)
    atoms = {
        "Planner": MockAtom("Planner", "implement add", intent="plan"),
        "Coder": MockAtom("Coder", "def add(a, b):\n    return a + b\n", intent="code"),
        "Tester": TesterTool(),
    }
    org = HANOrganism(
        config=config,
        atoms=atoms,
        graph=graph,
        controller=controller,
        log_dir=str(tmp_path),
    )
    result = org.run_episode({
        "spec": "Write add function",
        "tests": ["assert add(1, 2) == 3"],
    })
    assert "reward" in result
    assert "pass_rate" in result
    assert "steps" in result
    assert "final_code" in result


def test_organism_run_episode_increments_count(tmp_path):
    org = HANOrganism.default(log_dir=str(tmp_path))
    # Patch atoms to avoid LLM call
    org.atoms = {
        "Planner": MockAtom("Planner", "plan", intent="plan"),
        "Coder": MockAtom("Coder", "def add(a, b):\n    return a+b", intent="code"),
        "Tester": TesterTool(),
    }
    assert org._episode_count == 0
    org.run_episode({"spec": "add", "tests": ["assert add(1, 2) == 3"]})
    assert org._episode_count == 1


def test_organism_eval_mode_does_not_update_router(tmp_path):
    """In eval mode the router counts must not change."""
    org = HANOrganism.default(log_dir=str(tmp_path))
    org.atoms = {
        "Planner": MockAtom("Planner", "plan", intent="plan"),
        "Coder": MockAtom("Coder", "def add(a, b):\n    return a+b", intent="code"),
        "Tester": TesterTool(),
    }
    counts_before = list(org.controller.router._counts)
    org.run_episode({"spec": "add", "tests": ["assert add(1, 2) == 3"]}, mode="eval")
    counts_after = list(org.controller.router._counts)
    assert counts_before == counts_after


def test_organism_train_mode_updates_router(tmp_path):
    """In train mode the router counts should change after an episode."""
    org = HANOrganism.default(log_dir=str(tmp_path))
    org.atoms = {
        "Planner": MockAtom("Planner", "plan", intent="plan"),
        "Coder": MockAtom("Coder", "def add(a, b):\n    return a+b", intent="code"),
        "Tester": TesterTool(),
    }
    counts_before = list(org.controller.router._counts)
    org.run_episode({"spec": "add", "tests": ["assert add(1, 2) == 3"]}, mode="train")
    counts_after = list(org.controller.router._counts)
    assert counts_before != counts_after


def test_organism_snapshot_structure(tmp_path):
    org = HANOrganism.default(log_dir=str(tmp_path))
    snap = org.snapshot()
    assert "episode_count" in snap
    assert "graph" in snap
    assert "controller" in snap
    assert "recent_rewards" in snap


def test_organism_reward_history_grows(tmp_path):
    org = HANOrganism.default(log_dir=str(tmp_path))
    org.atoms = {
        "Planner": MockAtom("Planner", "plan", intent="plan"),
        "Coder": MockAtom("Coder", "def add(a, b):\n    return a+b", intent="code"),
        "Tester": TesterTool(),
    }
    for _ in range(3):
        org.run_episode({"spec": "add", "tests": ["assert add(1, 2) == 3"]})
    assert len(org._reward_history) == 3


def test_han_module_exports():
    """HANOrganism and Controller should be importable from top-level han package."""
    import han
    assert hasattr(han, "HANOrganism")
    assert hasattr(han, "Controller")
