"""Tests for the ICL-based HAN system."""
import json
import os
import tempfile

import pytest

from han.icl.backend import MockBackend, LLMResponse
from han.icl.trajectory import Trajectory, TrajectoryStep
from han.icl.orchestrator import ICLOrchestrator, OrchestratorDecision
from han.icl.atoms import (
    PlannerAtom, CoderAtom, CriticAtom, RetrieverAtom, TesterAtom,
    extract_python_code,
)
from han.icl.episode import ICLEpisode, EpisodeConfig, TaskSpec
from han.icl.organism import ICLOrganism


# ---------------------------------------------------------------------------
# Backend tests
# ---------------------------------------------------------------------------

class TestMockBackend:
    def test_generate_returns_response(self):
        backend = MockBackend(latency_ms=1)
        resp = backend.generate("system", "user")
        assert isinstance(resp.text, str)
        assert resp.prompt_tokens > 0
        assert resp.model == "mock"

    def test_orchestrator_json_response(self):
        backend = MockBackend(latency_ms=1)
        resp = backend.generate("You are the orchestrator", "step 0", json_mode=True)
        data = json.loads(resp.text)
        assert "action" in data
        assert "target_atom" in data

    def test_planner_response(self):
        backend = MockBackend(latency_ms=1)
        resp = backend.generate("You are a Planner", "task description")
        assert "Plan" in resp.text

    def test_coder_response(self):
        backend = MockBackend(latency_ms=1)
        resp = backend.generate("You are a Coder", "write add_two")
        assert "python" in resp.text.lower() or "def" in resp.text


# ---------------------------------------------------------------------------
# Trajectory tests
# ---------------------------------------------------------------------------

class TestTrajectory:
    def test_empty_trajectory(self):
        t = Trajectory(task_id="test", task_description="desc")
        assert t.num_steps == 0
        assert t.total_tokens == 0
        assert "(No steps" in t.format_for_orchestrator()

    def test_add_step(self):
        t = Trajectory(task_id="test", task_description="desc")
        step = TrajectoryStep(
            step=0, timestamp=1.0, actor="planner",
            action_type="plan", input_summary="in", output_summary="out",
            prompt_tokens=100, completion_tokens=50,
        )
        t.add_step(step)
        assert t.num_steps == 1
        assert t.total_tokens == 150

    def test_format_for_orchestrator(self):
        t = Trajectory(task_id="test", task_description="desc")
        t.add_step(TrajectoryStep(
            step=0, timestamp=1.0, actor="planner",
            action_type="plan", input_summary="in", output_summary="out",
        ))
        formatted = t.format_for_orchestrator()
        assert "planner" in formatted
        assert "Step 0" in formatted

    def test_save_and_load(self):
        t = Trajectory(task_id="test", task_description="desc")
        t.add_step(TrajectoryStep(
            step=0, timestamp=1.0, actor="coder",
            action_type="code", input_summary="in", output_summary="out",
            prompt_tokens=100, completion_tokens=50,
        ))
        t.finalize(pass_rate=0.8, code="x=1", reward=0.5)

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            t.save(path)
            loaded = Trajectory.load(path)
            assert loaded.task_id == "test"
            assert loaded.final_pass_rate == 0.8
            assert len(loaded.steps) == 1
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Atom tests
# ---------------------------------------------------------------------------

class TestAtoms:
    def test_planner_atom(self):
        backend = MockBackend(latency_ms=1)
        atom = PlannerAtom(backend)
        result = atom.run("Plan something")
        assert result.atom_name == "planner"
        assert len(result.output) > 0

    def test_coder_atom_extracts_code(self):
        backend = MockBackend(latency_ms=1)
        atom = CoderAtom(backend)
        result = atom.run("write add_two function")
        assert "def" in result.output
        assert result.metadata.get("code_extracted") is True

    def test_critic_atom(self):
        backend = MockBackend(latency_ms=1)
        atom = CriticAtom(backend)
        result = atom.run("Review this code")
        assert result.atom_name == "critic"

    def test_tester_atom_pass(self):
        tester = TesterAtom(timeout=5)
        code = "def add(a, b): return a + b"
        tests = "assert add(1, 2) == 3\nassert add(0, 0) == 0"
        result = tester.run(code, tests)
        assert result.metadata["pass_rate"] == 1.0

    def test_tester_atom_fail(self):
        tester = TesterAtom(timeout=5)
        code = "def add(a, b): return a - b"
        tests = "assert add(1, 2) == 3\nassert add(0, 0) == 0"
        result = tester.run(code, tests)
        assert result.metadata["pass_rate"] < 1.0

    def test_tester_atom_timeout(self):
        tester = TesterAtom(timeout=2)
        code = "import time\ndef slow(): time.sleep(10)"
        tests = "slow()"
        result = tester.run(code, tests)
        assert "TIMEOUT" in result.output

    def test_extract_python_code(self):
        text = "Here's the code:\n```python\ndef foo():\n    return 42\n```\nDone!"
        code = extract_python_code(text)
        assert "def foo" in code
        assert "return 42" in code

    def test_extract_no_code_blocks(self):
        text = "def bar():\n    pass"
        code = extract_python_code(text)
        assert "def bar" in code


# ---------------------------------------------------------------------------
# Orchestrator tests
# ---------------------------------------------------------------------------

class TestOrchestrator:
    def test_decide_returns_decision(self):
        backend = MockBackend(latency_ms=1)
        orch = ICLOrchestrator(backend, few_shot=True)
        traj = Trajectory(task_id="test", task_description="desc")

        decision = orch.decide(
            task_description="Add two numbers",
            test_code="assert add(1,2)==3",
            trajectory=traj,
            current_code="",
            last_test_result=None,
            step=0,
            max_steps=10,
            token_budget=10000,
        )
        assert isinstance(decision, OrchestratorDecision)
        assert decision.action in ("route", "stop")
        assert len(decision.reasoning) > 0

    def test_first_decision_routes_to_planner(self):
        backend = MockBackend(latency_ms=1)
        orch = ICLOrchestrator(backend, few_shot=False)
        traj = Trajectory(task_id="test", task_description="desc")

        decision = orch.decide(
            task_description="test", test_code="assert True",
            trajectory=traj, current_code="",
            last_test_result=None, step=0, max_steps=10, token_budget=10000,
        )
        assert decision.target_atom == "planner"

    def test_decision_history_tracked(self):
        backend = MockBackend(latency_ms=1)
        orch = ICLOrchestrator(backend)
        traj = Trajectory(task_id="test", task_description="desc")

        orch.decide("test", "assert True", traj, "", None, 0, 10, 10000)
        orch.decide("test", "assert True", traj, "", None, 1, 10, 10000)
        assert len(orch.decision_history) == 2

    def test_reset_clears_history(self):
        backend = MockBackend(latency_ms=1)
        orch = ICLOrchestrator(backend)
        traj = Trajectory(task_id="test", task_description="desc")
        orch.decide("test", "assert True", traj, "", None, 0, 10, 10000)
        orch.reset()
        assert len(orch.decision_history) == 0


# ---------------------------------------------------------------------------
# Episode tests
# ---------------------------------------------------------------------------

class TestEpisode:
    def test_episode_runs_to_completion(self):
        backend = MockBackend(latency_ms=1)
        organism = ICLOrganism(
            config=__import__("han.icl.organism", fromlist=["OrganismConfig"]).OrganismConfig(backend_type="mock"),
            atom_backend=backend,
            orchestrator_backend=backend,
        )
        task = TaskSpec(
            task_id="test_add",
            description="Write add(a, b) that returns a+b",
            test_code="assert add(1, 2) == 3",
        )
        result = organism.solve(task)
        assert result.task_id == "test_add"
        assert result.num_steps > 0
        assert result.trajectory.num_steps > 0

    def test_episode_with_passing_code(self):
        """Test with a task the mock coder can actually solve."""
        backend = MockBackend(latency_ms=1)
        organism = ICLOrganism.mock()
        task = TaskSpec(
            task_id="test_add_two",
            description="Write add_two(a, b) that returns a+b",
            test_code="assert add_two(1, 2) == 3\nassert add_two(0, 0) == 0",
        )
        result = organism.solve(task)
        # Mock coder returns add_two for "add" keyword
        assert result.trajectory.num_steps > 0


# ---------------------------------------------------------------------------
# Organism tests
# ---------------------------------------------------------------------------

class TestOrganism:
    def test_mock_organism_creation(self):
        org = ICLOrganism.mock()
        assert org.config.backend_type == "mock"
        assert "planner" in org.atoms
        assert "coder" in org.atoms

    def test_organism_summary(self):
        org = ICLOrganism.mock()
        task = TaskSpec(
            task_id="test", description="test",
            test_code="assert True",
        )
        org.solve(task)
        summary = org.summary()
        assert summary["episodes"] == 1
        assert "mean_pass_rate" in summary

    def test_organism_batch(self):
        org = ICLOrganism.mock()
        tasks = [
            TaskSpec(task_id="t1", description="test1", test_code="assert True"),
            TaskSpec(task_id="t2", description="test2", test_code="assert True"),
        ]
        results = org.solve_batch(tasks)
        assert len(results) == 2
        assert org.summary()["episodes"] == 2


# ---------------------------------------------------------------------------
# Task definition tests
# ---------------------------------------------------------------------------

class TestTasks:
    def test_all_tasks_have_required_fields(self):
        from han.icl.tasks import get_all_tasks
        tasks = get_all_tasks()
        assert len(tasks) >= 8
        for task in tasks:
            assert task.task_id
            assert task.description
            assert task.test_code
            assert task.difficulty in ("easy", "medium", "hard", "challenge")

    def test_task_from_dict(self):
        d = {
            "task_id": "test",
            "description": "desc",
            "test_code": "assert True",
            "difficulty": "easy",
        }
        task = TaskSpec.from_dict(d)
        assert task.task_id == "test"
