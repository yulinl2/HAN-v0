"""ICL Organism — The Complete HAN System.

An organism is a fully assembled HAN instance: frozen atoms wired together
by an ICL orchestrator, ready to solve tasks. This is the top-level API.

Biology analogy: if atoms are cells and the orchestrator is the nervous system,
the organism is the complete creature — capable of perceiving tasks, thinking
about approaches, acting through code, and learning from test feedback.

Key insight: the organism improves ACROSS episodes through prompt refinement
and few-shot exemplar accumulation, without any weight updates.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

from han.icl.backend import LLMBackend, OpenAIBackend, AnthropicBackend, MockBackend
from han.icl.orchestrator import ICLOrchestrator
from han.icl.atoms import PlannerAtom, CoderAtom, CriticAtom, RetrieverAtom, TesterAtom
from han.icl.episode import ICLEpisode, EpisodeConfig, EpisodeResult, TaskSpec
from han.icl.trajectory import Trajectory


@dataclass
class OrganismConfig:
    """Configuration for a complete HAN organism."""
    # Backend
    backend_type: str = "openai"  # "openai", "anthropic", "mock"
    atom_model: str = "gpt-4o-mini"  # The "7B-equivalent" frozen model
    orchestrator_model: str = "gpt-4o-mini"  # Can be same or different

    # Episode
    max_steps: int = 16
    token_budget: int = 50000

    # Orchestrator
    few_shot: bool = True
    orchestrator_temperature: float = 0.2
    atom_temperature: float = 0.3

    # Reward
    reward_task_weight: float = 1.0
    reward_cost_weight: float = 0.0005
    reward_step_weight: float = 0.01

    # Tester
    test_timeout: int = 15


class ICLOrganism:
    """A complete HAN organism using ICL orchestration.

    Usage:
        organism = ICLOrganism.create("openai", atom_model="gpt-4o-mini")
        result = organism.solve(task)
    """

    def __init__(
        self,
        config: OrganismConfig,
        atom_backend: LLMBackend,
        orchestrator_backend: LLMBackend,
    ):
        self.config = config
        self.atom_backend = atom_backend
        self.orchestrator_backend = orchestrator_backend

        # Build atoms
        self.atoms = {
            "planner": PlannerAtom(atom_backend, temperature=config.atom_temperature),
            "coder": CoderAtom(atom_backend, temperature=config.atom_temperature),
            "critic": CriticAtom(atom_backend, temperature=config.atom_temperature),
            "retriever": RetrieverAtom(atom_backend, temperature=config.atom_temperature),
        }
        self.tester = TesterAtom(timeout=config.test_timeout)

        # Build orchestrator
        self.orchestrator = ICLOrchestrator(
            backend=orchestrator_backend,
            few_shot=config.few_shot,
            temperature=config.orchestrator_temperature,
        )

        # Episode history
        self._results: list[EpisodeResult] = []
        self._trajectories: list[Trajectory] = []

    @classmethod
    def create(
        cls,
        backend_type: str = "openai",
        atom_model: str = "gpt-4o-mini",
        orchestrator_model: str | None = None,
        **kwargs: Any,
    ) -> ICLOrganism:
        """Factory method to create an organism."""
        orchestrator_model = orchestrator_model or atom_model

        config = OrganismConfig(
            backend_type=backend_type,
            atom_model=atom_model,
            orchestrator_model=orchestrator_model,
            **{k: v for k, v in kwargs.items() if hasattr(OrganismConfig, k)},
        )

        atom_backend = _make_backend(backend_type, atom_model)
        orch_backend = _make_backend(backend_type, orchestrator_model)

        return cls(config, atom_backend, orch_backend)

    @classmethod
    def mock(cls, **kwargs: Any) -> ICLOrganism:
        """Create a mock organism for testing."""
        config = OrganismConfig(backend_type="mock", **kwargs)
        backend = MockBackend()
        return cls(config, backend, backend)

    def solve(self, task: TaskSpec, verbose: bool = False) -> EpisodeResult:
        """Solve a single task."""
        self.orchestrator.reset()

        episode = ICLEpisode(
            orchestrator=self.orchestrator,
            atoms=self.atoms,
            tester=self.tester,
            config=EpisodeConfig(
                max_steps=self.config.max_steps,
                token_budget=self.config.token_budget,
                reward_task_weight=self.config.reward_task_weight,
                reward_cost_weight=self.config.reward_cost_weight,
                reward_step_weight=self.config.reward_step_weight,
            ),
        )

        result = episode.run(task, verbose=verbose)
        self._results.append(result)
        self._trajectories.append(result.trajectory)
        return result

    def solve_batch(
        self,
        tasks: list[TaskSpec],
        verbose: bool = False,
    ) -> list[EpisodeResult]:
        """Solve multiple tasks sequentially."""
        results = []
        for i, task in enumerate(tasks):
            if verbose:
                print(f"\n{'#'*60}")
                print(f"# Task {i+1}/{len(tasks)}: {task.task_id}")
                print(f"{'#'*60}")
            result = self.solve(task, verbose=verbose)
            results.append(result)
        return results

    @property
    def results(self) -> list[EpisodeResult]:
        return list(self._results)

    @property
    def trajectories(self) -> list[Trajectory]:
        return list(self._trajectories)

    def summary(self) -> dict[str, Any]:
        """Aggregate statistics across all episodes."""
        if not self._results:
            return {"episodes": 0}

        pass_rates = [r.pass_rate for r in self._results]
        rewards = [r.reward for r in self._results]
        tokens = [r.total_tokens for r in self._results]
        steps = [r.num_steps for r in self._results]
        successes = sum(1 for r in self._results if r.pass_rate >= 1.0)

        return {
            "episodes": len(self._results),
            "success_rate": successes / len(self._results),
            "mean_pass_rate": sum(pass_rates) / len(pass_rates),
            "mean_reward": sum(rewards) / len(rewards),
            "mean_tokens": sum(tokens) / len(tokens),
            "mean_steps": sum(steps) / len(steps),
            "total_tokens": sum(tokens),
            "outcomes": {
                "success": sum(1 for r in self._results if r.outcome == "success"),
                "partial": sum(1 for r in self._results if r.outcome == "partial"),
                "failure": sum(1 for r in self._results if r.outcome == "failure"),
            },
            "backend": self.atom_backend.name,
        }

    def save_trajectories(self, directory: str) -> list[str]:
        """Save all trajectories to a directory."""
        os.makedirs(directory, exist_ok=True)
        paths = []
        for traj in self._trajectories:
            path = os.path.join(directory, f"{traj.task_id}.json")
            traj.save(path)
            paths.append(path)
        return paths


def _make_backend(backend_type: str, model: str) -> LLMBackend:
    """Create an LLM backend from type string."""
    if backend_type == "openai":
        return OpenAIBackend(model=model)
    elif backend_type == "anthropic":
        return AnthropicBackend(model=model)
    elif backend_type == "mock":
        return MockBackend()
    else:
        raise ValueError(f"Unknown backend type: {backend_type}")


# ---------------------------------------------------------------------------
# Baseline organisms for comparison
# ---------------------------------------------------------------------------

class SinglePassOrganism:
    """Baseline: single LLM call, no hierarchy.

    Just asks one LLM to solve the task in one shot.
    """

    def __init__(self, backend: LLMBackend):
        self.backend = backend
        self._results: list[EpisodeResult] = []

    @classmethod
    def create(cls, backend_type: str = "openai", model: str = "gpt-4o-mini") -> SinglePassOrganism:
        return cls(_make_backend(backend_type, model))

    def solve(self, task: TaskSpec, verbose: bool = False) -> EpisodeResult:
        tester = TesterAtom()
        trajectory = Trajectory(task_id=task.task_id, task_description=task.description)

        prompt = (
            f"Write Python code to solve this task. Output ONLY the code in a ```python``` block.\n\n"
            f"## Task\n{task.description}\n\n"
            f"## Tests (your code must pass these)\n```python\n{task.test_code}\n```"
        )

        system = "You are a Python programmer. Write correct, complete code. Output ONLY a ```python``` code block."

        t0 = time.time()
        resp = self.backend.generate(system=system, user=prompt, max_tokens=2048)

        from han.icl.atoms import extract_python_code
        code = extract_python_code(resp.text) or resp.text

        step = TrajectoryStep(
            step=0, timestamp=time.time(), actor="single_llm",
            action_type="code", input_summary="One-shot generation",
            output_summary=code[:500],
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            wall_ms=resp.wall_ms,
        )
        trajectory.add_step(step)

        test_result = tester.run(code, task.test_code)
        test_step = TrajectoryStep(
            step=1, timestamp=time.time(), actor="tester",
            action_type="test", input_summary="Test single-pass code",
            output_summary=test_result.output,
            test_pass_rate=test_result.metadata.get("pass_rate", 0),
            test_details=test_result.metadata.get("fail_traces", ""),
        )
        trajectory.add_step(test_step)

        pr = test_result.metadata.get("pass_rate", 0)
        trajectory.finalize(pass_rate=pr, code=code, reward=pr)

        result = EpisodeResult(
            task_id=task.task_id, pass_rate=pr,
            pass_count=test_result.metadata.get("pass_count", 0),
            total_tests=test_result.metadata.get("total", 0),
            final_code=code, num_steps=1,
            total_tokens=resp.prompt_tokens + resp.completion_tokens,
            total_wall_ms=resp.wall_ms,
            reward=pr, outcome="success" if pr >= 1.0 else "failure",
            trajectory=trajectory,
        )
        self._results.append(result)

        if verbose:
            print(f"  SinglePass: {pr:.0%} pass rate, {result.total_tokens} tokens")

        return result


class FixedPipelineOrganism:
    """Baseline: fixed pipeline (plan → code → test → critic → code → test).

    No orchestrator — hardcoded 2-iteration pipeline.
    """

    def __init__(self, backend: LLMBackend):
        self.backend = backend
        self._results: list[EpisodeResult] = []

    @classmethod
    def create(cls, backend_type: str = "openai", model: str = "gpt-4o-mini") -> FixedPipelineOrganism:
        return cls(_make_backend(backend_type, model))

    def solve(self, task: TaskSpec, verbose: bool = False) -> EpisodeResult:
        atoms = {
            "planner": PlannerAtom(self.backend),
            "coder": CoderAtom(self.backend),
            "critic": CriticAtom(self.backend),
        }
        tester = TesterAtom()
        trajectory = Trajectory(task_id=task.task_id, task_description=task.description)
        step_idx = 0

        # Fixed pipeline: plan → code → test → (critic → code → test) × 2
        pipeline = ["planner", "coder", "critic", "coder", "critic", "coder"]
        current_code = ""
        last_test_result: dict[str, Any] | None = None

        for atom_name in pipeline:
            atom = atoms[atom_name]

            # Build input
            parts = [f"## Task\n{task.description}"]
            parts.append(f"\n## Tests\n```python\n{task.test_code}\n```")
            if current_code:
                parts.append(f"\n## Current Code\n```python\n{current_code}\n```")
            if last_test_result and last_test_result.get("fail_traces"):
                parts.append(f"\n## Test Failures\n{last_test_result['fail_traces']}")

            result = atom.run("\n".join(parts))
            trajectory.add_step(TrajectoryStep(
                step=step_idx, timestamp=time.time(), actor=atom_name,
                action_type=_atom_type(atom_name),
                input_summary=f"Fixed pipeline step", output_summary=result.output[:500],
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens, wall_ms=result.wall_ms,
            ))
            step_idx += 1

            if atom_name == "coder" and result.output.strip():
                current_code = result.output
                test_result = tester.run(current_code, task.test_code)
                last_test_result = test_result.metadata
                trajectory.add_step(TrajectoryStep(
                    step=step_idx, timestamp=time.time(), actor="tester",
                    action_type="test", input_summary="Auto-test",
                    output_summary=test_result.output,
                    test_pass_rate=test_result.metadata.get("pass_rate", 0),
                    test_details=test_result.metadata.get("fail_traces", ""),
                ))
                step_idx += 1
                if test_result.metadata.get("pass_rate", 0) >= 1.0:
                    break

        pr = last_test_result.get("pass_rate", 0) if last_test_result else 0
        trajectory.finalize(pass_rate=pr, code=current_code, reward=pr)

        ep_result = EpisodeResult(
            task_id=task.task_id, pass_rate=pr,
            pass_count=last_test_result.get("pass_count", 0) if last_test_result else 0,
            total_tests=last_test_result.get("total", 0) if last_test_result else 0,
            final_code=current_code, num_steps=step_idx,
            total_tokens=trajectory.total_tokens,
            total_wall_ms=trajectory.total_wall_ms,
            reward=pr, outcome="success" if pr >= 1.0 else ("partial" if pr > 0 else "failure"),
            trajectory=trajectory,
        )
        self._results.append(ep_result)

        if verbose:
            print(f"  FixedPipeline: {pr:.0%} pass rate, {step_idx} steps, {trajectory.total_tokens} tokens")

        return ep_result


def _atom_type(name: str) -> str:
    return {"planner": "plan", "coder": "code", "critic": "critique"}.get(name, name)


# Need this import at module level for TrajectoryStep usage in baselines
from han.icl.trajectory import TrajectoryStep
