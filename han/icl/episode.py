"""ICL Episode — One Complete Task-Solving Run.

An episode represents one attempt by the HAN organism to solve a task.
The ICL Orchestrator reads the growing trajectory and routes work to
frozen atoms until tests pass or budget is exhausted.

This is the "heartbeat" of HAN — the inner loop where atoms communicate,
code gets written and tested, and the orchestrator learns in-context
from the unfolding trajectory.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from han.icl.backend import LLMBackend
from han.icl.orchestrator import ICLOrchestrator, OrchestratorDecision
from han.icl.atoms import (
    PlannerAtom, CoderAtom, CriticAtom, RetrieverAtom, TesterAtom,
    AtomResult,
)
from han.icl.trajectory import Trajectory, TrajectoryStep


@dataclass
class TaskSpec:
    """A task for HAN to solve."""
    task_id: str
    description: str
    test_code: str  # Python assert statements
    starter_code: str = ""  # Optional starting code
    difficulty: str = "medium"  # easy, medium, hard
    tags: list[str] = field(default_factory=list)
    reference_solution: str = ""  # For evaluation only

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TaskSpec:
        return cls(
            task_id=d["task_id"],
            description=d["description"],
            test_code=d["test_code"],
            starter_code=d.get("starter_code", ""),
            difficulty=d.get("difficulty", "medium"),
            tags=d.get("tags", []),
            reference_solution=d.get("reference_solution", ""),
        )


@dataclass
class EpisodeResult:
    """Summary of an episode run."""
    task_id: str
    pass_rate: float
    pass_count: int
    total_tests: int
    final_code: str
    num_steps: int
    total_tokens: int
    total_wall_ms: float
    reward: float
    outcome: str
    trajectory: Trajectory


@dataclass
class EpisodeConfig:
    """Configuration for episode execution."""
    max_steps: int = 16
    token_budget: int = 50000
    reward_task_weight: float = 1.0
    reward_cost_weight: float = 0.0005
    reward_step_weight: float = 0.01


class ICLEpisode:
    """Runs one HAN episode using ICL orchestration.

    Flow:
    1. Orchestrator reads task + empty trajectory → routes to planner
    2. Planner produces plan → added to trajectory
    3. Orchestrator reads updated trajectory → routes to coder
    4. Coder writes code → Tester auto-runs tests
    5. Test results added to trajectory
    6. Orchestrator reads trajectory → routes to critic or coder
    7. Repeat until tests pass or budget exhausted
    """

    def __init__(
        self,
        orchestrator: ICLOrchestrator,
        atoms: dict[str, PlannerAtom | CoderAtom | CriticAtom | RetrieverAtom],
        tester: TesterAtom,
        config: EpisodeConfig | None = None,
    ):
        self.orchestrator = orchestrator
        self.atoms = atoms
        self.tester = tester
        self.config = config or EpisodeConfig()

    def run(self, task: TaskSpec, verbose: bool = False) -> EpisodeResult:
        """Execute a full episode."""
        trajectory = Trajectory(
            task_id=task.task_id,
            task_description=task.description,
        )
        current_code = task.starter_code
        last_test_result: dict[str, Any] | None = None
        step = 0

        if verbose:
            print(f"\n{'='*60}")
            print(f"EPISODE: {task.task_id}")
            print(f"{'='*60}")

        while step < self.config.max_steps:
            # --- Orchestrator decides ---
            decision = self.orchestrator.decide(
                task_description=task.description,
                test_code=task.test_code,
                trajectory=trajectory,
                current_code=current_code,
                last_test_result=last_test_result,
                step=step,
                max_steps=self.config.max_steps,
                token_budget=self.config.token_budget,
            )

            # Log orchestrator step
            orch_step = TrajectoryStep(
                step=step,
                timestamp=time.time(),
                actor="orchestrator",
                action_type="orchestrate",
                input_summary=f"Step {step}/{self.config.max_steps}, pass_rate={last_test_result.get('pass_rate', 'N/A') if last_test_result else 'N/A'}",
                output_summary=f"→ {decision.action}: {decision.target_atom} (conf={decision.confidence:.2f})",
                prompt_tokens=decision.prompt_tokens,
                completion_tokens=decision.completion_tokens,
                wall_ms=decision.wall_ms,
                routing_decision={
                    "action": decision.action,
                    "target": decision.target_atom,
                    "confidence": decision.confidence,
                    "reasoning": decision.reasoning,
                },
            )
            trajectory.add_step(orch_step)

            if verbose:
                print(f"\n--- Step {step} ---")
                print(f"Orchestrator: {decision.action} → {decision.target_atom}")
                print(f"  Reasoning: {decision.reasoning[:120]}...")

            # --- Check for stop ---
            if decision.action == "stop":
                if verbose:
                    print("  → STOP signal received")
                break

            # --- Check budget ---
            if trajectory.total_tokens >= self.config.token_budget:
                if verbose:
                    print(f"  → Token budget exhausted ({trajectory.total_tokens}/{self.config.token_budget})")
                break

            # --- Route to target atom ---
            target = decision.target_atom.lower()
            if target not in self.atoms:
                if verbose:
                    print(f"  → Unknown atom '{target}', defaulting to coder")
                target = "coder"

            atom = self.atoms[target]
            atom_input = self._build_atom_input(
                atom_name=target,
                task=task,
                decision=decision,
                current_code=current_code,
                last_test_result=last_test_result,
                trajectory=trajectory,
            )

            atom_result = atom.run(atom_input)
            step += 1

            # Log atom step
            atom_step = TrajectoryStep(
                step=step,
                timestamp=time.time(),
                actor=target,
                action_type=_atom_action_type(target),
                input_summary=decision.message_to_atom[:200],
                output_summary=atom_result.output[:500],
                prompt_tokens=atom_result.prompt_tokens,
                completion_tokens=atom_result.completion_tokens,
                wall_ms=atom_result.wall_ms,
                metadata=atom_result.metadata,
            )
            trajectory.add_step(atom_step)

            if verbose:
                print(f"  {target} output: {atom_result.output[:150]}...")

            # --- If coder produced code, run tests ---
            if target == "coder" and atom_result.output.strip():
                current_code = atom_result.output
                step += 1
                test_result = self.tester.run(current_code, task.test_code)
                last_test_result = test_result.metadata

                test_step = TrajectoryStep(
                    step=step,
                    timestamp=time.time(),
                    actor="tester",
                    action_type="test",
                    input_summary="Auto-test after coder",
                    output_summary=test_result.output,
                    test_pass_rate=test_result.metadata.get("pass_rate", 0),
                    test_details=test_result.metadata.get("fail_traces", ""),
                    metadata=test_result.metadata,
                )
                trajectory.add_step(test_step)

                if verbose:
                    pr = test_result.metadata.get("pass_rate", 0)
                    print(f"  Tester: {pr:.0%} pass rate")

                # Early stop if all tests pass
                if test_result.metadata.get("pass_rate", 0) >= 1.0:
                    if verbose:
                        print("  → All tests pass! Checking with orchestrator...")
                    # Give orchestrator one more chance to decide
                    # (it should stop, but let it confirm)

        # --- Compute reward ---
        pass_rate = last_test_result.get("pass_rate", 0.0) if last_test_result else 0.0
        pass_count = last_test_result.get("pass_count", 0) if last_test_result else 0
        total_tests = last_test_result.get("total", 0) if last_test_result else 0

        reward = self._compute_reward(
            pass_rate=pass_rate,
            total_tokens=trajectory.total_tokens,
            num_steps=step,
        )

        trajectory.finalize(
            pass_rate=pass_rate,
            code=current_code,
            reward=reward,
        )

        if verbose:
            print(f"\n{'='*60}")
            print(f"RESULT: {trajectory.outcome.upper()}")
            print(f"  Pass rate: {pass_rate:.0%} ({pass_count}/{total_tests})")
            print(f"  Steps: {step}, Tokens: {trajectory.total_tokens}")
            print(f"  Reward: {reward:.4f}")
            print(f"{'='*60}\n")

        return EpisodeResult(
            task_id=task.task_id,
            pass_rate=pass_rate,
            pass_count=pass_count,
            total_tests=total_tests,
            final_code=current_code,
            num_steps=step,
            total_tokens=trajectory.total_tokens,
            total_wall_ms=trajectory.total_wall_ms,
            reward=reward,
            outcome=trajectory.outcome,
            trajectory=trajectory,
        )

    def _build_atom_input(
        self,
        atom_name: str,
        task: TaskSpec,
        decision: OrchestratorDecision,
        current_code: str,
        last_test_result: dict[str, Any] | None,
        trajectory: Trajectory,
    ) -> str:
        """Build rich context for the target atom."""
        parts = [f"## Task\n{task.description}"]
        parts.append(f"\n## Orchestrator Instructions\n{decision.message_to_atom}")

        if atom_name == "planner":
            parts.append(f"\n## Test Cases (for reference)\n```python\n{task.test_code}\n```")
            if current_code:
                parts.append(f"\n## Existing Code\n```python\n{current_code}\n```")

        elif atom_name == "coder":
            parts.append(f"\n## Test Cases (your code must pass these)\n```python\n{task.test_code}\n```")
            if current_code:
                parts.append(f"\n## Current Code (fix/improve this)\n```python\n{current_code}\n```")
            if last_test_result and last_test_result.get("fail_traces"):
                parts.append(f"\n## Failing Test Traces\n{last_test_result['fail_traces']}")
            # Include recent trajectory context
            recent = [s for s in trajectory.steps[-6:] if s.actor in ("planner", "critic", "retriever")]
            if recent:
                parts.append("\n## Recent Analysis/Plans")
                for s in recent:
                    parts.append(f"\n### {s.actor} (step {s.step}):\n{s.output_summary}")

        elif atom_name == "critic":
            if current_code:
                parts.append(f"\n## Current Code\n```python\n{current_code}\n```")
            parts.append(f"\n## Test Cases\n```python\n{task.test_code}\n```")
            if last_test_result:
                parts.append(f"\n## Test Results")
                parts.append(f"Pass rate: {last_test_result.get('pass_rate', 0):.1%}")
                if last_test_result.get("fail_traces"):
                    parts.append(f"Failure traces:\n{last_test_result['fail_traces']}")

        elif atom_name == "retriever":
            parts.append(f"\n## Test Cases\n```python\n{task.test_code}\n```")
            if current_code:
                parts.append(f"\n## Current (failing) Code\n```python\n{current_code}\n```")

        return "\n".join(parts)

    def _compute_reward(
        self,
        pass_rate: float,
        total_tokens: int,
        num_steps: int,
    ) -> float:
        """Compute episode reward: task success - cost penalty."""
        c = self.config
        task_reward = c.reward_task_weight * pass_rate
        cost_penalty = c.reward_cost_weight * (total_tokens / max(self.config.token_budget, 1))
        step_penalty = c.reward_step_weight * (num_steps / max(self.config.max_steps, 1))
        return task_reward - cost_penalty - step_penalty


def _atom_action_type(name: str) -> str:
    return {
        "planner": "plan",
        "coder": "code",
        "critic": "critique",
        "retriever": "retrieve",
    }.get(name, name)
