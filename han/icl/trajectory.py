"""Trajectory capture and serialization.

Records every step of a HAN episode for analysis, visualization,
and in-context learning. The trajectory is the orchestrator's
"memory" — it reads the full history to make routing decisions.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class TrajectoryStep:
    """One step in a HAN episode trajectory."""
    step: int
    timestamp: float
    actor: str  # which atom ran
    action_type: str  # "plan", "code", "critique", "retrieve", "test", "orchestrate"
    input_summary: str  # what was sent to the atom
    output_summary: str  # what the atom produced
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    # Test-specific fields
    test_pass_rate: float | None = None
    test_details: str | None = None

    # Orchestrator-specific fields
    routing_decision: dict[str, Any] | None = None

    def to_context_string(self) -> str:
        """Format this step for inclusion in orchestrator context."""
        parts = [f"[Step {self.step}] {self.actor} ({self.action_type})"]
        if self.input_summary:
            # Truncate long inputs
            inp = self.input_summary[:300]
            if len(self.input_summary) > 300:
                inp += "..."
            parts.append(f"  Input: {inp}")
        if self.output_summary:
            out = self.output_summary[:500]
            if len(self.output_summary) > 500:
                out += "..."
            parts.append(f"  Output: {out}")
        if self.test_pass_rate is not None:
            parts.append(f"  Test pass rate: {self.test_pass_rate:.1%}")
            if self.test_details:
                parts.append(f"  Test details: {self.test_details[:200]}")
        parts.append(f"  Tokens: {self.prompt_tokens}+{self.completion_tokens}, Time: {self.wall_ms:.0f}ms")
        return "\n".join(parts)


@dataclass
class Trajectory:
    """Complete trajectory of a HAN episode."""
    task_id: str
    task_description: str
    steps: list[TrajectoryStep] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)
    end_time: float | None = None

    # Aggregate metrics
    final_pass_rate: float = 0.0
    final_code: str = ""
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_wall_ms: float = 0.0
    reward: float = 0.0
    outcome: str = ""  # "success", "partial", "failure", "budget_exhausted"

    def add_step(self, step: TrajectoryStep) -> None:
        self.steps.append(step)
        self.total_prompt_tokens += step.prompt_tokens
        self.total_completion_tokens += step.completion_tokens
        self.total_wall_ms += step.wall_ms

    def finalize(
        self,
        pass_rate: float,
        code: str,
        reward: float,
    ) -> None:
        self.end_time = time.time()
        self.final_pass_rate = pass_rate
        self.final_code = code
        self.reward = reward
        if pass_rate >= 1.0:
            self.outcome = "success"
        elif pass_rate > 0.0:
            self.outcome = "partial"
        else:
            self.outcome = "failure"

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    @property
    def duration_s(self) -> float:
        if self.end_time:
            return self.end_time - self.start_time
        return time.time() - self.start_time

    def format_for_orchestrator(self) -> str:
        """Format the full trajectory as context for the orchestrator."""
        if not self.steps:
            return "(No steps taken yet — this is the beginning of the episode.)"
        return "\n\n".join(s.to_context_string() for s in self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_description": self.task_description,
            "steps": [asdict(s) for s in self.steps],
            "start_time": self.start_time,
            "end_time": self.end_time,
            "final_pass_rate": self.final_pass_rate,
            "final_code": self.final_code,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_wall_ms": self.total_wall_ms,
            "total_tokens": self.total_tokens,
            "num_steps": self.num_steps,
            "duration_s": self.duration_s,
            "reward": self.reward,
            "outcome": self.outcome,
        }

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> Trajectory:
        with open(path) as f:
            data = json.load(f)
        traj = cls(
            task_id=data["task_id"],
            task_description=data["task_description"],
            start_time=data.get("start_time", 0),
        )
        traj.end_time = data.get("end_time")
        traj.final_pass_rate = data.get("final_pass_rate", 0)
        traj.final_code = data.get("final_code", "")
        traj.total_prompt_tokens = data.get("total_prompt_tokens", 0)
        traj.total_completion_tokens = data.get("total_completion_tokens", 0)
        traj.total_wall_ms = data.get("total_wall_ms", 0)
        traj.reward = data.get("reward", 0)
        traj.outcome = data.get("outcome", "")
        for sd in data.get("steps", []):
            step = TrajectoryStep(**{
                k: v for k, v in sd.items()
                if k in TrajectoryStep.__dataclass_fields__
            })
            traj.steps.append(step)
        return traj
