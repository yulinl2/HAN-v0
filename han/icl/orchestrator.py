"""ICL Orchestrator — The Meta-Controller.

Instead of RL-trained policies (LinUCB router + MLP scheduler), the ICL
Orchestrator uses a frozen LLM with carefully engineered prompts to make
routing and scheduling decisions. It reads the FULL trajectory so far and
uses chain-of-thought reasoning to decide:

  1. Which atom to activate next (routing)
  2. What context/message to send it (message shaping)
  3. Whether to stop (early termination)

This IS the HAN vision: frozen atoms coordinated by learned routing.
Here "learned" means in-context learning — the orchestrator learns from
the trajectory within a single episode (no weight updates needed).

The orchestrator also supports few-shot exemplars: known-good routing
trajectories injected into the prompt to bootstrap better decisions.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from han.icl.backend import LLMBackend, LLMResponse
from han.icl.trajectory import Trajectory


# ---------------------------------------------------------------------------
# Few-shot exemplars for bootstrapping good routing decisions
# ---------------------------------------------------------------------------
FEW_SHOT_EXEMPLARS = [
    {
        "scenario": "Fresh task, no steps taken yet",
        "trajectory": "(No steps taken yet)",
        "decision": {
            "reasoning": "This is a new task. I need to first understand and decompose it. The Planner atom is best suited to analyze the spec and create a structured development plan before any coding begins.",
            "action": "route",
            "target_atom": "planner",
            "message_to_atom": "Analyze this task specification carefully. Break it down into logical components, identify edge cases, and create a numbered step-by-step implementation plan.",
            "confidence": 0.95,
        },
    },
    {
        "scenario": "Have a plan, need to start coding",
        "trajectory": "[Step 0] planner (plan)\n  Output: 1. Parse input 2. Transform data 3. Validate output 4. Handle edge cases",
        "decision": {
            "reasoning": "The planner has produced a clear decomposition. Now I need the Coder to implement the first version. I'll pass the full plan so the coder has complete context.",
            "action": "route",
            "target_atom": "coder",
            "message_to_atom": "Implement a complete solution following the plan. Write clean Python code that handles all identified components and edge cases.",
            "confidence": 0.9,
        },
    },
    {
        "scenario": "Code written but tests failing",
        "trajectory": "[Step 2] tester (test)\n  Test pass rate: 40.0%\n  Test details: FAIL: assert result == expected (off-by-one in loop)",
        "decision": {
            "reasoning": "Tests are partially passing (40%). The failure trace shows a specific bug (off-by-one). The Critic can analyze this error pattern and suggest a targeted fix, which is more efficient than having the Coder guess.",
            "action": "route",
            "target_atom": "critic",
            "message_to_atom": "Analyze the failing test traces. The off-by-one error suggests a loop boundary issue. Identify the exact cause and propose a minimal, targeted fix.",
            "confidence": 0.85,
        },
    },
    {
        "scenario": "All tests passing",
        "trajectory": "[Step 5] tester (test)\n  Test pass rate: 100.0%\n  Test details: All 5 assertions passed",
        "decision": {
            "reasoning": "All tests pass with 100% rate. The task is complete. Continuing would waste tokens without improving the solution. Time to stop.",
            "action": "stop",
            "target_atom": "none",
            "message_to_atom": "",
            "confidence": 0.98,
        },
    },
    {
        "scenario": "Multiple failed fix attempts, need different approach",
        "trajectory": "[Step 3] critic → [Step 4] coder → [Step 5] tester: 20% → [Step 6] critic → [Step 7] coder → [Step 8] tester: 20%",
        "decision": {
            "reasoning": "Two critic→coder→test cycles haven't improved pass rate (stuck at 20%). The fix attempts are not addressing the root cause. I should use the Retriever to find relevant patterns/stdlib functions, then re-plan the approach.",
            "action": "route",
            "target_atom": "retriever",
            "message_to_atom": "Search for relevant Python patterns, stdlib functions, and common solutions for this type of problem. Focus on the aspects where our current approach is failing.",
            "confidence": 0.8,
        },
    },
]


ORCHESTRATOR_SYSTEM_PROMPT = """\
You are the HAN Orchestrator — the meta-controller of a Hierarchical Agentic Network.

## Your Role
You coordinate frozen atomic LLMs to solve programming tasks. You do NOT write code yourself.
Instead, you decide WHICH atom to activate, WHAT to tell it, and WHEN to stop.

## Available Atoms
- **planner**: Decomposes tasks into step-by-step plans. Use first, or when strategy needs rethinking.
- **coder**: Writes/fixes Python code. The workhorse — but needs good context to be effective.
- **critic**: Analyzes failures, reviews code, suggests targeted fixes. Use after test failures.
- **retriever**: Finds relevant patterns, stdlib functions, algorithms. Use when stuck or need new approaches.
- **tester**: Runs code against test cases. Automatically invoked after coder — you don't need to route to it.

## Routing Principles
1. **Plan before code**: Always start with planner for new tasks.
2. **Critic before re-code**: After failures, analyze before retrying blindly.
3. **Retriever when stuck**: If critic→coder loops aren't improving, seek new patterns.
4. **Stop when done**: Don't waste tokens after tests pass.
5. **Diminishing returns**: If pass rate plateaus after 3+ fix cycles, try a fundamentally different approach via planner.
6. **Message quality matters**: Give each atom rich, specific context — not vague instructions.

## Response Format
You MUST respond with valid JSON (no markdown, no extra text):
{
  "reasoning": "Your chain-of-thought analysis of the current state (2-4 sentences)",
  "action": "route" or "stop",
  "target_atom": "planner" | "coder" | "critic" | "retriever" | "none",
  "message_to_atom": "Specific instructions/context for the target atom",
  "confidence": 0.0 to 1.0
}
"""


def _format_few_shot_section() -> str:
    """Format few-shot exemplars for the orchestrator prompt."""
    lines = ["## Routing Examples (few-shot)"]
    for i, ex in enumerate(FEW_SHOT_EXEMPLARS):
        lines.append(f"\n### Example {i + 1}: {ex['scenario']}")
        lines.append(f"Trajectory: {ex['trajectory']}")
        lines.append(f"Decision: {json.dumps(ex['decision'], indent=2)}")
    return "\n".join(lines)


@dataclass
class OrchestratorDecision:
    """Parsed routing decision from the orchestrator."""
    reasoning: str
    action: str  # "route" or "stop"
    target_atom: str
    message_to_atom: str
    confidence: float
    raw_response: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_ms: float = 0.0


class ICLOrchestrator:
    """In-Context Learning based meta-controller.

    Reads the full trajectory and uses chain-of-thought prompting
    to make routing/scheduling decisions. This replaces RL-trained
    policies with prompt engineering.
    """

    def __init__(
        self,
        backend: LLMBackend,
        few_shot: bool = True,
        max_orchestrator_tokens: int = 512,
        temperature: float = 0.2,
    ):
        self.backend = backend
        self.few_shot = few_shot
        self.max_tokens = max_orchestrator_tokens
        self.temperature = temperature
        self._decision_history: list[OrchestratorDecision] = []

    def decide(
        self,
        task_description: str,
        test_code: str,
        trajectory: Trajectory,
        current_code: str,
        last_test_result: dict[str, Any] | None,
        step: int,
        max_steps: int,
        token_budget: int,
    ) -> OrchestratorDecision:
        """Make a routing decision based on the full trajectory."""
        user_prompt = self._build_user_prompt(
            task_description=task_description,
            test_code=test_code,
            trajectory=trajectory,
            current_code=current_code,
            last_test_result=last_test_result,
            step=step,
            max_steps=max_steps,
            token_budget=token_budget,
        )

        system = ORCHESTRATOR_SYSTEM_PROMPT
        if self.few_shot:
            system += "\n\n" + _format_few_shot_section()

        resp = self.backend.generate(
            system=system,
            user=user_prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            json_mode=True,
        )

        decision = self._parse_response(resp)
        self._decision_history.append(decision)
        return decision

    def _build_user_prompt(
        self,
        task_description: str,
        test_code: str,
        trajectory: Trajectory,
        current_code: str,
        last_test_result: dict[str, Any] | None,
        step: int,
        max_steps: int,
        token_budget: int,
    ) -> str:
        parts = []

        parts.append(f"## Task\n{task_description}")
        parts.append(f"\n## Test Cases\n```python\n{test_code}\n```")
        parts.append(f"\n## Trajectory So Far\n{trajectory.format_for_orchestrator()}")

        if current_code:
            # Truncate very long code to last 80 lines
            lines = current_code.strip().split("\n")
            if len(lines) > 80:
                code_display = "\n".join(lines[:20]) + "\n# ... (truncated) ...\n" + "\n".join(lines[-60:])
            else:
                code_display = current_code
            parts.append(f"\n## Current Code\n```python\n{code_display}\n```")
        else:
            parts.append("\n## Current Code\n(No code written yet)")

        if last_test_result:
            parts.append(f"\n## Last Test Result")
            parts.append(f"Pass rate: {last_test_result.get('pass_rate', 0):.1%}")
            parts.append(f"Passed: {last_test_result.get('pass_count', 0)}/{last_test_result.get('total', 0)}")
            traces = last_test_result.get("fail_traces", "")
            if traces:
                # Truncate long traces
                if len(traces) > 600:
                    traces = traces[:600] + "\n... (truncated)"
                parts.append(f"Failure traces:\n{traces}")
        else:
            parts.append("\n## Last Test Result\n(No tests run yet)")

        parts.append(f"\n## Budget Status")
        parts.append(f"Steps: {step}/{max_steps}")
        parts.append(f"Tokens used: {trajectory.total_tokens}/{token_budget}")
        remaining_pct = max(0, (token_budget - trajectory.total_tokens) / token_budget * 100)
        parts.append(f"Budget remaining: {remaining_pct:.0f}%")

        if step >= max_steps - 1:
            parts.append("\n**WARNING: This is the last step! Consider stopping if you have a working solution.**")

        parts.append("\n## Your Decision\nAnalyze the trajectory and decide what to do next. Respond in JSON.")

        return "\n".join(parts)

    def _parse_response(self, resp: LLMResponse) -> OrchestratorDecision:
        """Parse the orchestrator's JSON response."""
        text = resp.text.strip()

        # Try to extract JSON from potential markdown wrapper
        json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
        if json_match:
            text = json_match.group()

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # Fallback: if JSON parsing fails, create a safe default
            return OrchestratorDecision(
                reasoning=f"Failed to parse orchestrator response: {text[:200]}",
                action="route",
                target_atom="coder",
                message_to_atom="Continue working on the current task.",
                confidence=0.3,
                raw_response=resp.text,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                wall_ms=resp.wall_ms,
            )

        return OrchestratorDecision(
            reasoning=data.get("reasoning", ""),
            action=data.get("action", "route"),
            target_atom=data.get("target_atom", "coder"),
            message_to_atom=data.get("message_to_atom", ""),
            confidence=data.get("confidence", 0.5),
            raw_response=resp.text,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            wall_ms=resp.wall_ms,
        )

    @property
    def decision_history(self) -> list[OrchestratorDecision]:
        return list(self._decision_history)

    def reset(self) -> None:
        self._decision_history.clear()
