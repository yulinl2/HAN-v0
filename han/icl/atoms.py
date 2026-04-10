"""ICL Atoms — Frozen Specialist Workers.

Each atom is a frozen LLM with a fixed system prompt that defines its
speciality. Atoms never update their weights — all learning happens
at the orchestrator level through in-context learning.

Atoms in HAN are like cells in biology: simple, specialized, interchangeable.
Complex behaviour emerges from their coordination, not from individual capability.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from typing import Any

from han.icl.backend import LLMBackend, LLMResponse


@dataclass
class AtomResult:
    """Output from an atom execution."""
    atom_name: str
    output: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Base Atom
# ---------------------------------------------------------------------------

class BaseAtom:
    """Frozen atomic LLM with a fixed role."""

    def __init__(self, name: str, backend: LLMBackend, system_prompt: str,
                 max_tokens: int = 1024, temperature: float = 0.3):
        self.name = name
        self.backend = backend
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature

    def run(self, user_message: str) -> AtomResult:
        resp = self.backend.generate(
            system=self.system_prompt,
            user=user_message,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return AtomResult(
            atom_name=self.name,
            output=resp.text,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            wall_ms=resp.wall_ms,
        )


# ---------------------------------------------------------------------------
# Specialist Atoms
# ---------------------------------------------------------------------------

class PlannerAtom(BaseAtom):
    """Decomposes tasks into step-by-step implementation plans."""

    DEFAULT_SYSTEM = textwrap.dedent("""\
        You are a **Planner** atom in a Hierarchical Agentic Network.

        Your job: analyze a programming task specification and produce a clear,
        numbered implementation plan. You do NOT write code.

        ## Your output should include:
        1. **Task analysis**: What the function/module needs to do
        2. **Input/output contract**: Types, edge cases, constraints
        3. **Implementation steps**: Numbered, specific, actionable
        4. **Edge cases**: List potential pitfalls and how to handle them
        5. **Testing strategy**: What to verify beyond the given tests

        Be concise but thorough. Your plan guides the Coder atom.
    """)

    def __init__(self, backend: LLMBackend, **kwargs: Any):
        super().__init__("planner", backend, self.DEFAULT_SYSTEM, max_tokens=768, **kwargs)


class CoderAtom(BaseAtom):
    """Writes and fixes Python code."""

    DEFAULT_SYSTEM = textwrap.dedent("""\
        You are a **Coder** atom in a Hierarchical Agentic Network.

        Your job: write correct, clean Python code that satisfies the given
        specification and passes all test assertions.

        ## Rules:
        1. Output ONLY the Python code inside a ```python``` code block
        2. Include ALL necessary imports at the top
        3. Implement EVERY function/class mentioned in the spec
        4. Handle edge cases explicitly (empty input, None, type errors)
        5. Keep code simple and readable — no over-engineering
        6. If fixing existing code, output the COMPLETE corrected version

        ## Important:
        - Do NOT include test code in your output
        - Do NOT add if __name__ == "__main__" blocks
        - Do NOT add explanatory text outside the code block
    """)

    def __init__(self, backend: LLMBackend, **kwargs: Any):
        super().__init__("coder", backend, self.DEFAULT_SYSTEM, max_tokens=2048, **kwargs)

    def run(self, user_message: str) -> AtomResult:
        result = super().run(user_message)
        # Extract code from markdown blocks
        result.metadata["raw_output"] = result.output
        code = extract_python_code(result.output)
        if code:
            result.output = code
            result.metadata["code_extracted"] = True
        else:
            result.metadata["code_extracted"] = False
        return result


class CriticAtom(BaseAtom):
    """Analyzes failures and suggests targeted fixes."""

    DEFAULT_SYSTEM = textwrap.dedent("""\
        You are a **Critic** atom in a Hierarchical Agentic Network.

        Your job: analyze failing test output and the current code to identify
        the root cause of failures and suggest specific, minimal fixes.

        ## Your output should include:
        1. **Root cause analysis**: What specifically is wrong and why
        2. **Affected code locations**: Which functions/lines need changes
        3. **Suggested fix**: Concrete code changes (as precise as possible)
        4. **Confidence**: How certain you are this fix will resolve the issue

        ## Rules:
        - Be specific: "line 15 should use `<=` instead of `<`" not "fix the comparison"
        - Suggest MINIMAL changes — don't rewrite working code
        - If multiple issues exist, prioritize by impact on pass rate
        - Consider edge cases the original code might have missed
    """)

    def __init__(self, backend: LLMBackend, **kwargs: Any):
        super().__init__("critic", backend, self.DEFAULT_SYSTEM, max_tokens=1024, **kwargs)


class RetrieverAtom(BaseAtom):
    """Finds relevant patterns, stdlib functions, and algorithms."""

    DEFAULT_SYSTEM = textwrap.dedent("""\
        You are a **Retriever** atom in a Hierarchical Agentic Network.

        Your job: given a programming problem description, retrieve relevant
        Python patterns, stdlib functions, algorithms, and code snippets that
        could help solve it.

        ## Your output should include:
        1. **Relevant stdlib modules**: With specific function signatures
        2. **Useful patterns**: Common Python idioms for this type of problem
        3. **Algorithm suggestions**: If applicable, which algorithm/data structure to use
        4. **Example snippets**: Short code examples showing the pattern in use
        5. **Gotchas**: Common mistakes when implementing this type of solution

        Be practical and specific — the Coder atom will use your output directly.
    """)

    def __init__(self, backend: LLMBackend, **kwargs: Any):
        super().__init__("retriever", backend, self.DEFAULT_SYSTEM, max_tokens=768, **kwargs)


# ---------------------------------------------------------------------------
# Tester — deterministic, no LLM needed
# ---------------------------------------------------------------------------

class TesterAtom:
    """Runs Python code against test assertions in a subprocess sandbox.

    This is a deterministic tool, not an LLM — it executes code and reports
    pass/fail counts with error traces.
    """

    name = "tester"

    def __init__(self, timeout: int = 15):
        self.timeout = timeout

    def run(self, code: str, test_code: str) -> AtomResult:
        """Execute code + tests in isolated subprocess."""
        # Build the combined script
        full_script = code.strip() + "\n\n" + test_code.strip()

        try:
            proc = subprocess.run(
                [sys.executable, "-c", full_script],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )

            stdout = proc.stdout.strip()
            stderr = proc.stderr.strip()

            if proc.returncode == 0:
                # All assertions passed
                pass_count = _count_assertions(test_code)
                return AtomResult(
                    atom_name="tester",
                    output=f"ALL TESTS PASSED ({pass_count} assertions)",
                    metadata={
                        "pass_rate": 1.0,
                        "pass_count": pass_count,
                        "total": pass_count,
                        "fail_traces": "",
                        "stdout": stdout,
                    },
                )
            else:
                # Some tests failed
                pass_count, total, fail_info = _analyze_failure(
                    code, test_code, self.timeout
                )
                return AtomResult(
                    atom_name="tester",
                    output=f"TESTS FAILED: {pass_count}/{total} passed\n{fail_info}",
                    metadata={
                        "pass_rate": pass_count / max(total, 1),
                        "pass_count": pass_count,
                        "total": total,
                        "fail_traces": stderr or fail_info,
                        "stdout": stdout,
                    },
                )

        except subprocess.TimeoutExpired:
            total = _count_assertions(test_code)
            return AtomResult(
                atom_name="tester",
                output=f"TIMEOUT after {self.timeout}s — possible infinite loop",
                metadata={
                    "pass_rate": 0.0,
                    "pass_count": 0,
                    "total": total,
                    "fail_traces": f"Execution timed out after {self.timeout}s",
                },
            )
        except Exception as e:
            total = _count_assertions(test_code)
            return AtomResult(
                atom_name="tester",
                output=f"EXECUTION ERROR: {e}",
                metadata={
                    "pass_rate": 0.0,
                    "pass_count": 0,
                    "total": total,
                    "fail_traces": str(e),
                },
            )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_python_code(text: str) -> str:
    """Extract Python code from markdown code blocks."""
    # Try ```python ... ``` first
    pattern = r'```python\s*\n(.*?)```'
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return "\n\n".join(m.strip() for m in matches)

    # Try generic ``` ... ```
    pattern = r'```\s*\n(.*?)```'
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return "\n\n".join(m.strip() for m in matches)

    # If no code blocks, check if the whole text looks like code
    lines = text.strip().split("\n")
    code_lines = [l for l in lines if not l.startswith("#") or l.strip().startswith("# ")]
    if any(l.strip().startswith(("def ", "class ", "import ", "from ")) for l in code_lines):
        return text.strip()

    return ""


def _count_assertions(test_code: str) -> int:
    """Count the number of assert statements in test code."""
    return max(1, len(re.findall(r'^\s*assert\s', test_code, re.MULTILINE)))


def _analyze_failure(code: str, test_code: str, timeout: int) -> tuple[int, int, str]:
    """Run assertions one by one to get granular pass/fail info."""
    # Split test code into individual assertions
    lines = test_code.strip().split("\n")
    assertions = []
    current_block: list[str] = []
    non_assert_prefix: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("assert "):
            if current_block:
                assertions.append("\n".join(current_block))
                current_block = []
            assertions.append(line)
        elif not assertions:
            # Lines before any assertion (setup code)
            non_assert_prefix.append(line)
        else:
            current_block.append(line)

    if current_block:
        assertions.append("\n".join(current_block))

    if not assertions:
        return 0, 1, "No assertions found in test code"

    prefix = code.strip() + "\n\n" + "\n".join(non_assert_prefix) + "\n"

    pass_count = 0
    fail_traces: list[str] = []

    for i, assertion in enumerate(assertions):
        script = prefix + assertion
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode == 0:
                pass_count += 1
            else:
                err = proc.stderr.strip().split("\n")
                # Get last meaningful line
                trace = err[-1] if err else "Unknown error"
                fail_traces.append(f"Assertion {i + 1}: {trace}")
        except subprocess.TimeoutExpired:
            fail_traces.append(f"Assertion {i + 1}: TIMEOUT")
        except Exception as e:
            fail_traces.append(f"Assertion {i + 1}: {e}")

    total = len(assertions)
    fail_info = "\n".join(fail_traces) if fail_traces else ""
    return pass_count, total, fail_info
