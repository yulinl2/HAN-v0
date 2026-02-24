from __future__ import annotations
import json
import subprocess
import sys
from dataclasses import dataclass, field
from typing import List


@dataclass
class TestResult:
    pass_count: int = 0
    fail_count: int = 0
    total_count: int = 0
    pass_rate: float = 0.0
    fail_traces: List[str] = field(default_factory=list)
    error: str = ""

    @property
    def all_passed(self) -> bool:
        return self.total_count > 0 and self.fail_count == 0


class TesterTool:
    """Runs Python unit tests in a subprocess sandbox."""

    def run(self, code: str, tests: List[str], timeout: int = 10) -> TestResult:
        """
        code: Python function/module string
        tests: list of test assertion strings, e.g. ["assert f(1) == 2", "assert f(0) == 0"]
        timeout: seconds
        Returns TestResult
        """
        if not code.strip():
            return TestResult(error="No code provided")
        if not tests:
            return TestResult(error="No tests provided")

        # Build the test runner script without extra indentation
        tests_repr = repr(tests)
        script = (
            code
            + "\n\n"
            + "def _run_tests():\n"
            + "    results = []\n"
            + f"    _tests = {tests_repr}\n"
            + "    for _t in _tests:\n"
            + "        try:\n"
            + "            exec(compile(_t, '<test>', 'exec'), globals())\n"
            + "            results.append(('pass', _t, ''))\n"
            + "        except Exception as _e:\n"
            + "            results.append(('fail', _t, str(_e)))\n"
            + "    return results\n"
            + "\n"
            + "import json as _json\n"
            + "print(_json.dumps(_run_tests()))\n"
        )

        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return TestResult(error="Timeout")
        except Exception as e:
            return TestResult(error=str(e))

        if proc.returncode != 0:
            return TestResult(error=proc.stderr[:500])

        try:
            results = json.loads(proc.stdout.strip())
        except Exception:
            return TestResult(error=f"Could not parse output: {proc.stdout[:200]}")

        pass_count = sum(1 for r in results if r[0] == "pass")
        fail_count = sum(1 for r in results if r[0] == "fail")
        total = len(results)
        fail_traces = [f"{r[1]}: {r[2]}" for r in results if r[0] == "fail"]
        pass_rate = pass_count / total if total > 0 else 0.0

        return TestResult(
            pass_count=pass_count,
            fail_count=fail_count,
            total_count=total,
            pass_rate=pass_rate,
            fail_traces=fail_traces,
        )
