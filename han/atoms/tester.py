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
        Execute *code* and run each assertion string in *tests* inside a
        subprocess, then return a ``TestResult`` with pass/fail counts.

        **Security assumptions** — the subprocess provides process-level
        isolation (separate PID, memory space), but no OS-level sandboxing
        beyond the *timeout*.  Malicious test strings could still perform
        file-system reads/writes, network calls, or fork-bomb attempts before
        the timeout fires.  This tool is intended for use with
        **trusted task definitions** only (e.g. hand-crafted YAML task files
        in ``tasks/examples/``).  Do **not** expose it to untrusted user input
        without adding additional safeguards (e.g. seccomp, restricted globals,
        or a container-level sandbox).

        Args:
            code: Python function/module string to execute.
            tests: List of assertion strings, e.g. ``["assert f(1) == 2"]``.
            timeout: Maximum wall-clock seconds before the subprocess is killed.

        Returns:
            :class:`TestResult` with pass/fail counts and failure traces.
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
