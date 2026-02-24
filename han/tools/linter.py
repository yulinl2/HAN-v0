from __future__ import annotations
import subprocess
import sys
import tempfile
import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class LintResult:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return len(self.errors) == 0


def lint_code(code: str) -> LintResult:
    """Lint Python code using ruff (if available) or ast.parse fallback."""
    import ast
    result = LintResult()

    # Syntax check via ast
    try:
        ast.parse(code)
    except SyntaxError as e:
        result.errors.append(f"SyntaxError: {e}")
        return result

    # Try ruff for style warnings
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
            f.write(code)
            tmp_path = f.name
        proc = subprocess.run(
            [sys.executable, "-m", "ruff", "check", "--select=E,F", tmp_path],
            capture_output=True, text=True, timeout=10,
        )
        if proc.stdout.strip():
            for line in proc.stdout.strip().splitlines():
                if " E" in line or " F" in line:
                    result.warnings.append(line)
    except Exception:
        pass
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    return result
