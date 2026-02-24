"""Tests for han.tools.linter."""
import pytest
from han.tools.linter import lint_code, LintResult


def test_valid_code():
    code = "def add(a, b):\n    return a + b\n"
    result = lint_code(code)
    assert result.is_clean


def test_syntax_error():
    code = "def f(x)\n    return x"  # missing colon
    result = lint_code(code)
    assert not result.is_clean
    assert any("SyntaxError" in e for e in result.errors)


def test_empty_code():
    result = lint_code("")
    assert isinstance(result, LintResult)
    assert result.is_clean  # empty is syntactically valid
