"""Tests for han.atoms.tester."""
import pytest
from han.atoms.tester import TesterTool, TestResult


@pytest.fixture
def tester():
    return TesterTool()


def test_passing_tests(tester):
    code = "def add(a, b):\n    return a + b\n"
    tests = ["assert add(1, 2) == 3", "assert add(0, 0) == 0"]
    result = tester.run(code, tests)
    assert result.pass_count == 2
    assert result.fail_count == 0
    assert result.pass_rate == 1.0
    assert result.all_passed


def test_failing_tests(tester):
    code = "def add(a, b):\n    return a - b\n"  # bug: subtraction
    tests = ["assert add(1, 2) == 3", "assert add(0, 0) == 0"]
    result = tester.run(code, tests)
    assert result.fail_count > 0
    assert result.pass_rate < 1.0
    assert not result.all_passed


def test_empty_code(tester):
    result = tester.run("", ["assert True"])
    assert result.error != ""


def test_empty_tests(tester):
    result = tester.run("def f(): pass", [])
    assert result.error != ""


def test_partial_pass(tester):
    code = "def f(x):\n    return x * 2\n"
    tests = ["assert f(2) == 4", "assert f(3) == 9"]  # second one fails
    result = tester.run(code, tests)
    assert result.pass_count == 1
    assert result.fail_count == 1
    assert result.pass_rate == pytest.approx(0.5)


def test_syntax_error_code(tester):
    code = "def f(x)\n    return x"  # missing colon
    result = tester.run(code, ["assert True"])
    assert result.error != "" or result.fail_count > 0
