"""Tests for han.tools.utils."""
import pytest
from han.tools.utils import extract_python_code, prompt_hash


def test_extract_from_markdown_python_block():
    text = "Here's the code:\n```python\ndef f():\n    return 1\n```\n"
    result = extract_python_code(text)
    assert "def f():" in result
    assert "```" not in result


def test_extract_from_plain_code_block():
    text = "```\ndef g():\n    pass\n```"
    result = extract_python_code(text)
    assert "def g():" in result
    assert "```" not in result


def test_extract_no_block():
    text = "def h():\n    return 2"
    result = extract_python_code(text)
    assert "def h():" in result


def test_prompt_hash_deterministic():
    h1 = prompt_hash("role", "sys", "user")
    h2 = prompt_hash("role", "sys", "user")
    assert h1 == h2


def test_prompt_hash_different_inputs():
    h1 = prompt_hash("role", "sys", "user1")
    h2 = prompt_hash("role", "sys", "user2")
    assert h1 != h2


def test_prompt_hash_length():
    h = prompt_hash("role", "sys", "user")
    assert len(h) == 16
