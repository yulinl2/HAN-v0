from __future__ import annotations
import hashlib
import re


def extract_python_code(text: str) -> str:
    """Extract Python code from a text that may contain markdown code blocks."""
    # Try ```python ... ``` block (any whitespace after opening fence is allowed)
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Try ``` ... ``` block
    match = re.search(r"```(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def prompt_hash(role: str, system: str, user: str, schema: str = "", temperature: float = 0.0) -> str:
    """Fingerprint for caching LM responses."""
    raw = f"{role}|{system}|{user}|{schema}|{temperature}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]
