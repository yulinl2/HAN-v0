"""LLM Backend Abstraction.

Provides a unified interface for calling frozen LLMs across different
providers (OpenAI, Anthropic, local models). Each backend is stateless
and frozen — no fine-tuning, just inference.
"""
from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMResponse:
    """Standardised response from any LLM backend."""
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_ms: float = 0.0
    model: str = ""
    raw: Any = None  # provider-specific payload


class LLMBackend(ABC):
    """Abstract base for frozen LLM inference."""

    @abstractmethod
    def generate(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...


class OpenAIBackend(LLMBackend):
    """OpenAI-compatible backend (works with gpt-4o-mini, gpt-3.5-turbo, etc.)."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None):
        import openai
        self._model = model
        self._client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    @property
    def name(self) -> str:
        return f"openai/{self._model}"

    def generate(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        t0 = time.time()
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        usage = resp.usage
        return LLMResponse(
            text=choice.message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            wall_ms=(time.time() - t0) * 1000,
            model=self._model,
            raw=resp,
        )


class AnthropicBackend(LLMBackend):
    """Anthropic backend (claude-haiku, claude-sonnet, etc.)."""

    def __init__(self, model: str = "claude-haiku-4-5-20251001", api_key: str | None = None):
        import anthropic
        self._model = model
        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    @property
    def name(self) -> str:
        return f"anthropic/{self._model}"

    def generate(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        t0 = time.time()
        messages = [{"role": "user", "content": user}]

        resp = self._client.messages.create(
            model=self._model,
            system=system,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = resp.content[0].text if resp.content else ""
        return LLMResponse(
            text=text,
            prompt_tokens=resp.usage.input_tokens,
            completion_tokens=resp.usage.output_tokens,
            wall_ms=(time.time() - t0) * 1000,
            model=self._model,
            raw=resp,
        )


class MockBackend(LLMBackend):
    """Deterministic mock backend for testing and offline demos.

    Uses rule-based responses that simulate realistic atom behaviour
    without any API calls. Useful for testing the full pipeline.
    """

    def __init__(self, latency_ms: float = 50.0):
        self._latency = latency_ms
        self._call_count = 0

    @property
    def name(self) -> str:
        return "mock/deterministic"

    def generate(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        self._call_count += 1
        time.sleep(self._latency / 1000)

        # Route to different mock responses based on system prompt keywords
        text = self._mock_response(system, user, json_mode)

        tokens = len(text.split())
        return LLMResponse(
            text=text,
            prompt_tokens=len(user.split()) + len(system.split()),
            completion_tokens=tokens,
            wall_ms=self._latency,
            model="mock",
        )

    def _mock_response(self, system: str, user: str, json_mode: bool) -> str:
        system_lower = system.lower()

        if "orchestrator" in system_lower or json_mode:
            return self._mock_orchestrator(user)
        elif "planner" in system_lower:
            return self._mock_planner(user)
        elif "coder" in system_lower or "code" in system_lower:
            return self._mock_coder(user)
        elif "critic" in system_lower:
            return self._mock_critic(user)
        elif "retriever" in system_lower:
            return self._mock_retriever(user)
        else:
            return "I understand the request. Let me help with that."

    def _mock_orchestrator(self, user: str) -> str:
        user_lower = user.lower()
        # Simulate routing decisions based on trajectory state
        if "step 0" in user_lower or "no steps" in user_lower or "begin" in user_lower:
            return json.dumps({
                "reasoning": "Starting fresh — need a plan before coding.",
                "action": "route",
                "target_atom": "planner",
                "message_to_atom": "Please analyze this task and create a plan.",
                "confidence": 0.9,
            })
        elif "all tests pass" in user_lower or "pass_rate: 1.0" in user_lower:
            return json.dumps({
                "reasoning": "All tests pass. Task complete.",
                "action": "stop",
                "target_atom": "none",
                "message_to_atom": "",
                "confidence": 0.95,
            })
        elif "fail" in user_lower and "critic" not in user_lower:
            return json.dumps({
                "reasoning": "Tests failing — need critic to analyze errors.",
                "action": "route",
                "target_atom": "critic",
                "message_to_atom": "Analyze the failing tests and suggest fixes.",
                "confidence": 0.85,
            })
        elif "critic" in user_lower or "plan" in user_lower:
            return json.dumps({
                "reasoning": "Have analysis/plan — route to coder for implementation.",
                "action": "route",
                "target_atom": "coder",
                "message_to_atom": "Implement the solution based on the plan and feedback.",
                "confidence": 0.85,
            })
        else:
            return json.dumps({
                "reasoning": "Need to advance — send to coder.",
                "action": "route",
                "target_atom": "coder",
                "message_to_atom": "Write or fix the code based on current context.",
                "confidence": 0.7,
            })

    def _mock_planner(self, user: str) -> str:
        return (
            "## Plan\n"
            "1. Parse the input according to the specification\n"
            "2. Implement the core transformation logic\n"
            "3. Handle edge cases (empty input, invalid data)\n"
            "4. Return the result in the expected format\n"
            "5. Ensure all test assertions pass"
        )

    def _mock_coder(self, user: str) -> str:
        # Extract function signature hints from the user prompt
        if "add_two" in user.lower() or "add" in user.lower():
            return "```python\ndef add_two(a, b):\n    return a + b\n```"
        elif "reverse" in user.lower():
            return '```python\ndef reverse_string(s):\n    return s[::-1]\n```'
        else:
            return "```python\ndef solution(data):\n    # Process input\n    result = data\n    return result\n```"

    def _mock_critic(self, user: str) -> str:
        return (
            "## Analysis\n"
            "The current implementation has issues:\n"
            "1. Edge cases not handled (empty input)\n"
            "2. Type checking needed for robustness\n"
            "## Suggested Fix\n"
            "Add input validation and handle edge cases."
        )

    def _mock_retriever(self, user: str) -> str:
        return (
            "## Relevant Patterns\n"
            "- Use `isinstance()` for type checking\n"
            "- Handle `None` and empty inputs gracefully\n"
            "- Python stdlib: `itertools`, `collections` for common patterns"
        )
