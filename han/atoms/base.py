from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class NodeOutput:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_ms: float = 0.0
    cache_hit: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Atom:
    """Base class for all frozen LLM atoms."""

    role: str = "base"

    def __init__(self, model: str, system_prompt: str, **kwargs):
        self.model = model
        self.system_prompt = system_prompt
        self.kwargs = kwargs

    def _call_llm(self, user_message: str, max_tokens: int = 256) -> NodeOutput:
        """Call OpenAI API. Override for mocking in tests."""
        import openai, time
        client = openai.OpenAI()
        t0 = time.time()
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_message},
            ],
            max_tokens=max_tokens,
        )
        wall_ms = (time.time() - t0) * 1000
        choice = response.choices[0]
        return NodeOutput(
            text=choice.message.content or "",
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            wall_ms=wall_ms,
        )

    def run(self, inbox: list, controls: dict) -> NodeOutput:
        """
        inbox: List[Message]
        controls: dict with keys like max_tokens, temperature, schema_hint
        Returns NodeOutput
        """
        raise NotImplementedError
