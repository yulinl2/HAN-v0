from __future__ import annotations
import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class NodeOutput:
    """LLM call result with telemetry."""
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_ms: float = 0.0
    cache_hit: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class AtomOutput:
    """
    Structured output from an atom, suitable for message routing.
    Returned by Atom.__call__().
    """
    from_node: str
    summary: str
    intent: str = "summarize"
    certainty: float = 1.0
    novelty_est: float = 1.0
    cost_est: int = 0
    evidence: List[str] = field(default_factory=list)
    diff_hint: Optional[str] = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    wall_ms: float = 0.0


class Atom:
    """Base class for all frozen LLM atoms."""

    role: str = "base"
    default_intent: str = "summarize"
    default_max_tokens: int = 256

    def __init__(self, model: str, system_prompt: str, **kwargs):
        self.model = model
        self.system_prompt = system_prompt
        self.kwargs = kwargs
        # Lazily initialized OpenAI client, reused across LLM calls
        self._client = None

    def _call_llm(self, user_message: str, max_tokens: int = 256) -> NodeOutput:
        """Call OpenAI API. Import openai lazily so the module can be imported without the key.

        Raises RuntimeError wrapping the original OpenAI exception on API errors
        (rate limits, authentication failures, network errors, etc.) so callers
        can catch a single exception type without depending on the openai package.
        """
        import openai
        if self._client is None:
            self._client = openai.OpenAI()
        client = self._client
        t0 = time.time()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=max_tokens,
            )
        except openai.OpenAIError as exc:
            raise RuntimeError(f"OpenAI API error ({self.role}): {exc}") from exc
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
        Returns NodeOutput (raw LLM result).
        Override this in subclasses.
        """
        raise NotImplementedError

    def __call__(self, inbox: list, step: int = 0) -> AtomOutput:
        """
        Callable interface used by Episode.run().
        Calls self.run() and wraps the result into AtomOutput.
        """
        controls = {"max_tokens": self.default_max_tokens, "step": step}
        raw: NodeOutput = self.run(inbox, controls)
        return AtomOutput(
            from_node=self.role,
            summary=raw.text,
            intent=self.default_intent,
            cost_est=raw.total_tokens,
            wall_ms=raw.wall_ms,
        )
