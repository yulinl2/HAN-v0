from __future__ import annotations
import uuid
from dataclasses import dataclass, field
from typing import List, Optional

INTENTS = ["bootstrap", "plan", "code", "critique", "retrieve", "patch", "summarize"]


@dataclass
class Message:
    from_node: str
    to_node: str
    intent: str
    summary: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    certainty: float = 1.0
    novelty_est: float = 1.0
    cost_est: int = 0
    evidence: List[str] = field(default_factory=list)
    diff_hint: Optional[str] = None
    episode_id: str = ""
    step: int = 0
    parents: List[str] = field(default_factory=list)


def make_message(
    from_node: str,
    to_node: str,
    intent: str,
    summary: str,
    **kwargs,
) -> Message:
    return Message(
        from_node=from_node,
        to_node=to_node,
        intent=intent,
        summary=summary,
        **kwargs,
    )
