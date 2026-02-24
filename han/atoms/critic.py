from han.atoms.base import Atom, NodeOutput

_DEFAULT_PROMPT = (
    "You are a code critic. Read the failing tests/traces. "
    "Propose the smallest diff to fix the code. Keep style consistent."
)


class CriticAtom(Atom):
    role = "Critic"
    default_intent = "critique"
    default_max_tokens = 128

    def __init__(self, model: str = "gpt-4o-mini", system_prompt: str = _DEFAULT_PROMPT):
        super().__init__(model=model, system_prompt=system_prompt)

    def run(self, inbox: list, controls: dict) -> NodeOutput:
        max_tokens = controls.get("max_tokens", self.default_max_tokens)
        combined = "\n".join(m.summary for m in inbox if m.summary)
        return self._call_llm(combined or "No input provided.", max_tokens=max_tokens)
