from han.atoms.base import Atom, NodeOutput

_DEFAULT_PROMPT = (
    "You are a Python coder. Implement exactly what the dev brief states. "
    "Output only a valid Python function or module. If patching, output a unified diff only."
)


class CoderAtom(Atom):
    role = "Coder"
    default_intent = "code"
    default_max_tokens = 256

    def __init__(self, model: str = "gpt-4o-mini", system_prompt: str = _DEFAULT_PROMPT):
        super().__init__(model=model, system_prompt=system_prompt)

    def run(self, inbox: list, controls: dict) -> NodeOutput:
        max_tokens = controls.get("max_tokens", self.default_max_tokens)
        combined = "\n".join(m.summary for m in inbox if m.summary)
        return self._call_llm(combined or "No input provided.", max_tokens=max_tokens)
