from __future__ import annotations
from han.atoms.base import Atom, NodeOutput

_DEFAULT_PROMPT = (
    "You are a retriever. Given a dev brief, fetch up to 2 relevant Python snippets "
    "(names + 1-2 lines each) from your knowledge. Be concise."
)

class RetrieverAtom(Atom):
    role = "Retriever"

    def __init__(self, model: str = "gpt-4o-mini", system_prompt: str = _DEFAULT_PROMPT, corpus: list = None):
        super().__init__(model=model, system_prompt=system_prompt)
        self.corpus: list = corpus or []

    def run(self, inbox: list, controls: dict) -> NodeOutput:
        max_tokens = controls.get("max_tokens", 128)
        combined = "\n".join(m.summary for m in inbox if m.summary)
        # If we have a local corpus, prepend it
        if self.corpus:
            corpus_text = "\n".join(self.corpus[:10])
            prompt = f"Corpus:\n{corpus_text}\n\nQuery: {combined}"
        else:
            prompt = combined or "No input provided."
        return self._call_llm(prompt, max_tokens=max_tokens)
