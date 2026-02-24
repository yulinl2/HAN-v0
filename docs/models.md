# HAN — Base Models Guide

📅 *Last updated: February 2026*

---

## 1. Which models to use at the current stage

HAN atoms are **frozen**: their weights are never updated. Each atom calls one LLM via API; only the *wiring* (which atom talks to which, and in what order) is learned.  

For v1, the recommended defaults are OpenAI chat models accessed through the `openai` Python SDK.

### Recommended model per atom (gpt-4o-mini tier)

| Atom | Default model | Why |
|------|--------------|-----|
| `PlannerAtom` | `gpt-4o-mini` | Short, structured chain-of-thought; low cost |
| `CoderAtom` | `gpt-4o-mini` | Generates Python with good instruction-following |
| `CriticAtom` | `gpt-4o-mini` | Patch suggestions; fast enough for inline feedback |
| `RetrieverAtom` | `gpt-4o-mini` | Retrieval/snippet selection; context window fits |
| `SpecCompressor` *(planned)* | `gpt-4o-mini` | Short compression task; cheapest tier is fine |

Switch to `gpt-4o` (full) once you need better pass@1 on harder tasks (multi-function programs, algorithms with tricky edge cases). The architecture is model-agnostic; you only change the `model=` argument.

### Anthropic / Claude (planned, `ClaudeAtom`)

The codebase has an open TODO for a `ClaudeAtom` subclass in `han/atoms/base.py` using the `anthropic` SDK. The same frozen-atom interface applies:

```python
# Planned ClaudeAtom API (not yet wired)
from anthropic import Anthropic

class ClaudeAtom(Atom):
    def _call_llm(self, user_message: str, max_tokens: int = 256) -> NodeOutput:
        client = Anthropic()
        response = client.messages.create(
            model=self.model,   # e.g. "claude-3-haiku-20240307"
            max_tokens=max_tokens,
            system=self.system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        ...
```

Recommended Claude models when ready:

| Atom | Recommended Claude model | Notes |
|------|--------------------------|-------|
| `CoderAtom` | `claude-3-5-sonnet-20241022` | Best coding performance in the 3.x family |
| `CriticAtom` | `claude-3-haiku-20240307` | Very fast, low cost; good for short critiques |
| `PlannerAtom` | `claude-3-haiku-20240307` | Sufficient for structured planning |

---

## 2. How to connect / configure models

### 2.1 Environment variables

```bash
export OPENAI_API_KEY="sk-..."          # required for OpenAI atoms
export ANTHROPIC_API_KEY="sk-ant-..."   # required when ClaudeAtom is wired
```

### 2.2 Per-atom model selection (YAML)

`configs/atoms.yaml` controls the model for each atom. Override per-experiment:

```yaml
# configs/atoms.yaml
planner_model: gpt-4o-mini
coder_model: gpt-4o-mini
critic_model: gpt-4o-mini
retriever_model: gpt-4o-mini
```

At runtime:

```python
from han.core.config import load_config
cfg = load_config("configs/atoms.yaml")
planner = PlannerAtom(model=cfg["planner_model"])
```

### 2.3 Instantiating atoms in code

```python
from han.atoms.planner  import PlannerAtom
from han.atoms.coder    import CoderAtom
from han.atoms.critic   import CriticAtom
from han.atoms.retriever import RetrieverAtom
from han.atoms.tester   import TesterTool

atoms = {
    "Planner":   PlannerAtom(model="gpt-4o-mini"),
    "Coder":     CoderAtom(model="gpt-4o-mini"),
    "Critic":    CriticAtom(model="gpt-4o-mini"),
    "Retriever": RetrieverAtom(model="gpt-4o-mini"),
    "Tester":    TesterTool(),           # subprocess-based, no LLM key needed
}
```

### 2.4 Running without an API key (mocked atoms)

All tests and the evaluation harness work with `MockAtom` — a stub that returns canned outputs without hitting any API. See `tests/conftest.py` or `tests/test_episode.py` for the pattern:

```python
class MockAtom:
    role = "Coder"
    def __call__(self, inbox, step=0):
        from han.atoms.base import AtomOutput
        return AtomOutput(from_node=self.role, summary="def f(): pass", cost_est=10)
```

---

## 3. Cost guide (gpt-4o-mini, as of early 2026)

| Atom | Typical tokens/call | Cost/call (~) |
|------|--------------------:|:-------------:|
| Planner | 400 | < $0.001 |
| Coder | 600 | < $0.001 |
| Critic | 400 | < $0.001 |
| Retriever | 300 | < $0.001 |
| **Full episode (5 steps)** | ~2 000 | ~$0.002 |
| **50-episode eval run** | ~100 000 | ~$0.10 |

Upgrade to `gpt-4o` (full) only for final benchmarking runs; it is 10–15× more expensive.

---

## 4. Atom-level prompt engineering tips

- Keep system prompts under 100 words at the current stage — longer prompts increase cost without much benefit with mini models.
- Each atom's default prompt is in its module (`han/atoms/<name>.py`) as `_DEFAULT_PROMPT`. Override it by passing `system_prompt=` to the constructor.
- Planner should output a **numbered list** so Coder can reference steps.
- Coder should emit code inside a fenced ` ```python ` block; `extract_python_code()` in `han/tools/utils.py` parses this automatically.
- Critic should emit a **unified diff** or a **numbered patch list** — not full rewrites — to keep tokens low.
