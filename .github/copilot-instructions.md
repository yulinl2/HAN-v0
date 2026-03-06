# Copilot Instructions for HAN

## Project Overview

**HAN (Hierarchical Agentic Network)** is a minimal, self-organizing multi-agent architecture built from frozen LLM atoms. Instead of fine-tuning models, HAN learns only *how* components connect, communicate, and coordinate.

## Repository Structure

```
han/
  atoms/       # Frozen LLM/tool wrappers (base, coder, critic, planner, retriever, tester)
  core/        # Shared infrastructure (config, episode, graph, messages, organism, reward, telemetry)
  evolution/   # Population-level selection (mutations, population, selection)
  policies/    # Learnable RL controllers (controller, editor, router, scheduler)
  tools/       # Utility helpers
configs/       # YAML configuration files (env.yaml, atoms.yaml)
experiments/   # Entry-point scripts for running experiments
docs/          # Documentation and diagrams
```

## Key Concepts

- **Atoms**: Frozen LLMs or tools with fixed skills (plan, code, critique, retrieve, test). Never fine-tuned.
- **Controller**: Bundles Router + Scheduler behind a single interface (`han/policies/controller.py`). Decides *who sees what* and *who acts when*.
- **HANOrganism**: Top-level agent handle (`han/core/organism.py`). Wraps atoms, graph, and controller. Exposes `run_episode(task, mode)` and `snapshot()`.
- **Motifs (Organs)**: Small reusable patterns of connected atoms (e.g., Planner → Coder → Tester).
- **Graph (Tissue)**: The communication wiring—message routing and feedback loops between atoms.
- **Policies (Physiology)**: Learnable RL controllers (Router, Scheduler, Editor) that evolve the graph.
- **Evolution**: Population-level selection that keeps the best graphs, motifs, and routing styles.

## Primary Entry Point

```python
from han import HANOrganism

organism = HANOrganism.default()                       # zero-config
result   = organism.run_episode(task, mode="train")    # one episode
print(organism.snapshot())                             # inspect learned state
```

## Development Commands

```bash
# Install the package in editable mode
make install        # pip install -e .

# Lint the codebase
make lint           # ruff han

# Run tests
make test           # pytest -q

# Run the demo experiment
make run-demo       # python experiments/run_experiment.py
```

## Technology Stack

- **Python ≥ 3.10**
- **LLM APIs**: OpenAI (`openai`), Anthropic (`anthropic`)
- **Data / Config**: `pydantic`, `pyyaml`, `numpy`
- **Code manipulation**: `astor`
- **Linting**: `ruff`
- **Testing**: `pytest`

## Coding Conventions

- All source code lives under `han/`. Do not place module code outside this package.
- Use **Pydantic** models for all structured data (messages, config, rewards).
- Atoms must be stateless and side-effect-free; all state lives in `core/`.
- Policies are the *only* components that update weights or graph structure.
- Configuration is loaded from YAML files in `configs/`; avoid hard-coding parameters.
- Follow `ruff` style rules—run `make lint` before committing.
- Write `pytest` tests for any new public function or class; place tests in a top-level `tests/` directory mirroring the `han/` layout.
- Keep commits small and focused; one logical change per commit.
