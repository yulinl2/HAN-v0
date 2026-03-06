# HAN — Dev Strategy Guide

📅 *Last updated: February 2026*

A living document of the patterns and anti-patterns discovered building HAN v1.
Especially useful for newcomers to LLM-driven system development and for anyone
prone to losing thread mid-sprint.

---

## 1. Core DOs

### 1.1 Test everything without an API key

**Do** write every test against `MockAtom` (a stub returning fixed `AtomOutput`).  
Real API calls in tests are slow, flaky, and cost money. Reserve live-model runs for
end-to-end smoke tests only.

```python
class MockAtom:
    role = "Coder"
    def __call__(self, inbox, step=0):
        from han.atoms.base import AtomOutput
        return AtomOutput(from_node=self.role, summary="def f(x): return x", cost_est=10)
```

### 1.2 Keep atoms stateless

Atoms must not accumulate history between calls. All state lives in `Episode.inbox`
(short-term) or `core/` data structures (long-term). If you catch yourself adding
instance variables to an atom mid-sprint, stop — move the state out.

### 1.3 Separate concerns with types

- `NodeOutput` = raw LLM bytes + token counts (private to the atom)
- `AtomOutput` = structured routing payload (shared across the system)
- `Message` = the envelope passed through inboxes (immutable after creation)

Never pass a `NodeOutput` outside an atom, and never add mutable fields to `Message`.

### 1.4 Log first, optimise later

Every step logs a record via `Telemetry`. Never remove telemetry to speed things up.
Optimise prompts and routing *after* looking at the logs — otherwise you are flying blind.

### 1.5 Commit one logical change at a time

The repo history is the architecture diary. A commit like "fix router + refactor episode +
update three atom prompts" makes bisecting a regression nearly impossible.

### 1.6 Use `make lint && make test` before every push

```bash
make lint   # ruff han
make test   # pytest -q
```

Both run in under 5 seconds. If they're failing, nothing else you add is trustworthy.

### 1.7 Use YAML for all tunable numbers

`alpha`, `max_steps`, model names, reward weights — nothing should be a Python literal.
Put it in `configs/env.yaml` or `configs/policies.yaml`. This lets you run ablations
without touching code.

---

## 2. Core DON'Ts

### 2.1 Don't fine-tune atoms

The central hypothesis of HAN is that routing alone is enough. Fine-tuning an atom to
improve pass@1 conflates two signals and makes ablations uninterpretable. If an atom
is underperforming, improve its *system prompt* first, then try a stronger base model.

### 2.2 Don't add global mutable state

No module-level dicts, no class-level caches that persist across episodes. Use the
`Telemetry` context manager and `Episode` instance to contain all side effects.  
Shared mutable state is the fastest way to introduce subtle cross-episode contamination.

### 2.3 Don't hardcode model names

Bad:
```python
planner = PlannerAtom(model="gpt-4o-mini")  # inside episode.py
```
Good: read from config, inject through constructor.

### 2.4 Don't write long end-to-end tests

Tests that spin up a full `Episode` with real atoms and a real task take tens of seconds,
break on API changes, and tell you nothing specific when they fail.  
Write unit tests for each component; test the integration with a mock.

### 2.5 Don't add dependencies without checking for vulnerabilities

Before `pip install <new-package>`, run the advisory-DB check tool available in this
environment. Pin the version in `pyproject.toml`.

### 2.6 Don't let the inbox grow unbounded

If an atom has no successor, messages will pile up in its inbox forever.  
The episode loop clears an inbox when the atom runs (`inbox.pop(next_node, [])`).
If you add new nodes, make sure the graph has edges that drain them or the scheduler
will keep selecting them.

---

## 3. Reusable workflows

### 3.1 Adding a new atom

1. Create `han/atoms/<name>.py` with a class extending `Atom`.
2. Set `role`, `default_intent`, `default_max_tokens` as class attributes.
3. Implement `run(inbox, controls) -> NodeOutput`.
4. Add a system prompt constant `_DEFAULT_PROMPT` in the module.
5. Register it in `experiments/run_experiment.py` and `experiments/eval.py` atom dictionaries.
6. Add it to `configs/atoms.yaml` with its default model.
7. Write tests in `tests/test_<name>.py` using `MockAtom` stubs for its inbox.

### 3.2 Running a controlled ablation

```bash
# Baseline without the new atom
python experiments/eval.py --episodes 20 --baselines single fixed

# With the new atom wired in
python experiments/eval.py --episodes 20 --baselines han

# Review results
python experiments/plot_traces.py logs/eval_summary_<run_id>.json
```

Save the summary JSON with a descriptive name (`mv logs/eval_summary_X.json logs/ablation_no_retriever.json`)
before the next run overwrites it.

### 3.3 Debugging a bad episode

```bash
# Run a single episode and dump traces
python experiments/run_experiment.py --episodes 1 --config configs/env.yaml

# Inspect the trace
python experiments/plot_traces.py logs/<episode_id>.ndjson
```

Look for:
- Steps where `cost_est` spikes (prompt too long?)
- Steps where `pass_rate` doesn't improve after Coder runs (wrong code extracted?)
- Steps where Critic runs but Coder's next output is worse (feedback not being used?)

### 3.4 Updating reward weights

Edit `configs/env.yaml` → `reward:` section. Then run:

```bash
python experiments/eval.py --episodes 10 --baselines han
python experiments/plot_traces.py logs/eval_summary_<run_id>.json
```

Compare `mean_reward`, `mean_tokens`, `mean_steps` to the previous run.

### 3.5 Validating a graph topology change

```python
from han.core.graph import AtomGraph
g = AtomGraph([("Planner", "Coder"), ("Coder", "Critic"), ("Critic", "Coder")])
print(g.successors("Coder"))     # ['Critic']
print(g.predecessors("Coder"))   # ['Planner', 'Critic']
```

Run `make test` — `tests/test_graph.py` will catch broken invariants.

---

## 4. LLM dev pitfalls (newbie & ADHD edition)

### 4.1 The "one more feature" trap

LLM APIs make it *very* easy to add a new atom or a new routing strategy in an hour.
The result is a system that is complex, partially tested, and impossible to interpret.

**Rule**: complete one milestone (prove the router beats single-agent) before touching the next.
Use `docs/progress.md` milestones as guardrails.

### 4.2 Evaluating on the training distribution

If you tune prompts by watching a single episode, you are overfitting to that episode.
Always evaluate on a held-out task set. The `--tasks-dir` flag in `eval.py` lets you
separate train and test task directories.

### 4.3 Non-determinism surprises

LLM outputs are stochastic. Two runs of the same episode will give different code.
Never conclude that "the router improved" from a single episode — run ≥ 20 episodes
and compare distributions (pass@1, std_pass_rate).

### 4.4 Token counting confusion

`cost_est` in `AtomOutput` is *total tokens* (prompt + completion). Do not compare
raw token counts across different models — `gpt-4o-mini` and `gpt-4o` count tokens
differently. Normalize by price or use a model-agnostic step count instead.

### 4.5 Silent routing failures

If the router returns an empty list (no successor matches), the episode silently stalls:
no node gets a message, the scheduler finds nothing to run, and the loop exits with
`pass_rate = 0.0`. This looks like a failed episode, not a routing bug.

**Symptom**: `steps = 1`, `tokens_used = <small number>`, `pass_rate = 0.0`.  
**Fix**: add assertions in `Episode.run()` or check `plot_traces` for episodes with very few steps.

### 4.6 Circular inbox deadlock

A `Coder → Critic → Coder` cycle is intentional. But if both nodes have messages in
their inboxes simultaneously, the scheduler must break the tie deterministically.
The current role-priority list (Coder before Critic) handles this. If you reorder
priorities or add new roles, re-check that the priority list in `scheduler.py` is
consistent with the intended flow.

### 4.7 "Works on my machine" prompt sensitivity

System prompts that work well on `gpt-4o` can fail on `gpt-4o-mini` (shorter attention,
weaker instruction-following). Test every prompt change on both model tiers before
committing.

### 4.8 Scope creep via "just a small refactor"

Refactors that touch `Episode`, `RouterPolicy`, and atoms simultaneously are the
highest-risk commits. If you need to refactor, do it in a separate branch, and run
the full test suite before merging. Never refactor and add features in the same commit.

---

## 5. Useful mental models

- **HAN is a compiler, not a chat assistant.** Each episode is a compilation pipeline
  that transforms a spec into passing code. Think in terms of pipeline stages, not
  conversational turns.

- **Reward is the only truth.** If a change doesn't improve `mean_reward` or `pass@1`
  in a controlled eval, it didn't help — regardless of how elegant it looks.

- **Frozen atoms are a feature, not a limitation.** They make the system interpretable:
  if pass@1 improves, it is because routing improved, not because a model silently
  changed.

- **The graph is the hypothesis.** Each edge is a claim that "atom A's output is useful
  input for atom B". Prune edges that don't support that claim; add edges that do.
