# HAN v1 — Progress & Remaining TO-DOs
📅 *Last updated: February 2026*

This document tracks what has been built in the first implementation sprint,
what still needs work, and the suggested order for the next steps.

---

## ✅ Done (v1 foundation)

### Core engine (`han/core/`)
- [x] **`messages.py`** — `Message` dataclass with routing metadata: `intent`, `certainty`, `novelty_est`, `cost_est`, `evidence`, parent-message tracing
- [x] **`config.py`** — YAML loader → typed `BudgetConfig` / `RewardConfig` / `HANConfig`
- [x] **`graph.py`** — `AtomGraph`: add/remove edges, successors/predecessors, default candidate edges
- [x] **`reward.py`** — `compute_reward(pass_rate, tokens_used, redundancy, config)`
- [x] **`telemetry.py`** — per-step NDJSON logger, context manager, timestamped records
- [x] **`episode.py`** — full loop: bootstrap → scheduler → atom → router → tester → reward; inline Critic feedback on test failure; early-stop on 100% pass rate

### Frozen atoms (`han/atoms/`)
- [x] **`base.py`** — `Atom` base with lazy OpenAI call; `NodeOutput` (raw LLM) / `AtomOutput` (routing-ready) separation
- [x] **`planner.py`** — `PlannerAtom`: spec → dev brief (3-5 steps + edge cases)
- [x] **`coder.py`** — `CoderAtom`: brief → Python function / unified diff
- [x] **`critic.py`** — `CriticAtom`: failing tests → minimal patch suggestion
- [x] **`retriever.py`** — `RetrieverAtom`: brief → relevant snippets (optional local corpus)
- [x] **`tester.py`** — `TesterTool`: subprocess-sandboxed assertion runner → `TestResult` (pass/fail traces)

### Learnable policies (`han/policies/`)
- [x] **`router.py`** — LinUCB contextual bandit over candidate edges
- [x] **`scheduler.py`** — role-priority heuristic scheduler with budget-aware early-stop
- [x] **`editor.py`** — slow-timescale structural editor (add/remove/noop mutations, triggered every N episodes)

### Tools (`han/tools/`)
- [x] **`embedder.py`** — bag-of-words cosine similarity for novelty/redundancy scoring
- [x] **`linter.py`** — `ast.parse` syntax check + optional ruff style warnings → `LintResult`
- [x] **`utils.py`** — `extract_python_code()` (markdown block extraction), `prompt_hash()` (cache key)

### Evolution (`han/evolution/`)
- [x] **`mutations.py`** — `clone_branch`, `prune_node`, `fuse_nodes`
- [x] **`selection.py`** — `select_top_k`, `tournament_select`
- [x] **`population.py`** — `Population.evolve()`: top-k survival + random edge mutation

### Infrastructure
- [x] `configs/env.yaml`, `configs/atoms.yaml`, `configs/policies.yaml`, `configs/tasks.yaml`
- [x] `tasks/examples/` — YAML task files with assertion-based unit tests
- [x] `experiments/run_experiment.py` — wired demo runner (requires `OPENAI_API_KEY`)
- [x] **`experiments/eval.py`** — evaluation harness with 4 baselines (single, fixed, random, han)
- [x] **`experiments/plot_traces.py`** — NDJSON trajectory + eval-summary viewer (`make show-logs`)
- [x] **82 unit tests** across all modules, all passing

---

## 🔧 TO-DO (next steps, roughly ordered by priority)

### Milestone 1 — Prove the bandit router beats a single agent
*Goal: `han` baseline outperforms `single` on pass@1 at equal token budget.*

- [ ] **Run multi-episode eval** (`experiments/eval.py --episodes 50`) and save results
- [ ] **Prompt tuning**: tighten system prompts per atom so atoms stay on-task with gpt-4o-mini
- [ ] **`SpecCompressor` atom**: add a spec-compression pre-processing step; currently Planner receives raw spec — compression reduces noise and token cost
- [ ] **Cache layer** (`han/tools/cache.py`): `(prompt_hash → completion)` memo so counterfactual replays are cheap
- [ ] **Replay buffer** (`han/core/replay.py`): store `(state, action, reward, alt_actions)` for REINFORCE updates to the router

### Milestone 2 — Scheduler learns early-stop
*Goal: fewer steps per episode without hurting pass@k.*

- [ ] **Upgrade scheduler to small MLP** (2 layers × 64 units): takes state features → (next_node logits, stop_logit); train with REINFORCE
- [ ] **State encoder** (`han/core/state_encoder.py`): encode graph stats + telemetry + task progress into ≤ 256-dim vector (see design doc §2.4)
- [ ] **Policy update loop**: `router.update()` + `scheduler.update()` called after each episode with per-step advantages
- [ ] **Ping-pong guard**: block `A→B→A→B` repeats in `Episode.run()`

### Milestone 3 — Redundancy penalty drives specialisation
*Goal: emergent division of labour — Retriever used only when helpful; Critic patches shrink.*

- [ ] **Sentence embedding** (`han/tools/embedder.py`): swap bag-of-words for a real sentence encoder (e.g., `sentence-transformers`) for reliable redundancy scoring
- [ ] **Wire redundancy into reward**: compute `mean_pairwise_similarity` over parallel branch outputs and pass it to `compute_reward()`
- [ ] **Telemetry enrichment**: log `novelty_est`, `redundancy`, `entropy` per step for post-hoc analysis
- [x] **Visualisation script** (`experiments/plot_traces.py`): step-by-step trajectory viewer + eval summary table from NDJSON logs (`make show-logs`)

### Milestone 4 — Structural evolution
*Goal: smaller, better graphs via motif library.*

- [ ] **Editor integration**: call `EditorPolicy.step()` + `apply_mutation()` inside `Population.evolve()` every N episodes
- [ ] **Motif library**: record and name recurring subgraphs; allow Editor to replicate them
- [ ] **Population-level eval**: `Population.evolve()` selects top-k graphs by validation reward; add this to `experiments/eval.py`
- [ ] **Cross-task transfer test**: train on `add_two` tasks, evaluate motifs on `reverse_string` without retraining atoms

### Evergreen tasks
- [ ] **More task examples** (`tasks/examples/`): at least 10 varied Python synthesis tasks (sorting, string ops, math, data structures)
- [ ] **Task generator** (`tasks/generators/`): script to produce noisy specs and synthetic tests programmatically
- [ ] **Anthropic/Claude backend**: add `ClaudeAtom` subclass in `atoms/base.py` using `anthropic` SDK
- [ ] **GitHub Actions CI**: run `make lint && make test` on every push
- [ ] **Demo notebook** (`experiments/demo-minimal.ipynb`): end-to-end walkthrough with pre-recorded LLM responses (no key needed)
- [ ] **Architecture diagram** (`docs/han_layers.svg`): update SVG to reflect current module layout

---

## 📊 Evaluation Harness — Quick Reference

```bash
# Run all 4 baselines for 5 episodes each (mocked atoms work without API key)
python experiments/eval.py --episodes 5

# Run with real LLMs (requires OPENAI_API_KEY)
python experiments/eval.py --episodes 20 --baselines fixed han

# Specify a custom task directory
python experiments/eval.py --tasks-dir tasks/examples --episodes 10
```

**Baselines:**

| Baseline | Router | What it tests |
|----------|--------|---------------|
| `single` | `SingleAgentRouter` | Planner → Coder only; no feedback loop |
| `fixed`  | `FixedRouter` | All active graph edges, no learning |
| `random` | `RandomRouter` | Random successor selection; sanity floor |
| `han`    | `RouterPolicy` (LinUCB) | Learned edge selection; the main system |

**Metrics reported:**

| Metric | Meaning |
|--------|---------|
| `pass@1` | Fraction of episodes where all tests pass |
| `mean_pass` | Mean fraction of tests passing per episode |
| `mean_tokens` | Average tokens consumed per episode |
| `mean_steps` | Average scheduler steps per episode |
| `mean_reward` | Average composite reward per episode |

Results are saved to `logs/eval_summary_<run_id>.json` after each run.

---

## 🧪 Unit Tests — Current Coverage

| Module | Test file | Tests |
|--------|-----------|-------|
| `han/core/messages` | `tests/test_messages.py` | 4 |
| `han/core/config` | `tests/test_config.py` | 4 |
| `han/core/graph` | `tests/test_graph.py` | 8 |
| `han/core/reward` | `tests/test_reward.py` | 4 |
| `han/atoms/tester` | `tests/test_tester.py` | 6 |
| `han/tools/embedder` | `tests/test_embedder.py` | 6 |
| `han/tools/linter` | `tests/test_linter.py` | 3 |
| `han/tools/utils` | `tests/test_utils.py` | 6 |
| `han/policies/router` | `tests/test_router.py` | 5 |
| `han/policies/scheduler` | `tests/test_scheduler.py` | 4 |
| `han/core/episode` | `tests/test_episode.py` | 4 |
| `experiments/eval` | `tests/test_eval.py` | 15 |
| `experiments/plot_traces` | `tests/test_plot_traces.py` | 13 |
| **Total** | | **82** |

Run all tests: `make test` or `pytest -q`.
