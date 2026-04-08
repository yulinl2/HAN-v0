# HAN Build Guide (Current)

**Date:** 2026-04-08
**Author:** ChatGPT (GPT-5.4 Thinking)


## Status

This document is the **current recommended engineering guide** for building the HAN benchmark repository.

It is **not** the scientific source of truth.  
It is a provisional build scaffold that should be revised after the first real experimental runs.

This file exists to answer:

> If we were to build the benchmark now, what is the most sensible implementation order and repository scaffold?

---

## What this guide is and is not

### This guide is:

- the current default engineering plan,
- a practical scaffold for coding agents,
- a way to reduce build ambiguity,
- and a translation of the benchmark program into staged implementation work.

### This guide is not:

- benchmark doctrine,
- final measurement law,
- final file layout law,
- or proof that the chosen interfaces are optimal.

If experiments show that a different scaffold is cleaner, change the scaffold.

---

## 1. Build principles

1. Start with the toy MVP.
2. Implement generators and exact verifiers before sophisticated models.
3. Implement flat and oracle-HAN baselines before learned-HAN.
4. Keep the repo bilevel and disciplined in v1.
5. Preserve positive cases and negative controls.
6. Prefer deterministic, testable components over ambitious complexity.
7. Treat budget proxies as current defaults, not already-validated truths.

---

## 2. Scientific constraint carried into engineering

The implementation must preserve the narrow benchmark claim:

> Hierarchical architectures should help on tasks that admit sufficient, verifiable, compositional summaries, and should not automatically help on tasks without such summaries.

This means:

- no deleting negative controls because they are inconvenient,
- no replacing exact summary objects with only vague embeddings,
- no restating the goal as “make HAN win.”

---

## 3. Current MVP build target

### Phase 1 MVP

Implement these three families first:

1. `tree_parity`
2. `segmented_addition`
3. `crossblock_match`

These are sufficient for the first clean story:

- exact-summary positive case,
- compact-state positive case,
- no-summary negative control.

Do not try to build everything at once.

---

## 4. Current recommended build order

### Phase 0 — Core infrastructure

Implement first:

- shared example / prediction / budget types,
- task base interface,
- verifier base interface,
- model base interface,
- registry utilities,
- deterministic seed helpers,
- JSONL / manifest I/O,
- token / budget accounting helpers.

### Phase 1 — MVP generators and verifiers

Implement next:

- `tree_parity`
- `segmented_addition`
- `crossblock_match`

Each must include:

- deterministic generation,
- exact target verification,
- oracle structure generation,
- perturbation support,
- unit tests.

### Phase 2 — Minimal flat baselines

Implement:

- flat final-answer baseline,
- flat + auxiliary/intermediate supervision baseline,
- basic training loop,
- evaluation loop,
- result dumping.

### Phase 3 — Oracle hierarchy baseline

Implement:

- oracle-HAN local summary extraction,
- summary aggregation,
- optional local verification,
- summary-fidelity metrics.

This is the most important hierarchy baseline in the first round.

### Phase 4 — Learned hierarchy baseline

Implement a disciplined bilevel learned-HAN with:

- segmenter or router,
- local encoder,
- summary bottleneck,
- aggregator,
- optional auxiliary losses.

Do **not** attempt pseudo-recursive multilevel coordination in v1.

### Phase 5 — Plotting and reporting

Implement:

- accuracy vs length,
- accuracy vs noise,
- sample efficiency,
- depth curves,
- budget frontier plots.

### Phase 6 — Second-wave task families

After the MVP is stable, add:

- `sparse_certificate`
- `tree_formula`
- `global_hash`

Then later expand toward realistic families.

---

## 5. Current recommended repository skeleton

A reasonable current scaffold is:

```text
han-separation-bench/
  README.md
  docs/
    benchmark/
  requirements.txt
  pyproject.toml
  configs/
    tasks/
    training/
  data/
    raw/
    processed/
  results/
  scripts/
    generate_dataset.py
    train_model.py
    evaluate_model.py
    run_experiment.py
    run_mvp.sh
  src/
    han_bench/
      __init__.py
      types.py
      registry.py
      seed.py
      io_utils.py
      budget.py
      task_base.py
      verifier_base.py
      model_base.py
      tasks/
      verifiers/
      models/
      metrics/
      training/
      evaluation/
      plots/
  tests/
```

This is a recommendation, not a law.

---

## 6. Current module expectations

### 6.1 Core types

Have shared dataclasses or equivalents for:

- `Example`
- `DatasetBundle`
- `Prediction`
- `BudgetTrace`

### 6.2 Base interfaces

Have shared interfaces or abstract bases for:

- `TaskFamily`
- `LocalVerifier`
- `BenchmarkModel`

### 6.3 Registry layer

Keep task, verifier, and model registration centralized enough that CLI and experiment scripts can dispatch cleanly.

### 6.4 Task modules

Every task module should own:

- config parsing,
- generation,
- verification,
- rendering,
- perturbation,
- and summary schema declaration.

### 6.5 Model modules

At minimum, support:

- flat final-answer model,
- flat auxiliary model,
- oracle-HAN model,
- learned-HAN model.

### 6.6 Evaluation modules

Centralize:

- metrics computation,
- perturbation evaluation,
- prediction dumping,
- and budget trace summarization.

---

## 7. Current recommended task-level contracts

For each task family, the implementation should support:

- generation of all required splits,
- exact or near-exact verification,
- machine-readable raw structured input,
- oracle structure when meaningful,
- intermediate targets when meaningful,
- task-local perturbations,
- and a consistent evaluation hook.

The exact function signatures may evolve, but those responsibilities should not.

---

## 8. Current recommended CLI flow

### 8.1 Dataset generation

Recommended CLI:

```bash
python scripts/generate_dataset.py --task tree_parity --config configs/tasks/tree_parity.yaml --output data/processed/tree_parity/
```

### 8.2 Training

Recommended CLI:

```bash
python scripts/train_model.py --task tree_parity --model flat --task-config configs/tasks/tree_parity.yaml --train-config configs/training/flat.yaml --data-dir data/processed/tree_parity/ --output-dir results/tree_parity/flat/
```

### 8.3 Evaluation

Recommended CLI:

```bash
python scripts/evaluate_model.py --task tree_parity --model flat --checkpoint results/tree_parity/flat/best.pt --data-dir data/processed/tree_parity/ --output-dir results/tree_parity/flat_eval/
```

### 8.4 Chained run

Recommended convenience wrapper:

```bash
python scripts/run_experiment.py --task tree_parity --model flat
```

### 8.5 MVP batch run

Recommended shell wrapper:

```bash
bash scripts/run_mvp.sh
```

These CLI shapes are defaults, not sacred interfaces.

---

## 9. Current recommended training/evaluation priorities

### Before sophisticated hierarchy work

Ensure first that:

1. dataset generation is deterministic,
2. every example verifies against its own target,
3. task splits are valid,
4. oracle structures serialize cleanly,
5. verifiers reject corrupted summaries,
6. flat baseline can overfit a tiny toy set,
7. oracle-HAN can overfit a tiny toy set,
8. evaluation scripts produce valid metrics JSON,
9. plotting scripts run on dummy results.

If these fail, stop and fix them before expanding scope.

---

## 10. Budget tracking guidance

The benchmark should report more than final accuracy.

Useful current default budget objects include:

- billed token cost,
- raw token read volume,
- unique source coverage,
- read duplication ratio,
- peak active-state burden,
- integrated active-state burden,
- quadratic active-state proxy,
- coordination overhead,
- wall-clock latency.

These are current recommended proxies.  
They are not already empirically validated as the final best proxy set.

---

## 11. What not to lock in too early

Before real experiments, do **not** over-authoritize:

- exact file names,
- exact module names,
- exact class signatures,
- exact threshold menus,
- exact budget proxy formulas,
- or one fixed repo skeleton.

Keep the current scaffold strong enough to build, but weak enough to revise.

---

## 12. Do-not-do list

Do not:

- generalize the claim into “hierarchy is better,”
- skip negative controls,
- start with full pseudo-recursive multilevel HAN,
- replace exact summary objects with only fuzzy embeddings,
- optimize learned-HAN before oracle-HAN is correct,
- collapse theory, benchmark, and implementation into one vague README.

These are explicit project constraints.

---

## 13. Suggested companion docs

This build guide should be read together with:

1. `00_HAN_Benchmark_Thesis.md`
2. `01_HAN_Benchmark_Program.md`
3. `02_HAN_Generator_Contract.md`

Supporting theory notes can live separately.

---

## 14. One-paragraph summary

> The current recommended way to build the HAN benchmark is to start from a deterministic bilevel toy MVP, implement exact generators and verifiers first, then flat and oracle baselines, and only then add learned hierarchy and broader reporting. The scaffold in this document is meant to accelerate implementation without turning early engineering choices into scientific doctrine.
