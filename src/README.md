# `src/` — Source Package

This directory contains all production code for the HAN Separation Benchmark.

## Sub-packages

| Directory | Purpose | Key Classes / Functions |
|-----------|---------|------------------------|
| `generators/` | Deterministic data generators for all 6 task families | `BaseGenerator`, `Example`, `TreeParityGenerator`, ... |
| `models/` | Four neural architectures (2 flat + 2 hierarchical) | `FlatTransformer`, `FlatTransformerIntermediate`, `OracleHAN`, `LearnedHAN` |
| `metrics/` | Accuracy, routing, sensitivity, and summary fidelity metrics | `exact_match`, `routing_accuracy`, `perturb_distractor_bits`, ... |
| `training/` | Dataset loaders, tokeniser, training loop, evaluation | `SimpleTokenizer`, `BenchmarkDataset`, `train_epoch`, `evaluate` |
| `plots/` | Visualisation scripts for result analysis | `plot_accuracy_vs_length`, `plot_accuracy_vs_noise`, ... |

## Design Principles

1. **Determinism** — All generators are seeded; identical seeds produce identical datasets.
2. **Self-verification** — Every `Example` carries `verifier_info` for independent target re-derivation.
3. **Oracle structure** — Every `Example` carries segment boundaries for Oracle-HAN.
4. **Positive + negative** — Four positive-case tasks with provably sufficient local summaries, plus two negative controls where no local summary suffices.
5. **Unified evaluation** — All task families share the same metrics, splits, and training infrastructure.

## Theoretical Context

See `main.tex` for the full theoretical motivation.  The benchmark tests whether hierarchical processing reduces the *effective context length* (denoted `m_t` in the paper — the number of tokens that must be jointly attended to at inference step `t`) by exploiting conditional sparsifiability — the phenomenon where, after conditioning on useful intermediate summaries, the effective dependency graph collapses from dense to sparse.
