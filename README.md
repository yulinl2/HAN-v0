# HAN Separation Benchmark

**When Hierarchical Architectures Help — and When They Should Not**

## Purpose

This benchmark tests a specific claim:

> Hierarchical architectures are not universally better than flat models.
> They should outperform flat models specifically on tasks where the target
> computation admits a **sufficient, verifiable, compositional summary**.

The benchmark includes both **positive cases** (where compositional summaries
exist) and **negative controls** (where local summaries are insufficient).

## Task Families

| # | Family | Type | Summary Type |
|---|--------|------|-------------|
| 1 | Tree-of-Parities with Distractors | Positive | Block parity bit |
| 2 | Segmented Addition / Carry Propagation | Positive | Partial sum + carry |
| 3 | Tree Formula / Circuit Value | Positive | Subtree value |
| 4 | Sparse Certificate Retrieval | Positive | Certificate validity |
| 5a | Cross-Block Random Matching | Negative | None (global pairing) |
| 5b | Global Pseudohash Control | Negative | None (global mixing) |

## Quick Start

```bash
pip install -r requirements.txt

# Generate data for a task family
python -m src.generators.tree_parity --config configs/tree_parity.yaml --output data/tree_parity/

# Train a model
python -m src.training.train --config configs/tree_parity.yaml --model flat_transformer

# Evaluate
python -m src.training.evaluate --config configs/tree_parity.yaml --model flat_transformer --checkpoint results/checkpoints/latest.pt

# Plot results
python -m src.plots.plot_length --results-dir results/
```

## Evaluation Protocol

Every task family uses a unified protocol:

**Splits:** IID, length extrapolation, noise extrapolation, structure extrapolation

**Baselines:** Flat Transformer, Flat + Intermediate Supervision, Oracle-HTN, Learned-HTN

**Metrics:** Accuracy, length-extrapolation accuracy, sample efficiency, noise robustness, perturbation sensitivity, intermediate-state accuracy

## Build Order

1. Tree-of-Parities with Distractors
2. Segmented Addition
3. Cross-Block Matching (negative control)
4. Sparse Certificate Retrieval
5. Tree Formula / Circuit Value
6. Global Pseudohash (negative control)

## Minimal MVP

Tasks 1 + 2 + 5a provide the minimum convincing story:
one compositional-summary positive, one serial-state positive, one negative control.

## License

MIT
