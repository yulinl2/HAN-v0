# Benchmark Metadata

## Project

**HAN Separation Benchmark -- Layer I: Toy / Theorem-Facing**

This report documents a controlled experiment comparing hierarchical and flat
architectures on synthetic task families designed to isolate the
summary-compatible regime.

## Provenance

| Field | Value |
|-------|-------|
| Date | 2026-04-09 |
| Branch | `claude/review-and-iterate-u4jmA` |
| Commit | `45b66de05e14f8d593a0b21b675cb99f63b26dd3` |

## Hardware

All runs were executed on a **CPU-only** machine:

- 4 cores, 15 GB RAM, no GPU.
- Device reported by runner: `cpu`.
- Maximum parallel workers: 4.

No GPU acceleration was used. This is intentional: the toy layer is small
enough that CPU training is practical, and it removes GPU non-determinism as a
confound.

## Scale and Hyperparameters

| Parameter | Value |
|-----------|-------|
| Training set | 1000 examples |
| Test set | 200 examples |
| Max epochs | 40 |
| Early stopping patience | 10 epochs |
| Batch size | 64 |
| Learning rate | 1e-3 |
| Optimizer | AdamW + cosine annealing |
| Framework | PyTorch (custom transformer blocks) |

## Seeds and Statistical Protocol

Three seeds were used: **42, 1042, 2042**. Each (task, architecture)
combination was trained independently under every seed. Reported confidence
intervals are 95% CIs computed via the t-distribution (df = 2), which is the
correct choice for n = 3 -- it produces wider intervals than a normal
approximation, reflecting the genuine uncertainty of a small seed count.

## Total Compute

- **84 runs** in total: 72 from the main sweep plus 12 from a targeted
  `tree_formula` re-run.
- Wall-clock time: approximately **6889 seconds (~1 h 55 min)**, consistent
  with the ~2 h budget.
- Timestamp of completion: 2026-04-08 20:57:19 UTC.

## Reproducibility

To reproduce these results, check out the commit listed above, install the
Python environment described in the repository, and invoke the benchmark
runner with the same seed list and hyperparameters. Because training is
CPU-only with fixed seeds, results should be bitwise reproducible on the same
platform.
