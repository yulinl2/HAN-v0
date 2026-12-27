# `configs/` — Experiment Configurations

## Overview

Historical YAML configurations for the six task design families. Positive/negative labels are design labels only, not architecture-effect or impossibility evidence. No current dispatch derives from these configs; see the [accepted correction](../reports/BENCHMARK_REPORT.md#current-interpretation-and-next-decision).

## Files

| Config | Task Family | Type |
|--------|-------------|------|
| `tree_parity.yaml` | Tree-of-Parities with Distractors | Positive case |
| `segmented_addition.yaml` | Segmented Addition / Carry Propagation | Positive case |
| `tree_formula.yaml` | Tree Formula / Circuit Value | Positive case |
| `sparse_cert.yaml` | Sparse Certificate Retrieval | Positive case |
| `crossblock_match.yaml` | Cross-Block Random Matching | Negative control |
| `global_hash.yaml` | Global Pseudohash | Negative control |

## Config Structure

Each YAML file contains:
- `task_family` — Identifier string
- `description` — Human-readable task description
- `generator` — Default generator parameters
- `splits` — IID, length extrapolation, noise extrapolation, structure extrapolation
- `model` — Per-model hyperparameters (flat_transformer, flat_intermediate, htn_oracle, htn_learned)
- `training` — Epochs, batch size, learning rate, scheduler

## Split Types

1. **IID** — Train and test from same parameter range
2. **Length extrapolation** — Train short, test long
3. **Noise extrapolation** — Train low noise, test high noise
4. **Structure extrapolation** — Train shallow/simple, test deep/complex
