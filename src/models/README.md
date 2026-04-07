# `models/` — Neural Architecture Baselines

## Overview

Four model baselines spanning the spectrum from fully flat to fully hierarchical processing.  They form a controlled ablation ladder that isolates the contribution of each component of the hierarchical inductive bias.

## Architecture Ladder

```
FlatTransformer         — No structure, no intermediate supervision
       ↓ + auxiliary intermediate heads
FlatTransformerIntermediate  — No structure, but intermediate supervision
       ↓ + architectural decomposition (oracle boundaries)
OracleHTN               — Correct structure, learned summarisation
       ↓ + learned routing (no oracle)
LearnedHTN              — Learned structure, learned summarisation
```

## Model Details

### 1. FlatTransformer (`flat_transformer.py`)
- Standard encoder-only transformer with [CLS]/mean/max pooling
- Null-hypothesis baseline: if it matches HTN, hierarchy is unnecessary
- Expected: degrades with input length on positive-case tasks

### 2. FlatTransformerIntermediate (`flat_intermediate.py`)
- Wraps FlatTransformer + learned cross-attention queries for intermediate states
- Tests whether *auxiliary supervision signal* alone (without architectural decomposition) suffices
- Loss: `main_CE + 0.5 * auxiliary_CE`

### 3. OracleHTN (`htn_oracle.py`)
- Two-level: shared LocalAgent (per-segment transformer) → GlobalAggregator (over summaries)
- Receives ground-truth segment boundaries from `oracle_structure`
- Upper bound for hierarchical models: isolates benefit of *architecture*
- Key constraint: summary bottleneck (fixed `summary_dim` per segment)

### 4. LearnedHTN (`htn_learned.py`)
- Same two-level structure but segment boundaries are *learned* via Gumbel-softmax
- Most realistic HTN variant: must discover segmentation + summarisation from data
- Gap between Oracle-HTN and Learned-HTN quantifies the *cost of learning to route*

## Expected Results by Task Type

| Task Type | Flat | Flat+Intermediate | Oracle-HTN | Learned-HTN |
|-----------|------|-------------------|------------|-------------|
| Positive (IID) | Good | Better | Best | Good-Best |
| Positive (extrapolation) | Degrades | Degrades less | Robust | Moderate |
| Negative control | Baseline | ~Baseline | ~Baseline or worse | ~Baseline or worse |

## Shared Components

- `PositionalEncoding` (sinusoidal, from `flat_transformer.py`) — used by all models
- `LocalAgent` / `GlobalAggregator` (from `htn_oracle.py`) — reused by `LearnedHTN`
