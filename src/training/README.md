# `training/` — Training Infrastructure

## Overview

Connects generators, models, and metrics into end-to-end experiments.

## Modules

### `dataset.py` — Data loading and tokenisation
- **SimpleTokenizer** — Word/character-level tokeniser with sequential ID assignment.  No BPE — the benchmark uses controlled vocabularies.
- **BenchmarkDataset** — PyTorch Dataset for flat models.  Encodes `input_text` → padded token IDs + attention mask.
- **OracleHTNDataset** — PyTorch Dataset for Oracle-HTN.  Extracts per-segment token sequences from `oracle_structure`.

### `train.py` — Training loop
- **build_model()** — Factory function for all 4 model types.
- **train_epoch()** — One epoch with appropriate batch routing (flat vs. segment-based), auxiliary intermediate loss, gradient clipping (max norm 1.0).
- **evaluate()** — Inference-only pass returning loss and accuracy.
- **train()** — Full pipeline: data loading → tokeniser → model → AdamW + cosine annealing → checkpoints.

### `evaluate.py` — Multi-split evaluation
- Loads a trained checkpoint and runs against multiple JSONL splits.
- Computes length-bucketed accuracy, noise-robustness curves, intermediate-state accuracy.
- Produces `eval_results.json` consumed by plotting modules.

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| Cosine annealing LR | Standard for transformer training; smooth decay to zero |
| Gradient clipping (norm 1.0) | Prevents instability from Gumbel-softmax in Learned-HTN |
| Auxiliary loss weight 0.5 | Balances main task signal with auxiliary supervision |
| No data augmentation | Benchmark controls variation through generator parameters |
| Per-example reseeding | Adding examples doesn't cascade changes to others |
