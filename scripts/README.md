# `scripts/` — Run Scripts

## Overview

Archived synthetic proxy runners. The [accepted correction](../reports/BENCHMARK_REPORT.md#current-interpretation-and-next-decision) makes all old claims/launches historical only. Shared scope gate verifies the evidence pins before data generation, model import/training or pool dispatch; no default research job is active.

## Files

| Script | Purpose |
|--------|---------|
| `run_all.sh` | Run all task families sequentially |
| `run_tree_parity.sh` | Generate data + train + evaluate for Tree-of-Parities |
| `run_segmented_addition.sh` | Generate data + train + evaluate for Segmented Addition |
| `run_tree_formula.sh` | Generate data + train + evaluate for Tree Formula |
| `run_sparse_certificate.sh` | Generate data + train + evaluate for Sparse Certificate |
| `run_crossblock_match.sh` | Generate data + train + evaluate for Cross-Block Matching |
| `run_global_hash.sh` | Generate data + train + evaluate for Global Pseudohash |

## Explicit historical reproduction (not current research)

The old commands deliberately replay the old unmatched/test-selected protocol; do not relabel the result as causal hierarchy evidence. Choose an existing dedicated absolute directory outside the source checkout (do not use a parent of the checkout or a directory containing symlinks). The gate changes into that directory so the archived source results remain untouched. Do not run these simply to repeat known numerical controls.

```bash
python -m src.research_scope --status
# Explicit historical runs, only when independently requested:
bash scripts/run_tree_parity.sh --historical-reproduction /absolute/existing/archive-run
bash scripts/run_all.sh --historical-reproduction /absolute/existing/archive-run
python scripts/run_full_benchmark.py --historical-reproduction /absolute/existing/archive-run
python scripts/run_experiments.py --historical-reproduction /absolute/existing/archive-run
python scripts/run_two_stage_experiment.py --historical-reproduction /absolute/existing/archive-run
python scripts/run_rf_experiment.py --historical-reproduction /absolute/existing/archive-run
python scripts/generate_analysis.py --historical-reproduction /absolute/existing/archive-run
```

Direct training/evaluation and diagnostic CLIs require the same flag. Existing library primitives may be invoked by engineering tests; they are not research dispatch.
