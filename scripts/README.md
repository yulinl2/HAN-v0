# `scripts/` — Run Scripts

## Overview

Shell scripts for generating data, training models, and running evaluations for each task family.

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

## Usage

```bash
# Run a single task family
bash scripts/run_tree_parity.sh

# Run all task families
bash scripts/run_all.sh
```
