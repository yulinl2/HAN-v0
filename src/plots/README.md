# `plots/` — Visualisation Scripts

## Overview

Publication-ready plots visualising model performance across the benchmark's extrapolation axes.

## Modules

| Script | X-axis | What it reveals |
|--------|--------|-----------------|
| `plot_length.py` | Input token count | Length robustness: HANs should stay flat, flat models should degrade |
| `plot_noise.py` | Distractor / noise ratio | Noise robustness: HANs that filter locally should degrade more gracefully |
| `plot_depth.py` | Structural depth / complexity | Compositional advantage: deeper structure should widen the HAN gap |
| `plot_sample_efficiency.py` | Training set size (log scale) | Learning efficiency: hierarchical bias should give steeper curves |

## Input Format

All functions accept a `results` dict: `{model_name: {split_name: metrics_dict}}` loaded from `eval_results.json` files.

## Output

PNG files (150 DPI) with consistent styling using matplotlib's Set2 colormap.
