# `tests/` — Test Suite

## Overview

259 tests covering correctness, determinism, schemas, math invariants, edge cases, model shapes, metrics, pipeline integration, and scientific validation.

## Test Files

| File | Tests | Scope |
|------|-------|-------|
| `test_generators.py` | 109 | All 6 generators: correctness, determinism, schema, math invariants, batch generation, save/load |
| `test_models.py` | 30 | All 4 models: output shapes, gradient flow, pooling modes, loss computation |
| `test_metrics.py` | 33 | Accuracy, routing, sensitivity, summary fidelity |
| `test_dataset.py` | 20 | SimpleTokenizer, BenchmarkDataset, OracleHTNDataset |
| `test_training_integration.py` | 12 | build_model, train_epoch, evaluate, multi-epoch convergence |
| `test_scientific_validation.py` | 32 | Verifier exhaustiveness (500 examples/task), label distributions, compositional decomposability, negative control validity |
| `test_edge_cases.py` | 35 | Input validation, boundary conditions, degenerate configs, serialisation edge cases |

## Running

```bash
python -m pytest tests/ -v
```

## Scientific Validation Tests

The most important tests are in `test_scientific_validation.py`:
- **Verifier exhaustiveness** — 500 examples per generator, zero false positives/negatives
- **Label balance** — Both target classes appear with non-trivial frequency
- **Compositional decomposability** — Local summaries alone reconstruct the global target (positive cases)
- **Negative control validity** — Permuting global structure changes the target (negative controls)
- **Determinism** — Same seed produces identical output
- **Difficulty scaling** — More blocks/bits/depth produces longer inputs
