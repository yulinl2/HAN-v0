"""Training infrastructure for the HAN Separation Benchmark.

This sub-package provides the data-loading, tokenisation, training loop,
and evaluation pipeline that connects generators, models, and metrics
into end-to-end experiments.

Modules
-------
``dataset``
    Tokeniser (``SimpleTokenizer``) and two PyTorch ``Dataset`` classes:
    ``BenchmarkDataset`` for flat models (token-level input with padding
    and attention masks) and ``OracleHTNDataset`` for Oracle-HTN (which
    extracts per-segment token sequences from the ``oracle_structure``
    field and pads to fixed segment count and segment length).

``train``
    Model factory (``build_model``), single-epoch training loop
    (``train_epoch``), evaluation function (``evaluate``), and full
    training pipeline (``train``) with cosine-annealing LR scheduling,
    gradient clipping, checkpoint saving, and training history export.
    Supports all four model types with appropriate data routing
    (flat vs. segment-based batches) and optional auxiliary intermediate
    loss for FlatTransformerIntermediate and OracleHTN.

``evaluate``
    Standalone evaluation script that loads a trained checkpoint and
    runs it against multiple data splits, computing length-bucketed
    accuracy, noise-robustness curves, and intermediate-state accuracy.
    Produces a single ``eval_results.json`` consumed by the plotting
    modules.
"""
