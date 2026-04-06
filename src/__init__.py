"""HAN Separation Benchmark — source package.

This package implements a scientific benchmark for evaluating whether
hierarchical attention networks (HANs) outperform flat transformer
architectures on tasks whose ground-truth computation is compositional.

Design Rationale
----------------
The central hypothesis is that hierarchical models should excel when (and
only when) a task admits *sufficient, verifiable, locally computable*
summaries — i.e., each segment of the input can be reduced to a compact
summary, and the global answer is a deterministic function of those
summaries alone.  To test this cleanly, the benchmark provides:

* **Four positive-case task families** whose targets are provably
  computable from local block/chunk/subtree summaries (Tree-of-Parities,
  Segmented Addition, Tree Formula, Sparse Certificate Retrieval).
* **Two negative-control task families** whose targets depend on globally
  entangled information that *cannot* be summarised locally (Cross-Block
  Random Matching, Global Pseudohash).

By comparing HAN architectures (Oracle-HAN with ground-truth segment
boundaries, Learned-HAN with soft routing) against flat baselines (plain
Flat Transformer, Flat Transformer + Intermediate Supervision) across all
six families, the benchmark measures whether the hierarchical inductive
bias helps exactly where compositional structure exists and does not
artificially help where it does not.

Package Layout
--------------
generators/   Deterministic data generators for all 6 task families.
models/       Four neural architectures (2 flat baselines + 2 HANs).
metrics/      Accuracy, routing quality, sensitivity, summary fidelity.
training/     Dataset loaders, tokeniser, training loop, evaluation.
plots/        Visualisation scripts for length / noise / depth / sample
              efficiency curves.
"""
