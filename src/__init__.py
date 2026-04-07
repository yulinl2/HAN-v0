"""HAN Separation Benchmark — source package.

This package implements a scientific benchmark for evaluating whether
hierarchical attention networks (HANs) outperform flat transformer
architectures on tasks whose ground-truth computation is compositional.

Theoretical Context (see main.tex)
-----------------------------------
HAN is motivated by the concept of *conditional sparsifiability*: after
conditioning on a useful coarse summary or latent frame, the effective
dependency graph of a reasoning task may collapse from dense to sparse.
The key cost decomposition is:

    T_total  =  T_read  +  T_coord  +  T_solve

where T_read is the cost of ingesting and indexing context, T_coord is
the cost of routing, merging, and synchronising partial results, and
T_solve is the intrinsic cost of the actual reasoning once the relevant
state has been isolated.

The benchmark targets the regime where:

    f(x)  =  A( s_1(x_{C_1}), s_2(x_{C_2}), ..., s_m(x_{C_m}) )

i.e. the target function f admits a decomposition into local summaries
s_j over sub-contexts C_j, composed by a top-level aggregator A.  The
summaries must be both **sufficient** (no information loss for downstream
computation) and **verifiable** (a local checker can validate them).

The intended claim is *conditional*, not universal: HAN should help on
summary-compatible tasks and should *not* automatically help on tasks
whose dependencies remain globally entangled.  Without negative controls,
the project would risk collapsing into the vague claim that "hierarchy is
just better."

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

By comparing HTN architectures (Oracle-HTN with ground-truth segment
boundaries, Learned-HTN with soft routing) against flat baselines (plain
Flat Transformer, Flat Transformer + Auxiliary Supervision) across all
six families, the benchmark measures whether the hierarchical inductive
bias helps exactly where compositional structure exists and does not
artificially help where it does not.

Terminology Note
~~~~~~~~~~~~~~~~
The hierarchical models in this package are **HTN** (Hierarchical
Transformer Network) variants — train-time, end-to-end neural
architectures.  They are *not* HAN (Hierarchical Agentic Network),
which is a test-time coordination regime over frozen atomic agents.
HTN serves as a proxy to test one prediction of the HAN theory.

Key transition being measured: from raw-input sensitivity to summary-space
sensitivity.  In the favourable regime, hierarchy does not magically solve
hard tasks — it changes *where* the hard dependency lives by reducing the
number of tokens that must remain jointly active during computation.
(A sufficient summary preserves the information content needed for the
downstream answer, but compresses it into a much shorter representation,
so the global aggregator operates over summaries rather than raw tokens.)

Package Layout
--------------
generators/   Deterministic data generators for all 6 task families.
models/       Four neural architectures (2 flat baselines + 2 HANs).
metrics/      Accuracy, routing quality, sensitivity, summary fidelity.
training/     Dataset loaders, tokeniser, training loop, evaluation.
plots/        Visualisation scripts for length / noise / depth / sample
              efficiency curves.
"""
