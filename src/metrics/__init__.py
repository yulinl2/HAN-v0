"""Evaluation metrics for the HAN Separation Benchmark.

This sub-package provides four metric modules that collectively measure
not just *what* the model predicts, but *how* and *why* it succeeds or
fails — enabling fine-grained diagnosis of hierarchical vs. flat behaviour.

Metric Modules
--------------
``accuracy``
    Core classification metrics: exact-match accuracy, accuracy bucketed
    by input length, accuracy vs. noise/distractor ratio, sample
    efficiency curves, intermediate-state accuracy, and perturbation
    sensitivity (flip rate, accuracy drop under input corruption).

``routing``
    Routing quality metrics for hierarchical models: how closely the
    learned segmenter's assignments match oracle segment boundaries
    (via permutation-aligned or greedy matching), plus summary fidelity
    (cosine similarity or discrete accuracy between predicted and oracle
    local summaries).  Also includes certificate-level precision/recall
    for the sparse-certificate task family.

``sensitivity``
    Input perturbation functions for causal probing: flip distractor bits
    (target should be invariant), flip relevant bits (target should
    change), or inject extra distractors (target should be invariant).
    These perturbations test whether models attend to the correct input
    features and ignore irrelevant ones — a key diagnostic for
    distinguishing hierarchical reasoning from pattern matching.

``summary_fidelity``
    Summary-space quality metrics: information sufficiency (k-NN proxy
    for how much target information the summaries carry), compactness
    (effective dimensionality via SVD entropy, variance concentration).
    These help diagnose whether hierarchical models learn useful,
    compact local representations or degenerate to pass-through encodings.
"""
