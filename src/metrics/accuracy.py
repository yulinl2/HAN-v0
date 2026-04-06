"""Core accuracy and evaluation metrics.

Motivation
----------
This module provides the primary quantitative measures for comparing
model performance.  Beyond simple accuracy, it includes *bucketed*
metrics that reveal how performance varies along the benchmark's
extrapolation axes (input length, noise level, training set size), and
*perturbation sensitivity* metrics that probe whether models are
attending to the right input features.

Functions
---------
``exact_match``
    Basic string-equality accuracy.  Used for all task families
    regardless of target format (binary bits, TRUE/FALSE, etc.).

``accuracy_from_logits``
    Argmax accuracy from raw model logits.  Used during training/eval
    loops where targets are integer class indices.

``length_extrapolation_accuracy``
    Accuracy bucketed by input token count.  Reveals whether models
    degrade on longer inputs — the key diagnostic for hierarchical
    models, which should maintain accuracy because per-segment work
    stays constant.

``noise_robustness_curve``
    Accuracy bucketed by noise/distractor level.  Shows whether models
    are robust to irrelevant information — HANs that correctly filter
    distractors at the local level should degrade more gracefully.

``sample_efficiency``
    Maps training set sizes to test accuracies.  Reveals whether the
    hierarchical inductive bias provides a stronger learning signal
    per example (steeper learning curve).

``intermediate_state_accuracy``
    Measures how well models predict intermediate targets (block
    parities, carry bits, etc.).  High intermediate accuracy with low
    final accuracy suggests correct local processing but broken
    aggregation.  Low intermediate accuracy suggests the bottleneck:
    the model is not learning to decompose.

``perturbation_sensitivity``
    Compares predictions before and after input perturbation.  Measures
    flip rate (how many predictions change), accuracy drop, and
    direction of change.

``compute_all_metrics``
    Convenience wrapper that runs all applicable metrics given the
    available data (lengths, noise levels, intermediates).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def exact_match(predictions: list[str], targets: list[str]) -> float:
    """Compute exact string-equality accuracy between predictions and targets.

    Works for all target formats: "0"/"1", "TRUE"/"FALSE", binary strings.
    Returns 0.0 for empty prediction lists.
    """
    if not predictions:
        return 0.0
    correct = sum(1 for p, t in zip(predictions, targets) if p == t)
    return correct / len(predictions)


def accuracy_from_logits(logits: np.ndarray, labels: np.ndarray) -> float:
    """Compute accuracy from logit predictions."""
    preds = logits.argmax(axis=-1)
    return (preds == labels).mean().item()


def length_extrapolation_accuracy(
    predictions: list[str],
    targets: list[str],
    lengths: list[int],
    length_bins: list[tuple[int, int]] | None = None,
) -> dict[str, float]:
    """Compute accuracy bucketed by input token count.

    Reveals whether models degrade on longer inputs.  Hierarchical models
    should maintain accuracy across length bins on positive-case tasks.

    If ``length_bins`` is None, 5 equal-width bins are auto-computed from
    the min/max lengths.  Returns a dict mapping bin labels ("lo-hi") to
    accuracy floats.
    """
    if length_bins is None:
        min_l, max_l = min(lengths), max(lengths)
        step = max(1, (max_l - min_l) // 5)
        length_bins = [(i, i + step) for i in range(min_l, max_l, step)]

    results = {}
    for lo, hi in length_bins:
        mask = [(lo <= l < hi) for l in lengths]
        if not any(mask):
            continue
        bucket_preds = [p for p, m in zip(predictions, mask) if m]
        bucket_targs = [t for t, m in zip(targets, mask) if m]
        results[f"{lo}-{hi}"] = exact_match(bucket_preds, bucket_targs)
    return results


def noise_robustness_curve(
    predictions: list[str],
    targets: list[str],
    noise_levels: list[float],
    num_bins: int = 5,
) -> dict[str, float]:
    """Compute accuracy as a function of noise/distractor level.

    Reveals how robust each model is to irrelevant information.
    Hierarchical models that filter distractors locally should show
    flatter curves.
    """
    min_n, max_n = min(noise_levels), max(noise_levels)
    step = max(1e-6, (max_n - min_n) / num_bins)
    results = {}
    for i in range(num_bins):
        lo = min_n + i * step
        hi = lo + step
        mask = [(lo <= n < hi) for n in noise_levels]
        if not any(mask):
            continue
        bucket_preds = [p for p, m in zip(predictions, mask) if m]
        bucket_targs = [t for t, m in zip(targets, mask) if m]
        results[f"noise_{lo:.2f}-{hi:.2f}"] = exact_match(bucket_preds, bucket_targs)
    return results


def sample_efficiency(
    train_sizes: list[int],
    accuracies: list[float],
) -> dict[str, float]:
    """Record accuracy as a function of training set size.

    Returns a simple dict mapping stringified training sizes to accuracy
    values.  The hierarchical inductive bias should produce steeper
    learning curves (higher accuracy at small training set sizes).
    """
    return {str(s): a for s, a in zip(train_sizes, accuracies)}


def intermediate_state_accuracy(
    predicted_intermediates: list[list[Any]],
    target_intermediates: list[list[Any]],
) -> float:
    """Compute accuracy of intermediate state predictions.

    Measures how well the model predicts local summaries (block parities,
    carry bits, subtree values).  High intermediate accuracy with low
    final accuracy suggests correct decomposition but broken aggregation.
    """
    total = 0
    correct = 0
    for pred_list, targ_list in zip(predicted_intermediates, target_intermediates):
        for p, t in zip(pred_list, targ_list):
            total += 1
            if p == t:
                correct += 1
    return correct / max(total, 1)


def perturbation_sensitivity(
    original_predictions: list[str],
    perturbed_predictions: list[str],
    targets: list[str],
) -> dict[str, float]:
    """Measure how much predictions change under input perturbation.

    Returns:
    - ``original_accuracy``: Accuracy on unperturbed inputs.
    - ``perturbed_accuracy``: Accuracy on perturbed inputs.
    - ``flip_rate``: Fraction of examples where prediction changed.
    - ``accuracy_drop``: original_accuracy - perturbed_accuracy.
    """
    n = len(targets)
    orig_correct = sum(1 for p, t in zip(original_predictions, targets) if p == t)
    pert_correct = sum(1 for p, t in zip(perturbed_predictions, targets) if p == t)
    flipped = sum(1 for o, p in zip(original_predictions, perturbed_predictions) if o != p)

    return {
        "original_accuracy": orig_correct / max(n, 1),
        "perturbed_accuracy": pert_correct / max(n, 1),
        "flip_rate": flipped / max(n, 1),
        "accuracy_drop": (orig_correct - pert_correct) / max(n, 1),
    }


def compute_all_metrics(
    predictions: list[str],
    targets: list[str],
    lengths: list[int] | None = None,
    noise_levels: list[float] | None = None,
    predicted_intermediates: list[list[Any]] | None = None,
    target_intermediates: list[list[Any]] | None = None,
) -> dict[str, Any]:
    """Compute all standard metrics, including optional bucketed analyses.

    Runs exact_match accuracy unconditionally, then adds
    length_extrapolation, noise_robustness, and intermediate_accuracy
    only if the corresponding data is provided.  This is the main entry
    point called by the evaluation script.
    """
    results: dict[str, Any] = {
        "accuracy": exact_match(predictions, targets),
        "n_samples": len(predictions),
    }

    if lengths is not None:
        results["length_extrapolation"] = length_extrapolation_accuracy(
            predictions, targets, lengths
        )

    if noise_levels is not None:
        results["noise_robustness"] = noise_robustness_curve(
            predictions, targets, noise_levels
        )

    if predicted_intermediates is not None and target_intermediates is not None:
        results["intermediate_accuracy"] = intermediate_state_accuracy(
            predicted_intermediates, target_intermediates
        )

    return results
