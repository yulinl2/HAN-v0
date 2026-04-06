"""Summary fidelity metrics — measuring quality of learned local summaries."""

from __future__ import annotations

import numpy as np


def summary_information_sufficiency(
    summaries: np.ndarray,
    targets: np.ndarray,
) -> float:
    """Estimate how much information the summaries carry about the target.

    Simple proxy: train a small linear classifier from summaries to targets
    and report accuracy. Uses leave-one-out style evaluation.
    """
    n = len(targets)
    if n < 4:
        return 0.0

    # Simple k-NN proxy (k=3)
    k = min(3, n - 1)
    correct = 0
    for i in range(n):
        # Compute distances to all other points
        dists = np.linalg.norm(summaries - summaries[i], axis=-1)
        dists[i] = float("inf")
        nearest = np.argsort(dists)[:k]
        # Majority vote
        votes = targets[nearest]
        pred = int(np.round(votes.mean()))
        if pred == targets[i]:
            correct += 1
    return correct / n


def summary_compactness(
    summaries: np.ndarray,
) -> dict[str, float]:
    """Measure compactness of the summary space.

    Reports effective dimensionality and variance concentration.
    """
    if summaries.ndim == 1:
        return {"effective_dim": 1.0, "total_variance": float(summaries.var())}

    # SVD-based effective dimensionality
    centered = summaries - summaries.mean(axis=0)
    if centered.shape[0] < 2:
        return {"effective_dim": 1.0, "total_variance": 0.0}

    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    s_sq = s ** 2
    total = s_sq.sum()
    if total < 1e-10:
        return {"effective_dim": 0.0, "total_variance": 0.0}

    # Shannon entropy of normalized singular values
    p = s_sq / total
    p = p[p > 1e-10]
    entropy = -np.sum(p * np.log(p))
    effective_dim = np.exp(entropy)

    return {
        "effective_dim": float(effective_dim),
        "total_variance": float(total),
        "top1_variance_ratio": float(s_sq[0] / total),
    }
