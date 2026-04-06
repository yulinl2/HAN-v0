"""Routing and summary fidelity metrics for hierarchical models."""

from __future__ import annotations

import numpy as np


def routing_accuracy(
    predicted_segments: np.ndarray,
    oracle_segments: np.ndarray,
) -> float:
    """Measure how well the learned segmenter matches oracle segmentation.

    Uses best-match permutation alignment (Hungarian matching).

    Args:
        predicted_segments: (n_tokens,) predicted segment assignments
        oracle_segments: (n_tokens,) oracle segment assignments
    """
    from itertools import permutations

    pred_ids = set(predicted_segments)
    oracle_ids = set(oracle_segments)

    if len(pred_ids) > 10 or len(oracle_ids) > 10:
        # Fall back to simple overlap for large segment counts
        return _greedy_routing_accuracy(predicted_segments, oracle_segments)

    best_acc = 0.0
    for perm in permutations(sorted(pred_ids)):
        mapping = dict(zip(sorted(pred_ids), perm))
        mapped = np.array([mapping.get(p, -1) for p in predicted_segments])
        acc = (mapped == oracle_segments).mean()
        best_acc = max(best_acc, acc)
    return best_acc


def _greedy_routing_accuracy(
    predicted_segments: np.ndarray,
    oracle_segments: np.ndarray,
) -> float:
    """Greedy segment alignment for many segments."""
    pred_ids = sorted(set(predicted_segments))
    oracle_ids = sorted(set(oracle_segments))
    used = set()
    total_matched = 0

    for pid in pred_ids:
        pred_mask = predicted_segments == pid
        best_overlap = 0
        best_oid = None
        for oid in oracle_ids:
            if oid in used:
                continue
            overlap = (pred_mask & (oracle_segments == oid)).sum()
            if overlap > best_overlap:
                best_overlap = overlap
                best_oid = oid
        if best_oid is not None:
            used.add(best_oid)
            total_matched += best_overlap

    return total_matched / len(predicted_segments)


def summary_fidelity(
    predicted_summaries: np.ndarray,
    oracle_summaries: np.ndarray,
) -> dict[str, float]:
    """Measure how well predicted summaries match oracle summaries.

    Args:
        predicted_summaries: (n_segments,) or (n_segments, dim)
        oracle_summaries: (n_segments,) or (n_segments, dim)
    """
    if predicted_summaries.ndim == 1:
        # Discrete summaries
        acc = (predicted_summaries == oracle_summaries).mean()
        return {"summary_accuracy": float(acc)}

    # Continuous summaries: use cosine similarity
    norms_p = np.linalg.norm(predicted_summaries, axis=-1, keepdims=True).clip(min=1e-8)
    norms_o = np.linalg.norm(oracle_summaries, axis=-1, keepdims=True).clip(min=1e-8)
    cos_sim = (predicted_summaries / norms_p * oracle_summaries / norms_o).sum(axis=-1)
    return {
        "mean_cosine_similarity": float(cos_sim.mean()),
        "min_cosine_similarity": float(cos_sim.min()),
    }


def certificate_precision_recall(
    predicted_valid: list[bool],
    actual_valid: list[bool],
) -> dict[str, float]:
    """Compute precision and recall for certificate detection."""
    tp = sum(1 for p, a in zip(predicted_valid, actual_valid) if p and a)
    fp = sum(1 for p, a in zip(predicted_valid, actual_valid) if p and not a)
    fn = sum(1 for p, a in zip(predicted_valid, actual_valid) if not p and a)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
