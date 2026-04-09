from __future__ import annotations
from typing import List
import numpy as np


def _simple_bag_of_words(text: str) -> dict:
    """Minimal bag-of-words representation for novelty scoring."""
    import re
    words = re.findall(r"\w+", text.lower())
    counts: dict = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    return counts


def _bow_to_vector(bow: dict, vocab: List[str]) -> np.ndarray:
    vec = np.zeros(len(vocab), dtype=float)
    for i, w in enumerate(vocab):
        vec[i] = bow.get(w, 0)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def cosine_similarity(a: str, b: str) -> float:
    """Compute cosine similarity between two texts using bag-of-words."""
    bow_a = _simple_bag_of_words(a)
    bow_b = _simple_bag_of_words(b)
    vocab = list(set(bow_a) | set(bow_b))
    va = _bow_to_vector(bow_a, vocab)
    vb = _bow_to_vector(bow_b, vocab)
    return float(np.dot(va, vb))


def mean_pairwise_similarity(texts: List[str]) -> float:
    """Mean cosine similarity among all pairs (as a redundancy score).

    Complexity: O(n²) in the number of texts.  This is acceptable for the
    small parallel branches produced per episode (typically ≤ 5 atom outputs),
    but should not be called with large lists in hot loops.
    """
    if len(texts) < 2:
        return 0.0
    sims = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            sims.append(cosine_similarity(texts[i], texts[j]))
    return float(np.mean(sims)) if sims else 0.0
