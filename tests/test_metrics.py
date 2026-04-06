"""Unit tests for all metrics modules.

Tests cover:
- accuracy.py: exact match, length extrap, noise robustness, sample efficiency
- sensitivity.py: perturbation functions
- routing.py: routing accuracy, summary fidelity, certificate P/R
- summary_fidelity.py: information sufficiency, compactness
"""

import numpy as np
import pytest

from src.metrics.accuracy import (
    exact_match,
    accuracy_from_logits,
    length_extrapolation_accuracy,
    noise_robustness_curve,
    sample_efficiency,
    intermediate_state_accuracy,
    perturbation_sensitivity,
    compute_all_metrics,
)
from src.metrics.routing import (
    routing_accuracy,
    summary_fidelity,
    certificate_precision_recall,
)
from src.metrics.summary_fidelity import (
    summary_information_sufficiency,
    summary_compactness,
)
from src.metrics.sensitivity import (
    perturb_distractor_bits,
    perturb_relevant_bits,
    add_distractors,
)
from src.generators.base import Example


# ═══════════════════════════════════════════════════════════════════════════
# Test: accuracy.py
# ═══════════════════════════════════════════════════════════════════════════

class TestExactMatch:
    def test_perfect(self):
        assert exact_match(["1", "0", "1"], ["1", "0", "1"]) == 1.0

    def test_zero(self):
        assert exact_match(["0", "0", "0"], ["1", "1", "1"]) == 0.0

    def test_partial(self):
        assert exact_match(["1", "0", "1", "0"], ["1", "1", "1", "0"]) == 0.75

    def test_empty(self):
        assert exact_match([], []) == 0.0

    def test_single(self):
        assert exact_match(["x"], ["x"]) == 1.0
        assert exact_match(["x"], ["y"]) == 0.0


class TestAccuracyFromLogits:
    def test_basic(self):
        logits = np.array([[2.0, 0.1], [0.1, 3.0], [1.0, 0.5]])
        labels = np.array([0, 1, 0])
        assert accuracy_from_logits(logits, labels) == 1.0

    def test_wrong(self):
        logits = np.array([[0.1, 2.0], [3.0, 0.1]])
        labels = np.array([0, 1])
        assert accuracy_from_logits(logits, labels) == 0.0

    def test_multiclass(self):
        logits = np.array([[0.1, 0.2, 3.0], [3.0, 0.1, 0.2]])
        labels = np.array([2, 0])
        assert accuracy_from_logits(logits, labels) == 1.0


class TestLengthExtrapolation:
    def test_basic_binning(self):
        preds =   ["1", "1", "0", "0", "1"]
        targets = ["1", "0", "0", "1", "1"]
        lengths = [10, 20, 30, 40, 50]
        result = length_extrapolation_accuracy(preds, targets, lengths)
        assert isinstance(result, dict)
        assert len(result) > 0

    def test_custom_bins(self):
        preds = ["1", "1"]
        targets = ["1", "0"]
        lengths = [5, 15]
        result = length_extrapolation_accuracy(
            preds, targets, lengths, length_bins=[(0, 10), (10, 20)]
        )
        assert "0-10" in result
        assert result["0-10"] == 1.0

    def test_empty_bin(self):
        preds = ["1"]
        targets = ["1"]
        lengths = [5]
        result = length_extrapolation_accuracy(
            preds, targets, lengths, length_bins=[(0, 10), (100, 200)]
        )
        assert "100-200" not in result


class TestNoiseRobustness:
    def test_basic(self):
        preds = ["1"] * 10
        targets = ["1"] * 10
        noise = [0.1 * i for i in range(10)]
        result = noise_robustness_curve(preds, targets, noise)
        assert isinstance(result, dict)
        assert all(v == 1.0 for v in result.values())


class TestSampleEfficiency:
    def test_basic(self):
        result = sample_efficiency([100, 500, 1000], [0.6, 0.8, 0.95])
        assert result["100"] == 0.6
        assert result["1000"] == 0.95


class TestIntermediateStateAccuracy:
    def test_perfect(self):
        pred = [[1, 0, 1], [0, 1]]
        targ = [[1, 0, 1], [0, 1]]
        assert intermediate_state_accuracy(pred, targ) == 1.0

    def test_half(self):
        pred = [[1, 0], [1, 0]]
        targ = [[1, 1], [1, 1]]
        assert intermediate_state_accuracy(pred, targ) == 0.5

    def test_empty(self):
        assert intermediate_state_accuracy([], []) == 0.0


class TestPerturbationSensitivity:
    def test_basic(self):
        orig = ["1", "0", "1"]
        pert = ["0", "0", "1"]
        targ = ["1", "0", "1"]
        result = perturbation_sensitivity(orig, pert, targ)
        assert result["original_accuracy"] == 1.0
        assert result["flip_rate"] == pytest.approx(1 / 3)

    def test_no_change(self):
        preds = ["1", "1"]
        result = perturbation_sensitivity(preds, preds, preds)
        assert result["flip_rate"] == 0.0
        assert result["accuracy_drop"] == 0.0


class TestComputeAllMetrics:
    def test_basic(self):
        preds = ["1", "0", "1"]
        targs = ["1", "1", "1"]
        result = compute_all_metrics(preds, targs)
        assert "accuracy" in result
        assert result["accuracy"] == pytest.approx(2 / 3)
        assert result["n_samples"] == 3

    def test_with_lengths(self):
        result = compute_all_metrics(
            ["1", "0"], ["1", "0"],
            lengths=[10, 50]
        )
        assert "length_extrapolation" in result

    def test_with_intermediates(self):
        result = compute_all_metrics(
            ["1"], ["1"],
            predicted_intermediates=[[1, 0]],
            target_intermediates=[[1, 1]],
        )
        assert "intermediate_accuracy" in result
        assert result["intermediate_accuracy"] == 0.5


# ═══════════════════════════════════════════════════════════════════════════
# Test: routing.py
# ═══════════════════════════════════════════════════════════════════════════

class TestRoutingAccuracy:
    def test_perfect_match(self):
        pred = np.array([0, 0, 1, 1, 2, 2])
        oracle = np.array([0, 0, 1, 1, 2, 2])
        assert routing_accuracy(pred, oracle) == 1.0

    def test_permuted_match(self):
        pred = np.array([2, 2, 0, 0, 1, 1])
        oracle = np.array([0, 0, 1, 1, 2, 2])
        assert routing_accuracy(pred, oracle) == 1.0

    def test_completely_wrong(self):
        pred = np.array([0, 1, 0, 1])
        oracle = np.array([0, 0, 1, 1])
        acc = routing_accuracy(pred, oracle)
        assert 0.0 <= acc <= 1.0


class TestSummaryFidelity:
    def test_discrete_perfect(self):
        pred = np.array([0, 1, 0, 1])
        oracle = np.array([0, 1, 0, 1])
        result = summary_fidelity(pred, oracle)
        assert result["summary_accuracy"] == 1.0

    def test_continuous_cosine(self):
        pred = np.array([[1.0, 0.0], [0.0, 1.0]])
        oracle = np.array([[1.0, 0.0], [0.0, 1.0]])
        result = summary_fidelity(pred, oracle)
        assert result["mean_cosine_similarity"] == pytest.approx(1.0, abs=1e-5)

    def test_orthogonal(self):
        pred = np.array([[1.0, 0.0], [0.0, 1.0]])
        oracle = np.array([[0.0, 1.0], [1.0, 0.0]])
        result = summary_fidelity(pred, oracle)
        assert result["mean_cosine_similarity"] == pytest.approx(0.0, abs=1e-5)


class TestCertificatePrecisionRecall:
    def test_perfect(self):
        pred = [True, False, True]
        actual = [True, False, True]
        result = certificate_precision_recall(pred, actual)
        assert result["precision"] == 1.0
        assert result["recall"] == 1.0
        assert result["f1"] == 1.0

    def test_false_positive(self):
        pred = [True, True]
        actual = [True, False]
        result = certificate_precision_recall(pred, actual)
        assert result["precision"] == 0.5
        assert result["recall"] == 1.0

    def test_false_negative(self):
        pred = [True, False]
        actual = [True, True]
        result = certificate_precision_recall(pred, actual)
        assert result["precision"] == 1.0
        assert result["recall"] == 0.5

    def test_all_negative(self):
        pred = [False, False]
        actual = [False, False]
        result = certificate_precision_recall(pred, actual)
        assert result["precision"] == 0  # 0/0 -> 0
        assert result["recall"] == 0


# ═══════════════════════════════════════════════════════════════════════════
# Test: summary_fidelity.py
# ═══════════════════════════════════════════════════════════════════════════

class TestSummaryInformationSufficiency:
    def test_separable_clusters(self):
        # Two well-separated clusters
        summaries = np.array([
            [0.0, 0.0], [0.1, 0.1], [0.05, 0.05],
            [5.0, 5.0], [5.1, 5.1], [4.95, 4.95],
        ])
        targets = np.array([0, 0, 0, 1, 1, 1])
        acc = summary_information_sufficiency(summaries, targets)
        assert acc > 0.8, f"Expected high accuracy for separable data, got {acc}"

    def test_random_summaries(self):
        rng = np.random.RandomState(42)
        summaries = rng.randn(20, 4)
        targets = np.array([0, 1] * 10)
        acc = summary_information_sufficiency(summaries, targets)
        # Random summaries should give ~50% accuracy
        assert 0.0 <= acc <= 1.0

    def test_too_few_samples(self):
        summaries = np.array([[1.0, 2.0]])
        targets = np.array([0])
        acc = summary_information_sufficiency(summaries, targets)
        assert acc == 0.0


class TestSummaryCompactness:
    def test_1d(self):
        summaries = np.array([1.0, 2.0, 3.0])
        result = summary_compactness(summaries)
        assert "effective_dim" in result
        assert result["effective_dim"] == 1.0

    def test_2d_rank1(self):
        summaries = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
        result = summary_compactness(summaries)
        assert result["effective_dim"] < 1.5  # Nearly rank-1

    def test_2d_full_rank(self):
        summaries = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.3]])
        result = summary_compactness(summaries)
        assert result["effective_dim"] > 1.0


# ═══════════════════════════════════════════════════════════════════════════
# Test: sensitivity.py
# ═══════════════════════════════════════════════════════════════════════════

class TestSensitivityPerturbations:
    def _make_example(self) -> Example:
        return Example(
            task_family="tree_parity",
            task_name="test",
            split="test",
            input_text="Region 1: R1 D0 R0 D1 R1 D0\nRegion 2: D1 R0 D0 R1",
            target="1",
            intermediate_targets={"block_parities": [0, 1]},
            meta={"seed": 42},
        )

    def test_perturb_distractor_bits_preserves_target(self):
        ex = self._make_example()
        perturbed = perturb_distractor_bits(ex, flip_ratio=1.0)
        # Target should not change (only D tokens flipped)
        assert perturbed.target == ex.target
        # But input should change
        assert perturbed.input_text != ex.input_text

    def test_perturb_distractor_bits_flips_d_tokens(self):
        ex = self._make_example()
        perturbed = perturb_distractor_bits(ex, flip_ratio=1.0)
        # All D0 -> D1, D1 -> D0
        orig_d = [t for t in ex.input_text.split() if t.startswith("D")]
        pert_d = [t for t in perturbed.input_text.split() if t.startswith("D")]
        for o, p in zip(orig_d, pert_d):
            assert o != p

    def test_perturb_relevant_bits(self):
        ex = self._make_example()
        perturbed = perturb_relevant_bits(ex, flip_ratio=1.0)
        # R-bit tokens (R0, R1) should be flipped
        import re
        orig_r = re.findall(r'R[01]', ex.input_text)
        pert_r = re.findall(r'R[01]', perturbed.input_text)
        assert len(orig_r) == len(pert_r)
        for o, p in zip(orig_r, pert_r):
            assert o != p

    def test_add_distractors(self):
        ex = self._make_example()
        perturbed = add_distractors(ex, num_extra=5)
        # Perturbed input should be longer
        assert len(perturbed.input_text) > len(ex.input_text)
        assert perturbed.target == ex.target

    def test_zero_flip_ratio(self):
        ex = self._make_example()
        perturbed = perturb_distractor_bits(ex, flip_ratio=0.0)
        assert perturbed.input_text == ex.input_text
