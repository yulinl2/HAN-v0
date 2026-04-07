# `metrics/` — Evaluation Metrics

## Overview

Four metric modules measuring not just *what* the model predicts, but *how* and *why* — enabling fine-grained diagnosis of hierarchical vs. flat behaviour.

## Modules

### `accuracy.py` — Core classification metrics
- `exact_match()` — String-equality accuracy
- `accuracy_from_logits()` — Argmax accuracy from model logits
- `length_extrapolation_accuracy()` — Accuracy bucketed by input token count
- `noise_robustness_curve()` — Accuracy bucketed by noise/distractor level
- `sample_efficiency()` — Accuracy vs. training set size
- `intermediate_state_accuracy()` — How well models predict local summaries
- `perturbation_sensitivity()` — Flip rate and accuracy drop under input corruption
- `compute_all_metrics()` — Unified entry point

### `routing.py` — Hierarchical routing quality
- `routing_accuracy()` — Permutation-aligned segment assignment accuracy
- `summary_fidelity()` — Cosine similarity or discrete accuracy of predicted vs. oracle summaries
- `certificate_precision_recall()` — Precision/recall for certificate detection (sparse cert task)

### `sensitivity.py` — Input perturbation functions
- `perturb_distractor_bits()` — Flip distractors (target should NOT change)
- `perturb_relevant_bits()` — Flip relevant bits (target SHOULD change)
- `add_distractors()` — Inject extra irrelevant tokens (target should NOT change)

### `summary_fidelity.py` — Summary space quality
- `summary_information_sufficiency()` — k-NN proxy for target information in summaries
- `summary_compactness()` — Effective dimensionality via SVD entropy

## Scientific Purpose

These metrics test the specific predictions of the HAN hypothesis:
1. Hierarchical models should be **length-robust** on positive tasks (length_extrapolation)
2. Hierarchical models should be **noise-robust** (noise_robustness, perturbation)
3. The hierarchical bottleneck should produce **compact, informative summaries** (summary_fidelity)
4. Learned routing should **align with oracle boundaries** (routing_accuracy)
