## 6. Statistical Significance

> **2026-12-26 status:** Historical April results only. The [current interpretation and next decision](../BENCHMARK_REPORT.md#current-interpretation-and-next-decision) supersede causal architecture and structural negative-control claims. Same-information/supervision comparisons, untouched evaluation and practical-effect margins are required. Earlier prose and data remain as provenance; no new run was conducted.

This section formalizes whether the accuracy differences reported earlier are
statistically reliable or could plausibly arise from random seed variation.
All tests use a two-sided independent-samples t-test across 3 training seeds,
with chance calibrated at 0.500 +/- 0.069 (95% CI, n_test = 200).

### 6.1 Pairwise Oracle-HTN vs Flat Transformer

The headline comparison asks: on each task, does Oracle-HTN significantly
outperform the Flat baseline?

| Task                  | Polarity | Accuracy Diff | p-value | Significance |
|-----------------------|----------|---------------|---------|--------------|
| tree_parity           | [+]      | +0.485        | <0.0001 | ***          |
| segmented_addition    | [+]      | +0.283        | 0.0001  | ***          |
| tree_formula          | [+]      | +0.025        | 0.2617  | ns           |
| sparse_certificate    | [+]      | +0.248        | 0.0003  | ***          |
| crossblock_match      | [-]      | +0.000        | 1.0000  | ns           |
| global_hash           | [-]      | +0.000        | 1.0000  | ns           |

Three of the four positive-polarity tasks show significant Oracle advantages at
p < 0.001 (tree_parity, segmented_addition, sparse_certificate).  The two
negative-polarity tasks show exactly zero difference, confirming that Oracle
gains nothing when hierarchical decomposition is theoretically inapplicable.

### 6.2 The tree_formula Exception

The tree_formula result (diff = +0.025, p = 0.26) is not statistically
significant at any conventional threshold.  Oracle-HTN does achieve the
numerically highest mean accuracy on this task (0.710 vs Flat 0.685), but
the effect is small relative to cross-seed variance.  Two factors contribute
to the wide confidence interval.  First, all four models perform well above
chance on tree_formula (0.678--0.710), so the absolute gap between Oracle and
Flat is compressed.  Second, with only 3 seeds the t-test has just 4 degrees
of freedom, severely limiting statistical power for modest effects.

To bring this comparison to significance, future work should either (a) run
a wider seed sweep (10--20 seeds would reduce the standard error of the mean
by roughly 2x), or (b) increase the test set size N beyond 200 to tighten
per-seed accuracy estimates.  Both approaches are straightforward and would
clarify whether Oracle holds a genuine but small edge on this task or whether
all architectures are effectively equivalent once the root-gate information
is provided.

### 6.3 Separation Summary

The separation diagnostic aggregates accuracy across all positive-polarity
tasks versus all negative-polarity tasks for each model family, producing a
single "gap" score that measures how well a model exploits hierarchical
structure when it exists while remaining at chance when it does not.

| Model        | Positive Avg | Negative Avg | Gap    |
|--------------|-------------|--------------|--------|
| Oracle-HTN   | 0.883       | 0.523        | +0.360 |
| Flat         | 0.623       | 0.523        | +0.100 |
| Flat+Aux     | 0.625       | 0.532        | +0.093 |
| Learned-HTN  | 0.612       | 0.523        | +0.089 |

Oracle-HTN's gap of +0.360 is roughly 3.6x larger than the next-best model
(Flat at +0.100).  This is the single most telling number in the benchmark:
it shows that Oracle dramatically amplifies performance on tasks where
hierarchy helps, without inflating performance on tasks where it should not.
The Flat+Aux and Learned-HTN models, despite receiving intermediate
supervision or learning to segment, achieve gaps barely distinguishable from
the vanilla Flat baseline.  The architectural constraint of local-then-global
processing is doing the heavy lifting, not just the auxiliary training signal.
