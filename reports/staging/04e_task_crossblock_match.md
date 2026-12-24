### Cross-Block Matching -- Negative Control

**Motivation.** The positive-case tasks share a key structural property: each block can compute a small, self-contained summary that feeds into a global aggregation step. Cross-block matching tests what happens when this property is absent. The target depends on a hidden random perfect matching between blocks -- block i's contribution is determined by which *other* block it is paired with, and the pairing is never revealed to the model. The relevant information is inherently relational, living in the joint content of two blocks chosen by a secret permutation.

**Why no local summary exists.** The interaction rule (`popcount_mod3`) computes a value from each matched pair, and the final label is the XOR of all pair results. A useful summary for block i would need to anticipate every possible partner, but the pairing is drawn uniformly at random per instance. A 32-dimensional summary vector cannot encode the full block content needed for an arbitrary partner, so the hierarchical bottleneck discards exactly what matters. Even the flat model cannot learn the hidden matching from 1000 examples with 8 blocks (8! = 40,320 possible matchings).

**Configuration.** `num_blocks=8`, `block_size=8`, `interaction_rule=popcount_mod3`, `n_train=1000`, `n_test=200`.

| Model | Accuracy (mean +/- 95% CI) | Params |
|---|---|---|
| Oracle-HTN | 0.510 +/- 0.011 | 173,604 |
| Flat Transformer | 0.510 +/- 0.011 | 139,522 |
| Flat+Aux | 0.523 +/- 0.017 | 173,828 |
| Learned-HTN | 0.510 +/- 0.011 | 234,284 |

**Key audit.** Oracle vs Flat: diff = 0.000, p = 1.000 (ns). All four models hover at chance level (~0.51 on a balanced binary task). Training losses plateau near log(2) = 0.693, confirming that no model extracts any signal. The Flat+Aux model shows a tiny numerical edge (0.523) that falls well within noise -- its wider confidence interval reflects instability, not learning.

**Discussion.** This is not a failure of the benchmark -- it is one of its most important findings. Without a negative control, the positive results on compositional tasks could be dismissed with "hierarchy always helps by regularizing the model." Cross-block matching refutes that objection directly: hierarchy provides zero benefit when the task lacks compositional local summaries. The perfect equality (diff = 0.000, p = 1.000) is exactly the outcome predicted by the thesis. The failure is *structural* -- the hidden matching makes per-block summaries uninformative regardless of data or compute. This confirms criterion 3 of the benchmark: the hierarchical advantage is conditional, not universal.

**Plot reference.** See `fig1_accuracy_overview.png`, `fig3_separation_diagnostic.png`.
