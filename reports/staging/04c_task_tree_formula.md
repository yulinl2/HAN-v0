### Tree Formula -- Gate-Diverse Circuit Evaluation (Positive Case 3)

**Motivation.**
Tree Formula is the most *general* positive-case task in the benchmark. It
subsumes Tree Parity (which uses only XOR gates with binary leaves) by allowing
arbitrary Boolean gates (AND, OR, XOR, NAND, MAJ) at each internal node. The
scientific purpose is twofold: (1) gate diversity forces the model to learn
gate-specific summarisation rather than a single reduction rule, and
(2) evaluating subtrees of variable depth tests whether hierarchical models
compositionally generalise the recursive evaluation procedure.

**Compositional structure.**
A rooted tree T with random-bit leaves L and internal gate-nodes G:

    For each internal node g with children c_1, ..., c_k:
        value(g) = gate_g(value(c_1), ..., value(c_k))

Summary type: subtree evaluation value (1 bit).

**Configuration:** `tree_depth=3, branching_factor=2, xor_fraction=0.3`.
Training set: 1000 examples, test set: 200. Average input length: 64 tokens.
Label balance: 500/500 (train), 101/99 (test) -- perfectly balanced.

| Model | Accuracy (mean +/- 95% CI) | Params | Active-State Tokens |
|---|---|---|---|
| Oracle HTN | **0.710 +/- 0.033** | 158,692 | 64 |
| Flat+Aux | 0.687 +/- 0.014 | 158,916 | 64 |
| Flat Transformer | 0.685 +/- 0.076 | 124,610 | 64 |
| Learned HTN | 0.678 +/- 0.052 | 219,372 | 64 |

**Key audit.** Labels are perfectly balanced. The oracle's advantage over flat
is small (+2.5 percentage points) and the confidence intervals overlap
substantially. All models show high seed variance, reflecting the inherent
difficulty of gate-diverse evaluation.

**Discussion.**
The oracle scores 71.0% -- the best model, but not by a statistically
significant margin (Oracle vs Flat: diff = +0.025, p = 0.2617, ns). Three
factors limit the oracle's performance: (a) Gate diversity -- five different
gate types (AND, OR, XOR, NAND, MAJ) require gate-specific aggregation logic,
and with 1000 examples split across 5 gates, each gate-value combination
receives roughly 100 training examples. (b) Depth-2 subtrees have complex
internal structure that the local agent must fully evaluate. (c) This is the
most general positive task, deliberately trading clean compositional separation
for breadth of coverage.

A key practical lesson emerged during development. Before fixing a root-gate
bug, the oracle scored 0.57 (the *worst* model), because the root gate identity
was not included in the segment information passed to the aggregator. After
exposing the root gate as a segment, the oracle rose to 0.71 (the *best*
model). This illustrates that the oracle decomposition must expose ALL
compositionally relevant information; omitting even a single piece of global
context can negate the hierarchical advantage entirely.

**Plot reference:** See `fig1_accuracy_overview.png`, `fig2_training_curves.png`.
