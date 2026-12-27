# Complexity of Learning Parity: Theory Behind the HAN Benchmark

> **Archived interpretation after accepted #31 (2026-12-26):** The April literature mapping below is historical. In particular, SQ lower bounds require their stated query-model assumptions; a deterministic parity tree's depth/leaves are representational complexity, not a necessary training-sample count. An affine classifier on raw parity inputs differs from a learner using interaction features. The archived 1k/50k grid contrast does not establish exponential efficiency, a general smooth-optimization impossibility or architecture causality. The earlier headings and claimed theorem are retained as historical assertions, not admitted results. See the [source-pinned actor/channel audit](evidence/2026-12-25-actor-channel/audit.md) and [current interpretation](../reports/BENCHMARK_REPORT.md#current-interpretation-and-next-decision).

**Date:** 2026-04-10
**Context:** Theoretical grounding for the experimental results in the HAN
separation benchmark.

> **Reading order:** Start with [`docs/model_internals_deep_dive.md`](https://github.com/yulinl2/HAN/blob/claude/review-and-iterate-u4jmA/docs/model_internals_deep_dive.md)
> for concrete examples and experimental data, then read this document for
> the theoretical framework that explains those results. For the high-level
> story, see the [project README](https://github.com/yulinl2/HAN/blob/claude/review-and-iterate-u4jmA/README.md).

---

## Table of Contents

1. [The Parity Learning Problem](#1-the-parity-learning-problem) — problem definition, our instance
2. [Statistical Query Lower Bounds](#2-statistical-query-sq-lower-bounds) — why SGD fundamentally fails
3. [Neural Networks + SGD](#3-neural-networks--sgd-tight-polynomial-bounds) — tight n^O(k) bounds, phase transitions
4. [Transformers + Chain of Thought](#4-transformers--chain-of-thought) — Oracle-HTN ≈ CoT supervision
5. [Decision Trees and Fourier Analysis](#5-decision-trees-and-fourier-analysis) — why DT works, why linear fails
6. [Learning Parity with Noise](#6-learning-parity-with-noise-lpn) — cryptographic hardness
7. [Decomposition Efficiency Theorem](#7-the-decomposition-efficiency-theorem) — exponential savings formalized
8. [Hierarchical Ensembles](#8-hierarchical-ensembles-composing-weak-models) — MoE, HME, boosting, stacking, co-training
9. [Transformer/LLM Boosting](#9-transformerllm-boosting) — modern instantiations and why boosting can't help here
10. [Theory ↔ Experiment Summary](#10-summary-theory--experiment-mapping) — every finding matched to theory

---

## Overview

The HAN benchmark's core task (tree_parity) is a specific instance of the
**parity learning problem** — one of the most studied problems in
computational learning theory. Our experimental results (Oracle-HTN = 1.000,
Flat Transformer = 0.50, Learned-HTN = 0.50, DT with decomposition = 1.000,
DT without = chance) align precisely with decades of theoretical work.

This document curates the key results and maps them to our findings.

---

## 1. The Parity Learning Problem

**Definition.** Given *n* input bits, the *k*-sparse parity function selects
a hidden subset S ⊂ {1, ..., n} of size k and computes:

```
f_S(x) = XOR(x_i : i ∈ S) = (Σ_{i ∈ S} x_i) mod 2
```

The learner receives (x, f_S(x)) pairs and must identify f_S.

**Our instance.** tree_parity has n ≈ 32 data bits (12 relevant R-bits +
20 noise D-bits) embedded in 90 tokens. The target is:

```
y = XOR(parity(block_1), parity(block_2), parity(block_3), parity(block_4))
  = XOR of k = 12 relevant bits
```

With the Oracle-HTN decomposition, this reduces to 4 independent 3-bit
parity subproblems plus a 4-bit aggregation — dramatically easier.

---

## 2. Statistical Query (SQ) Lower Bounds

### The SQ Model

**Kearns (1998).** The Statistical Query model restricts a learner to asking
questions of the form "what is E[φ(x, y)]?" rather than seeing individual
examples. The key measure is the **SQ dimension**: the maximum number of
nearly-uncorrelated target functions.

> **Theorem (Kearns 1998).** The SQ dimension of the class of all n-bit
> parities is 2^n - 1. Any SQ algorithm requires either 2^Ω(n) queries or
> tolerance 2^{-Ω(n)} to learn parity.

### Why This Matters for SGD

SGD on population loss is an SQ algorithm — each gradient step computes an
expectation over the data distribution. Therefore:

> SGD on any architecture (including transformers) requires **exponentially
> many steps** to learn arbitrary parity, unless it exploits finite-sample
> structure that the SQ model forbids.

**Our finding:** Flat Transformer ≈ 0.50 after 40 epochs on 1000 examples.
The SQ bound says it would need ~2^12 ≈ 4096 effective queries just for
the 12-bit parity, far exceeding our training budget.

**Citation:** Kearns, M. "Efficient noise-tolerant learning from statistical
queries." *JACM* 45(6), 1998.

---

## 3. Neural Networks + SGD: Tight Polynomial Bounds

### SGD Learns Parities Near the Computational Limit

**Barak, Edelman, Goel, Kakade, Malach, Zhang (NeurIPS 2022).** SGD on
neural networks (including two-layer nets) learns k-sparse parity on n bits
with the following complexity:

> **Theorem (Barak et al. 2022).** SGD on a neural network learns k-sparse
> parity on n bits in **n^O(k)** samples and iterations. This nearly matches
> the correlational SQ (CSQ) lower bound of **n^Ω(k)**.

Key properties of the learning dynamics:
- **Hidden progress:** Loss remains flat for n^Θ(k) steps, then drops
  abruptly to zero in a sharp phase transition.
- **Sequential coordinate discovery:** SGD finds the k relevant bits one
  at a time, each taking ~n^O(1) additional steps.

**Our finding:** For tree_parity, k = 12 and n ≈ 90. The predicted sample
complexity is 90^O(12) — astronomically large. Even with k = 4 (if we
could somehow reduce to block parities), we'd need 90^O(4) ≈ 10^8 steps.
This explains why 40 epochs × 1000 examples is nowhere near sufficient.

**Citation:** Barak, B., Edelman, B.L., Goel, S., Kakade, S., Malach, E.,
Zhang, C. "Hidden Progress in Deep Learning: SGD Learns Parities Near the
Computational Limit." *NeurIPS 2022.* arXiv:2207.08799.

### Leap Complexity: A Precise Characterization

**Abbe, Boix-Adsera, Misiakiewicz (COLT 2022, 2023).** Introduced **leap
complexity** as a precise measure of SGD difficulty for sparse functions.

> **Definition.** The leap of a function f is the minimum over all orderings
> of its support coordinates of the maximum "jump" in complexity at each
> step of the sequential learning process.

> **Theorem (Abbe et al. 2023).** For SGD on two-layer networks:
> - Time complexity = Θ̃(n^{max(Leap(f), 2)})
> - For k-XOR (parity): **Leap = k**, so time = **Θ̃(n^k)**
> - k-parity does NOT satisfy the "merged-staircase property" needed
>   for O(n) sample efficiency

The learning dynamics follow a **saddle-to-saddle trajectory**: the network
sequentially escapes k saddle points, each corresponding to discovering one
more relevant coordinate.

**Citation:** Abbe, E., Boix-Adsera, E., Misiakiewicz, T. "SGD learning
on neural networks: leap complexity and saddle-to-saddle dynamics."
*COLT 2023.* arXiv:2302.11055.

---

## 4. Transformers + Chain of Thought

### The Theoretical Analog of Oracle-HTN

**Kim & Suzuki (ICLR 2025).** "Transformers Provably Solve Parity
Efficiently with Chain of Thought."

> **Theorem (Kim & Suzuki 2025).**
> - **Without** intermediate supervision: any finite-precision gradient
>   method requires **exponential** iterations to learn parity.
> - **With** chain-of-thought supervision (intermediate parity labels
>   provided during training): a 1-layer transformer learns parity in a
>   **single gradient step** under teacher forcing.
> - Without teacher forcing but with verification data: learning remains
>   efficient (polynomial).

**Mapping to our benchmark:**

| Kim & Suzuki setting | Our benchmark equivalent |
|---|---|
| No CoT, no intermediate labels | Flat Transformer (0.50) |
| CoT with teacher forcing | Oracle-HTN (1.000) |
| CoT without teacher forcing | Learned-HTN (0.50) — must discover intermediates |

The Oracle-HTN's intermediate targets (block parities) are exactly the
chain-of-thought supervision that collapses exponential → polynomial
complexity. The Learned-HTN fails because discovering these intermediates
without supervision is itself exponentially hard.

**Citation:** Kim, J. & Suzuki, T. "Transformers Provably Solve Parity
Efficiently with Chain of Thought." *ICLR 2025.* arXiv:2410.08633.

---

## 5. Decision Trees and Fourier Analysis

### Decision Tree Complexity of k-XOR

**Standard result.** A decision tree computing XOR of k specified bits
requires:
- **Depth:** exactly k (must query every relevant bit)
- **Size:** 2^k - 1 internal nodes (complete binary tree)
- **Sample complexity:** O(2^k) to populate all leaves

With decomposition into B blocks of m bits each:
- **Per-block depth:** m
- **Aggregation depth:** B
- **Total effective depth:** max(m, B)
- **Sample complexity:** O(2^{max(m,B)})

**Our finding (tree_parity, k=12, B=4 blocks, m=3 bits/block):**

| Representation | Effective k | Predicted O(2^k) | Empirical threshold |
|---|---|---|---|
| 4 block parities | 4 | O(16) | 1k examples suffices |
| 12 R-bits | 12 | O(4096) | ~50k needed |
| 32 data bits | 12 + noise | O(4096+) | ~50k needed |

The match between theory and experiment is precise.

### Fourier Analysis of Parity

**Kushilevitz & Mansour (SIAM J. Comput. 1993).** Decision trees of size s
have Fourier spectra concentrated on at most s non-zero coefficients.

Key insight for parity: the k-XOR function has a **single** non-zero Fourier
coefficient, at level k:

```
f̂_S(T) = { 1  if T = S
           { 0  otherwise
```

This means:
- All Fourier weight is at the highest level — no low-order approximation
  exists
- Linear models (which capture level-1 Fourier coefficients) get zero
  signal — explaining why LogReg ≈ 0.50
- Any model must capture level-k interactions to succeed

**Citation:** Kushilevitz, E. & Mansour, Y. "Learning decision trees using
the Fourier spectrum." *SIAM J. Comput.* 22(6), 1993.

---

## 6. Learning Parity with Noise (LPN)

**Blum, Kalai, Wasserman (JACM 2003).** When labels are corrupted by noise
(each label flipped with probability η < 1/2):

> **Theorem (BKW 2003).** The best known algorithm for learning n-bit
> parity with noise runs in time **2^{O(n/log n)}** — slightly
> subexponential. For k-sparse parity with noise, polynomial time is
> achievable when k = O(log n · log log n).

LPN is a candidate for **post-quantum cryptographic** hardness assumptions.
The fact that our benchmark task is closely related to a cryptographic
hardness assumption underscores that this is a genuinely hard problem for
algorithmic discovery — not merely a matter of more compute.

**Citation:** Blum, A., Kalai, A., Wasserman, H. "Noise-tolerant learning,
the parity problem, and the statistical query model." *JACM* 50(4), 2003.

---

## 7. The Decomposition Efficiency Theorem

### Informal Statement

For compositional functions with hierarchical structure, providing the
decomposition converts exponential sample complexity into polynomial.

### Formal Version

Consider a target function with *d* levels of hierarchy, branching
factor *b*, and *m* features per leaf group:

| Approach | Sample complexity | Time complexity |
|---|---|---|
| Monolithic (no decomposition) | O(2^{b^d · m}) or n^Ω(b^d · m) | Exponential |
| Hierarchical (oracle boundaries) | O(d · 2^{b·m}) or d · n^O(b·m) | Polynomial per level |
| **Efficiency ratio** | **Exponential in depth d** | **Exponential in depth d** |

For tree_parity (d=2, b=4 at root, m=3 bits per block):

```
Without decomposition:  O(2^{4×3}) = O(2^12) = 4096 examples
With decomposition:     O(2^4 + 4·2^3) = O(16 + 32) = 48 examples
Ratio:                  85× (exponential in composition depth)
```

### Connection to the HAN Thesis

This theorem is the formal backbone of the HAN separation claim:

1. **Positive tasks** have compositional structure → hierarchy provides
   exponential savings
2. **Negative controls** lack compositional structure → hierarchy provides
   no benefit (there's nothing to decompose)
3. The **gap** between Oracle-HTN and Flat measures the value of decomposition
4. The **gap** between Oracle-HTN and Learned-HTN measures the cost of
   discovering decomposition via gradient descent

---

## 8. Hierarchical Ensembles: Composing Weak Models

The HAN architecture — weak local models composed via a coordination
layer — belongs to a family of hierarchical ensemble methods. Understanding
where HAN sits in this landscape clarifies what's novel and what's inherited.

### 8.1 Boosting: Sequential Composition over Same Input

**AdaBoost (Freund & Schapire, 1997).** Composes T weak learners (each
barely better than chance) via re-weighted sequential training.

> **Boosting Theorem (Schapire 1990).** Any weak learner with accuracy
> ≥ 0.5 + γ can be boosted to arbitrarily high accuracy. The ensemble
> error drops as exp(-2γ²T).

**Gradient Boosting (Friedman, 2001).** Each weak learner fits the
*residual* of the previous ensemble — gradient descent in function space.
Modern variants: XGBoost, LightGBM, CatBoost.

**Connection to HAN:** Boosting composes weak models *sequentially over the
same input*. HAN composes weak models *in parallel over different input
partitions*. Boosting can solve tree_parity (our GBT achieves 1.000 with
50k examples) because each round can correct one more bit of the XOR. But
boosting provides no spatial decomposition — it doesn't reduce interaction
order, just adds depth.

### 8.2 Stacking: Hierarchical Meta-Learning

**Stacked Generalization (Wolpert, 1992).** A multi-level architecture:

- Level 0: Train K diverse base models on the data
- Level 1: Train a meta-learner on the base models' *outputs*
- Extensible to arbitrary depth (level 2 stacks on level 1, etc.)

This is the closest classical analog to HAN:

| Stacking | HAN |
|---|---|
| Level-0 base models | LocalAgents |
| Meta-learner | GlobalAggregator |
| Every base model sees full input | Each LocalAgent sees only its segment |

Key difference: stacking's decomposition is *functional* (different model
types on same input), while HAN's is *spatial* (same model type on different
input partitions). The spatial decomposition is what provides the exponential
sample complexity reduction (Section 7).

### 8.3 Mixture of Experts: Gated Routing

**Mixture of Experts (Jacobs, Jordan, Nowlan, Hinton, 1991).** N expert
networks plus a gating network that routes each input to expert(s).
Output = weighted sum of expert outputs. Trained end-to-end via EM or
gradient descent.

**Hierarchical Mixture of Experts (Jordan & Jacobs, 1994).** Tree-structured
gating: the top gate splits into subtrees, each subtree has its own gate,
leaves are experts. Trained via EM.

> **HME is the most direct precursor to Learned-HTN.** The parallels are
> exact:

| HME (1994) | Learned-HTN |
|---|---|
| Tree-structured gating | Gumbel-softmax segment router |
| Expert networks at leaves | LocalAgent per segment |
| Top-level combination | GlobalAggregator |
| EM training | Gradient descent + Gumbel-softmax |
| Soft routing | Soft routing |

**And the same failure mode.** HME was known to struggle when experts need
to specialize on *disjoint input regions* rather than *different function
modes*. Soft gating tends toward uniform mixing — the exact degeneration
our Learned-HTN exhibits. Jordan & Jacobs (1994) noted this and proposed
hard splits, which never fully solved the problem for gradient-based
training.

**Switch Transformer (Fedus, Zoph, Shazeer, 2022).** The modern scaled-up
MoE: sparse top-1 routing with load-balance loss (which our Learned-HTN
also uses). Sidesteps the routing problem via enormous scale and heuristic
balancing, not fundamental solutions.

### 8.4 Random Subspace / Feature Bagging

**Random Subspace Method (Ho, 1998).** Each base model sees a *random
subset of features*. The ensemble aggregates across models with different
feature views.

This IS spatial decomposition — but random rather than structural. It works
when useful features are spread uniformly, but fails on tree_parity because
random feature partitions don't align with block structure. This is
empirical evidence that structured decomposition (oracle boundaries) is
essential — random decomposition is insufficient.

### 8.5 Multi-View Learning and Co-Training

**Co-Training (Blum & Mitchell, 1998).** Input is split into multiple
"views" (feature subsets), each assumed *sufficient* for the task. Separate
models train on each view and teach each other on unlabeled data.

Co-training's **sufficiency assumption** maps to the HAN thesis's "sufficient
compositional summary" condition. The difference: co-training assumes each
view is sufficient for the *full* task, while HAN assumes each segment is
sufficient for a *local subtask* that composes into the global answer.

### 8.6 Cascade / Rejection Classifiers

**Viola-Jones Cascade (2001).** Chain of increasingly complex weak
classifiers. Each stage rejects easy negatives; only hard examples reach
deeper stages. Hierarchical in *depth* (sequential filtering), not in
*spatial decomposition*.

### 8.7 The Taxonomy

| Method | Input decomp. | Routing | How weak → strong |
|---|---|---|---|
| Boosting | None (same input) | Sequential | Residual fitting |
| Bagging / RF | None (data subsets) | Parallel vote | Variance reduction |
| Stacking | Functional | Learned meta-model | Complementary errors |
| **MoE / HME** | **Learned spatial** | **Learned gating** | **Specialization** |
| Random Subspace | Random spatial | Random | Feature diversity |
| Co-Training | Given views | Mutual teaching | View sufficiency |
| Cascade | None | Sequential reject | Easy-first filtering |
| **Oracle-HTN** | **Structural spatial** | **Given** | **Compositional summaries** |
| **Learned-HTN** | **Learned spatial** | **Learned (Gumbel)** | **Fails (≈ flat)** |

### 8.8 The Critical Observation

Every method that successfully composes weak models either:

**(a)** Does not decompose the input (boosting, bagging) — sidesteps
routing entirely, but loses the exponential sample efficiency of
decomposition.

**(b)** Has the decomposition given or random (Oracle-HTN, co-training,
random subspace) — gets the benefit of decomposition but requires
structural knowledge from outside the learning process.

**(c)** Learns routing at enormous scale with heuristics (Switch Transformer,
GShard) — works in practice via load-balance tricks and massive
overparameterization, but doesn't solve routing fundamentally.

No established method learns spatial decomposition end-to-end from task loss
alone at small scale. This is the HAN benchmark's central finding:
**the routing problem is not an implementation gap — it is a fundamental
computational barrier** (Section 3), and it was already visible in the
HME literature 30 years ago.

---

## 9. Transformer/LLM Boosting

Can the boosting paradigm — sequential composition of weak learners — be
applied with transformers or LLMs as base models? Several recent papers
explore this, but none solve the routing problem that HAN exposes.

### 9.1 Direct Boosting with LLM Weak Learners

**PromptBoosting (Hou et al., ICML 2023).** The cleanest instantiation.
Applies classical AdaBoost where each weak learner is a frozen LLM with a
different verbalizer (label-word mapping). Re-weights examples each round.
Achieves strong few-shot classification with ~10 forward passes. This is
textbook boosting with LLM prompts as the weak learner family.

**Gradient-Boosted Neural Networks (Badirli et al., ICLR 2020).** Trains
neural networks as weak learners in a gradient boosting framework — each
network fits the residual of the previous ensemble. Not transformer-specific
but the framework generalizes.

### 9.2 Implicit Boosting: Sequential LLM Refinement

**Self-Refine (Madaan et al., NeurIPS 2023).** LLM generates → critiques →
refines, iteratively. Each iteration targets the "residual" (errors
identified by the critique step). Structurally analogous to boosting
without explicit re-weighting.

**Mixture-of-Agents (Together AI, 2024).** Multiple LLMs in layers: layer
*i*'s agents see layer *i-1*'s outputs and refine. The sequential
correction structure directly parallels boosting rounds, though combination
is via LLM synthesis rather than weighted voting.

**FrugalGPT (Chen et al., 2023).** LLM cascade: queries cheap models first,
escalates to expensive ones when confidence is low. Related to boosting's
sequential correction via confidence-based routing (cf. Viola-Jones cascades,
Section 8.6).

### 9.3 Ensemble / Voting (Closer to Bagging)

**LLM-Blender (Jiang et al., ACL 2023).** PairRanker scores outputs from
multiple LLMs, GenFuser combines top candidates. More like stacking than
boosting — no sequential residual fitting.

**Self-Consistency (Wang et al., 2023).** Sample multiple chain-of-thought
reasoning paths, take majority vote. This is bagging (parallel, equal
weight), not boosting (sequential, re-weighted). Weighted variants
approach boosting territory but lack the theoretical guarantees.

### 9.4 The Residual Stream: Transformers as Internal Boosting

An elegant structural observation: **a transformer already IS a boosted
ensemble internally.**

Each layer adds a residual correction to the hidden state:

```
h_{l+1} = h_l + Attention(h_l) + FFN(h_l)
```

Veit et al. (2016) showed ResNets behave like ensembles of shallow
networks. Huang et al. (2018) formalized this: training residual blocks
sequentially is theoretically equivalent to functional gradient boosting.
Each transformer layer is a "boosting round" that makes an incremental
correction to the residual stream.

Our 2-layer flat transformer is, in this view, already a 2-round boosted
ensemble — and it still achieves 0.50. Two rounds of boosting are not
enough for 12-bit XOR.

### 9.5 Why Boosting Can't Help on tree_parity

Classical boosting theory (Schapire 1990) guarantees:

> If a weak learner achieves accuracy ≥ 0.5 + γ for some γ > 0, then
> T rounds of AdaBoost achieve error ≤ exp(-2γ²T).

But on tree_parity, our flat transformer achieves **exactly 0.50** — the
weak learning assumption is violated. The base model has zero edge over
random guessing. This isn't a weak learner — it's a trivial learner.

**You can't boost a coin flip.**

The reason traces back to the SQ lower bound (Section 2): XOR has no
low-order Fourier component that gradient-based training can detect. No
amount of re-weighting changes this — re-weighting shifts the data
distribution, but XOR remains invisible to smooth optimization under
*any* distribution (this is the key SQ insight).

What CAN help is **decomposition** (Oracle-HTN, DT with block parities) —
which doesn't boost the same weak model on the same problem, but changes
the problem structure so each local model faces a tractable subproblem
where the weak learning assumption IS satisfied.

### 9.6 The Taxonomy Updated

| Method | Base model | Composition | Helps on tree_parity? |
|---|---|---|---|
| AdaBoost + DT stumps | Decision stump | Sequential reweight | No (stumps can't beat 0.50 on XOR) |
| XGBoost + full DT | Decision tree | Sequential residual | Yes (with enough data, ~50k) |
| PromptBoosting | Frozen LLM | Sequential reweight | Only if LLM already has edge |
| Self-Refine | Single LLM | Iterative critique | Only if LLM understands task |
| Mixture-of-Agents | Multiple LLMs | Layered refinement | Only if LLMs bring structural knowledge |
| **Oracle-HTN** | **LocalAgent** | **Parallel + aggregate** | **Yes (decomposes the problem)** |

The pattern: boosting helps when the base model has *some* edge (γ > 0).
For parity/XOR, achieving that edge requires either discrete splits (DT)
or structural knowledge (LLM pre-training, oracle boundaries). Smooth
gradient-trained models on raw features have γ = 0 — boosting is powerless.

---

## 10. Summary: Theory ↔ Experiment Mapping

| Theoretical result | Prediction | Our experiment | Match? |
|---|---|---|---|
| SQ lower bound (Kearns 1998) | SGD needs 2^Ω(k) queries for k-parity | Flat Transformer ≈ 0.50 | Yes |
| SGD near-optimal (Barak et al. 2022) | n^O(k) samples, with phase transition | No phase transition in 40 epochs | Yes (budget too small) |
| Leap complexity (Abbe et al. 2023) | Leap(k-XOR) = k → n^k time | 90^12 ≫ 40×1000 | Yes |
| CoT collapses complexity (Kim & Suzuki 2025) | Polynomial with intermediate supervision | Oracle-HTN = 1.000 with 1k | Yes |
| No CoT → exponential (Kim & Suzuki 2025) | Exponential without intermediates | Learned-HTN ≈ 0.50 | Yes |
| DT depth = k for k-XOR | DT(12 bits) needs depth 12, O(2^12) data | DT reaches 1.000 at n=50k | Yes |
| DT(4 parities) needs depth 4 | O(2^4) = 16 examples sufficient | DT = 1.000 at n=1k | Yes |
| XOR has zero level-1 Fourier weight | Linear models get no signal | LogReg ≈ 0.50 at all feature levels | Yes |
| LPN hardness (BKW 2003) | Parity with noise is crypto-hard | Task structure is inherently hard | Yes |

Every experimental finding has a corresponding theoretical explanation.
The benchmark is not just an empirical observation — it's a controlled
instantiation of well-understood computational learning theory.

---

## References

1. Kearns, M. "Efficient noise-tolerant learning from statistical queries."
   *JACM* 45(6), 1998.

2. Barak, B., Edelman, B.L., Goel, S., Kakade, S., Malach, E., Zhang, C.
   "Hidden Progress in Deep Learning: SGD Learns Parities Near the
   Computational Limit." *NeurIPS 2022.* arXiv:2207.08799.

3. Abbe, E., Boix-Adsera, E., Misiakiewicz, T. "SGD learning on neural
   networks: leap complexity and saddle-to-saddle dynamics." *COLT 2023.*
   arXiv:2302.11055.

4. Abbe, E., Boix-Adsera, E., Misiakiewicz, T. "The merged-staircase
   property: a necessary and nearly sufficient condition for SGD learning of
   sparse functions on two-layer neural networks." *COLT 2022.*
   arXiv:2202.08658.

5. Kim, J., Suzuki, T. "Transformers Provably Solve Parity Efficiently with
   Chain of Thought." *ICLR 2025.* arXiv:2410.08633.

6. Daniely, A., Malach, E. "Learning Parities with Neural Networks."
   *NeurIPS 2020.* arXiv:2002.07400.

7. Blum, A., Kalai, A., Wasserman, H. "Noise-tolerant learning, the parity
   problem, and the statistical query model." *JACM* 50(4), 2003.

8. Kushilevitz, E., Mansour, Y. "Learning decision trees using the Fourier
   spectrum." *SIAM J. Comput.* 22(6), 1993.

9. Schapire, R.E. "The Strength of Weak Learnability." *Machine Learning*
   5(2), 1990.

10. Freund, Y., Schapire, R.E. "A Decision-Theoretic Generalization of
    On-Line Learning and an Application to Boosting." *JCSS* 55(1), 1997.

11. Friedman, J.H. "Greedy Function Approximation: A Gradient Boosting
    Machine." *Annals of Statistics* 29(5), 2001.

12. Wolpert, D.H. "Stacked Generalization." *Neural Networks* 5(2), 1992.

13. Jacobs, R.A., Jordan, M.I., Nowlan, S.J., Hinton, G.E. "Adaptive
    Mixtures of Local Experts." *Neural Computation* 3(1), 1991.

14. Jordan, M.I., Jacobs, R.A. "Hierarchical Mixtures of Experts and the
    EM Algorithm." *Neural Computation* 6(2), 1994.

15. Fedus, W., Zoph, B., Shazeer, N. "Switch Transformers: Scaling to
    Trillion Parameter Models with Simple and Efficient Sparsity."
    *JMLR* 23(120), 2022.

16. Ho, T.K. "The Random Subspace Method for Constructing Decision Forests."
    *IEEE TPAMI* 20(8), 1998.

17. Blum, A., Mitchell, T. "Combining Labeled and Unlabeled Data with
    Co-Training." *COLT 1998.*

18. Viola, P., Jones, M. "Rapid Object Detection using a Boosted Cascade of
    Simple Features." *CVPR 2001.*

19. Hou, Y., et al. "PromptBoosting: Black-Box Text Classification with
    Ten Forward Passes." *ICML 2023.*

20. Badirli, S., et al. "Gradient Boosting Neural Networks: GrowNet."
    *arXiv:2002.07971, 2020.*

21. Madaan, A., et al. "Self-Refine: Iterative Refinement with
    Self-Feedback." *NeurIPS 2023.* arXiv:2303.17651.

22. Jiang, D., et al. "LLM-Blender: Ensembling Large Language Models with
    Pairwise Ranking and Generative Fusion." *ACL 2023.* arXiv:2306.02561.

23. Wang, X., et al. "Self-Consistency Improves Chain of Thought Reasoning
    in Language Models." *ICLR 2023.* arXiv:2203.11171.

24. Veit, A., Wilber, M., Belongie, S. "Residual Networks Behave Like
    Ensembles of Relatively Shallow Networks." *NeurIPS 2016.*
    arXiv:1605.06431.

25. Huang, F., et al. "Learning Deep ResNet Blocks Sequentially using
    Boosting Theory." *ICML 2018.* arXiv:1706.04964.
