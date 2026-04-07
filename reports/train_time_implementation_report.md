# HTN Train-Time Benchmark: Scientific Analysis

**Date:** 2026-04-07
**Branch:** `claude/han-separation-benchmark-7xscd`
**Track:** Theory / Separation (train-time proxy)

---

## 0. Terminology

| Term | Meaning |
|------|---------|
| **HAN** | Hierarchical Agentic Network — test-time coordination of frozen agents. The project's theoretical target. |
| **HTN** | Hierarchical Transformer Network — train-time, end-to-end neural proxy. What this benchmark implements. |
| **Oracle-HTN** | HTN with ground-truth segment boundaries provided. |
| **Learned-HTN** | HTN that discovers segmentation via Gumbel-softmax. |

---

## 1. Experiment Setup

### 1.1 Models

| Model | Parameters (range) | What it receives | What learns |
|-------|--------------------|------------------|-------------|
| Flat Transformer | 81–193K | Flat token sequence | Everything end-to-end |
| Flat + Auxiliary | 107–219K | Flat tokens + intermediate labels | Same + auxiliary CE loss (weight 0.5) |
| Oracle-HTN | 24–80K | Pre-segmented input + per-segment labels | Two-level hierarchy (LocalAgent → summary → GlobalAggregator) |
| Learned-HTN | 63–176K | Flat token sequence (no oracle info) | Same hierarchy + Gumbel-softmax routing |

Parameter counts vary by task because vocab size depends on the task's symbol set.

### 1.2 Tasks

| Task | Type | Local Summary | Avg Tokens | Vocab |
|------|------|---------------|------------|-------|
| Tree Parity | positive | Block parity (1 bit) | 90 | 82 |
| Segmented Addition | positive | (partial_sum, carry_out) | 15 | 342 |
| Tree Formula | positive | Subtree value (1 bit) | 64 | 114 |
| Sparse Certificate | positive | Certificate valid? (bool) | 488 | 1835 |
| Cross-Block Match | negative | N/A | 66 | 345 |
| Global Hash | negative | N/A | 145 | 160 |

### 1.3 Training Configuration

| Parameter | Value |
|-----------|-------|
| Training examples | 100 per task |
| Test examples | 50 per task |
| Epochs | 10 |
| Batch size | 32 |
| Learning rate | 1e-3 (AdamW) |
| LR schedule | Cosine annealing |
| Gradient clipping | Max norm 1.0 |
| Device | CPU |
| Wall time | ~32 minutes |

---

## 2. Results

### 2.1 Best Test Accuracy

![Figure 1: Best test accuracy by task and model](plots/fig1_accuracy_overview.png)

| Task | Flat | Flat+Aux | Oracle-HTN | Learned-HTN | Chance |
|------|------|----------|------------|-------------|--------|
| tree_parity | 0.50 | 0.50 | **0.58** | 0.50 | 0.50 |
| segmented_addition | **1.00** | **1.00** | **1.00** | **1.00** | ~0.00 |
| tree_formula | 0.52 | **0.60** | 0.48 | 0.48 | 0.50 |
| sparse_certificate | 0.56 | **0.58** | 0.54 | 0.44 | 0.50 |
| crossblock_match | **0.58** | 0.56 | 0.54 | 0.54 | 0.50 |
| global_hash | 0.56 | 0.56 | 0.56 | 0.56 | 0.50 |

### 2.2 Statistical Context

With n=50 test examples, the 95% confidence interval for a coin flip (p=0.5) is **[0.361, 0.639]**. This means:

> **Every accuracy value in the table above — except segmented_addition — is statistically indistinguishable from chance.**

The reported "0.58" for Oracle-HTN on tree_parity, or "0.60" for Flat+Aux on tree_formula, could easily arise from random label assignment. At n=50, you need accuracy above **0.64** to reject the null hypothesis that the model is guessing.

**Tasks where any model exceeds the chance CI:**
- Segmented addition: 4/4 models (1.00)
- All other tasks: 0/4 models

This is the single most important finding. The previous report treated sub-CI fluctuations as signals ("Oracle-HTN shows 0.58 vs 0.50"). They are not.

---

## 3. What the Data Actually Shows

### 3.1 Segmented Addition: Solved, But Uninformative at This Scale

All 4 models reach 100% test accuracy by epoch 0–1. The task (16-bit addition with 4-bit chunks, 100 training examples) is too easy.

But the **loss curves** are informative (Figure 5):

![Figure 5: Convergence speed on segmented addition](plots/fig5_convergence_speed.png)

| Model | Test loss at epoch 0 | Test loss at epoch 9 | Convergence speed |
|-------|---------------------|---------------------|-------------------|
| Flat | 0.104 | 0.001 | Fastest |
| Learned-HTN | 0.310 | 0.026 | Fast |
| Flat+Aux | 0.093 | 0.001 | Fast (test), slow (train, due to aux loss) |
| Oracle-HTN | 0.460 | 0.030 | Slowest |

Flat Transformer converges fastest because it has the most parameters (97K) and sees all tokens at once. Oracle-HTN converges slowest despite having the "correct" architecture — the summary bottleneck (dim=16) and the auxiliary loss initially push it away from the optimum. By epoch 9, all test losses are near zero, but the relative ordering tells us something: at this trivially small scale, the hierarchical inductive bias is overhead, not advantage.

**This task will only become diagnostic under length extrapolation** (e.g., train on 16-bit, test on 64-bit or 128-bit). The flat model's quadratic attention cost and the hierarchical model's linear segment-wise cost should diverge.

### 3.2 Tree Parity: Complete Failure Across the Board

All models stuck at chance. Loss never drops below ~0.693 (= −ln 0.5), the theoretical minimum for a random binary classifier.

![Figure 2: Training loss curves](plots/fig2_training_curves.png)

This is expected. XOR parity is a known hard problem for gradient descent:
- The loss surface has exponentially many saddle points
- Local gradients provide almost no directional information
- With only 100 examples and 10 epochs, no model architecture can overcome this

The "0.58" for Oracle-HTN at epoch 0 is its *first* evaluation after random initialization — not a learned signal. By epoch 9, Oracle-HTN is at 0.46 (worse than chance, consistent with noise).

**What would change the picture:** 1000+ examples, 50+ epochs, or a curriculum that explicitly trains block parity first.

### 3.3 Tree Formula: Overfitting, Not Learning

![Figure 4: Generalisation gap](plots/fig4_overfitting_diagnostic.png)

The Flat Transformer shows a classic overfitting signature on tree_formula:
- Train loss decreases: 0.714 → 0.654
- Test loss *increases*: 0.734 → 0.797
- Train accuracy reaches 0.64, but test accuracy stays at 0.48

The model is memorising training examples. With 83K parameters and only 100 training examples (ratio: 830 params/example), this is expected.

Flat+Aux (0.60 best test) has a flatter generalisation gap because the auxiliary loss acts as a regulariser — it forces the model to predict intermediate states, which constrains the hypothesis space. But even this "best" result (0.60) is within the chance CI.

Oracle-HTN and Learned-HTN are stuck at 0.48 — below chance. With only 25–65K parameters, less capacity, and a restrictive summary bottleneck (dim=16), they can't even memorise.

### 3.4 Sparse Certificate: Longest Inputs, Worst HTN Performance

Sparse certificate has the longest inputs (avg 488 tokens, vocab 1835). Oracle-HTN has 80K params here (driven up by the large embedding), yet achieves only 0.44 — below chance.

The problem: each document is ~61 tokens, and the LocalAgent (32-dim, 1 layer) must compress this into a 16-dim summary. The checksum verification rule requires the model to (a) find the `a`, `b`, and `tag` fields, (b) compute `tag == (a+b) mod 10`, (c) check key consistency — all within a tiny transformer operating on 61 tokens, with the result squeezed through a 16-dim bottleneck. This is too much compression for too little capacity.

Meanwhile, the Flat Transformer (193K params) can attend globally and reaches 0.56 — still within the chance CI but higher than HTN.

**This reveals a real architectural issue:** the summary bottleneck that should help (by forcing local compression) actually hurts at small scale because the local agent can't learn the verification rule with so few parameters and examples.

### 3.5 Negative Controls: Validated

Cross-Block Match and Global Hash show all models near chance (0.54–0.58, well within the CI). No model architecture helps on tasks without decomposable structure. This is correct.

One notable pattern: Flat+Aux on cross-block match *collapses* from 0.56 to 0.36 test accuracy by epoch 9. The auxiliary supervision (which targets per-block labels that are meaningless for this task) actively degrades performance. This is actually a useful negative result — it confirms that auxiliary supervision on non-decomposable tasks hurts.

### 3.6 Test Accuracy Trajectories

![Figure 3: Test accuracy over epochs](plots/fig3_test_accuracy_curves.png)

Key patterns visible in the trajectories:
- **Segmented addition:** all models jump to 1.0 immediately — the only real signal
- **Tree parity:** flat lines at 0.50 — no model learns anything
- **Tree formula:** Flat+Aux slowly drifts up (0.48 → 0.60), Flat fluctuates, HTN models locked at 0.48
- **Sparse certificate:** noisy fluctuations, no trend
- **Negative controls:** flat lines near majority class

### 3.7 Parameter Count Does Not Explain Performance

![Figure 6: Parameter count vs accuracy](plots/fig6_params_vs_accuracy.png)

Excluding segmented_addition, there is no correlation between parameter count and accuracy. All points cluster in the [0.44, 0.60] band regardless of whether the model has 24K or 219K parameters. This means:
- More parameters don't help at n=100
- Fewer parameters don't help either
- The limiting factor is **data scale and training duration**, not model capacity

---

## 4. Honest Assessment

### 4.1 What the Experiment Validates

1. **The benchmark infrastructure works.** All 24 (task × model) combinations train to completion, produce correct output shapes, and gradients flow. 259 tests pass.
2. **The negative controls are valid.** No model beats chance on globally-entangled tasks.
3. **The generators produce balanced, verified data.** After fixing 4 bugs, all 6 task families have balanced labels and pass exhaustive verification.
4. **Segmented addition is solvable.** The decomposition works in principle — all models succeed.

### 4.2 What the Experiment Does NOT Show

1. **No separation signal.** No hierarchical model outperforms any flat model on any task (beyond noise).
2. **No evidence for or against the HAN hypothesis.** The experiment is too small to test it.
3. **No extrapolation data.** The generators support length/noise/structure extrapolation, but only IID was tested.

### 4.3 Why "No Signal" Is Expected, Not Alarming

The experiment was designed as a **pipeline validation run**, not a scientific demonstration. The combination of:
- 100 training examples (not enough to learn XOR parity or certificate verification)
- 10 epochs (not enough for hard compositional tasks)
- IID split only (the theory predicts separation under *extrapolation*, not IID)
- Unmatched parameter counts (Oracle-HTN has 3–7× fewer params than Flat)

...means that absence of signal is the expected outcome. This is not a failure of the benchmark design — it's a confirmation that the validation run is honestly too small to draw conclusions.

---

## 5. Loss Curve Analysis

The loss curves (Figure 2) contain more information than the accuracy tables. Key observations:

### 5.1 Auxiliary Loss Artifact

Flat+Aux and Oracle-HTN show **train loss > 0.693** on tree_parity (1.05 and 1.02 respectively). Since the theoretical minimum for binary CE at chance is 0.693, a train loss above this means the **auxiliary loss component is increasing total loss** even when the primary head is at chance. The auxiliary targets (block parities) provide a learning signal, but 10 epochs isn't enough for it to propagate to the final classification head.

### 5.2 Generalisation Gap Signature

Figure 4 reveals two distinct regimes:
- **Tasks with real learning** (segmented_addition): Flat+Aux and Oracle-HTN show large *negative* gaps (train loss >> test loss) because auxiliary loss inflates train loss while test loss measures only the primary head.
- **Tasks without learning** (tree_parity, cross-block, global_hash): gaps are near zero — both train and test loss hover at ~0.693.
- **Tasks with overfitting** (tree_formula, sparse_certificate): Flat Transformer shows *positive* gap (test loss > train loss) — classic overfitting with too many parameters relative to training data.

### 5.3 Loss Stationarity Diagnostic

For any task where the loss hasn't decreased below 0.65 by epoch 10, the model has not begun learning the task structure. This applies to:
- Tree parity: all models
- Tree formula: Flat models show mild decrease; HTN models stationary
- Sparse certificate: Flat shows mild decrease; Oracle-HTN stationary
- Both negative controls: all models (correct)

---

## 6. Methodology Gap: Train-Time HTN vs Test-Time HAN

### 6.1 What HTN Is vs What HAN Is

| Dimension | HAN (Test-Time Target) | HTN (This Implementation) |
|-----------|------------------------|---------------------------|
| **Atoms** | Frozen LLMs/tools with pre-existing competence | Random-init transformers learned from scratch |
| **What learns** | Router, scheduler only | Everything end-to-end |
| **When** | Test-time coordination | Train-time capability formation |
| **Information flow** | Iterative: up → lateral → down → repeat | Single-pass: local → summary → global |
| **Verification** | First-class (agents check summaries) | Data-generation only |

### 6.2 What HTN Results Can Tell Us About HAN

HTN is a **necessary condition test**:
- If hierarchical processing doesn't help even with perfect routing (Oracle-HTN) and end-to-end learning, it won't help with frozen atoms and learned routing
- If hierarchy helps under HTN, it *might* help under HAN (but the converse isn't guaranteed)

At current scale, HTN shows no advantage, so we cannot draw conclusions about HAN in either direction.

### 6.3 Gaps to Close

| Gap | Priority | Needed |
|-----|----------|--------|
| **Scale** | Critical | 1000+ train, 50+ epochs, matched params |
| **Extrapolation** | Critical | Length/noise/structure splits |
| **Frozen atoms** | For HAN track | Pre-trained components, learned router only |
| **Iterative refinement** | For HAN track | Multi-pass top-down/bottom-up |
| **Efficiency metrics** | High | FLOPs, attention entropy, active state size |

---

## 7. Concrete Next Steps

### 7.1 Immediate (To Make This Benchmark Produce Signal)

1. **Increase data to 1000+ train / 200+ test** per task. This brings the 95% CI to ±0.069, making 57%+ accuracy statistically significant.
2. **Increase epochs to 50+** for hard tasks (tree_parity, tree_formula, sparse_certificate).
3. **Match parameter counts.** Scale Oracle-HTN's dimensions (d_model, num_layers) so all models have ~80K params, eliminating the capacity confound.
4. **Run extrapolation splits.** The generators already support this — just pass different configs for train vs test.
5. **Multiple seeds.** Run 3–5 seeds per configuration for proper error bars.

### 7.2 Medium-Term (To Strengthen Scientific Claims)

6. **Add curriculum learning for Learned-HTN.** Start with explicit boundaries, anneal to Gumbel-softmax — the cold-start routing problem may explain why Learned-HTN never outperforms.
7. **Increase summary bottleneck for sparse_certificate.** The current dim=16 is clearly too small for document-level certificate verification. Try dim=32 or 64.
8. **Add attention entropy metric.** Measure whether hierarchical models actually use shorter effective context than flat models.

### 7.3 For the HAN Track (Separate)

9. Replace learned-from-scratch atoms with frozen pre-trained components.
10. Implement iterative multi-pass protocol from main.tex §5.
11. Add test-time verification loop.

---

## 8. Appendix: Raw Data Highlights

### 8.1 Segmented Addition Loss Convergence

| Model | Epoch 0 Test Loss | Epoch 9 Test Loss | Ratio |
|-------|-------------------|-------------------|-------|
| Flat | 0.1040 | 0.0010 | 104× |
| Flat+Aux | 0.0926 | 0.0009 | 103× |
| Learned-HTN | 0.3095 | 0.0260 | 12× |
| Oracle-HTN | 0.4600 | 0.0296 | 16× |

Flat models converge ~8× faster to low test loss. Both HTN variants plateau at ~0.03 test loss — still achieving 100% accuracy but with lower confidence in predictions.

### 8.2 Tree Formula Overfitting Trajectory

| Epoch | Flat Train Loss | Flat Test Loss | Gap |
|-------|----------------|---------------|-----|
| 0 | 0.714 | 0.734 | +0.020 |
| 3 | 0.657 | 0.719 | +0.062 |
| 6 | 0.656 | 0.781 | +0.125 |
| 9 | 0.654 | 0.797 | +0.143 |

The gap monotonically increases — the model gets better at train and worse at test. This is textbook overfitting with params/data ratio = 830.

### 8.3 Cross-Block Match Flat+Aux Collapse

| Epoch | Test Accuracy |
|-------|--------------|
| 0 | 0.56 |
| 3 | 0.36 |
| 5 | 0.38 |
| 9 | 0.36 |

Flat+Aux test accuracy drops *below* chance. The auxiliary supervision (per-block labels) is harmful on a non-decomposable task — it pushes the model toward a decomposition that doesn't exist, actively degrading performance.

---

## 9. Verified Properties (259 Tests)

- All 6 generators deterministic (same seed → same output)
- All 6 verifiers pass on 500+ examples (zero failures)
- Labels balanced for all 6 tasks (after 4 bug fixes)
- Positive tasks: compositionally decomposable (local summaries reconstruct target)
- Negative tasks: globally entangled (structure/token changes alter target)
- All 4 models produce correct shapes, gradients flow
- Full pipeline works for all 24 (task × model) pairs
