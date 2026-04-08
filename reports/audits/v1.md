# HAN Separation Benchmark — Audit Report v1

**Date:** 2026-04-06
**Test suite version:** 224 tests, all passing
**Branch:** `claude/han-separation-benchmark-7xscd`

---

## 1. Test Coverage Summary

| Module | Tests | Status |
|--------|-------|--------|
| Generators (6 families) | 109 | PASS |
| Models (4 baselines) | 30 | PASS |
| Metrics (accuracy, routing, sensitivity, fidelity) | 33 | PASS |
| Dataset/Tokenizer pipeline | 20 | PASS |
| Training integration | 12 | PASS |
| Scientific validation | 32 | PASS |
| **Total** | **224** | **ALL PASS** |

---

## 2. Bugs Found and Fixed

### Bug 1: Segmented Addition Verifier — Leading Zero Mismatch (CRITICAL)

**Location:** `src/generators/segmented_addition.py:218-223`

**Symptom:** `verify()` failed on ~20% of examples. The verifier compared `bin(a+b)[2:]` (no leading zeros) against the target string (which preserves padding zeros from chunked computation).

**Root cause:** `_chunk_addition()` pads inputs to a multiple of `chunk_size`, so the output may include leading zeros. `bin()` strips them.

**Fix:** Changed verifier to compare integer values (`int(target, 2) == a + b`) instead of string comparison.

**Impact:** Without this fix, the verifier would reject valid examples, making the benchmark unreliable for training supervision.

### Bug 2: Cross-Block Matching — XOR Interaction Was Matching-Independent (CRITICAL)

**Location:** `src/generators/crossblock_match.py:49-53`

**Symptom:** The `xor_match` interaction rule (`sum(a_i XOR b_i) mod 2`) composed with XOR aggregation reduces to `XOR(all bits)` — completely independent of which blocks are paired.

**Root cause:** XOR is linear: `XOR(XOR(a_i, b_i) for all pairs)` = `XOR(all a_i) XOR XOR(all b_i)` = `XOR(all bits)`. This means the "negative control" was actually trivially decomposable — the exact opposite of what was intended.

**Fix:** Replaced interaction functions with genuinely non-linear operations:
- `xor_match`: now uses `(count_a + count_b) % 3 == 0` (popcount-based, depends on specific pairing)
- `pair_hash`: now uses a non-linear recurrence `h = (h*5 + a*3 + b*7 + i) % 11`

**Impact:** Without this fix, the negative control would not actually test whether hierarchy fails on globally-entangled tasks — it would be a trivially solvable task, undermining the benchmark's core scientific claim.

### Bug 3: Sparse Certificate — Degenerate Label Distribution (MODERATE)

**Location:** `src/generators/sparse_certificate.py:176`

**Symptom:** With `num_relevant_docs=3` and `aggregator_k=2`, every example had >= 2 valid certificates, so the label was always TRUE.

**Root cause:** `num_relevant_docs` was fixed per dataset rather than randomized per example.

**Fix:** Randomize the actual number of relevant docs per example: `actual_relevant = rng.randint(0, num_relevant_docs)`.

**Impact:** Without this fix, models would achieve 100% accuracy by always predicting TRUE — making the task scientifically useless.

### Bug 4: Sensitivity Perturbation — Newline Destruction (MINOR)

**Location:** `src/metrics/sensitivity.py:22,37`

**Symptom:** `perturb_distractor_bits()` used `text.split()` + `" ".join()` which collapsed all newlines into spaces, changing the input format.

**Fix:** Replaced with regex-based token replacement (`re.sub`) that preserves line structure.

---

## 3. Scientific Validation Results

### 3.1 Verifier Exhaustiveness

All 6 generators verified on 500 examples each — **zero false positives or negatives**.

### 3.2 Label Distributions

| Task Family | Label Counts (n=500) | Balanced? |
|---|---|---|
| Tree Parity | ~250/250 (0/1) | YES |
| Segmented Addition | 200+ unique targets | YES (diverse) |
| Tree Formula | ~250/250 (0/1) | YES |
| Sparse Certificate | Both TRUE/FALSE appear | YES (after fix) |
| Cross-Block Matching | ~250/250 (0/1) | YES |
| Global Hash | Both TRUE/FALSE | YES (TRUE is minority due to small accept set) |

### 3.3 Compositional Structure Validation

**Tree Parity:** Block parities are proven sufficient — recomputing XOR from block parities alone reproduces the target in 100% of cases.

**Segmented Addition:** Chunk sums + carries reconstruct the full sum in 100% of cases.

**Tree Formula:** Root value matches recursive evaluation in 100% of cases.

**Sparse Certificate:** Local certificate verification (checksum, key-match, triplet) is independently verified per document.

### 3.4 Negative Control Validation

**Cross-Block Matching (after fix):** Changing the matching changes the target in >20% of cases (50 trials), confirming genuine dependence on global pairing structure.

**Global Hash:** Flipping a single early token changes the final hash in >80% of cases (100 trials), confirming global sensitivity.

### 3.5 Determinism

All generators produce identical datasets from the same seed. Verified on 50-example batches for tree parity, segmented addition, and global hash.

### 3.6 Difficulty Scaling

Confirmed that increasing difficulty parameters (more blocks, more bits, deeper trees, more documents) produces longer inputs across all task families.

---

## 4. Model Pipeline Validation

### 4.1 Forward Pass Shapes

All 4 models produce correct output shapes for all tested configurations:
- FlatTransformer: logits `(B, C)`, supports cls/mean/max pooling
- FlatIntermediate: logits `(B, C)` + intermediate logits `(B, S, C)`
- OracleHTN: logits `(B, C)` + local logits `(B, N, C)` + summaries `(B, N, D)`
- LearnedHTN: logits `(B, C)` + segment probs `(B, L, N)` + summaries `(B, N, D)`

### 4.2 Gradient Flow

All models have non-zero gradients flowing to their embeddings and key layers.

### 4.3 Training Convergence

Flat Transformer shows monotonic loss decrease over 10 epochs on a tiny tree-parity dataset (32 train examples), confirming the pipeline works end-to-end.

### 4.4 Segment Probability Validity

LearnedHTN segment probabilities sum to 1.0 (within 1e-4 tolerance) in eval mode, confirming proper softmax normalization.

---

## 5. Remaining Risks and Recommendations

### 5.1 Carry Propagation Chunk Ordering

The segmented addition chunks are stored in an order that may confuse reconstruction. The `chunk_id` assignments (highest = MSB) are consistent but could be documented more clearly.

### 5.2 Hidden-Rule Marker Mode

The `hidden-rule` mode in tree parity uses `rng.sample()` for position selection, which contradicts the docstring comment about "positions where index mod 3 == 0". The documentation should be corrected, or the mode should implement a truly deterministic positional rule.

### 5.3 No Input Validation

No generator validates parameters (e.g., `num_relevant_per_block > block_size` would crash). Consider adding `__post_init__` validation to config dataclasses.

### 5.4 Consistency Aggregator

The `consistency` aggregator rule in sparse certificates checks that all valid certs share the same `header_key`. This interacts subtly with the randomized `num_relevant_docs` and may need separate testing.

---

## 6. Conclusion

After identifying and fixing 4 bugs (2 critical, 1 moderate, 1 minor), the benchmark suite passes all 224 tests covering correctness, mathematical invariants, label balance, compositional structure, negative control validity, determinism, and training pipeline integration.

The most scientifically significant finding was Bug 2 (cross-block matching interaction independence), which would have undermined the benchmark's core negative-control argument. The fix ensures that the negative control genuinely requires global information.
