# Scientific Validation Report

## Document Purpose
Records the scientific validation methodology and results for the HAN Separation Benchmark.  This document complements the unit test suite (`test_scientific_validation.py`, 32 tests) with mathematical reasoning about why each validation is necessary and what it proves.

---

## 1. Verifier Exhaustiveness

### What We Test
For each of the 6 generators, generate 500 examples and verify that `generator.verify(example)` returns `True` for every one.

### Why It Matters
If the verifier fails on even one example, either:
- The generation logic has a bug (target doesn't match the computation), or
- The verifier logic has a bug (re-derivation doesn't match target)

Either case would make the benchmark scientifically unsound.

### Result
All 6 generators: **0 failures on 500 examples each** (3000 total verified examples).

---

## 2. Label Distribution Balance

### What We Test
Generate 500 examples per task family and verify that both target classes appear with non-trivial frequency (not all-same).

### Why It Matters
A degenerate label distribution (e.g., always TRUE) means the task is trivially solvable by majority-class prediction.  This would make accuracy comparisons between models meaningless.

### Known Bug and Fix
Sparse Certificate initially had degenerate labels (always TRUE) because `num_relevant_docs=3` always exceeded `aggregator_k=2`.  Fixed by randomising `actual_relevant = rng.randint(0, num_relevant_docs)` per example.

### Result

| Task Family | Label 0 Count | Label 1 Count | Balanced? |
|---|---|---|---|
| Tree Parity | ~250 | ~250 | YES |
| Segmented Addition | 200+ unique targets | — | YES (diverse) |
| Tree Formula | ~250 | ~250 | YES |
| Sparse Certificate | Both TRUE/FALSE | — | YES |
| Cross-Block Matching | ~250 | ~250 | YES |
| Global Hash | Both TRUE/FALSE | — | YES |

---

## 3. Compositional Decomposability (Positive Cases)

### What We Test
For each positive-case task family, verify that the target can be *exactly reconstructed* from the ground-truth intermediate local summaries alone, without access to the raw input.  This validates the *theoretical decomposability* of the task (i.e. that `f(x) = A(s_1, ..., s_m)` holds by construction), not the model's empirical ability to learn the summaries.

### Tree-of-Parities
- **Claim:** `target = XOR_tree(block_parity_1, ..., block_parity_K)`
- **Test:** Recompute XOR tree from `intermediate_targets["block_parities"]`, verify match with `target`.
- **Mathematical justification:** XOR is associative and commutative; the tree structure is deterministic given the branching factor; block parities are independent of each other and of distractors.

### Segmented Addition
- **Claim:** `target = concat(sum_chunks)` where each chunk's sum depends only on its operands and the carry-in from the previous chunk.
- **Test:** Reconstruct full sum by concatenating `intermediate_targets["chunk_sums"]` with carry propagation, verify integer equality with `target`.
- **Mathematical justification:** Binary addition is a sequential composition of chunk additions threaded by a single-bit carry.

### Tree Formula
- **Claim:** `target = value(root)` where `value(node) = gate(value(children))`.
- **Test:** All `intermediate_targets["node_values"]` are consistent with recursive evaluation.
- **Mathematical justification:** Gate evaluation is a purely local function of child values.

### Sparse Certificate
- **Claim:** `target = aggregate(cert_valid_1, ..., cert_valid_D)` where each cert_valid is locally determinable.
- **Test:** Each document's certificate validity is independently verifiable from the document's fields alone.
- **Mathematical justification:** Checksum, key-match, and triplet rules are self-contained per document.

### Result
All 4 positive-case families: **compositional decomposability verified on 500 examples each** (the target is exactly reconstructible from the intermediate local summaries alone, confirming that the decomposition `f(x) = A(s_1, ..., s_m)` holds).

---

## 4. Negative Control Validity

### What We Test
Verify that the target *cannot* be determined from local information alone.

### Cross-Block Matching
- **Test:** Generate examples, permute the matching (reassign which blocks are paired), recompute the target.  Verify that the permuted target differs from the original in >20% of cases.
- **Result:** Permuting the matching changes the target in **>20% of cases**, confirming matching-dependence.

### Global Hash
- **Test:** Flip a single early token and recompute the hash.  Verify that the final state changes in >80% of cases.
- **Result:** Flipping one early token changes the final hash in **>80% of cases**, confirming global sensitivity.

---

## 5. Determinism

### What We Test
Generate examples with the same seed twice.  Verify byte-identical output.

### Result
All 6 generators produce **identical output** from identical seeds.

---

## 6. Difficulty Scaling

### What We Test
Increasing the difficulty parameters (more blocks, more bits, deeper trees, more documents) produces longer inputs.

### Result
All task families show monotonic increase in input length with difficulty parameters.
