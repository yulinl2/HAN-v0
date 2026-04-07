# Design Notes — HAN Separation Benchmark

## Document Purpose
This file records key design decisions, trade-offs considered, and rationale for the benchmark's architecture.  It serves as a companion to the code-level docstrings and the oracle specification documents (`main.tex`, `ROADMAP.md`, `detailed-generator-specs.md`).

---

## 1. Why Synthetic Tasks?

**Decision:** Start with synthetic task families where the correct summary type is mathematically clean, rather than natural-language tasks.

**Rationale (from ROADMAP.md, Design Principle 1):** "Exactness before naturalism."  Synthetic tasks allow:
- Provably correct ground-truth labels (no annotation noise)
- Exact verification of compositional decomposability
- Controlled manipulation of difficulty parameters (length, noise, structure depth)
- Clean isolation of the hierarchical vs. flat distinction

Natural-language tasks can be added later as extensions once the synthetic core is validated.

---

## 2. Why Both Positive Cases and Negative Controls?

**Decision:** Include 4 positive-case task families AND 2 negative controls.

**Rationale (from ROADMAP.md):** "Without negative controls, the project would risk collapsing into the vague claim that 'hierarchy is just better.'"

The benchmark's claim is *conditional*: HAN helps when local summaries are sufficient.  Showing that HAN does NOT help on globally-entangled tasks is equally important scientific evidence.  This is the difference between "hierarchy works" (weak claim) and "hierarchy works because of compositional structure" (strong, testable claim).

---

## 3. Why Four Models (Not Two)?

**Decision:** Implement a 4-model ablation ladder: Flat → Flat+Intermediate → Oracle-HAN → Learned-HAN.

**Rationale:** Each step isolates one factor:
- Flat → Flat+Intermediate: Does intermediate supervision alone help? (Tests training signal vs. architecture)
- Flat+Intermediate → Oracle-HAN: Does architectural decomposition help beyond supervision? (Tests structure)
- Oracle-HAN → Learned-HAN: How much does learning to route cost? (Tests routing difficulty)

A simpler Flat vs. HAN comparison would confound multiple factors.

---

## 4. Summary Compression Bottleneck as the Key Mechanism

**Decision:** Oracle-HAN and Learned-HAN enforce a fixed-size `summary_dim`-dimensional compression bottleneck between the local agent and global aggregator.

**Rationale:** This is the *diagnostic core* of the benchmark.  If the summary is truly sufficient (positive cases), the bottleneck loses nothing.  If the summary cannot capture the global dependency (negative controls), the bottleneck causes fatal information loss.  This makes the architecture's success/failure diagnosable rather than opaque.

---

## 5. Gumbel-Softmax for Learned Routing

**Decision:** Learned-HAN uses Gumbel-softmax soft routing rather than hard assignment.

**Rationale:** Hard routing (argmax) is non-differentiable, making end-to-end training impossible without REINFORCE-style estimators.  Gumbel-softmax provides a differentiable approximation that:
- Allows gradient-based optimisation of routing decisions
- Produces near-categorical (one-hot-like) assignments at low temperature
- Avoids the high variance of score-function estimators

The trade-off is that soft routing allows "hedging" — assigning tokens partially to multiple segments — which may produce weaker specialisation than hard routing.

---

## 6. Per-Example Reseeding Strategy

**Decision:** `generate_dataset()` reseeds the RNG to `base_seed + i` before generating example `i`.

**Rationale:** This ensures:
- Adding or removing examples does not cascade changes to later examples
- Each example is independently reproducible from its seed
- Different splits use non-overlapping seed ranges
- Dataset versioning is stable (changing N from 1000 to 2000 keeps the first 1000 identical)

---

## 7. Verifier Independence

**Decision:** The `verify()` method re-derives the target from `verifier_info` without accessing the original RNG state.

**Rationale:** This makes verification independent of the generation code path.  A bug in generation that produces correct `verifier_info` but incorrect `target` will be caught.  A bug that produces incorrect `verifier_info` will be caught by the scientific validation tests that recompute from raw structured input.

---

## 8. XOR Tree (Not Arbitrary Composition) for Tree-of-Parities

**Decision:** Use XOR as the default composition operator in the parity tree.

**Rationale:** XOR is information-preserving — every child bit matters equally to the parent.  This is the hardest composition for flat models because there are no short-circuit opportunities (unlike AND/OR where a single child can determine the parent).  XOR also preserves the parity interpretation cleanly up the tree.

---

## 9. Non-Linear Interaction for Cross-Block Matching

**Decision:** Use `popcount-mod-3` rather than `bitwise XOR mod 2` for the cross-block interaction function.

**Rationale (Bug Fix #2):** The original `xor_match` rule `sum(a_i XOR b_i) mod 2` mathematically reduces to `XOR(all bits)` — completely independent of the matching.  This destroyed the negative-control property because the task became trivially decomposable.  The replacement `(popcount(a) + popcount(b)) % 3 == 0` depends on the *joint* popcount of paired blocks, which cannot be decomposed into independent per-block functions.

---

## 10. Randomised Relevant Count for Sparse Certificates

**Decision:** Randomise the number of relevant documents per example (`rng.randint(0, num_relevant_docs)`) rather than using a fixed count.

**Rationale (Bug Fix #3):** With fixed `num_relevant_docs=3` and `aggregator_k=2`, every example had >= 2 valid certificates, making the label always TRUE.  Randomising ensures both TRUE and FALSE labels appear with non-trivial frequency, preventing degenerate training dynamics.
