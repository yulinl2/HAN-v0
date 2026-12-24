# HAN Complexity Landscape & Research Program

**Date:** 2026-04-13
**Context:** Theoretical grounding for the HAN thesis research program.
Companion to `han_thesis_bibliography.bib`.

---

## 1. The Function Class: $\mathcal{F}_{d,k,n}$

**Compositional hierarchy class** — the formal target for all complexity claims:

$$f(x) = g_0(g_1(x_{S_1}), g_2(x_{S_2}), \ldots, g_m(x_{S_m}))$$

| Parameter | Meaning | tree_parity instance |
|---|---|---|
| $n$ | Total input dimension | ~90 tokens |
| $k$ | Fan-in of each local function $g_i$ | 3 (R-bits per block) |
| $d$ | Composition depth | 2 (block parity → XOR-tree) |
| $\{S_i\}$ | (Approximate) partition of input | 4 blocks × 8 tokens |
| $\mathcal{G}$ | Local function class | XOR / parity |

**Nested family:**

$$\mathcal{F}_{1,k,n} \subset \mathcal{F}_{2,k,n} \subset \cdots \subset \mathcal{F}_{d_{\max},k,n}$$

**No Free Lunch caveat:** All optimality claims are relative to $\mathcal{F}_{d,k,n}$.
Any claim of universal superiority violates the NFL theorem (Wolpert 1996).

---

## 2. Complexity Landscape

### 2.1 Sample Complexity (on $\mathcal{F}_{d,k,n}$)

| Algorithm / Setting | Sample Complexity | Status | Key References |
|---|---|---|---|
| Information-theoretic lower bound (any algorithm) | $\Omega(k \log n)$ | Known | Blumer et al. 1987; Occam bound |
| Oracle-HAN (partition given) | $O(d \cdot 2^k \cdot \log(1/\delta))$ | Provable (combine existing results) | Kim & Suzuki 2025 + induction over $d$ |
| Flat model, information-theoretic (no decomposition) | $O(k^d \log n)$ | Known | Same; $k \to k^d$ without decomposition |
| Flat + SGD (actual budget needed) | $n^{\Omega(k^d)}$ | Empirically verified; formal proof for $\mathcal{F}_{d,k,n}$ pending | Barak et al. 2022; Abbe et al. 2023 |
| Learned-HAN, Gumbel-softmax (current) | Same order as Flat + SGD | Observed experimentally; theory pending | This project (negative result) |
| MDL routing (information-theoretically optimal, uncomputable) | $O\!\left(d \cdot 2^k + \log \binom{n}{k}\right)$ | Existence known; no efficient algorithm | Solomonoff 1964; Blumer et al. 1987 |

**Key gap:**

$$\text{Oracle-HAN} \text{ vs } \text{Flat+SGD} = \exp(d) \text{ in sample complexity}$$

The gap grows exponentially with composition depth $d$.

---

### 2.2 Parameter Complexity (to *express* $\mathcal{F}_{d,k,n}$)

| Architecture | Parameter Complexity | Status | Key References |
|---|---|---|---|
| Oracle-HAN | $O(d \cdot P(k))$, where $P(k)$ = params for a single $k$\-bit local problem | Provable | Poggio et al. 2017; Mhaskar & Poggio 2016 |
| Flat model (to express same function class) | $\Omega(e^k)$ width **or** $\Omega(d)$ depth | Known lower bound | Merrill & Sabharwal 2023; Mhaskar & Poggio 2016 |
| **Gap** | **Exponential in $k$** (or linear depth constraint) | Known | Same |

---

### 2.3 Time Complexity (SGD training steps to convergence)

| Algorithm | Time Complexity | Status | Key References |
|---|---|---|---|
| Oracle-HAN (partition given) | $\mathrm{poly}(d,\, 2^k,\, n,\, 1/\varepsilon)$ | Provable | Kim & Suzuki 2025 (direct) |
| Flat + SGD, $k$\-sparse parity | $n^{\Omega(k)}$ per coordinate; $n^{\Omega(k^d)}$ total | Known for parity; extension to $\mathcal{F}_{d,k,n}$ pending | Barak et al. 2022; Abbe et al. 2023 |
| Learned-HAN, Gumbel-softmax | Same order as Flat + SGD (routing does not converge) | Experimentally verified; theory pending | This project |
| Learned-HAN, optimal routing algorithm | **Unknown — this is the core open question** | **Open** | — |
| NP-oracle routing (combinatorial solver as subroutine) | $\mathrm{poly}(d,\, 2^k,\, n)$ (conjectured, approaching Oracle-HAN) | Conjecture; formal proof pending | — |

---

### 2.4 Summary: The Three Gaps

```
                        Sample          Param           Time
                     ┌──────────────┬──────────────┬──────────────────┐
Oracle-HAN           │ d·2^k        │ d·P(k)       │ poly(d, 2^k, n)  │
                     ├──────────────┼──────────────┼──────────────────┤
Flat+SGD             │ n^(k^d)      │ e^k          │ n^(k^d)          │
                     ├──────────────┼──────────────┼──────────────────┤
Gap                  │ exp in d     │ exp in k     │ exp in d         │
                     └──────────────┴──────────────┴──────────────────┘
```

All three gaps are exponential and co-occur. The inductive bias of HAN
(compositionality + locality + sparsity + symmetry) is what closes them —
but *only when the routing is solved*.

---

## 3. The Four Inductive Biases of HAN

| Bias | Architectural Implementation | Training Protocol Implementation |
|---|---|---|
| **Compositionality** | Two-stage hierarchy: LocalAgent → GlobalAggregator | Curriculum: single block → two blocks → full input |
| **Locality** | LocalAgent sees only its assigned window | Data augmentation: shuffle block positions, force position-invariant local features |
| **Sparsity** | Top\-\$k\$ hard routing (replaces Gumbel-softmax) | Entropy regularization to encourage sparse routing |
| **Symmetry** | Hungarian matching (already implemented) | Data augmentation: permute block order, enforce permutation-invariant aggregator |

HAN emphasizes **compositionality** most strongly; the other three
are supporting constraints that make composition learnable.

---

## 4. The Core Open Question: Routing Tractability

> **Does there exist a computationally efficient routing algorithm
> such that Learned-HAN achieves sample complexity approaching
> Oracle-HAN on $\mathcal{F}_{d,k,n}$?**

Current answer (experimental): **No** for Gumbel-softmax.
Theoretical lower bound for Gumbel-softmax: **pending**.

### Candidate Directions

**Direction A — MDL Routing**
```
S* = argmin_{partition S} [ L(S) + L(residuals | S) ]
```
Information-theoretically optimal. Generally NP-hard.
Research target: tractability conditions on $\mathcal{F}_{d,k,n}$
and approximation algorithms.

**Direction B — Spectral / Clustering-Based Routing**
Exploit locality bias: relevant tokens cluster in embedding space.
Use spectral clustering or $k$-means as routing initialization,
then fine-tune. Abandons end-to-end gradient; may be tractable.

**Direction C — Non-Gradient Routing**
Treat routing as discrete optimization: REINFORCE, evolutionary
algorithms, or combinatorial search. Sample-inefficient but
principled. Establishes an upper bound on routing difficulty.

---

## 5. Circuit Complexity Grounding

Flat transformers (L layers, width $w$) simulate $\mathsf{TC}^0$ circuits.
Functions in $\mathcal{F}_{d,k,n}$ with $d > O(1)$ (including tree_parity's
XOR tree) are **not** in $\mathsf{TC}^0$ (Furst-Saxe-Sipser 1984;
Razborov-Smolensky 1987).

**Formal lower bound for flat transformers:**

$$\text{Flat transformer computing } \mathcal{F}_{d,k,n}\ (d > O(1))
\implies L = \Omega(d) \text{ or } w = \exp(\Omega(k))$$

**HAN requirement:**

$$\text{LocalAgent depth} = O(1), \quad
\text{Aggregator depth} = O(d), \quad
\text{Total params} = O(d \cdot \mathrm{poly}(k))$$

This is the **main theorem** the thesis aims to state and prove formally:
on $\mathcal{F}_{d,k,n}$, HAN achieves exponential sample × time × param
advantage over flat models, *if and only if* routing can be (approximately)
solved.

---

## 6. Two-Phase Research Program

### Phase 1 — Given $(d, k, n)$: Prove Optimality
*(Current target; sufficient for thesis)*

- [ ] Oracle-HAN sample/param upper bounds (combinable from existing results)
- [ ] Flat model lower bounds (circuit complexity + SQ theory)
- [ ] Formalize the gap: $\exp(d)$ in sample, $\exp(k)$ in param
- [ ] Routing tractability: negative result for Gumbel-softmax (theory)
- [ ] Routing tractability: positive result for at least one restricted
      setting (e.g., block structure detectable from embedding geometry)

### Phase 2 — Unknown $(d, k)$: Adaptive Estimation
*(Future work; journal scope)*

Adaptively identify which $\mathcal{F}\_{d,k,n}$ class the task belongs to.
Classical tool: **structural risk minimization** over the nested family,
or **MDL over model classes**. Statistical cost of adaptivity:
$O(\log d\_{\max})$ additional samples — negligible.

Core difficulty is **not statistical but computational**: model selection
requires solving routing at each candidate $(d, k)$, which inherits
Phase 1's open questions. Phase 2 is only meaningful after Phase 1
is resolved.

---

## 7. Mapping to Prior Literature

| This project | Prior framework | Reference |
|---|---|---|
| $\mathcal{F}_{d,k,n}$ class | Compositional / hierarchical functions | Poggio et al. 2017; Cohen et al. 2016 |
| Flat model lower bound | Circuit complexity ($\mathsf{AC}^0$, $\mathsf{TC}^0$) | Furst et al. 1984; Merrill & Sabharwal 2023 |
| SGD hardness on parity | SQ theory; leap complexity | Kearns 1998; Abbe et al. 2023 |
| Oracle-HAN tractability | CoT collapses complexity | Kim & Suzuki 2025 |
| MDL routing | Minimum Description Length | Rissanen 1978; Grünwald 2007 |
| Inductive bias taxonomy | Relational inductive biases | Battaglia et al. 2018 |
| No Free Lunch (scope caveat) | NFL theorem | Wolpert 1996 |
| Online / minimax framing | Prediction, Learning, and Games | Cesa-Bianchi & Lugosi 2006 |
| MoE routing (ancestral) | Adaptive Mixtures of Local Experts | Jacobs et al. 1991 |

---

*Companion files:*

- `han_thesis_bibliography.bib` — full annotated BibTeX (35 entries, 9 themes)
- `two_stage_training_thesis.md` — experimental results (two-stage experiment)
- `parity_learning_complexity.md` — theory ↔ experiment mapping
- `model_internals_deep_dive.md` — model architectures and training dynamics
