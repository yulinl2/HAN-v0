# HAN Conditional Accounting Theorem

## Status

This note is a polished theorem-facing consolidation of the current **bilevel-first** HAN direction.
It is meant to serve as a future-reference `.md` note for the first formal runtime claim, before attempting the full multilevel or pseudo-recursive HAN formalization.

The guiding stance is deliberately narrow:

> **HAN is not claimed to be universally faster or universally better than flat models.**
> The relevant theorem target is conditional: on task families that admit the right summaries, and for executions whose conditioned communication stays sparse enough, a HAN-style solver can achieve near-linear or `O(n polylog n)` total work.

---

## 1. Purpose

The point of this note is to make precise what kind of statement should actually be proved when we say:

> “HAN can be `O(n polylog n)`.”

The correct version is **not**:

- HAN is always `O(n polylog n)`;
- hierarchy universally beats flat processing;
- learned routing automatically discovers the right decomposition.

The correct first theorem target is instead:

> For a task family that admits sufficient, locally verifiable, compositional summaries, if summary construction and conditioned interaction remain sparse enough, then a HAN-style execution has total runtime `O(n polylog n)`.

So the theorem is an **accounting theorem under structural assumptions**, not a universal claim about all tasks.

---

## 2. Setup and notation

Let:

- `x` be an input instance;
- `n = |x|` denote the total external input size;
- `L` denote the number of hierarchy levels;
- `z_v^{(ell)}` denote the summary/state stored at node `v` on level `ell`;
- `y` denote the final output.

We decompose total cost as

```math
T_{HAN}(x)
=
T_{read}(x)
+
T_{summ}(x)
+
T_{coord}(x)
+
T_{verify}(x)
+
T_{solve}(x).
```

Interpretation:

- `T_read`: scanning, indexing, or retrieving raw input;
- `T_summ`: constructing local or higher-level summaries;
- `T_coord`: routing, message passing, merging, branching, scheduling;
- `T_verify`: local checking of summaries or certificates;
- `T_solve`: remaining intrinsic computation after the relevant state has been isolated.

This is just bookkeeping, but it is the right bookkeeping. The theorem will follow by bounding each component through summary cost and conditioned interaction cost.

---

## 3. Conditional neighborhoods

The central structural object is the **conditioned dependency neighborhood**.

For level `ell`, one possible definition is:

```math
N_{ell}(i ; z_{ell})
=
\{ j : I(y ; x_j \mid x_i, z_{ell}) > \tau_{ell} \},
```

where:

- `z_ell` is the current summary at level `ell`;
- `I(· ; · | ·)` is conditional mutual information or an analogous relevance proxy;
- `tau_ell` is a threshold.

Interpretation:

- before conditioning on a useful summary, many interactions may appear potentially relevant;
- after conditioning on the right summary, only a small neighborhood may remain relevant.

This is the mathematical core of **conditional sparsification**.

---

## 4. Total conditional interaction burden

Define the total conditional burden of an execution by

```math
C_{cond}(x)
=
\min_{\{z_{ell}\}}
\sum_{ell=1}^L
\sum_i
\bigl|N_{ell}(i ; z_{ell})\bigr|
+
\sum_{ell=1}^L cost(z_{ell}).
```

This quantity charges two things:

1. the cost of constructing the summaries;
2. the total number of interactions that remain necessary after conditioning on those summaries.

This is the right object because it already folds the hierarchy depth into the sum. If `C_cond(x)` is `O(n polylog n)`, one should **not** multiply by another factor of `O(log n)` merely because the hierarchy has depth `L = O(log n)`.

That proof hygiene point matters.

---

## 5. Main accounting theorem

### Theorem 1 (Conditional Accounting Theorem)

Let `F = {f_n}` be a task family on inputs of size `n`.
Assume there exists a HAN-style execution for each instance `x` such that:

1. **Read cost bound**

   ```math
   T_{read}(x) = O(n \operatorname{polylog} n).
   ```

2. **Summary construction bound**

   The total summary cost across all levels satisfies

   ```math
   \sum_{ell,v} cost\bigl(z_v^{(ell)}\bigr)
   = O(n \operatorname{polylog} n).
   ```

3. **Sparse conditioned interaction bound**

   The total number of conditioned interactions across all levels satisfies

   ```math
   \sum_{ell,v} \deg_{ell}(v ; z_{ell})
   = O(n \operatorname{polylog} n),
   ```

   where `deg_ell(v ; z_ell)` is the number of states or items that node `v` still has to interact with after conditioning on the level-`ell` summary.

4. **Local work bound**

   Each local routing, update, merge, verification, or message action costs at most `polylog n`, or is already absorbed into the previous two charges.

Then

```math
T_{HAN}(x) = O(n \operatorname{polylog} n).
```

### Proof sketch

Charge every unit of work to one of four sources:

- reading/indexing raw input;
- summary construction;
- one conditioned interaction edge;
- a local polylogarithmic control or verification step.

By Assumptions 1–3, the total number of charged objects is `O(n polylog n)`. By Assumption 4, each such object costs at most `polylog n` and is already absorbed into the same asymptotic budget. Therefore the total work is `O(n polylog n)`.

---

## 6. What the theorem is really saying

The theorem does **not** say that hierarchy magically compresses every problem.
It says that runtime can be reduced to:

```math
\text{summary construction cost}
\quad + \quad
\text{conditioned interaction cost}.
```

So the whole burden moves to a structural question:

> Does the task admit summaries that are sufficient, locally verifiable, and strong enough to collapse the relevant interaction graph from dense to sparse?

That is where the real math lives.

---

## 7. Bilevel special case

The first clean theorem layer is the **bilevel** setting.

Suppose the input is partitioned into blocks:

```math
x = (x_{B_1}, \dots, x_{B_m}),
```

and the task admits a decomposition

```math
f(x) = A\bigl(s_1(x_{B_1}), \dots, s_m(x_{B_m})\bigr).
```

This already captures the core mechanism:

- local subproblems are solved first;
- each block is mapped to a summary/state;
- the final answer depends only on the summaries.

That is enough for the first existence theorem.

### Assumptions for the bilevel setting

#### Assumption A: Summary compatibility

```math
f_n(x) = A_n\bigl(s_{n,1}(x_{B_1}), \dots, s_{n,m}(x_{B_m})\bigr).
```

#### Assumption B: Sufficiency

The final answer depends only on the summaries:

```math
Y = \phi(Z),
\qquad
Z = (Z_1, \dots, Z_m),
\qquad
Z_j = s_j(X_{B_j}).
```

or in probabilistic form,

```math
P(Y \mid X) = P(Y \mid Z).
```

#### Assumption C: Local verifiability

Each summary can be checked locally:

```math
V_j(X_{B_j}, Z_j) \in \{0,1\}.
```

#### Assumption D: Active-state reduction

The summary is smaller or operationally more manageable than the raw block, e.g.

```math
|Z_j| \ll |X_{B_j}|,
```

or more generally the jointly active burden after summarization is much smaller than before.

---

## 8. Bilevel proposition template

### Proposition 2 (Bilevel Conditional Runtime Bound)

Let `F = {f_n}` be a task family on inputs of size `n`.
Suppose that for every instance `x`, there exists a bilevel decomposition

```math
f_n(x)=A_n\bigl(s_{n,1}(x_{B_1}),\dots,s_{n,m}(x_{B_m})\bigr)
```

such that:

1. all local summaries `s_{n,j}(x_{B_j})` can be computed in total `O(n polylog n)` work;
2. the summaries are sufficient for the final answer;
3. each local summary is verifiable in `O(polylog n)` time or less, or this cost is absorbed into summary computation;
4. once summaries are known, the aggregator requires only `O(n polylog n)` total cross-summary interaction.

Then there exists a HAN-style bilevel solver with runtime

```math
T(n)=O(n \operatorname{polylog} n).
```

### Proof sketch

- Read the input.
- Compute local summaries blockwise.
- Verify summaries locally.
- Run the aggregator only over summaries rather than raw blocks.

The local phase costs `O(n polylog n)` by Assumption 1. The aggregation phase costs `O(n polylog n)` by Assumption 4. Verification is absorbed by Assumption 3. Therefore the total runtime is `O(n polylog n)`.

---

## 9. Stronger positive cases: exact-summary families

For the first wave of results, the best task families are those with **explicit exact summary algebras**.

### 9.1 Tree-of-parities with distractors

Suppose each block has relevant bits and distractors, and define

```math
z_j = \operatorname{PARITY}(x_{B_j}^{relevant}).
```

Then the final target is

```math
y = T(z_1, \dots, z_m),
```

where `T` is a tree or XOR-based composition.

A constructive solver:

1. scan each block once;
2. compute local parity;
3. optionally verify relevance locally;
4. aggregate parity bits up the tree.

If the total input size is `n`, then:

- local scanning is `O(n)`;
- local parity computation is `O(n)`;
- tree aggregation is `O(m) <= O(n)`.

So in fact this family admits a stronger bound.

### Proposition 3 (Tree parity positive case)

For tree-of-parities with oracle-exposed block structure and locally checkable relevance rule, there exists a bilevel/HAN-style solver with

```math
T(n)=O(n)
```

work and `O(log n)` depth.

Therefore it is automatically within the `O(n polylog n)` target class.

---

### 9.2 Segmented addition / carry propagation

Let the input be two long numbers partitioned into chunks.
Each chunk summary is an exact local state, such as:

- carry-out;
- partial sum;
- chunk transition map.

A constructive solver:

1. partition into chunks;
2. compute local state per chunk;
3. combine states via carry propagation or prefix composition.

Again, the total work is linear or near-linear.

### Proposition 4 (Segmented addition positive case)

For segmented addition with explicit chunking and exact carry/state summaries, there exists a bilevel/HAN-style solver with

```math
T(n)=O(n)
```

work, or `O(n log^k n)` if extra routing/verification overhead is explicitly charged.

So this family also lies within the desired `O(n polylog n)` class.

---

## 10. Why negative controls matter

A true separation theorem cannot stop at positive cases.
It must also say where the argument breaks.

### 10.1 Cross-block random matching

If the target depends on hidden global pairings across distant blocks, then local summaries are not sufficient unless they already encode the globally relevant pairing structure.

### 10.2 Global pseudohash / globally mixed control

If the target depends on a globally mixed recurrence or hash-like property, then any substantially compressed local summary may lose decisive information.

### Proposition 5 (No-summary boundary condition, informal)

For task families in which no sufficiently small, locally verifiable summary exists, the structural runtime advantage of the bilevel/HAN architecture weakens or disappears.

### Proof intuition

The proof of the positive theorem fails because at least one of the key assumptions breaks:

- sufficiency fails;
- local verifiability fails;
- or conditioned interaction remains dense.

Then either:

- summaries must be nearly as large as the raw input, or
- the post-summary interaction graph remains dense.

In either case, the near-linear accounting collapses.

That failure is not a bug. It is part of the intended claim.

---

## 11. Where the polylog factor can come from

It is important to be honest about where `polylog n` arises.
Common sources include:

- hierarchy depth `L = O(log n)`;
- balanced tree aggregation;
- indexing or retrieval structures;
- local verifier cost `O(polylog n)`;
- scheduling / routing data structures.

But again: if the total conditional burden already sums over all levels, then one should **not** multiply by an extra `O(log n)` merely because the hierarchy is multilevel.

---

## 12. What this note does not prove

This theorem plan does **not** yet prove:

1. that a learned router discovers the right summaries;
2. that end-to-end gradient training will find the good decomposition;
3. that hierarchy helps on every difficult task;
4. that full pseudo-recursive HAN has been formalized.

So there are really two theorem layers:

### Layer 1: algorithmic existence

There exists a HAN-style execution with near-linear or `O(n polylog n)` work on summary-compatible task families.

### Layer 2: learning or discovery

A learned system can reliably find or approximate the right decomposition.

Layer 1 is realistic now. Layer 2 is much harder.

---

## 13. Recommended theorem path

The clean development order is:

1. prove the accounting theorem;
2. prove constructive positive results for exact-summary families;
3. prove or empirically validate failure on no-summary controls;
4. then extend from bilevel to multilevel;
5. only after that, attempt pseudo-recursive refinement, lateral coordination, or learned routing.

That is the mathematically honest order.

---

## 14. Short consensus version

If this needs to be compressed into one paragraph, use:

> The first formal HAN runtime claim should be conditional rather than universal. One does not prove that HAN is always `O(n polylog n)`. Instead, one proves an accounting theorem: if a task family admits sufficient, locally verifiable, compositional summaries whose total construction cost is `O(n polylog n)`, and if conditioning on those summaries reduces the remaining interaction burden to `O(n polylog n)`, then a HAN-style execution also runs in `O(n polylog n)`. The real mathematical work is therefore not the final summation, but showing that the task family has the right summary algebra and enough conditional sparsification. This is why tree parity and segmented addition are the right first positive cases, and why no-summary controls are necessary boundary conditions.

---

## 15. Immediate next document

The most natural follow-up note is:

**`Formal_Task_Family_Definitions_for_HAN_Bilevel_Separation.md`**

It should specify:

- exact generators;
- train / test / extrapolation splits;
- oracle-HAN interfaces;
- baseline list;
- metrics;
- expected qualitative outcomes.

