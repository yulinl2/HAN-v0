# HAN Bilevel-First Theorem Plan

## Status

This note is a **bilevel-first** consolidation of the current theory direction. It is meant to serve as a clean theorem/benchmark planning memo before attempting the full multilevel or pseudo-recursive HAN formalization.

The guiding stance is narrow and disciplined:

> Hierarchical architectures should not be treated as universally better than flat models.
> The relevant claim is conditional: hierarchy should help on task families that admit **sufficient, verifiable, compositional summaries**, and should not automatically help when no such local summary exists.

This document focuses on the **first provable spine** of that claim.

---

## 1. Why start with the bilevel case?

The bilevel case already isolates the core mechanism:

- the raw input is partitioned into local regions or blocks,
- each block is mapped to a local summary or state,
- a top-level aggregator combines those summaries into the final answer.

Formally, the target family is written as

\[
f(x) = A\big(s_1(x_{B_1}), s_2(x_{B_2}), \dots, s_m(x_{B_m})\big).
\]

This is intentionally simpler than full HAN. It does **not** yet capture:

- multilevel summary chains,
- top-down refinement,
- lateral coordination,
- asynchronous updates,
- pseudo-recursive re-entry.

But it already captures the key transition:

> moving hard dependence from **raw input space** into a smaller **summary space**.

That transition is the first thing worth proving.

---

## 2. Comparison classes

For the first theorem layer, compare two families of solvers.

### 2.1 Flat family

\[
\mathcal F_{\mathrm{flat}}
\]

A flat solver operates directly on the full raw input and must realize the target computation without an explicit task-aligned intermediate summary.

### 2.2 Bilevel family

\[
\mathcal F_{\mathrm{bi}}
\]

A bilevel solver first computes local summaries and then aggregates them:

\[
x=(x_{B_1},\dots,x_{B_m}), \qquad z_j = s_j(x_{B_j}), \qquad y = A(z_1,\dots,z_m).
\]

For the first pass, routing and partition structure are treated as **given** or **oracle-exposed**. This deliberately removes confounds and focuses on the summary mechanism itself.

---

## 3. Core assumptions

The first theorem plan only needs a small set of assumptions.

### Assumption A: Summary compatibility

The task family admits a bilevel decomposition:

\[
f_n(x) = A_n\big(s_{n,1}(x_{B_1}), \dots, s_{n,m}(x_{B_m})\big).
\]

This says that there exists a task-aligned intermediate representation, rather than forcing the solver to stay in raw input space throughout.

### Assumption B: Sufficiency

Each local summary preserves exactly the information needed for downstream computation.

A clean probabilistic formulation is:

\[
P(Y \mid X) = P(Y \mid Z), \qquad Z = (Z_1,\dots,Z_m),\; Z_j = s_j(X_{B_j}).
\]

In deterministic settings, this reduces to existence of a map

\[
Y = \phi(Z).
\]

### Assumption C: Local verifiability

Each summary can be checked locally, without re-solving the full global problem.

That is, for each block there exists a checker

\[
V_j(X_{B_j}, Z_j) \in \{0,1\}
\]

that accepts the correct summary and rejects incorrect local summaries with high reliability.

This assumption is important because a compressed but unverifiable summary is only a fragile bottleneck, not a reliable computation state.

### Assumption D: Summary compression / active-state reduction

The summary is significantly smaller or more operationally manageable than the raw block:

\[
|Z_j| \ll |X_{B_j}|,
\]

or, more generally, the jointly active information required after summarization is much smaller than the jointly active burden in the raw representation.

This is the precise place where the theory should talk about **active-state burden**, not vague “more memory.”

---

## 4. Main theorem target (informal)

The first desired theorem is not “HAN always wins.”

It is closer to the following statement.

### Informal proposition

Suppose a task family is highly sensitive in raw input space, but admits a bilevel decomposition through summaries that are:

- sufficient,
- locally verifiable,
- and significantly smaller than the raw blocks.

Then a bilevel solver can relocate the hard dependency from raw input space to summary space, thereby reducing the amount of information that must remain jointly active during computation.

By contrast, a flat solver must directly realize the same task while staying sensitive to the full raw representation.

As a result, the bilevel solver should enjoy a structural advantage in at least one of the following senses:

- sample efficiency,
- extrapolation behavior,
- robustness to distractors,
- optimization geometry,
- or active-state cost.

The exact axis of advantage may depend on the task family and the model class.

---

## 5. What should be compared?

To keep the first theory layer honest, avoid making one giant undefined notion of “better.”

Instead compare along explicit quantities.

### 5.1 Learning / optimization side

Possible theorem or empirical targets:

- sample complexity,
- number of gradient steps to reach a target error,
- failure of length extrapolation,
- instability under distractors,
- sensitivity of solutions to perturbation.

### 5.2 Inference / organization side

Possible task-facing quantities:

- active-state burden,
- amount of jointly active information,
- amount of required exact cross-block interaction,
- routing/verification overhead versus raw global processing.

### 5.3 Overhead framing

The clean high-level comparison is:

\[
T_{\mathrm{total}} = T_{\mathrm{read}} + T_{\mathrm{coord}} + T_{\mathrm{solve}}.
\]

The bilevel theorem direction is strongest when it can show that the hierarchy reduces architecture-induced overhead relative to the intrinsic solve burden, rather than pretending to beat the task’s intrinsic complexity.

---

## 6. Positive task families for the first separation results

The first proofs and experiments should start from exact or near-exact summary algebras.

### 6.1 Tree-of-Parities with Distractors

This is the cleanest high-sensitivity positive case.

Partition the input into blocks:

\[
B_1, \dots, B_m.
\]

Define local summaries:

\[
z_j = \operatorname{PARITY}(x_{B_j}^{\mathrm{relevant}}).
\]

Then define the global target by a tree or top-level parity composition over the block summaries.

Why this task matters:

- raw input dependence is highly sensitive,
- there is an exact local summary,
- the summary type is closed under composition,
- distractors stress conditional sparsification.

This is likely the cleanest first positive theorem/demo family.

### 6.2 Segmented Addition / Carry Propagation

This is the cleanest compact-state positive case.

The crucial summary is not a semantic embedding but an exact local state such as

- partial sum,
- carry-out,
- or a chunk-level state transition summary.

This family complements parity by testing serial-state structure rather than pure XOR-like sensitivity.

### 6.3 Tree Formula / Circuit Value

This is the most general compositional logic family.

Each internal node computes a local gate over child values; the root gives the target. This family is valuable because it can interpolate between easier AND/OR-like structure and harder XOR-heavy structure.

---

## 7. Negative controls

A true separation story requires tasks where hierarchy should **not** enjoy automatic advantage.

### 7.1 Cross-block random matching

The target depends on hidden global pairings across distant blocks. Local summaries are not sufficient unless the pairing structure is already known.

This stresses the case where local summaries are not closed under composition.

### 7.2 Global pseudohash / globally mixed control

The target depends on a globally mixed recurrence or hash-like property. In such tasks, any local summary that is substantially smaller than the raw input tends to lose decisive information.

These controls are essential because they test whether the theory really says

> “hierarchy helps when the task is summary-compatible,”

rather than the vague and false claim

> “hierarchy is simply better.”

---

## 8. Most plausible first propositions

Here are the theorem targets that seem most realistic for the first wave.

### Proposition 1: Exact-summary positive separation

For a task family such as block/tree parity, if the target admits an exact bilevel decomposition through small local summaries, then an oracle-bilevel solver achieves stable performance under scaling conditions where a flat baseline degrades substantially.

The separation may be expressed through:

- length extrapolation,
- distractor robustness,
- or active-state burden.

### Proposition 2: State-passing advantage

For compact-serial-state tasks such as segmented addition, if the intermediate carry/state is explicitly preserved and passed, then the architecture scales more gracefully with length than a flat end-to-end solver that must implicitly rediscover that state.

### Proposition 3: No-summary boundary condition

For task families where no sufficiently small, locally verifiable local summary exists, the structural advantage of a bilevel architecture weakens or disappears.

This is the key anti-hype proposition.

---

## 9. Mathematical proof directions

The first proof layer does not need to solve everything at once. Different task families may admit different techniques.

### 9.1 Sensitivity / Boolean analysis route

For parity-like families, use:

- influence / average sensitivity,
- Fourier analysis on the Boolean cube,
- arguments that relate high input sensitivity to fragile solution geometry.

This route is strongest when the target task is globally brittle in raw space but admits exact local invariants.

### 9.2 Serial computation / circuit complexity route

For addition and related tasks, use:

- bounded-depth versus sequential-state distinctions,
- scratchpad / workspace interpretations,
- reductions to circuit-size or serial-state requirements.

This route is strongest when the key advantage comes from preserving a compact exact state rather than from merely filtering distractors.

### 9.3 Active-state / overhead route

For the broader HAN framing, use a bookkeeping and asymptotic argument around

- raw context size,
- active working footprint,
- coordination cost,
- and solve cost.

This route is particularly aligned with the long-context / low-SNR / conditional-sparsifiability memo line.

---

## 10. Recommended empirical MVP

Do **not** start with a huge benchmark suite.

The smallest convincing MVP is:

1. **Tree-of-Parities with Distractors**
2. **Segmented Addition**
3. **Cross-block Matching Negative Control**

This already gives:

- one exact-summary positive case,
- one compact-state positive case,
- one no-summary control.

That is enough to support the project’s core claim in a disciplined way.

---

## 11. How multilevel enters later

The multilevel and pseudo-recursive versions should be treated as later generalizations.

The clean strategy is:

1. prove a bilevel statement first,
2. identify closure assumptions under which the aggregator itself can be summary-compatible,
3. lift the bilevel argument recursively to a multilevel setting,
4. only then add top-down refinement, lateral coordination, and pseudo-recursive re-entry.

In this sense, multilevel HAN is best viewed as a **recursive reuse of the bilevel mechanism**, not as a completely different theorem target from the start.

---

## 12. Short version for repo-level consensus

If this needs to be compressed into one paragraph for a roadmap or theorem memo, use:

> We begin with the bilevel case because it already isolates the core mechanism of HAN: relocating hard dependence from raw input space into a smaller summary space. The first theorem target is therefore conditional rather than universal: on task families that admit sufficient, locally verifiable, compositional summaries, a bilevel architecture should enjoy a structural advantage over flat processing; on task families without such summaries, that advantage should weaken or disappear. Multilevel and pseudo-recursive HAN are treated as later generalizations built on top of this bilevel spine.

---

## 13. Immediate next step

The most natural next document after this one is:

**“Formal Task Family Definitions for the Bilevel Separation Benchmark.”**

That document should specify:

- exact generators,
- train/test/extrapolation splits,
- oracle-HAN interfaces,
- baseline list,
- metrics,
- and expected qualitative outcomes.

