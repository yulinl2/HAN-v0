# HAN Separation Benchmark Roadmap

## Working title
**HAN Separation Benchmark: When Hierarchical Architectures Help — and When They Should Not**

## Purpose

This document is the development-time north star for the repository.  
It defines the benchmark's central hypothesis, task families, evaluation protocol, implementation order, and the boundaries of the claim.

All agents working on this repo should treat this file as the canonical project-level consensus.

---

## Executive summary

The benchmark is designed to test a specific claim:

> **Hierarchical architectures are not universally better than flat models.**
> They should outperform flat models specifically on tasks where the target computation admits a **sufficient, verifiable, compositional summary**.

Equivalently:

- If a task can be rewritten from a hard dependency on the full raw input into a dependency on a small set of correct intermediate summaries, then a hierarchical architecture should have a structural advantage.
- If no such local summary exists, or if the summary is not locally verifiable, then hierarchy should not automatically help.

This benchmark therefore includes both:

- **positive cases**, where compositional summaries exist, and
- **negative controls**, where local summaries are insufficient.

That distinction is essential.  
Without negative controls, the project would risk collapsing into the vague claim that “hierarchy is just better.”

---

## Core theoretical stance

### Main hypothesis

Let the target function be \( f(x) \). The benchmark focuses on task families for which \( f \) may or may not admit a decomposition of the form

\[
f(x) = A(s_1(x_{C_1}), s_2(x_{C_2}), \dots, s_m(x_{C_m})),
\]

where:

- each \( C_j \) is a local sub-context,
- each \( s_j \) is a local summary / invariant / state,
- the top-level aggregator \( A \) combines those summaries,
- and the summaries are both:
  - **sufficient** for downstream computation, and
  - **verifiable** at the local level.

### Interpretation

The intended advantage of HAN is **not** “more memory” in a vague sense.  
More precisely, HAN should help when it can reduce the amount of information that must remain **jointly active** during computation.

So the key transition is:

- from **raw-input sensitivity**
- to **summary-space sensitivity**

In the favorable regime, hierarchy does not magically solve hard tasks.  
It instead changes *where* the hard dependency lives.

### What this benchmark is testing

This benchmark asks whether hierarchy helps because it imposes the right **structural bias**:

- separating abstraction levels,
- isolating local subproblems,
- caching locally sufficient states,
- and preventing irrelevant information from remaining jointly active.

---

## What this benchmark is **not** claiming

This project does **not** assume:

1. that hierarchy is always better than flat attention,
2. that all difficult reasoning tasks admit good summaries,
3. that “long context” problems disappear once hierarchy is introduced,
4. that vague semantic summaries are enough,
5. that any improvement from hierarchy automatically reflects better reasoning.

The intended claim is narrower:

> **HAN should help on tasks that are summary-compatible.**
> It should not necessarily help on tasks whose dependencies remain globally entangled.

---

## Design principles

All benchmark tasks should be built to reflect the following principles.

### 1. Exactness before naturalism

Start with synthetic task families where the correct summary type is mathematically clean.  
This makes the separation easier to diagnose and easier to formalize.

### 2. Positive + negative evidence

For every family where hierarchy should help, include at least one control family where it should not.

### 3. Summary type matters

A hierarchy is only meaningful if the intermediate representation is the *right* one.

Examples:

- parity -> local parity bit
- addition -> carry / partial state
- theorem-like symbolic tasks -> lemma / constraint cache
- retrieval reasoning -> verified evidence set

A wrong summary type can destroy decisive information even if the overall architecture looks hierarchical.

### 4. Verifiability matters

A summary is much more useful when a local checker can validate it.

### 5. Evaluate extrapolation, not only IID fit

The benchmark should emphasize:

- length extrapolation,
- structure extrapolation,
- distractor robustness,
- and sample efficiency.

Flat models may look competitive under IID conditions while failing under extrapolation.

---

## Benchmark structure

The benchmark contains five task families.

### Family 1: Tree-of-Parities with Distractors

#### Why this task exists
This is the cleanest initial positive case.

It combines:

- high input sensitivity,
- exact local summaries,
- adversarial distractors,
- hierarchical composition.

#### Core structure
Partition the input into blocks.  
Each block contains a mixture of relevant bits and distractors.

Define local summaries:
\[
z_j = \operatorname{PARITY}(x_{B_j}^{\text{relevant}})
\]

Define the global target by composing those block summaries, e.g. with a tree parity or another XOR-based composition.

#### What it is testing
- Can a model isolate the relevant local structure?
- Can it preserve a 1-bit sufficient summary per block?
- Does hierarchy improve robustness and extrapolation under distractors?

#### Expected result
- Flat models may succeed in-distribution.
- Flat models should degrade with longer inputs or more distractors.
- Oracle-HAN should be strong.
- Learned-HAN should help if it recovers the correct summary type.
- Flat CoT should help, but usually less cleanly than oracle hierarchy.

---

### Family 2: Segmented Addition / Carry Propagation

#### Why this task exists
This is the cleanest serial-state task.

The difficulty is not primarily from broad semantic ambiguity.  
It comes from the need to propagate a small but exact intermediate state.

#### Core structure
Provide two long binary integers and ask for exact addition.

Decompose them into segments.  
Each segment outputs a local state such as:

- partial sum,
- carry out.

#### What it is testing
- compact sufficient state,
- serial dependence,
- local state caching,
- whether intermediate supervision changes the scaling behavior.

#### Expected result
- Flat models may solve short cases.
- Long-length extrapolation and dense carry cases should be much harder.
- Hierarchical or scratchpad-style systems with explicit state passing should improve more reliably.

---

### Family 3: Tree Formula / Circuit Value

#### Why this task exists
This is the most general compositional logic family.

It bridges parity-like tasks and more general structured reasoning tasks.

#### Core structure
Construct a rooted tree whose leaves are bits and whose internal nodes are small gates, e.g.

- AND
- OR
- XOR
- MAJ
- NAND

The label of each internal node is computed recursively from its children.  
The final target is the root value.

#### What it is testing
- compositional summaries,
- tree-structured evaluation,
- whether hierarchy matches the true factorization of the task.

#### Expected result
- When functions are composition-friendly, hierarchy should help.
- XOR-heavy and depth-heavy variants should widen the gap.
- Tree-aware hierarchy should be especially strong when the structure is exposed or partially learnable.

---

### Family 4: Sparse Certificate Retrieval with Adversarial Distractors

#### Why this task exists
This is the closest positive case to long-context reasoning in realistic LLM settings.

It operationalizes **conditional sparsification**.

#### Core structure
The input consists of many regions or documents.  
Only a small number contain locally valid certificates or witnesses.

Each local certificate should be **verifiable** from the local region alone.

The global answer is produced by aggregating certificate-level signals, e.g.

- existence,
- threshold,
- consistency,
- parity,
- exact-cover style conditions.

#### What it is testing
- sparse relevance,
- local verification,
- selective routing,
- whether hierarchy reduces the amount of information that must stay jointly active.

#### Expected result
- Flat models may perform decently on short contexts.
- Performance should drop with more documents and more fake certificates.
- Hierarchical systems that verify locally and aggregate certificates should scale more gracefully.

---

### Family 5: No-Summary Negative Control

#### Why this task exists
This family is mandatory.

Without it, the benchmark cannot support the intended claim.

#### Core structure
Design tasks where local summaries are not enough.

Recommended variants:

1. **Cross-block random matching**  
   The target depends on hidden random pairings across distant blocks.

2. **Global hash-like control**  
   The target depends on a globally mixed property that resists local sufficient summaries.

#### What it is testing
- whether hierarchy fails to help when the task has no good local decomposition,
- whether the benchmark can distinguish real structure-induced gains from architecture hype.

#### Expected result
- Hierarchy should lose most of its structural advantage.
- In some variants, it may even underperform a strong flat baseline.

---

## Unified evaluation protocol

All task families should follow a shared protocol.

### Standard splits

Each family should support:

1. **IID split**  
   Train and test follow the same size and structure distribution.

2. **Length extrapolation split**  
   Test inputs are longer than training inputs.

3. **Noise extrapolation split**  
   Test inputs contain more distractors, more irrelevant regions, or more deceptive clutter.

4. **Structure extrapolation split**  
   Test inputs differ in tree depth, composition pattern, or grouping structure.

### Required baselines

At minimum, implement:

1. **Flat Transformer**
2. **Flat Transformer + CoT / intermediate supervision**
3. **Oracle-HAN**
4. **Learned-HAN**

Optional additions:

- retriever + flat aggregator,
- RNN or state-space baseline,
- symbolic solver upper bound for tiny cases.

### Required metrics

Every task family should report:

- accuracy
- length-extrapolation accuracy
- sample efficiency
- robustness to distractors / noise
- perturbation sensitivity
- intermediate-state accuracy, when available

Recommended additional metrics:

- certificate precision / recall
- routing accuracy
- calibration
- efficiency proxies related to active-state burden

### Required plots

Every family should produce:

- accuracy vs input length
- accuracy vs distractor ratio
- accuracy vs training set size
- accuracy vs structural depth / complexity

---

## Implementation order

Do **not** build all task families at once.

### Phase 1
**Tree-of-Parities with Distractors**

Reason:
- fastest clean positive result,
- exact summary algebra,
- easy to debug,
- easy to formalize.

### Phase 2
**Segmented Addition**

Reason:
- adds serial-state evidence,
- complements parity with a different type of summary.

### Phase 3
**Sparse Certificate Retrieval**

Reason:
- most relevant bridge to long-context reasoning and selective routing.

### Phase 4
**Tree Formula / Circuit Value**

Reason:
- expands the benchmark toward more general structured computation.

### Phase 5
**No-Summary Negative Control**

Reason:
- finalizes the benchmark's boundary conditions and claim discipline.

---

## Repository expectations

The repository should support the following structure or something close to it:

```text
han-separation-bench/
  README.md
  ROADMAP.md
  requirements.txt
  configs/
  data/
  src/
    generators/
    models/
    training/
    metrics/
    plots/
  scripts/
  results/
```

### Engineering expectations

- deterministic data generation from seeds
- simple config-driven experiments
- task metadata stored with every sample
- no hidden preprocessing assumptions
- easy plotting and result reproduction
- task-family interfaces should be consistent

---

## Agent instructions

All coding agents working in this repository should follow the rules below.

### Rule 1: Do not blur the claim
Never rewrite the project goal as “test whether hierarchy is better.”  
Always preserve the narrower claim about **summary-compatible tasks**.

### Rule 2: Preserve negative controls
Do not drop or de-prioritize the no-summary family just because positive cases are easier to show.

### Rule 3: Keep summary types explicit
For every task family, document what the intended local summary type is.

### Rule 4: Prefer exact synthetic tasks first
Naturalistic tasks are welcome later, but the first priority is clean separable synthetic structure.

### Rule 5: Keep the evaluation protocol unified
Baselines, metrics, and split logic should stay as comparable as possible across task families.

### Rule 6: Treat verifiability as first-class
Whenever possible, local summaries should come with a local checker.

### Rule 7: Do not overclaim from IID gains
A model doing well on IID train/test is not enough evidence.  
Extrapolation and robustness are central.

---

## Immediate MVP recommendation

The fastest convincing benchmark MVP is:

1. **Tree-of-Parities with Distractors**
2. **Segmented Addition**
3. **Cross-block Matching Negative Control**

This is enough to establish the project's core logic:

- one exact-summary positive case,
- one compact-serial-state positive case,
- one control where local summaries are insufficient.

---

## Minimal success criteria

The benchmark is doing its job if it can show all three of the following:

1. **Positive separation exists**  
   Hierarchical systems outperform flat models on at least one summary-compatible task family.

2. **The advantage is structured, not universal**  
   The advantage weakens or disappears on no-summary controls.

3. **The gain is strongest under extrapolation**  
   The clearest separation appears not merely on IID fit, but on longer, noisier, or structurally harder cases.

---

## Long-term extension ideas

After the core benchmark is stable, extensions may include:

- richer natural-language wrappers around the synthetic logic,
- learned routing under partial supervision,
- summary verification modules,
- noisy or imperfect summaries,
- theorem-like constraint accumulation,
- evidence aggregation with conflicting certificates,
- active-state cost proxies,
- theoretical toy-model analysis aligned with the benchmark families.

---

## One-sentence project summary

> **This repository tests whether hierarchical architectures help precisely when hard raw-input dependencies can be rewritten as computation over small, sufficient, verifiable, compositional summaries — and not otherwise.**
