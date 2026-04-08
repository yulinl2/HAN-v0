# HAN Benchmark Thesis

**Date:** 2026-04-08
**Author:** ChatGPT (GPT-5.4 Thinking)


## Purpose

This document is the stable north-star statement for the HAN benchmark track.

It defines the **scientific claim** the benchmark is meant to test, the **boundary conditions** of that claim, and the high-level distinction between the toy/theorem-facing and realistic/agentic layers.

This file should remain short, stable, and difficult to accidentally over-edit.

---

## One-sentence thesis

> The HAN benchmark tests whether hierarchical architectures help **specifically** when hard raw-input dependence can be reorganized into computation over **small, sufficient, verifiable, compositional summaries**, and whether that gain appears on explicit **resource-performance frontiers** rather than as a vague universal win.

---

## The core claim

The benchmark is built around a narrow claim:

- Hierarchical architectures are **not** assumed to be universally better than flat models.
- The meaningful positive regime is the **summary-compatible** regime.
- The correct unit of comparison is not only a final score, but also the **resource frontier** on which that score is achieved.

A task is in the intended positive regime when it admits a decomposition of the form

\[
f(x) = A\big(s_1(x_{C_1}), s_2(x_{C_2}), \dots, s_m(x_{C_m})\big),
\]

where each local summary \(s_j\):

1. preserves the information needed downstream,
2. can be checked locally or near-locally,
3. and is small or operationally structured enough to reduce the amount of information that must remain jointly active.

The hypothesis is that hierarchy helps by moving dependence from:

- **raw input space**
- to **summary space**.

---

## What the benchmark is trying to show

The benchmark is trying to show that, on the right task families, hierarchy can improve one or more of the following:

- sample efficiency,
- length extrapolation,
- distractor robustness,
- active-state efficiency,
- test-time compute efficiency,
- or architecture-induced overhead.

In other words, the benchmark is trying to show a **structured gain**, not a universal win.

---

## What the benchmark is not claiming

This benchmark is **not** claiming that:

1. hierarchy is always better,
2. every difficult task admits a useful summary,
3. all long-context problems disappear under hierarchy,
4. semantic compression alone is enough,
5. or higher IID accuracy alone proves better reasoning.

Those stronger claims are explicitly outside scope.

---

## Positive and negative evidence are both required

A valid benchmark story must contain both:

- **positive task families**, where the task really is summary-compatible, and
- **negative controls**, where no safe local summary exists or where global entanglement survives summarization.

Without negative controls, the project drifts into the unscientific statement that “hierarchy helped somewhere.”  
That is not enough.

The intended standard is stronger:

> hierarchy should help where summary-compatible structure exists, and should weaken or fail where it does not.

---

## The frontier principle

The benchmark should compare **frontiers**, not just single scores.

For every method and task family, the benchmark should support three comparison modes:

1. **Same-budget performance**
   - hold the resource budget fixed,
   - compare performance.

2. **Same-performance minimum budget**
   - hold a target performance threshold fixed,
   - compare the minimum budget required to reach it.

3. **Pareto frontier comparison**
   - compare non-dominated tradeoffs such as:
     - accuracy vs cost,
     - accuracy vs latency,
     - accuracy vs test-time compute,
     - accuracy vs active-state burden,
     - accuracy vs retrieved-context volume.

This is the right anti-hype discipline.

---

## Benchmark layers

The benchmark has two complementary layers.

### Layer I: Toy / theorem-facing layer

Purpose:

- clean proof-of-concept separation,
- easier interpretability,
- tighter control of budgets and perturbations,
- and better alignment with theorem-facing analysis.

This is the first layer to build.

### Layer II: Realistic language / agentic layer

Purpose:

- test whether the same frontier logic survives in realistic long-context, tool-using, repo-scale, or evidence-routing settings,
- and compare hierarchy against practical alternatives rather than only against naive flat prompting.

This is downstream of the toy layer, not a replacement for it.

---

## The role of active-state burden

This benchmark is not mainly about “more memory” in a vague sense.

The cleaner intuition is:

- some tasks require the system to keep too much raw detail jointly active;
- hierarchy helps only when that dependence can be rewritten into dependence on a smaller set of correct intermediate summaries;
- the real gain therefore appears when hierarchy reduces the **jointly active burden** without destroying decisive information.

This is why active-state proxies are first-class benchmark objects rather than optional extras.

---

## Minimal success criteria

The benchmark is doing its job if it can show all of the following:

1. **Positive separation exists**
   - hierarchy wins on at least one summary-compatible family.

2. **The gain is structured**
   - the win appears on one or more explicit frontiers, not just as a raw score bump.

3. **The gain is not universal**
   - the advantage weakens or disappears on no-summary controls.

4. **The gain strengthens under scale stress**
   - longer, noisier, deeper, or tighter-budget regimes expose the clearest separation.

---

## Short policy for future contributors

When editing benchmark docs or code, preserve the following rules:

1. Do not rewrite the claim into “hierarchy is better.”
2. Preserve negative controls.
3. Keep summary types explicit.
4. Keep verifier assumptions explicit.
5. Report frontiers, not only one-number scores.
6. Do not overclaim from IID gains.
7. Treat the toy layer as the first scientific proving ground.

---

## Relationship to supporting theory docs

This thesis doc is intentionally benchmark-facing only.

Separate supporting notes may elaborate on:

- bilevel-first theorem plans,
- conditional accounting / runtime claims,
- compiled-vs-test-time hierarchy distinctions,
- methodology reviews,
- or related-work positioning.

Those notes support the benchmark, but they are not the benchmark thesis itself.
