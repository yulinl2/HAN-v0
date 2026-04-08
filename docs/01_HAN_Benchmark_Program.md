# HAN Benchmark Program

**Date:** 2026-04-08
**Author:** ChatGPT (GPT-5.4 Thinking)


## Purpose

This document defines the benchmark program implied by the HAN benchmark thesis.

It answers the practical question:

> What task families, baselines, splits, metrics, plots, and development phases are needed to make the benchmark scientifically convincing?

This file is the main benchmark-level planning document.

---

## Program summary

The HAN benchmark program has two layers:

1. **Toy / theorem-facing benchmark**
2. **Realistic language / agentic benchmark**

Both layers use a shared evaluation philosophy:

- positive cases and negative controls,
- explicit resource frontiers,
- unified split logic where possible,
- and a staged build order that begins with the toy MVP.

---

## 1. Comparison modes

Every task family should support the following views of separation.

### 1.1 Same-budget performance

Fix a resource budget and compare performance.

Question:

> At the same budget, does hierarchy perform better?

### 1.2 Same-performance minimum budget

Fix a performance threshold and compare the minimum budget required.

Question:

> To reach the same target performance, does hierarchy require less of at least one key resource?

### 1.3 Pareto / frontier comparison

Rather than forcing all resources into one scalar, compare non-dominated tradeoffs.

Question:

> Which methods lie on the best frontier for accuracy, latency, cost, active-state burden, or robustness?

### 1.4 Boundary-condition comparison

Positive evidence is not enough.

Question:

> On no-summary task families, does the structural advantage weaken or disappear?

This is mandatory.

---

## 2. Budget-vector view

The benchmark treats resource use as a vector rather than a single score.

### 2.1 Toy / theorem-facing budget

A useful synthetic-task budget vector is:

\[
B_{\text{toy}} =
(
P_{\text{coord}},
N_{\text{train}},
C_{\text{train}},
C_{\text{test}},
M_{\text{active}},
B_{\text{branch}},
V_{\text{verify}}
).
\]

Interpretation:

- \(P_{\text{coord}}\): coordination/routing parameters or coordination capacity
- \(N_{\text{train}}\): training examples
- \(C_{\text{train}}\): train-time compute
- \(C_{\text{test}}\): test-time compute
- \(M_{\text{active}}\): active-state budget
- \(B_{\text{branch}}\): branching / rollout budget
- \(V_{\text{verify}}\): verifier budget

### 2.2 Realistic language / agentic budget

A useful realistic-task budget vector is:

\[
B_{\text{real}} =
(
\text{model family},
\$,
\text{latency},
\text{input toks},
\text{output toks},
\text{tool calls},
\text{retrieval calls},
\text{branches},
\text{verifier calls},
M_{\text{active-proxy}}
).
\]

This is operational rather than theoretically pure, which is acceptable.

---

## 3. Layer I — Toy / theorem-facing benchmark

This layer is the first scientific priority.

### 3.1 Positive toy families

#### T1. Tree-of-Parities with Distractors

Main role:

- exact local summary algebra,
- high raw-input sensitivity,
- distractor robustness,
- conditional sparsification.

Summary type:

- block parity bit.

Expected use:

- cleanest first positive case.

#### T2. Segmented Addition / Carry Propagation

Main role:

- compact serial state,
- explicit state passing,
- distinction between local state and raw flat solving.

Summary type:

- carry state / chunk-level partial state.

Expected use:

- cleanest serial-state positive case.

#### T3. Tree Formula / Circuit Value

Main role:

- general compositional logic,
- recursive local composition,
- control over depth and gate sensitivity.

Summary type:

- subtree value.

Expected use:

- more general compositional logic benchmark.

#### T4. Sparse Certificate Retrieval with Adversarial Distractors

Main role:

- conditional sparsification,
- locally verifiable evidence,
- bridge toward long-context reasoning.

Summary type:

- verified certificate / evidence object.

Expected use:

- most natural bridge between symbolic and language-like settings.

### 3.2 Negative toy families

#### T5. Cross-Block Random Matching

Main role:

- failure of local sufficiency,
- hidden global pairings,
- breakdown of local closed-form summaries.

Expected use:

- core no-summary sanity check.

#### T6. Global Pseudohash / Globally Mixed Control

Main role:

- globally entangled dependence,
- failure of small local summaries,
- sensitivity to irreversible information loss.

Expected use:

- stronger no-summary control.

### 3.3 Toy MVP

The minimum convincing theorem/demo package is:

1. Tree-of-Parities with Distractors
2. Segmented Addition
3. Cross-Block Random Matching

This is enough to establish:

- one exact-summary positive case,
- one compact-state positive case,
- one no-summary control.

---

## 4. Layer II — Realistic language / agentic benchmark

This layer asks whether the same theory survives in more realistic settings.

### 4.1 Positive realistic families

#### R1. Long-Context Evidence Aggregation QA

Input:

- many documents,
- few decisive evidence items,
- many distractors or near-miss evidence pieces.

Summary type:

- verified evidence object.

Final task:

- answer supported by evidence aggregation.

#### R2. Agentic Long-Document Clarification and Synthesis

Input:

- long ambiguous problem statement,
- many supporting files or documents,
- possible need for multi-step clarification.

Summary type:

- clarification state plus grounded local notes.

Final task:

- synthesized answer or plan.

#### R3. Repo-Scale Bug Localization and Repair

Input:

- code repository,
- issue description,
- logs, tests, and stack traces.

Summary type:

- local hypotheses, file-level evidence, local test results.

Final task:

- final patch, fix, or diagnosis.

#### R4. Tool-Augmented Research / Synthesis

Input:

- multi-step question,
- search results,
- tools,
- note-taking or structured memory.

Summary type:

- verified sub-results.

Final task:

- grounded synthesis.

### 4.2 Realistic negative controls

#### R5. Cross-Document Hidden Pairing

Global answer depends on hidden cross-document pairings.

#### R6. Global Consistency / Checksum / Entangled Constraint Tasks

Answer depends on exact globally mixed structure that resists safe local compression.

These realistic negatives are mandatory before making strong real-world claims.

---

## 5. Baseline families

The benchmark compares **spending styles**, not just architectures.

### 5.1 Required synthetic baselines

At minimum:

1. Flat Transformer
2. Flat Transformer + intermediate supervision / auxiliary targets
3. Oracle-HAN
4. Learned-HAN

Optional:

- RNN / state-space baseline,
- retriever + flat aggregator,
- symbolic oracle for tiny settings.

### 5.2 Required realistic baselines

At minimum:

1. Flat long-context baseline
2. Flat + retrieval
3. Flat + self-consistency
4. Planner-executor split
5. Non-hierarchical multi-agent baseline
6. Hierarchical summary-routing
7. Hierarchical summary-routing + verifier
8. Hierarchical summary-routing + verifier + branching

### 5.3 Two realistic evaluation regimes

#### Regime A: Same-backbone strategy comparison

Hold the same model family fixed and vary only the strategy.

#### Regime B: Cross-model frontier comparison

Allow different model families, but compare them through frontier plots rather than pretending they are directly normalized.

---

## 6. Shared split design

Every task family should support at least four split types.

### Required splits

1. **IID**
2. **Length extrapolation**
3. **Noise extrapolation**
4. **Structure extrapolation**

### Optional but recommended extensions

For some tasks, also support:

5. **Budget extrapolation**
6. **Shifted evidence placement**
7. **Buried-evidence shift**
8. **Distribution shift**
9. **Hard-composition split**

Not every family needs every extension, but these should remain part of the project vocabulary.

---

## 7. Required metrics

### 7.1 Core performance metrics

Every family should report:

- final accuracy / success rate,
- exact match where meaningful,
- length-extrapolation accuracy,
- noise robustness,
- structure extrapolation performance,
- sample efficiency.

### 7.2 Intermediate / decomposition metrics

Whenever available, also report:

- intermediate-state accuracy,
- summary fidelity,
- routing accuracy,
- local verifier precision / recall,
- certificate precision / recall.

### 7.3 Efficiency / cost metrics

Where measurable, also report:

- train-time compute,
- test-time compute,
- cost,
- latency,
- tool-call count,
- retrieval-call count,
- verifier-call count,
- branch count,
- active-state burden proxy.

### 7.4 Robustness / perturbation metrics

Also report:

- perturbation sensitivity,
- degradation under distractors,
- degradation under misplaced or hidden relevant evidence,
- and other task-local perturbation probes.

---

## 8. Required plots

Every task family should produce three families of plots.

### 8.1 Fixed-budget performance plots

Examples:

- accuracy vs length at fixed test-time compute,
- accuracy vs distractor ratio at fixed active-state budget,
- accuracy vs structure depth at fixed sample size,
- accuracy vs train size at fixed architecture and inference budget.

### 8.2 Threshold frontier plots

For thresholds such as 70 / 80 / 90 / 95, report:

- minimum train size to hit threshold,
- minimum test-time compute to hit threshold,
- minimum active-state budget to hit threshold,
- minimum verifier budget to hit threshold,
- minimum cost or latency to hit threshold.

### 8.3 Pareto plots

Examples:

- accuracy vs cost,
- accuracy vs latency,
- accuracy vs active-state burden,
- accuracy vs retrieved-context volume,
- accuracy vs branch count.

These threshold menus are default reporting suggestions, not sacred constants.

---

## 9. Development phases

### Phase 0 — Benchmark scaffolding

Deliverables:

- canonical docs,
- generator contract,
- run/config conventions,
- logging and plotting scaffolding,
- task-family interfaces.

### Phase 1 — Toy MVP

Build only:

1. Tree-of-Parities with Distractors
2. Segmented Addition
3. Cross-Block Random Matching

Goal:

- first clean positive/negative frontier story.

### Phase 2 — Toy extension

Add:

- Tree Formula / Circuit Value
- Sparse Certificate Retrieval
- Global Pseudohash

Goal:

- broaden positive/negative regimes,
- and bridge toward long-context reasoning.

### Phase 3 — Realistic benchmark v1

Build:

- Long-Context Evidence Aggregation QA
- Repo-Scale Bug Localization and Repair
- one realistic negative control

Goal:

- test whether the toy-theory story survives realistic settings.

### Phase 4 — Realistic benchmark v2

Add:

- clarification-heavy agentic tasks,
- tool-augmented synthesis,
- richer negative controls,
- and broader same-backbone / cross-model frontier suites.

### Phase 5 — Theory-aligned paperization

Standardize:

- benchmark tables,
- frontier plots,
- threshold plots,
- ablations,
- qualitative failure analysis,
- and anti-hype boundary conditions.

---

## 10. Minimal program success criteria

The benchmark is succeeding if it shows all of the following:

1. **Positive separation exists**
2. **The gain is structured**
3. **The gain is not universal**
4. **The gain is strongest under scale stress**

That is the minimal benchmark narrative.

---

## 11. Organizational principle

The benchmark repo should make positive/negative and toy/realistic structure visible.

A recommended conceptual organization is:

```text
benchmark/
  toy/
    positives/
    negatives/
  realistic/
    positives/
    negatives/
```

The exact file layout may vary, but the conceptual separation should not disappear.

---

## 12. Editing policy

When editing this file:

- preserve the narrow claim,
- preserve negative controls,
- preserve the frontier view,
- do not overfit the program to a single current implementation,
- and do not let the realistic layer swallow the toy layer.
