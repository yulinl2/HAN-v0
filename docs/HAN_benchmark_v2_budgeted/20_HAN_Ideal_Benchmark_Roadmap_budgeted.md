# HAN Ideal Benchmark Roadmap

## Working title
**HAN Benchmark Suite: Resource-Bounded Separation for Summary-Compatible Reasoning**

## Purpose

This document defines the ideal benchmark program for the HAN repository.

The benchmark is designed to test a narrow claim:

> Hierarchical architectures are not universally better than flat models.  
> They should help specifically when hard raw-input dependence can be rewritten as computation over **small, sufficient, verifiable, compositional summaries**, and the gain should appear as an improvement on one or more **resource-performance frontiers** rather than as a vague universal win.

This roadmap is intended to serve as the canonical benchmark-level north star for the theory/separation track.

---

## 1. Core claim

The benchmark should not ask only:

- “Which method gets the highest score?”

It should ask:

- **At the same resource budget, which strategy performs better?**
- **To reach the same target performance, which strategy needs less budget?**
- **On which task families does hierarchy produce a real structural advantage, and on which families does that advantage disappear?**

The key idea is that hierarchy should help when a task admits a decomposition of the form

\[
f(x) = A\big(s_1(x_{C_1}), s_2(x_{C_2}), \dots, s_m(x_{C_m})\big),
\]

where each \(s_j\) is:

- **sufficient** for downstream computation,
- **verifiable** at the local level,
- and small enough to reduce the **jointly active burden** relative to working directly in raw input space.

This is the core “summary-compatible” regime.

---

## 2. Benchmark philosophy

### 2.1 What the benchmark is trying to show

The benchmark is trying to show that hierarchy can improve one or more of the following:

- sample efficiency,
- length extrapolation,
- distractor robustness,
- active-state efficiency,
- test-time compute efficiency,
- or architecture-induced overhead.

### 2.2 What the benchmark is not claiming

The benchmark is **not** claiming that:

1. hierarchy is always better,
2. every difficult task admits a useful summary,
3. all long-context problems disappear with hierarchy,
4. semantic compression alone is sufficient,
5. or higher IID accuracy alone proves better reasoning.

### 2.3 Benchmark principle

The unit of comparison should be a **frontier**, not a single score.

For every method and task family, the benchmark should report:

1. **Fixed-budget performance curves**
2. **Minimum-budget-to-hit-threshold curves**
3. **Pareto frontiers**

---

## 3. Budget-vector view

The benchmark should be organized around an explicit budget vector.

### 3.1 Toy / theorem-facing benchmark budget

For synthetic tasks, the clean budget vector is:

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

Suggested meanings:

- \(P_{\text{coord}}\): trainable coordination/routing parameters
- \(N_{\text{train}}\): number of training examples
- \(C_{\text{train}}\): train-time compute
- \(C_{\text{test}}\): test-time compute
- \(M_{\text{active}}\): maximum active-state budget
- \(B_{\text{branch}}\): branching or rollout budget
- \(V_{\text{verify}}\): verifier-call budget

### 3.2 Realistic language/agentic benchmark budget

For LLM/agent tasks, the more operational budget vector is:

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

Suggested meanings:

- **model family**: underlying base model or model class
- **$**: cost
- **latency**: wall-clock time
- **input/output toks**: total consumed/generated tokens
- **tool calls**: code, search, execution, environment interactions
- **retrieval calls**: explicit retrieval budget
- **branches**: number of rollouts or branch expansions
- **verifier calls**: verifier/judge invocations
- \(M_{\text{active-proxy}}\): active-state proxy such as peak jointly retained context

### 3.3 Canonical comparison modes

Every task family should support three comparison modes:

#### Mode A. Same-budget performance
Fix the budget, compare performance.

#### Mode B. Same-performance minimum budget
Fix a target performance threshold, compare the minimum budget required.

#### Mode C. Pareto frontier
Plot non-dominated tradeoffs such as:

- accuracy vs cost
- accuracy vs latency
- accuracy vs test-time compute
- accuracy vs active-state burden
- accuracy vs retrieved-context volume

---

## 4. Benchmark architecture: two-layer program

The ideal benchmark should have **two layers**:

1. **Toy / theorem-facing layer**
2. **Realistic language/agentic layer**

These are complementary and should live in the same repository under a unified format.

---

## 5. Layer I: Toy / theorem-facing benchmark

This layer is for clean separations, low-level interpretability, and eventual proofs.

### 5.1 Positive task families

#### Family A. Tree-of-Parities with Distractors
Tests:

- exact local summary algebra,
- high raw-input sensitivity,
- distractor filtering,
- summary-space aggregation.

Summary type:

- block parity bit

Expected result:

- clear positive separation under extrapolation and distractors.

#### Family B. Segmented Addition / Carry Propagation
Tests:

- compact serial state,
- explicit state passing,
- workspace-like intermediate summaries.

Summary type:

- carry state / chunk-level partial state

Expected result:

- strong gain from explicit intermediate state passing.

#### Family C. Tree Formula / Circuit Value
Tests:

- general compositional logic,
- recursive local composition,
- interaction between depth and gate sensitivity.

Summary type:

- subtree value

Expected result:

- strongest on XOR-heavy / depth-heavy cases.

#### Family D. Sparse Certificate Retrieval with Adversarial Distractors
Tests:

- conditional sparsification,
- locally verifiable evidence,
- sparse relevance under distractors.

Summary type:

- verified local certificate / evidence object

Expected result:

- flatter models degrade with clutter; hierarchy helps via local verification.

### 5.2 Negative control families

#### Family E. Cross-Block Random Matching
Tests:

- failure of local sufficiency,
- hidden global pairings,
- breakdown of local closed-form summaries.

Expected result:
- hierarchy advantage weakens or disappears.

#### Family F. Global Pseudohash / Globally Mixed Control
Tests:

- globally entangled dependence,
- failure of small local summaries,
- sensitivity to irreversible information loss.

Expected result:

- local summarization should not provide structural help.

### 5.3 Toy MVP

The first minimal convincing theorem/demo benchmark should include:

1. Tree-of-Parities with Distractors
2. Segmented Addition
3. Cross-Block Random Matching

That is enough to demonstrate:

- one exact-summary positive case,
- one compact-state positive case,
- one no-summary control.

---

## 6. Layer II: Realistic language / agentic benchmark

This layer asks whether the same theory survives when the units become:

- documents,
- tools,
- repos,
- search traces,
- structured evidence,
- and agent loops.

### 6.1 Positive realistic families

#### Family G. Long-context evidence aggregation QA
Input:

- many documents
- few decisive pieces of evidence
- many distractors / near-miss evidence items

Summary type:

- verified evidence object

Final task:

- answer supported by evidence aggregation

Expected comparison:

- flat long-context
- RAG
- self-consistency
- hierarchical evidence-routing
- hierarchical evidence-routing + verifier

#### Family H. Agentic long-document clarification and synthesis
Input:

- long ambiguous problem statement
- many supporting files or documents
- multi-step clarification need

Summary type:

- clarification state + grounded local notes

Final task:

- synthesized answer or plan

Expected comparison:

- read-once prompting
- retrieve-then-read
- structured clarification tree
- hierarchical summarization + selective follow-up

#### Family I. Repo-scale bug localization and repair
Input:

- code repository
- issue description
- logs, tests, stack traces

Summary type:

- local hypotheses, file-level evidence, local test results

Final task:

- final patch / fix / diagnosis

Expected comparison:

- direct long-context code agent
- retrieve-then-repair
- planner-executor
- hierarchical localization + patching + verification

#### Family J. Tool-augmented research / synthesis tasks
Input:

- multi-step open-ended question
- search results
- computational tools
- note-taking or structured memory

Summary type:

- locally verified sub-results

Final task:

- correct grounded synthesis

Expected comparison:

- flat tool-using agent
- self-consistency
- planner-executor
- hierarchical evidence-routing with verification

### 6.2 Realistic negative controls

#### Family K. Cross-document hidden pairing
Global answer depends on hidden cross-doc pairings.

#### Family L. Global consistency / checksum tasks
Answer depends on exact globally mixed structure that resists local compression.

#### Family M. Globally entangled dispersed constraints
Any single local summary is insufficient unless it preserves almost all raw detail.

Expected result for all:

- hierarchy should not automatically dominate.

---

## 7. Baselines

### 7.1 Shared synthetic baselines

At minimum:

1. Flat Transformer
2. Flat Transformer + CoT / intermediate supervision
3. Oracle-HAN
4. Learned-HAN

Optional:

- RNN / state-space baseline
- retriever + flat aggregator
- symbolic oracle for tiny regimes

### 7.2 Shared realistic baselines

At minimum:

1. Flat long-context baseline
2. Flat + retrieval
3. Flat + self-consistency
4. Planner-executor split
5. Non-hierarchical multi-agent
6. Hierarchical summary-routing
7. Hierarchical summary-routing + verifier
8. Hierarchical summary-routing + verifier + branching

### 7.3 Two evaluation regimes for realistic systems

#### Regime 1. Same-backbone strategy comparison
Use the same model family and same budget envelope; vary only the strategy.

This isolates the effect of hierarchy.

#### Regime 2. Cross-model frontier comparison
Allow different model families, but compare them on Pareto frontiers rather than as if they were directly normalized.

---

## 8. Unified evaluation outputs

Every family should report:

### 8.1 Core performance metrics
- final accuracy
- exact match
- length-extrapolation accuracy
- noise robustness
- structure extrapolation performance
- sample efficiency

### 8.2 Intermediate / decomposition metrics
- intermediate-state accuracy
- summary fidelity
- local verifier precision / recall
- routing accuracy
- certificate precision / recall

### 8.3 Efficiency / cost metrics
- test-time compute
- train-time compute
- latency
- tool-call count
- retrieval-call count
- verifier-call count
- branch count
- active-state burden proxy

### 8.4 Robustness / perturbation metrics
- perturbation sensitivity
- single-bit / single-region flip sensitivity
- degradation under distractors
- degradation under misplaced or hidden relevant evidence

---

## 9. Required plots

Every task family should produce three families of plots.

### 9.1 Fixed-budget performance plots
- accuracy vs length at fixed test-time compute
- accuracy vs distractor ratio at fixed active-state budget
- accuracy vs structure depth at fixed sample size
- accuracy vs train size at fixed architecture and inference budget

### 9.2 Threshold frontier plots
For target thresholds such as 70/80/90/95:

- minimum train size to hit threshold
- minimum test-time compute to hit threshold
- minimum active-state budget to hit threshold
- minimum verifier budget to hit threshold
- minimum dollar cost / latency to hit threshold

### 9.3 Pareto plots
- accuracy vs cost
- accuracy vs latency
- accuracy vs active-state burden
- accuracy vs retrieved-context volume
- accuracy vs branch count

---

## 10. Implementation phases

### Phase 0. Benchmark scaffolding
- unified JSON schema
- config system
- logging
- plotting
- run registry
- task-family interfaces

### Phase 1. Toy MVP
- Tree-of-Parities with Distractors
- Segmented Addition
- Cross-Block Random Matching

Goal:

- first clean frontier-based separation story

### Phase 2. Toy extension
- Tree Formula / Circuit Value
- Global Pseudohash
- Sparse Certificate Retrieval

Goal:

- broaden positive/negative regimes and bridge toward long-context reasoning

### Phase 3. Realistic benchmark v1
- Long-context evidence aggregation QA
- Repo-scale bug localization/repair
- One realistic negative control

Goal:

- test whether the toy-theory story survives real LLM/agent settings

### Phase 4. Realistic benchmark v2
- tool-augmented synthesis
- clarification-heavy agentic tasks
- richer negative controls
- same-backbone and cross-model frontier suites

### Phase 5. Theory-aligned paperization
- distilled theorem claims
- benchmark paper tables
- frontier-based comparisons
- anti-hype boundary conditions

---

## 11. Repository expectations

Recommended structure:

```text
han-benchmark/
  README.md
  ROADMAP.md
  GENERATOR_SPEC.md
  configs/
    synthetic/
    realistic/
    baselines/
  data/
    synthetic/
    realistic/
  src/
    generators/
      synthetic/
      realistic/
    baselines/
    evaluation/
    metrics/
    plotting/
    utils/
  scripts/
  results/
    runs/
    frontiers/
    tables/
```

### Engineering requirements
- deterministic generation from seeds
- metadata on every sample
- unified run manifests
- no hidden preprocessing assumptions
- reproducible plots and tables
- consistent interfaces across families

---

## 12. Rules for benchmark contributors

1. Do not blur the claim into “hierarchy is better.”
2. Preserve negative controls.
3. Make summary types explicit.
4. Keep verifier assumptions explicit.
5. Report frontiers, not only one-number scores.
6. Separate same-budget and same-performance comparisons.
7. Treat active-state burden as a first-class metric.
8. Do not overclaim from IID gains.
9. Keep toy and realistic suites distinct but interoperable.

---

## 13. Minimal success criteria

The benchmark is succeeding if it shows all of the following:

1. **Positive separation exists**
   - hierarchy wins on at least one summary-compatible family.

2. **The gain is structured**
   - it appears as an improvement on one or more frontiers, not merely as a raw score bump.

3. **The gain is not universal**
   - it weakens or disappears on no-summary controls.

4. **The gain is strongest under scale stress**
   - longer, noisier, deeper, or more resource-constrained regimes produce the clearest separation.

---

## 14. One-sentence summary

> This repository tests whether hierarchical architectures help precisely when hard raw-input dependence can be reorganized into computation over small, sufficient, verifiable summaries, and measures that advantage through explicit resource-performance frontiers rather than through a single leaderboard score.
