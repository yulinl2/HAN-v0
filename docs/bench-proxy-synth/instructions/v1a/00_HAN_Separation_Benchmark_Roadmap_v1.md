# HAN Separation Benchmark Roadmap (v1)

## Working title
**HAN Separation Benchmark: Summary-Compatible Structure, Resource Frontiers, and Boundary Conditions**

## Status
This document is the current roadmap for the benchmark-facing branch of the HAN repository.
It supersedes earlier versions that focused mainly on positive summary-compatible toy tasks, by explicitly adding:

1. **multi-fold separation criteria** rather than a single vague notion of “better,”
2. **budget-vector evaluation** rather than one scalar cost,
3. **both toy and realistic/agentic benchmark layers**, and
4. **positive and negative task families** at both layers.

The central project stance remains narrow and disciplined:

> Hierarchical architectures should not be treated as universally better than flat models.
> The meaningful claim is conditional: hierarchy should help on tasks that admit **sufficient, verifiable, compositional summaries**, and should not automatically help when no such local summary exists.

---

## 1. Core benchmark thesis

The benchmark is designed to test whether a hierarchical architecture helps by relocating hard dependence from **raw input space** into a smaller **summary space**, thereby reducing the amount of information that must remain jointly active during computation.

The benchmark is **not** trying to prove that hierarchy is always better.
It is trying to identify the regimes where hierarchy has a structural advantage, the resource axis on which that advantage appears, and the regimes where the advantage should weaken or disappear.

---

## 2. Multi-fold separation targets

The benchmark should support three complementary views of separation.

### 2.1 Same-budget performance separation
For a budget vector

\[
B = (P_{\text{cap}}, P_{\text{coord}}, N_{\text{train}}, C_{\text{train}}, C_{\text{test}}, M_{\text{active}}, B_{\text{branch}}, V_{\text{verify}}, R_{\text{retrieve}}),
\]

compare

\[
\mathrm{Perf}_A(B)
\]

for architecture/strategy family \(A\).

The question is:

> At the same budget, does hierarchy achieve better performance?

### 2.2 Fixed-performance minimal-budget separation
For a target performance level \(\tau\), define

\[
B_A^\star(\tau) = \inf\{B : \mathrm{Perf}_A(B) \ge \tau\}.
\]

The question is:

> To reach the same target performance, does hierarchy need less of at least one key resource?

### 2.3 Pareto / frontier separation
Rather than collapsing all resources into one scalar too early, the benchmark should identify non-dominated tradeoffs.

The question is:

> Which strategies lie on the best frontier for accuracy, latency, cost, active-state burden, or robustness?

### 2.4 Boundary-condition separation
Positive separation alone is not enough.
The benchmark must also show:

> On no-summary task families, the structural advantage of hierarchy weakens or disappears.

This is the anti-hype clause and is required for a valid claim.

---

## 3. Budget vector design

The benchmark should treat resource use as a vector, not a single number.

### 3.1 Generic budget vector

\[
B = (P_{\text{cap}}, P_{\text{coord}}, N_{\text{train}}, C_{\text{train}}, C_{\text{test}}, M_{\text{active}}, B_{\text{branch}}, V_{\text{verify}}, R_{\text{retrieve}})
\]

where:

- **\(P_{\text{cap}}\)**: capability parameters or fixed backbone capacity
- **\(P_{\text{coord}}\)**: extra routing / coordination / memory / controller parameters
- **\(N_{\text{train}}\)**: train examples or trace budget
- **\(C_{\text{train}}\)**: train-time compute
- **\(C_{\text{test}}\)**: test-time compute
- **\(M_{\text{active}}\)**: active-state budget or peak jointly active footprint
- **\(B_{\text{branch}}\)**: branching / rollout budget
- **\(V_{\text{verify}}\)**: verifier budget
- **\(R_{\text{retrieve}}\)**: retrieval budget

### 3.2 Toy benchmark budget vector
For toy tasks, the benchmark can directly control:

\[
B_{\text{toy}} = (P_{\text{coord}}, N_{\text{train}}, C_{\text{train}}, C_{\text{test}}, M_{\text{active}}, B_{\text{branch}}, V_{\text{verify}})
\]

Usually the backbone family should be held fixed inside one experiment.

### 3.3 Realistic benchmark budget vector
For realistic LLM/agentic tasks, exact parameter parity is often impossible across proprietary models.
Use an operational vector such as:

\[
B_{\text{real}} = (\text{model family}, \$\text{ cost}, \text{latency}, \text{input tokens}, \text{output tokens}, \text{tool calls}, \text{retrieval calls}, \text{branches}, \text{verifier calls}, M_{\text{active-proxy}})
\]

---

## 4. Benchmark layers

The benchmark has two layers that should be developed in order.

### Layer A: Toy / theorem-facing benchmark
Purpose:

- clean proof-of-concept separation,
- easier interpretation,
- tighter control of budgets,
- theorem/demo alignment.

### Layer B: Realistic language / agentic benchmark
Purpose:

- test whether the same frontier story survives in real long-context, tool-using, agentic settings,
- compare hierarchy to related practical strategies rather than to a straw-man flat baseline only.

---

## 5. Toy benchmark suite

### 5.1 Positive task families

#### Family T1: Tree-of-Parities with Distractors
Main role:

- exact local summary algebra,
- high raw-input sensitivity,
- distractor robustness,
- conditional sparsification.

Expected local summary:

- block parity bit.

Expected global composition:

- XOR tree or parity over block summaries.

#### Family T2: Segmented Addition / Carry Propagation
Main role:

- compact serial state,
- explicit state passing,
- distinction between local state and global flat solving.

Expected local summary:

- carry / partial-sum state.

#### Family T3: Tree Formula / Circuit Value
Main role:

- general compositional logic,
- control over tree depth and gate type,
- interpolation between easier and harder compositional regimes.


Expected local summary:

- subtree value.

#### Family T4: Sparse Certificate Retrieval with Adversarial Distractors
Main role:

- bridge from symbolic toy tasks to realistic long-context reasoning,
- evidence routing,
- local verification.

Expected local summary:

- verified certificate object.

### 5.2 Negative task families

#### Family T5: Cross-Block Random Matching
Main role:

- local summaries are insufficient unless hidden global pairing is already known.

#### Family T6: Global Pseudohash / Globally Mixed Control
Main role:

- any substantially compressed local summary loses decisive information.

### 5.3 What toy positives and negatives should show

The toy suite succeeds if it demonstrates all three:

1. hierarchy has a measurable structural advantage on at least one positive family,
2. the gain appears on an interpretable frontier such as sample efficiency, active-state burden, extrapolation, or distractor robustness,
3. the gain weakens or disappears on the negative controls.

---

## 6. Realistic language / agentic benchmark suite

### 6.1 Positive task families

#### Family R1: Long-Context Evidence Aggregation QA
Input:

- many documents,
- only a few contain decisive evidence.

Expected local summary:

- verified evidence object, citation, or grounded evidence tuple.

Expected global aggregation:

- threshold / consistency / conflict resolution over evidence.

#### Family R2: Agentic Long-Document Understanding with Clarification
Input:

- long or multi-document context,
- vague or underspecified task,
- possible multi-step clarification or retrieval.

Expected local summary:

- clarification note, scoped evidence set, local plan fragment.

Expected global aggregation:

- answer after iterative clarification and evidence routing.

#### Family R3: Repo-Scale Bug Localization and Repair
Input:

- codebase + issue + logs + tests.

Expected local summary:

- file-level or module-level diagnosis,
- local patch candidate,
- local test result.

Expected global aggregation:

- final repair proposal and global verification outcome.

#### Family R4: Tool-Augmented Research / Synthesis Tasks
Input:

- ambiguous multi-step question requiring search, retrieval, code, or structured note-keeping.

Expected local summary:

- verified subresult object, source-grounded note, tool output summary.

Expected global aggregation:

- final synthesis with grounded support.

### 6.2 Realistic negative controls

#### Family R5: Cross-Document Hidden Pairing
Language-wrapped version of cross-block matching.
Local summaries are unsafe unless nearly all cross-document structure is preserved.

#### Family R6: Global Consistency / Checksum / Entangled Constraint Tasks
Examples:

- dispersed constraints with no reliable local sufficient summary,
- hidden contradiction anywhere invalidates the global answer,
- exact global recurrence or checksum over all parts.

### 6.3 What the realistic benchmark should show

The realistic suite should test whether hierarchy remains competitive when compared against practical alternatives, not just against naive flat prompting.
The central question is not “does hierarchy win?” but rather:

> On which real tasks does hierarchy occupy a better cost/accuracy/latency frontier, and why?

---

## 7. Baseline families

The benchmark should compare **spending styles**, not just architectures.

### 7.1 Required toy baselines

- Flat transformer
- Flat transformer + intermediate supervision / CoT
- Oracle-HAN
- Learned-HAN
- Optional RNN / state-space baseline for serial tasks

### 7.2 Required realistic baselines

- Flat long-context prompting
- Flat + retrieval / RAG
- Flat + self-consistency / multiple rollouts
- Planner-executor or simple workflow agent
- Non-hierarchical multi-agent baseline
- Hierarchical routing baseline
- Hierarchical routing + verifier
- Hierarchical routing + verifier + branching

### 7.3 Two comparison levels for realistic tasks

#### Level 1: Same-backbone strategy comparison
Hold the underlying model family fixed and compare strategies only.
This isolates architecture/coordination effects.

#### Level 2: Cross-model frontier comparison
Allow different model families but compare them only through common budget envelopes and Pareto frontiers.

---

## 8. Unified split design

Every task family should support four split types.

1. **IID split**
2. **Length extrapolation split**
3. **Noise extrapolation split**
4. **Structure extrapolation split**

For realistic tasks, add two optional variants:

5. **Budget extrapolation split**
   - evaluate under stricter inference/tool budgets than training/evaluation development assumed.

6. **Shifted evidence placement split**
   - move decisive evidence into more adversarial or buried locations.

---

## 9. Required metrics

Every task family should report:

- final accuracy / success rate
- exact match where meaningful
- length-extrapolation accuracy
- noise robustness
- sample efficiency
- perturbation sensitivity
- intermediate-state accuracy when available

### 9.1 Toy-specific recommended metrics
- local summary fidelity
- routing accuracy
- active-state burden
- verifier precision / recall

### 9.2 Realistic-task recommended metrics
- grounded evidence precision / recall
- citation faithfulness
- localization recall (for repo tasks)
- patch validity / test pass rate
- cost in dollars
- latency
- total tokens
- number of tool calls
- number of retrieval calls
- peak active-state proxy

---

## 10. Required plots

Each task family should support three views.

### View A: Same-budget performance curves
Examples:

- accuracy vs length at fixed test budget,
- accuracy vs distractor ratio at fixed active-state budget,
- accuracy vs depth at fixed training and inference budget.

### View B: Minimal-budget-to-threshold frontiers
Examples:

- minimum train examples to hit 90%,
- minimum verifier calls to hit 90%,
- minimum active-state budget to hit 90%,
- minimum cost or latency to hit 90%.

### View C: Pareto frontiers
Examples:

- accuracy vs latency,
- accuracy vs cost,
- accuracy vs peak active-state burden,
- accuracy vs branches / verifier calls.

---

## 11. Benchmark organization principle

The repo should make the positive/negative and toy/realistic structure explicit.
A clean top-level organization is:

```text
benchmark/
  toy/
    positives/
    negatives/
  realistic/
    positives/
    negatives/
```

This prevents the project from drifting into a vague “hierarchy helped somewhere” narrative.

---

## 12. Repository implementation phases

### Phase 0: Canonical docs and benchmark contracts
Deliverables:

- roadmap,
- generator spec,
- JSON schemas,
- run configuration templates,
- baseline interfaces.

### Phase 1: Toy MVP
Build only:

1. Tree-of-Parities with Distractors
2. Segmented Addition
3. Cross-Block Random Matching

Reason:

- fastest clean positive/negative story,
- best theorem/demo alignment,
- easy debugging and plotting.

### Phase 2: Extended toy suite
Add:

- Tree Formula / Circuit Value
- Sparse Certificate Retrieval
- Global Pseudohash negative control

### Phase 3: Realistic MVP
Build:

- Long-Context Evidence Aggregation QA
- Repo-Scale Bug Localization and Repair
- one realistic negative control

### Phase 4: Full realistic suite
Add:

- clarification-heavy agentic tasks,
- tool-augmented research/synthesis,
- more entangled no-summary controls.

### Phase 5: Paper-quality frontier reporting
Standardize:

- fixed-budget curves,
- threshold frontiers,
- Pareto frontiers,
- ablation tables,
- qualitative failure analysis.

---

## 13. Minimal success criteria

The benchmark is successful if it can demonstrate all of the following.

### Criterion 1: Positive separation exists
Hierarchy outperforms flat or non-hierarchical baselines on at least one summary-compatible task family.

### Criterion 2: The advantage is structured, not universal
The advantage weakens or disappears on no-summary controls.

### Criterion 3: The frontier story is visible
The gain appears on at least one explicit frontier such as:

- lower sample budget,
- lower inference budget,
- lower active-state burden,
- better distractor robustness,
- or better length extrapolation.

### Criterion 4: The realistic story survives
At least one realistic benchmark family should show that the same frontier logic carries beyond synthetic tasks.

---

## 14. Agent instructions for the benchmark branch

All contributors and coding agents should follow these rules.

### Rule 1
Do not restate the project as “test whether hierarchy is better.”
Always preserve the narrower claim about summary-compatible tasks and boundary conditions.

### Rule 2
Do not drop negative controls just because they are harder or less flattering.

### Rule 3
Keep the resource vector explicit.
Do not reduce all comparisons to a single scalar unless the scalar is clearly defined as a downstream reporting choice.

### Rule 4
Prefer exact synthetic structures before naturalistic wrappers.

### Rule 5
Use the same reporting protocol across task families whenever possible.

### Rule 6
Treat verifiability as first-class.
A summary without local checking is not automatically a valid benchmark object.

### Rule 7
Do not overclaim from IID gains.
The strongest evidence should come from extrapolation and frontier comparisons.

---

## 15. One-paragraph project summary

> This benchmark tests whether hierarchical architectures help precisely when hard raw-input dependence can be rewritten as computation over smaller, sufficient, verifiable, compositional summaries. It does so by comparing flat, hierarchical, and related practical strategies under explicit budget vectors, using both toy and realistic task families, and by requiring both positive summary-compatible cases and negative no-summary controls.
