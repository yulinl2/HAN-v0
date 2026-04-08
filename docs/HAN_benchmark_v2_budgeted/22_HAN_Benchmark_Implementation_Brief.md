# HAN Separation Benchmark — Implementation Brief for Claude Code

This brief is the single implementation-facing source of truth for the current benchmark direction.

It consolidates:

- the project-level roadmap,
- the bilevel-first theorem spine,
- the compiled-vs-test-time hierarchy distinction,
- and the detailed generator/task specs.

---

## 1. Scientific goal

Build a benchmark that tests the following **conditional** claim:

> Hierarchical architectures are **not** universally better than flat models.
> They should help specifically on task families that admit **sufficient, verifiable, compositional summaries**.

Equivalent framing:
- If a task can be rewritten from a hard dependence on the full raw input into dependence on a small set of correct intermediate summaries, hierarchy should have a structural advantage.
- If no such local summary exists, hierarchy should not automatically help.

This benchmark therefore **must** include:
- positive cases where good summaries exist,
- and negative controls where they do not.

---

## 2. Theory stance

We are starting from the **bilevel** case, not the full pseudo-recursive HAN.

The core theorem-facing object is:

\[
f(x) = A\big(s_1(x_{B_1}), s_2(x_{B_2}), \dots, s_m(x_{B_m})\big)
\]

where:
- each \(B_j\) is a local block / region,
- each \(s_j\) is a task-aligned local summary or state,
- the summary is **sufficient** for downstream computation,
- the summary is **locally verifiable**,
- and the top-level aggregator \(A\) operates on summaries rather than raw inputs.

The point is to test whether hierarchy helps by relocating dependence from:
- **raw-input space**
- to **summary space**.

This is a benchmark about:
- conditional sparsification,
- active-state burden,
- extrapolation,
- and structured rather than universal gains.

---

## 3. What counts as “HAN” here

For this benchmark, distinguish two classes clearly.

### Static / compiled hierarchy
A single learned map:
\[
y = g_\theta(x)
\]
This includes flat baselines and train-time hierarchical baselines such as end-to-end summary bottleneck models.

### HAN-style solver
A test-time or solver-style architecture that runs over explicit local summaries, interfaces, and optional verifiers:
\[
y = \Pi_\phi(x)
\]
where the computation may include:
- local processing,
- explicit summary formation,
- local verification,
- aggregation,
- and possibly routing / scheduling.

For the **first benchmark version**, we do **not** need full pseudo-recursive multilevel coordination.
We only need a disciplined bilevel approximation:
- local summary stage,
- then top-level aggregation.

In practice, the implemented models should include both:
- train-time proxies (to establish signal cleanly),
- and oracle-HAN-style structured baselines.

---

## 4. Benchmark task families

Implement the following families.

### Positive families
1. **Tree-of-Parities with Distractors**
2. **Segmented Addition / Carry Propagation**
3. **Tree Formula / Circuit Value**
4. **Sparse Certificate Retrieval with Adversarial Distractors**

### Negative controls
5. **Cross-Block Random Matching**
6. **Global Pseudohash Control**

### Build order
Follow this order:
1. Tree-of-Parities with Distractors
2. Segmented Addition
3. Cross-Block Random Matching
4. Sparse Certificate Retrieval
5. Tree Formula
6. Global Pseudohash

### Minimal MVP
If implementation time is limited, build only:
1. Tree-of-Parities with Distractors
2. Segmented Addition
3. Cross-Block Random Matching

That is enough to establish:
- one exact-summary positive case,
- one compact-state positive case,
- one no-summary control.

---

## 5. Global data format

Each example should be stored as JSON with this schema:

```json
{
  "task_family": "tree_parity",
  "task_name": "tree_parity_depth3_noise20",
  "split": "train",
  "input_text": "full text prompt shown to the model",
  "target": "1",
  "intermediate_targets": {},
  "meta": {
    "seed": 123,
    "difficulty": "medium"
  },
  "oracle_structure": {},
  "verifier_info": {},
  "raw_structured_input": {}
}
```

Field meanings:
- `input_text`: prompt given to the model
- `target`: final answer
- `intermediate_targets`: local summaries / carry states / certificate labels if available
- `meta`: configuration metadata
- `oracle_structure`: block / tree / document grouping for oracle-HAN
- `verifier_info`: exact local checking info
- `raw_structured_input`: machine-readable problem instance for deterministic evaluation

---

## 6. Shared split design

Every task family must support four split types.

### 1. IID
Train and test from the same parameter range.

### 2. Length extrapolation
Train on shorter instances, test on longer ones.

### 3. Noise extrapolation
Train on lower distractor / fake-certificate / clutter levels, test on higher levels.

### 4. Structure extrapolation
Train on shallower / simpler structures, test on deeper or differently composed ones.

---

## 7. Shared baselines

Implement at least the following baselines.

### A. Flat Transformer
Reads the whole input and predicts only the final answer.

### B. Flat Transformer + Intermediate Supervision
Flat architecture, but optionally supervised on intermediate states or trained with auxiliary objectives.

### C. Oracle-HAN
The correct decomposition is exposed.
Local modules receive the true blocks / chunks / docs / subtrees, and the correct summary type is used.

### D. Learned-HAN
The system must learn routing, local summary formation, and aggregation.

Optional additions:
- retriever + flat aggregator
- scratchpad baseline
- RNN / state-space baseline
- symbolic oracle upper bound on tiny cases

---

## 8. Shared metrics

For all tasks, compute:
- final accuracy
- exact match
- length-extrapolation accuracy
- noise robustness curve
- sample efficiency curve
- perturbation sensitivity
- intermediate-state accuracy where available

Optional:
- calibration
- routing accuracy
- summary fidelity
- verifier precision / recall
- support-set F1 for retrieval-style tasks

---

## 9. Budget proxies beyond accuracy

The benchmark should report more than final performance.

Use the bookkeeping decomposition:
\[
T_{\mathrm{total}} = T_{\mathrm{read}} + T_{\mathrm{coord}} + T_{\mathrm{solve}}
\]

Also track the following proxies.

### A. Billed token cost
\[
R_{\mathrm{bill}} = \sum_{c} \text{billed tokens}(c)
\]

### B. Total raw read volume
\[
R_{\mathrm{raw}} = \sum_c |\text{source tokens shown in call } c|
\]

### C. Unique source coverage
\[
U_{\mathrm{raw}} = \left|\bigcup_c \text{source tokens shown in call } c\right|
\]

### D. Read duplication ratio
\[
\rho_{\mathrm{dup}} = \frac{R_{\mathrm{raw}}}{U_{\mathrm{raw}}}
\]

### E. Peak active-state burden
\[
M_{\max} = \max_t m_t
\]
where \(m_t\) is the amount of information jointly active at step \(t\).

### F. Integrated active-state burden
\[
M_{\Sigma} = \sum_t m_t
\]
or the dense-attention proxy
\[
Q = \sum_t m_t^2
\]

### G. Coordination overhead
\[
C_{\mathrm{coord}} = \#\text{model calls} + \beta\#\text{messages} + \gamma\#\text{verifier calls} + \delta\#\text{branches}
\]

### H. Wall-clock latency
Track end-to-end runtime and call count.

The main reporting object should be an **accuracy–budget frontier**, not just accuracy.

---

## 10. Task 1 — Tree-of-Parities with Distractors

### Core idea
This is the cleanest positive case:
- high raw-input sensitivity,
- exact local summary algebra,
- controllable distractors,
- and strong expected hierarchy advantage.

### Formal definition
Partition the input into blocks:
\[
B_1, B_2, \dots, B_m
\]

Each block contains relevant and distractor symbols.

Define local summary:
\[
z_j = \mathrm{PARITY}(B_j^{\text{relevant}})
\]

Define global target:
\[
y = T(z_1, z_2, \dots, z_m)
\]

Recommended default:
- local summary = block parity bit
- global composition = binary XOR tree

### Generator config
```python
TreeParityConfig(
    num_blocks: int,
    block_size: int,
    num_relevant_per_block: int,
    distractor_ratio: float,
    tree_branching_factor: int,
    tree_depth: int,
    relevant_marker_mode: str,   # "explicit", "implicit", "hidden-rule"
    symbol_alphabet_size: int,
    distractor_type: str,        # "random_bits", "near_relevant", "patterned"
    output_mode: str,            # "bit", "text_bit"
    seed: int,
)
```

### Intermediate targets
- block parity list
- internal tree node values

### Oracle-HAN contract
Local module returns:
- block parity
- optional verifier trace over relevant positions

Global aggregator receives:
- block summaries
- composition tree

### Expected qualitative result
- flat model works better IID than under extrapolation
- flat model degrades with longer/noisier inputs
- oracle-HAN is much more robust
- learned-HAN helps only if it recovers the correct summary type

### Key ablations
- remove distractors
- replace exact parity summary with embedding-only summary
- remove intermediate supervision
- hide relevant positions
- replace logical aggregation with average pooling

---

## 11. Task 2 — Segmented Addition / Carry Propagation

### Core idea
This is the compact serial-state positive case.
The correct summary is not semantic; it is an exact local state.

### Formal definition
Given two integers:
\[
a = a_1a_2\dots a_n, \quad b = b_1b_2\dots b_n
\]
Target:
\[
y = a+b
\]

Partition into chunks:
\[
(a^{(1)}, b^{(1)}), \dots, (a^{(m)}, b^{(m)})
\]

Each chunk summary is:
\[
s_j = (\text{partial sum chunk}, \text{carry out})
\]

### Generator config
```python
SegmentedAdditionConfig(
    total_bits: int,
    chunk_size: int,
    base: int,
    carry_density_mode: str,   # "low", "mixed", "high"
    formatting_noise: float,
    expose_carry_in: bool,
    request_intermediate_outputs: bool,
    seed: int,
)
```

### Intermediate targets
- carry chain
- chunk sums

### Oracle-HAN contract
Local module input:
- chunk of A
- chunk of B
- carry_in

Local module output:
- sum_chunk
- carry_out

Global aggregator:
- stitches chunk outputs together in order

### Expected qualitative result
- flat models can learn short addition
- longer lengths and dense-carry cases reveal failures
- explicit state passing should help strongly
- oracle-HAN should scale better with length

### Key ablations
- remove explicit carry supervision
- vary chunk size
- reverse chunk order
- add distracting numeric text
- require only final answer vs final + intermediate carry chain

---

## 12. Task 3 — Tree Formula / Circuit Value

### Core idea
General compositional logic family.
Tests whether hierarchy helps when the task truly factors recursively.

### Formal definition
Leaves are bits:
\[
x_1, x_2, \dots, x_n
\]
Internal nodes are gates:
\[
g_v \in \{AND, OR, XOR, MAJ, NAND\}
\]
Node values:
\[
z_v = g_v(z_{c_1}, \dots, z_{c_k})
\]
Target = root value.

### Generator config
```python
TreeFormulaConfig(
    num_leaves: int,
    tree_depth: int,
    branching_factor: int,
    gate_set: list[str],
    xor_fraction: float,
    balanced: bool,
    representation_mode: str,   # "explicit_tree", "prefix", "infix", "parenthesized"
    distractor_subtrees: int,
    seed: int,
)
```

### Intermediate targets
- internal node values

### Expected qualitative result
- low-sensitivity gate mixes may be manageable for flat models
- XOR-heavy or deeper formulas should favor hierarchy more
- oracle-HAN should be strong when structure is exposed

### Key ablations
- use only AND/OR
- increase XOR fraction
- vary depth while holding leaf count fixed
- explicit tree serialization vs flattened text
- with / without local node-value supervision

---

## 13. Task 4 — Sparse Certificate Retrieval with Adversarial Distractors

### Core idea
Most natural language-like positive case.
This directly operationalizes conditional sparsification.

The right summary is a **locally verifiable certificate**, not a fuzzy semantic gist.

### Formal definition
Input documents:
\[
R_1, R_2, \dots, R_m
\]
Each document may contain a certificate \(c_j\): absent / valid / invalid / conflicting.

Global answer:
\[
y = A(c_1, c_2, \dots, c_m)
\]

Aggregator rules can be:
- at least \(k\) valid certificates exist
- all required certificate types are covered
- no certificate conflict
- exact-threshold / parity / consistency rule

### Generator config
```python
SparseCertConfig(
    num_docs: int,
    doc_length: int,
    num_relevant_docs: int,
    fake_cert_ratio: float,
    certificate_type: str,        # "checksum", "key-match", "triplet-rule"
    aggregator_rule: str,         # "exists_k", "exact_k", "all_types", "consistency"
    distractor_style: str,        # "random", "near_miss", "format_clone"
    mention_noise: float,
    seed: int,
)
```

### Local certificate designs
Use exact symbolic rules, e.g.:
- checksum certificate
- key-match certificate
- triplet-rule certificate

### Required output
Do not score only the final answer.
Require:
- final TRUE/FALSE (or class label)
- supporting document IDs
- document-level certificate statuses

### Oracle-HAN contract
Local module returns:
- certificate present/valid flag
- certificate type
- normalized evidence fields

Global aggregator receives:
- doc-level summaries
- aggregator rule

### Expected qualitative result
- flat models may do okay on short clean inputs
- fake certificates and long contexts hurt flat models
- local verification + aggregation should help significantly
- retrieval without verification should fail on near-miss distractors

### Key ablations
- replace exact certificate with fuzzy text-only clue
- remove local verification
- increase near-miss fake certificates
- increase irrelevant documents
- vary aggregator from existential to exact-threshold / conflict-sensitive

---

## 14. Task 5 — Cross-Block Random Matching (negative control)

### Core idea
Local summaries are not sufficient unless the global matching structure is already known.

### Formal definition
Partition into blocks \(B_1, \dots, B_m\).
A hidden global matching \(M\) pairs blocks.
Target:
\[
y = \bigoplus_{(i,j)\in M} h(B_i, B_j)
\]

### Generator config
```python
CrossBlockMatchConfig(
    num_blocks: int,
    block_size: int,
    interaction_rule: str,   # "xor_match", "equality_match", "pair_hash"
    reveal_matching: bool,
    distractor_ratio: float,
    seed: int,
)
```

### Why it matters
Local summary types are not closed under composition unless the matching structure is known.

### Expected qualitative result
- hierarchy should lose much of its structural advantage
- learned-HAN may even underperform
- this is a boundary-condition sanity check

---

## 15. Task 6 — Global Pseudohash Control (negative control)

### Core idea
Globally mixed dependence that resists local sufficient summaries.

### Formal definition
Given a long token sequence \(x\), define:
\[
y = \mathbf{1}\{H(x) \in S\}
\]
where \(H\) is a toy globally mixing recurrence.

Example:
```python
state = 0
for i, token in enumerate(tokens):
    state = ((state * A) ^ token ^ (i * B)) % M
label = int(state in S)
```

### Generator config
```python
GlobalHashConfig(
    sequence_length: int,
    vocab_size: int,
    modulus: int,
    A: int,
    B: int,
    accept_set_size: int,
    distractor_style: str,
    seed: int,
)
```

### Why it matters
Any local summary is typically insufficient unless it preserves nearly the whole global state.

### Expected qualitative result
- hierarchy should not show the same kind of benefit
- a strong flat model may be equally good or better

---

## 16. Reporting requirements

Each task family must produce:
- accuracy vs input length
- accuracy vs distractor ratio / noise
- accuracy vs train set size
- accuracy vs structural depth / complexity
- budget frontier plots where possible

For retrieval-like tasks also produce:
- support-set precision / recall / F1
- certificate-status accuracy
- relevant-doc recall

---

## 17. Repository skeleton

```text
han-separation-bench/
  README.md
  ROADMAP.md
  requirements.txt
  configs/
    tree_parity.yaml
    segmented_addition.yaml
    tree_formula.yaml
    sparse_cert.yaml
    crossblock_match.yaml
    global_hash.yaml
  src/
    generators/
      tree_parity.py
      segmented_addition.py
      tree_formula.py
      sparse_certificate.py
      crossblock_match.py
      global_hash.py
    models/
      flat_transformer.py
      flat_intermediate.py
      han_oracle.py
      han_learned.py
    metrics/
      accuracy.py
      sensitivity.py
      routing.py
      summary_fidelity.py
      support_metrics.py
      budget_metrics.py
    training/
      train.py
      evaluate.py
    plots/
      plot_length.py
      plot_noise.py
      plot_sample_efficiency.py
      plot_depth.py
      plot_budget_frontier.py
  scripts/
    run_tree_parity.sh
    run_segmented_addition.sh
    run_tree_formula.sh
    run_sparse_certificate.sh
    run_crossblock_match.sh
    run_global_hash.sh
```

---

## 18. Short paste-ready instruction for Claude Code

```text
Please build a benchmark repo called han-separation-bench.

Main scientific goal:
Test whether hierarchical architectures outperform flat models specifically when the task admits a sufficient, verifiable, compositional summary, rather than universally.

Implement these task families:
1. Tree-of-Parities with Distractors
2. Segmented Addition / Carry Propagation
3. Tree Formula / Circuit Value
4. Sparse Certificate Retrieval with Adversarial Distractors
5. Cross-Block Random Matching (negative control)
6. Global Pseudohash Control (negative control)

For every task:
- implement a reproducible data generator
- support IID, length extrapolation, noise extrapolation, and structure extrapolation splits
- save examples as JSON with input_text, target, intermediate_targets, meta, oracle_structure, verifier_info, and raw_structured_input
- implement baselines:
  - flat transformer
  - flat transformer with intermediate supervision
  - oracle-HAN
  - learned-HAN
- implement metrics:
  - final accuracy
  - exact match
  - length extrapolation accuracy
  - noise robustness
  - sample efficiency
  - perturbation sensitivity
  - intermediate-state accuracy where available
  - budget proxies where possible
- implement plotting scripts

Build order:
1. tree parity
2. segmented addition
3. cross-block matching
4. sparse certificate retrieval
5. tree formula
6. global pseudohash

Important:
Positive and negative task families must both be included.
The benchmark should make it possible to test when hierarchy helps, and when it should not help.
```

---

## 19. Immediate implementation priority

Start with:
1. data generators,
2. oracle-HAN interfaces,
3. exact verifiers,
4. minimal flat baseline,
5. minimal oracle-HAN baseline,
6. unified evaluation harness.

Do **not** over-optimize the learned-HAN path before the benchmark scaffold is clean.

The first job is to make the positive and negative task families scientifically legible.
