# HAN Separation Benchmark: Detailed Generator Specs

## Project Goal

Build a synthetic benchmark suite to test the following claim:

> Hierarchical architectures should outperform flat models specifically on tasks where there exists a sufficient, verifiable, compositional summary, not universally.

The benchmark should contain five task families:

1. Tree-of-Parities with Distractors
2. Segmented Addition / Carry Propagation
3. Tree Formula / Circuit Value
4. Sparse Certificate Retrieval with Adversarial Distractors
5. No-Summary Negative Control

The repo should support:

- reproducible data generation
- IID and extrapolation splits
- flat vs hierarchical baselines
- oracle-HAN and learned-HAN modes
- unified metrics and plotting

---

# Global Data Format

Every example should be stored as a JSON object with this schema:

```json id="m9hsbo"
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
  }
}
```

Recommended optional fields:

```json id="dosxap"
{
  "oracle_structure": {},
  "verifier_info": {},
  "raw_structured_input": {}
}
```

Where:

- `input_text` is the natural-language or semi-structured prompt
- `target` is the final answer
- `intermediate_targets` stores local summaries or intermediate states if available
- `oracle_structure` stores block/tree/document grouping for oracle-HAN
- `verifier_info` stores any exact verifier-related info
- `raw_structured_input` stores the original machine-readable problem instance

---

# Shared Split Design

Every task family should support four split types:

## 1. IID
Train and test from the same parameter range.

## 2. Length Extrapolation
Train on shorter instances, test on longer ones.

## 3. Noise Extrapolation
Train on lower distractor/noise levels, test on higher ones.

## 4. Structure Extrapolation
Train on simpler trees/compositions, test on deeper or differently structured ones.

---

# Shared Baselines

Implement at least these:

## Flat Transformer
Reads entire input and predicts final answer.

## Flat Transformer + Intermediate Supervision
Flat architecture, but optionally trained to emit or match intermediate states.

## Oracle-HAN
True decomposition is exposed. Local agents receive correct partitions. Global aggregator receives correct local summary types.

## Learned-HAN
Model must learn local routing, local summary formation, and aggregation.

Optional:

- retrieval + flat aggregation
- RNN/state-space baseline
- scratchpad baseline

---

# Shared Metrics

For all tasks, compute:

- final accuracy
- exact match
- length extrapolation accuracy
- noise robustness curve
- sample efficiency curve
- perturbation sensitivity
- intermediate-state accuracy if relevant

Optional:

- calibration
- summary fidelity
- routing accuracy
- verifier precision/recall

---

# Task 1: Tree-of-Parities with Distractors

## Core Idea

This is the cleanest positive-case task.

It combines:

- high raw-input sensitivity
- exact local summary algebra
- long-context distractors
- strong expected hierarchy advantage

## Formal Definition

Let the input be partitioned into blocks:

$$
B_1, B_2, \dots, B_m
$$

Each block contains both relevant and distractor symbols.

Define local summary:

$$
z_j = \mathrm{PARITY}(B_j^{\text{relevant}})
$$

Define global target:

$$
y = T(z_1, z_2, \dots, z_m)
$$

Recommended default:

- local summary = block parity bit
- global composition = binary tree of XOR operations

## Generator Parameters

```python id="db6dhz"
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
    seed: int
)
```

Recommended ranges:

- `num_blocks`: 4, 8, 16, 32
- `block_size`: 8, 16, 32, 64
- `num_relevant_per_block`: 2 to block_size // 2
- `distractor_ratio`: 0.0 to 0.9
- `tree_depth`: 1 to 5

## Instance Construction

For each block:

1. Sample relevant bits.
2. Sample distractor tokens.
3. Place relevant bits either:
   - explicitly marked (`R0`, `R1`)
   - hidden under a deterministic local rule
   - mixed with near-miss distractors
4. Compute local parity.
5. Build a higher-level tree over local parity bits.

## Label Rule

Final label is the root bit of the parity tree.

## Intermediate Targets

```json id="a1lhgh"
{
  "block_parities": [1, 0, 1, 1],
  "tree_internal_values": [1, 0, 1]
}
```

## Sample Prompt: Easy Version

```text id="5zd0yq"
You are given 4 regions.
Each region contains many symbols.
Only symbols with prefix R are relevant. Symbols with prefix D are distractors.

Region 1: D1 D0 R1 D1 R0 D0
Region 2: R1 D0 D1 R1 D1 D0
Region 3: D0 R0 R1 D1 D1 D0
Region 4: R1 D1 D0 R0 D1 D1

First compute the parity bit of each region using only the R-symbols.
Then compute the parity of those region parity bits.
Return only the final bit.
```

## Sample Target

```text id="g81ucm"
1
```

## Oracle-HAN Interface

### Local Agent Input

```json id="0wjd2d"
{
  "block_id": 3,
  "tokens": ["D0", "R1", "R0", "D1", "R1"],
  "task": "Compute block parity using relevant symbols only."
}
```

### Local Agent Output

```json id="7kxyqv"
{
  "block_parity": 0,
  "verifier_trace": {
    "relevant_indices": [1, 2, 4],
    "relevant_bits": [1, 0, 1]
  }
}
```

### Global Aggregator Input

```json id="wuzctg"
{
  "block_summaries": [1, 0, 1, 0],
  "composition_tree": {
    "type": "xor_tree",
    "children": [[0, 1], [2, 3]]
  }
}
```

### Global Aggregator Output

```json id="ka63uk"
{
  "final_answer": 0
}
```

## Verifier

Exact verifier should recompute parity from the known relevant symbols.

## Recommended Ablations

- remove distractors
- replace exact local parity summary with dense embedding only
- remove intermediate supervision
- replace logical aggregation with average pooling
- hide relevant positions completely

## Expected Result

- flat model does okay IID
- flat model degrades on long/noisy inputs
- oracle-HAN is much more robust
- learned-HAN helps if it learns the right summary type

---

# Task 2: Segmented Addition / Carry Propagation

## Core Idea

This is the main serial-computation task.

The key point is that the right summary exists, but it is a compact state, not a static semantic summary.

## Formal Definition

Given two integers:

$$
a = a_1a_2\dots a_n, \quad b = b_1b_2\dots b_n
$$

Goal:

$$
y = a + b
$$

Partition the numbers into chunks:

$$
(a^{(1)}, b^{(1)}), \dots, (a^{(m)}, b^{(m)})
$$

Each chunk summary is:

$$
s_j = (\text{partial sum chunk}, \text{carry out})
$$

## Generator Parameters

```python id="eesxh3"
SegmentedAdditionConfig(
    total_bits: int,
    chunk_size: int,
    base: int,                  # usually 2, optionally 10
    carry_density_mode: str,    # "low", "mixed", "high"
    formatting_noise: float,
    expose_carry_in: bool,
    request_intermediate_outputs: bool,
    seed: int
)
```

Recommended ranges:

- `total_bits`: 8, 16, 32, 64, 128, 256
- `chunk_size`: 2, 4, 8, 16
- `base`: 2 initially
- `formatting_noise`: 0.0 to 0.5

## Instance Construction

1. Sample two random numbers of `total_bits`.
2. Optionally bias data toward high carry density.
3. Partition into chunks.
4. Compute chunk-wise addition with carry propagation.
5. Optionally inject formatting distractors.

## Label Rule

Final label is exact sum in binary.

## Intermediate Targets

```json id="xedzyp"
{
  "carry_chain": [0, 1, 1, 0],
  "chunk_sums": ["10", "01", "11", "00"]
}
```

## Sample Prompt

```text id="tqjhe9"
Add the following two binary numbers.

A: 10110110
B: 01101101

Return only the exact binary sum.
```

Harder prompt:

```text id="kw6kxt"
Add the following two binary numbers.
You may reason chunk by chunk from right to left.

A: 10110110
B: 01101101

Return the exact binary sum.
```

## Oracle-HAN Interface

### Local Agent Input

```json id="q0la3v"
{
  "chunk_id": 2,
  "a_chunk": "0110",
  "b_chunk": "1101",
  "carry_in": 1,
  "task": "Return sum_chunk and carry_out."
}
```

### Local Agent Output

```json id="e4akhc"
{
  "sum_chunk": "0100",
  "carry_out": 1
}
```

### Global Aggregator Input

```json id="k92evh"
{
  "ordered_chunk_outputs": [
    {"chunk_id": 0, "sum_chunk": "0011", "carry_out": 0},
    {"chunk_id": 1, "sum_chunk": "1100", "carry_out": 1}
  ]
}
```

### Global Aggregator Output

```json id="fm9wff"
{
  "final_answer": "11110011"
}
```

## Verifier

Exact verifier recomputes binary addition and carry transitions.

## Recommended Ablations

- remove explicit carry supervision
- vary chunk size
- reverse chunk order
- add distracting numeric text
- request only final answer vs final + intermediate carry chain

## Expected Result

- flat models often learn short addition
- longer lengths and heavy-carry inputs expose failures
- explicit state-passing should help strongly
- oracle-HAN should scale better with length

---

# Task 3: Tree Formula / Circuit Value

## Core Idea

This is the most general compositional logic task.

It tests whether hierarchy helps when the task truly has recursive local composition.

## Formal Definition

Given a rooted tree with leaves as bits and internal nodes as gates.

Leaves:

$$
x_1, x_2, \dots, x_n
$$

Internal gates:

$$
g_v \in \{AND, OR, XOR, MAJ, NAND\}
$$

Each node value:

$$
z_v = g_v(z_{c_1}, \dots, z_{c_k})
$$

Target is the root value.

## Generator Parameters

```python id="89874s"
TreeFormulaConfig(
    num_leaves: int,
    tree_depth: int,
    branching_factor: int,
    gate_set: list[str],
    xor_fraction: float,
    balanced: bool,
    representation_mode: str,   # "explicit_tree", "prefix", "infix", "parenthesized"
    distractor_subtrees: int,
    seed: int
)
```

Recommended ranges:

- `num_leaves`: 8 to 256
- `tree_depth`: 2 to 8
- `branching_factor`: 2 or 3
- `xor_fraction`: 0.0 to 1.0

## Instance Construction

1. Sample a tree shape.
2. Assign bits to leaves.
3. Assign gates to internal nodes.
4. Evaluate recursively.
5. Serialize into text.

## Label Rule

Root node value.

## Intermediate Targets

```json id="obwp2h"
{
  "node_values": {
    "n1": 1,
    "n2": 0,
    "n3": 1
  }
}
```

## Sample Prompt

```text id="un1znb"
Evaluate the following Boolean formula tree.

Node7 = XOR(Node3, Node4)
Node3 = AND(Node1, Node2)
Node4 = OR(Node5, Node6)
Node1 = 1
Node2 = 0
Node5 = 1
Node6 = 1

Return only the value of Node7.
```

## Oracle-HAN Interface

### Local Agent Input

```json id="f8hx80"
{
  "subtree_root": "Node3",
  "subtree_spec": {
    "gate": "AND",
    "children": [
      {"type": "leaf", "value": 1},
      {"type": "leaf", "value": 0}
    ]
  }
}
```

### Local Agent Output

```json id="w6n0k5"
{
  "subtree_value": 0
}
```

### Global Aggregator Input

```json id="l367ci"
{
  "subtree_values": {
    "Node3": 0,
    "Node4": 1
  },
  "root_gate": "XOR"
}
```

### Global Aggregator Output

```json id="sus1tr"
{
  "final_answer": 1
}
```

## Verifier

Exact recursive evaluator over the tree.

## Recommended Ablations

- use only AND/OR
- increase XOR fraction
- deeper tree vs same leaf count
- explicit graph serialization vs flat text serialization
- with or without local node-value supervision

## Expected Result

- low-sensitivity gate mixes may be easier for flat models
- XOR-heavy or deeper formulas should favor hierarchy more
- oracle-HAN should be very strong when structure is exposed

---

# Task 4: Sparse Certificate Retrieval with Adversarial Distractors

## Core Idea

This is the most natural long-context task.

It directly operationalizes conditional sparsification.

The right summary is not "semantic gist"; it is a locally verifiable certificate.

## Formal Definition

Input consists of many documents:

$$
R_1, R_2, \dots, R_m
$$

Each document may contain a local certificate \(c_j\), where \(c_j\) may be:

- absent
- valid
- invalid
- conflicting

Global answer is computed from certificate-level aggregation:

$$
y = A(c_1, c_2, \dots, c_m)
$$

Examples:

- at least 2 valid certificates exist
- all required certificate types are covered
- there is no certificate conflict
- parity or threshold over certificate flags

## Generator Parameters

```python id="f6ynxt"
SparseCertConfig(
    num_docs: int,
    doc_length: int,
    num_relevant_docs: int,
    fake_cert_ratio: float,
    certificate_type: str,        # "checksum", "key-match", "triplet-rule"
    aggregator_rule: str,         # "exists_k", "exact_k", "all_types", "consistency"
    distractor_style: str,        # "random", "near_miss", "format_clone"
    mention_noise: float,
    seed: int
)
```

Recommended ranges:

- `num_docs`: 8, 16, 32, 64, 128
- `doc_length`: 20 to 300 tokens
- `num_relevant_docs`: 1 to 8
- `fake_cert_ratio`: 0.0 to 0.9

## Local Certificate Design

Use simple symbolic certificates with exact verification.

Examples:

### Checksum Certificate
A document contains fields:

- `key = K17`
- `a = 3`
- `b = 9`
- `tag = 12`

Certificate is valid iff `tag = (a + b) mod M`.

### Key-Match Certificate
A document contains:

- header key
- witness key
- consistency token

Valid iff all fields agree.

### Triplet Rule
A document contains a triple `(x, y, z)` and is valid iff `z = f(x, y)`.

## Label Rule

Depends on aggregator rule.

Example:

```python id="kj8lu2"
label = int(number_of_valid_certificates >= 2)
```

or

```python id="90jvkq"
label = int(all_required_types_present and no_conflict)
```

## Sample Prompt

```text id="yopf7h"
There are 12 documents.
A document may contain a valid certificate.

A certificate is valid if:
1. the document contains fields a, b, and tag
2. tag = (a + b) mod 10
3. the header key matches the witness key

Return TRUE if at least 2 valid certificates exist.
Return FALSE otherwise.
```

## Sample Output

```text id="zhwo6r"
TRUE
```

## Intermediate Targets

```json id="074fbq"
{
  "doc_certificate_status": {
    "doc_1": "invalid",
    "doc_2": "valid",
    "doc_3": "absent"
  },
  "valid_doc_ids": [2, 9]
}
```

## Oracle-HAN Interface

### Local Agent Input

```json id="hb719c"
{
  "doc_id": 9,
  "document_text": "...",
  "certificate_rule": {
    "type": "checksum_key_match",
    "modulus": 10
  }
}
```

### Local Agent Output

```json id="gpbdaa"
{
  "certificate_present": true,
  "certificate_valid": true,
  "certificate_type": "checksum_key_match",
  "evidence": {
    "a": 3,
    "b": 9,
    "tag": 2,
    "header_key": "K17",
    "witness_key": "K17"
  }
}
```

### Global Aggregator Input

```json id="w5g3ch"
{
  "doc_summaries": [
    {"doc_id": 2, "certificate_valid": true},
    {"doc_id": 5, "certificate_valid": false},
    {"doc_id": 9, "certificate_valid": true}
  ],
  "aggregator_rule": "exists_at_least_k",
  "k": 2
}
```

### Global Aggregator Output

```json id="s5a9qi"
{
  "final_answer": true
}
```

## Verifier

Local verifier recomputes certificate validity from exact symbolic fields.

## Recommended Ablations

- replace exact certificate with fuzzy description
- remove local verification
- increase near-miss fake certificates
- increase irrelevant documents
- move relevant docs farther apart
- switch aggregator from existential to exact-threshold or conflict-sensitive

## Expected Result

- flat models may do okay on short clean inputs
- fake certificates and long contexts should hurt flat models
- hierarchy should help if local verification is strong
- pure retrieval without verification may fail badly

---

# Task 5: No-Summary Negative Control

## Core Idea

This is essential.

If the claim is not universal, then the benchmark must include tasks where hierarchy should not help much.

## Family 5A: Cross-Block Random Matching

### Formal Definition

Input is partitioned into blocks \(B_1, \dots, B_m\).

Hidden random matching \(M\) pairs blocks globally.

Final answer depends on pairwise interactions:

$$
y = \bigoplus_{(i,j)\in M} h(B_i, B_j)
$$

The key is that a local block summary is not sufficient unless the model already knows the global partner assignment.

### Generator Parameters

```python id="cl9yvc"
CrossBlockMatchConfig(
    num_blocks: int,
    block_size: int,
    interaction_rule: str,    # "xor_match", "equality_match", "pair_hash"
    reveal_matching: bool,
    distractor_ratio: float,
    seed: int
)
```

### Sample Prompt

```text id="gexpcz"
You are given 8 blocks.
Each block contains a bit string.
The final answer depends on hidden pairings between blocks.
For each hidden pair, compute whether the two blocks satisfy the rule.
Then XOR all pair results.

Return the final bit.
```

For the hardest version, hidden pairing is not explicitly revealed in text.

### Why This Is a Negative Control

Local summaries are not closed under composition unless the matching structure is known.

### Oracle-HAN Interface

Only oracle mode gets access to pairing structure.

If even oracle-HAN does not help much, that is informative.

---

## Family 5B: Global Pseudohash Control

### Formal Definition

Input is one long symbolic string \(x\).

Define:

$$
y = \mathbf{1}\{H(x) \in S\}
$$

where \(H\) is a toy globally mixing function.

This is not meant to be cryptographically strong, just globally entangled enough that local summaries are not sufficient.

### Example Toy Hash

Use a reversible or near-global mixing recurrence, for example:

```python id="i88wl5"
state = 0
for i, token in enumerate(tokens):
    state = ((state * A) ^ token ^ (i * B)) % M
label = int(state in S)
```

### Generator Parameters

```python id="7z4xv1"
GlobalHashConfig(
    sequence_length: int,
    vocab_size: int,
    modulus: int,
    A: int,
    B: int,
    accept_set_size: int,
    distractor_style: str,
    seed: int
)
```

### Sample Prompt

```text id="srekvq"
You are given a sequence of symbols.
Compute the global hash rule described below and return whether the final hash state is in the accept set.

Rule:
state = 0
for each symbol token_i at position i:
    state = ((state * 7) XOR token_i XOR (3 * i)) mod 97

Return TRUE if final state is in {4, 19, 23}; else FALSE.
```

### Why This Is a Negative Control

Any local summary is usually insufficient unless it preserves nearly the full global state.

### Oracle-HAN Interface

Local agents may summarize chunks, but unless they preserve exact transition structure, information loss is fatal.

---

# Recommended Build Order

## Phase 1
Tree-of-Parities with Distractors

## Phase 2
Segmented Addition

## Phase 3
Cross-Block Matching negative control

## Phase 4
Sparse Certificate Retrieval

## Phase 5
Tree Formula

## Phase 6
Global Pseudohash negative control

That order gives the fastest clean story.

---

# Minimal MVP

If you want the smallest convincing first version, build only these three:

1. Tree-of-Parities with Distractors
2. Segmented Addition
3. Cross-Block Random Matching

That already gives:

- one strong positive compositional-summary case
- one strong serial-state case
- one negative-control case

---

# Repo Skeleton

```text id="6vjzrh"
han-separation-bench/
  README.md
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
    training/
      train.py
      evaluate.py
    plots/
      plot_length.py
      plot_noise.py
      plot_sample_efficiency.py
      plot_depth.py
  scripts/
    run_tree_parity.sh
    run_segmented_addition.sh
    run_tree_formula.sh
    run_sparse_certificate.sh
    run_crossblock_match.sh
    run_global_hash.sh
```

---

# Short Paste-Ready Prompt for Claude Code

```text id="1e8n67"
Please build a benchmark repo called han-separation-bench.

Main scientific goal:
Test whether hierarchical architectures outperform flat models specifically when the task admits a sufficient, verifiable, compositional summary, rather than universally.

Implement the following task families:
1. Tree-of-Parities with Distractors
2. Segmented Addition / Carry Propagation
3. Tree Formula / Circuit Value
4. Sparse Certificate Retrieval with Adversarial Distractors
5. Cross-Block Random Matching (negative control)
6. Global Pseudohash Control (negative control)

For every task:
- implement a reproducible data generator
- support IID, length extrapolation, noise extrapolation, and structure extrapolation splits
- save examples as JSON with input_text, target, intermediate_targets, meta, oracle_structure, and raw_structured_input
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