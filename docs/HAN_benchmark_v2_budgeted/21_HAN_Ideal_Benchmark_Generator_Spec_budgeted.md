# HAN Ideal Benchmark Generator Specification

## Purpose

This document defines the generator-level specification for the ideal HAN benchmark repository.

It covers:

- shared data format,
- shared budget annotations,
- shared split design,
- generator interfaces,
- synthetic task families,
- realistic task families,
- negative controls,
- and expected metadata needed for frontier-based evaluation.

This spec is designed to be implementation-facing.

---

## 1. Shared sample schema

Every generated example should be stored as a JSON object.

### 1.1 Minimal schema

```json
{
  "benchmark_layer": "synthetic",
  "task_family": "tree_parity",
  "task_name": "tree_parity_depth3_noise20",
  "split": "train",
  "input_text": "full text prompt shown to the model",
  "target": "1",
  "meta": {
    "seed": 123,
    "difficulty": "medium"
  }
}
```

### 1.2 Recommended full schema

```json
{
  "benchmark_layer": "synthetic",
  "task_family": "tree_parity",
  "task_name": "tree_parity_depth3_noise20",
  "split": "train",
  "instance_id": "tree_parity/train/00000123",
  "input_text": "full text prompt shown to the model",
  "target": "1",
  "intermediate_targets": {},
  "oracle_structure": {},
  "verifier_info": {},
  "raw_structured_input": {},
  "budget_annotations": {},
  "meta": {
    "seed": 123,
    "difficulty": "medium",
    "summary_exists": true,
    "verifier_exists": true
  }
}
```

### 1.3 Field meanings

- `benchmark_layer`: `synthetic` or `realistic`
- `task_family`: stable family key
- `task_name`: variant name with difficulty and regime information
- `split`: `train`, `val`, `test_iid`, `test_length`, `test_noise`, `test_structure`, etc.
- `instance_id`: deterministic unique id
- `input_text`: model-facing text or serialized task representation
- `target`: final answer
- `intermediate_targets`: local summaries, state traces, or hidden decomposition labels if available
- `oracle_structure`: oracle partitions / tree / matching / doc boundaries
- `verifier_info`: information required by a local verifier
- `raw_structured_input`: machine-readable exact task instance
- `budget_annotations`: per-instance budget-relevant descriptors
- `meta`: human- and script-readable metadata

---

## 2. Shared budget annotation schema

Every instance should include standardized budget-related descriptors when available.

### 2.1 Suggested fields

```json
{
  "budget_annotations": {
    "context_length": 128,
    "num_regions": 16,
    "num_relevant_regions": 4,
    "active_state_lower_bound_proxy": 8,
    "recommended_branch_budget": 2,
    "recommended_verifier_budget": 4,
    "structure_depth": 3,
    "noise_level": 0.35
  }
}
```

### 2.2 Interpretation

These are not ground-truth intrinsic complexities.
They are benchmark-facing descriptors to help produce resource-performance frontier plots.

Possible shared keys:

- `context_length`
- `num_regions`
- `num_relevant_regions`
- `structure_depth`
- `noise_level`
- `distractor_ratio`
- `active_state_lower_bound_proxy`
- `recommended_branch_budget`
- `recommended_verifier_budget`
- `retrieval_difficulty`
- `global_entanglement_flag`

---

## 3. Shared split design

Every task family should support the following split types.

### 3.1 IID split
Train and test from the same parameter range.

### 3.2 Length extrapolation split
Train on shorter contexts, test on longer ones.

### 3.3 Noise extrapolation split
Train on lower clutter/noise, test on higher clutter/noise.

### 3.4 Structure extrapolation split
Train on simpler trees/compositions, test on deeper or differently structured ones.

### 3.5 Optional hard-composition split
Train on easier summary-compatible cases, test on harder summary-compatible cases with the same summary type but more hostile composition.

---

## 4. Shared generator interface

Every family generator should expose the same high-level API shape.

```python
class BaseGenerator:
    def sample_instance(self, split: str, seed: int) -> dict:
        ...
    def generate_dataset(self, split: str, n: int, seed: int) -> list[dict]:
        ...
    def verify_instance(self, instance: dict) -> bool:
        ...
    def compute_intermediate_targets(self, instance: dict) -> dict:
        ...
    def default_sweep_grid(self) -> dict:
        ...
```

### 4.1 Required invariants

Every generator must:

1. be deterministic under `(config, seed)`,
2. emit `input_text` and `raw_structured_input`,
3. emit `oracle_structure` if oracle-HAN is meaningful,
4. emit `verifier_info` if local verification is meaningful,
5. validate that `target` matches the structured instance.

---

## 5. Synthetic family specifications

---

## 5A. Tree-of-Parities with Distractors

### Core idea
High raw-input sensitivity, exact local summaries, and controllable distractors.

### Formal definition
Partition input into blocks:

\[
B_1, B_2, \dots, B_m
\]

Define local summary:

\[
z_j = \mathrm{PARITY}(B_j^{\text{relevant}})
\]

Define final target:

\[
y = T(z_1, \dots, z_m)
\]

Recommended default:
- `T` = binary XOR tree

### Config

```python
TreeParityConfig(
    num_blocks: int,
    block_size: int,
    num_relevant_per_block: int,
    distractor_ratio: float,
    tree_branching_factor: int,
    tree_depth: int,
    relevant_marker_mode: str,   # "explicit", "implicit", "hidden_rule"
    symbol_alphabet_size: int,
    distractor_type: str,        # "random_bits", "near_relevant", "patterned"
    output_mode: str,            # "bit", "text_bit"
    seed: int
)
```

### Recommended parameter ranges
- `num_blocks`: 4, 8, 16, 32
- `block_size`: 8, 16, 32, 64
- `num_relevant_per_block`: 2 to block_size // 2
- `distractor_ratio`: 0.0 to 0.9
- `tree_depth`: 1 to 5

### Raw structured input

```json
{
  "blocks": [
    {
      "tokens": ["D0", "R1", "R0", "D1", "R1"],
      "relevant_indices": [1, 2, 4]
    }
  ],
  "composition_tree": {
    "type": "xor_tree",
    "children": [[0, 1], [2, 3]]
  }
}
```

### Intermediate targets

```json
{
  "block_parities": [1, 0, 1, 1],
  "tree_internal_values": [1, 0, 1]
}
```

### Oracle structure

```json
{
  "blocks": [
    [0, 1, 2, 3, 4],
    [5, 6, 7, 8, 9]
  ],
  "composition_tree": {
    "type": "xor_tree",
    "children": [[0, 1], [2, 3]]
  }
}
```

### Verifier info

```json
{
  "block_verifier_type": "exact_parity",
  "relevant_indices_per_block": [[1, 2, 4], [0, 3]]
}
```

### Expected use
This should be the first positive-case synthetic family built.

---

## 5B. Segmented Addition / Carry Propagation

### Core idea
The right summary exists, but it is an exact serial state.

### Formal definition
Given two integers:

\[
a = a_1a_2\dots a_n,\quad b = b_1b_2\dots b_n
\]

Partition into chunks:

\[
(a^{(1)}, b^{(1)}), \dots, (a^{(m)}, b^{(m)})
\]

Chunk summary:

\[
s_j = (\text{sum_chunk}, \text{carry_out})
\]

Final output:
- exact full sum

### Config

```python
SegmentedAdditionConfig(
    total_bits: int,
    chunk_size: int,
    base: int,
    carry_density_mode: str,      # "low", "mixed", "high"
    formatting_noise: float,
    expose_carry_in: bool,
    request_intermediate_outputs: bool,
    seed: int
)
```

### Recommended parameter ranges
- `total_bits`: 8, 16, 32, 64, 128, 256
- `chunk_size`: 2, 4, 8, 16
- `base`: 2 initially
- `formatting_noise`: 0.0 to 0.5

### Raw structured input

```json
{
  "a_bits": "10110110",
  "b_bits": "01101101",
  "chunks": [
    {"a_chunk": "10", "b_chunk": "01"},
    {"a_chunk": "11", "b_chunk": "10"}
  ]
}
```

### Intermediate targets

```json
{
  "carry_chain": [0, 1, 1, 0],
  "chunk_sums": ["10", "01", "11", "00"]
}
```

### Oracle structure

```json
{
  "chunk_boundaries": [[0, 1], [2, 3], [4, 5], [6, 7]],
  "evaluation_order": "right_to_left"
}
```

### Verifier info

```json
{
  "verifier_type": "exact_addition",
  "base": 2
}
```

### Expected use
This should be the second synthetic family built.

---

## 5C. Tree Formula / Circuit Value

### Core idea
Most general compositional symbolic family.

### Formal definition
Leaves are bits, internal nodes are gates.

\[
z_v = g_v(z_{c_1}, \dots, z_{c_k})
\]

Final target:
- root node value

### Config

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
    seed: int
)
```

### Recommended parameter ranges
- `num_leaves`: 8 to 256
- `tree_depth`: 2 to 8
- `branching_factor`: 2 or 3
- `xor_fraction`: 0.0 to 1.0

### Raw structured input

```json
{
  "nodes": {
    "Node1": {"type": "leaf", "value": 1},
    "Node2": {"type": "leaf", "value": 0},
    "Node3": {"type": "gate", "gate": "AND", "children": ["Node1", "Node2"]}
  },
  "root": "Node7"
}
```

### Intermediate targets

```json
{
  "node_values": {
    "Node3": 0,
    "Node4": 1,
    "Node7": 1
  }
}
```

### Oracle structure

```json
{
  "subtrees": {
    "Node3": ["Node1", "Node2"],
    "Node4": ["Node5", "Node6"]
  }
}
```

### Verifier info

```json
{
  "verifier_type": "exact_recursive_evaluator"
}
```

---

## 5D. Sparse Certificate Retrieval with Adversarial Distractors

### Core idea
Long-context bridge family where the right summary is a locally verifiable certificate.

### Formal definition
Documents:

\[
R_1, R_2, \dots, R_m
\]

Each document may contain a local certificate \(c_j\).

Final answer:

\[
y = A(c_1, \dots, c_m)
\]

### Config

```python
SparseCertConfig(
    num_docs: int,
    doc_length: int,
    num_relevant_docs: int,
    fake_cert_ratio: float,
    certificate_type: str,        # "checksum", "key_match", "triplet_rule"
    aggregator_rule: str,         # "exists_k", "exact_k", "all_types", "consistency"
    distractor_style: str,        # "random", "near_miss", "format_clone"
    mention_noise: float,
    seed: int
)
```

### Recommended parameter ranges
- `num_docs`: 8, 16, 32, 64, 128
- `doc_length`: 20 to 300 tokens
- `num_relevant_docs`: 1 to 8
- `fake_cert_ratio`: 0.0 to 0.9

### Certificate templates
- checksum certificate
- key-match certificate
- triplet-rule certificate

### Raw structured input

```json
{
  "documents": [
    {
      "doc_id": 1,
      "fields": {"a": 3, "b": 9, "tag": 2, "header_key": "K17", "witness_key": "K17"},
      "certificate_status": "valid"
    }
  ],
  "aggregator_rule": "exists_at_least_k",
  "k": 2
}
```

### Intermediate targets

```json
{
  "doc_certificate_status": {
    "doc_1": "valid",
    "doc_2": "invalid",
    "doc_3": "absent"
  },
  "valid_doc_ids": [1, 9]
}
```

### Oracle structure

```json
{
  "doc_boundaries": [0, 1, 2, 3],
  "aggregation_rule": "exists_at_least_k"
}
```

### Verifier info

```json
{
  "verifier_type": "local_certificate_checker",
  "certificate_type": "checksum_key_match",
  "modulus": 10
}
```

---

## 5E. Cross-Block Random Matching (negative control)

### Core idea
Local summaries are not sufficient unless hidden global pairings are known.

### Formal definition

\[
y = \bigoplus_{(i,j)\in M} h(B_i, B_j)
\]

where \(M\) is a hidden matching.

### Config

```python
CrossBlockMatchConfig(
    num_blocks: int,
    block_size: int,
    interaction_rule: str,    # "xor_match", "equality_match", "pair_hash"
    reveal_matching: bool,
    distractor_ratio: float,
    seed: int
)
```

### Raw structured input

```json
{
  "blocks": [
    {"block_id": 0, "tokens": [1, 0, 1, 1]},
    {"block_id": 1, "tokens": [0, 1, 0, 1]}
  ],
  "hidden_matching": [[0, 3], [1, 2]],
  "interaction_rule": "xor_match"
}
```

### Intermediate targets
Usually omitted for non-oracle learners, but may be stored privately:

```json
{
  "pair_results": {
    "(0,3)": 1,
    "(1,2)": 0
  }
}
```

### Oracle structure

```json
{
  "hidden_matching": [[0, 3], [1, 2]]
}
```

### Verifier info

```json
{
  "verifier_type": "pairwise_rule_checker"
}
```

---

## 5F. Global Pseudohash / Globally Mixed Control (negative control)

### Core idea
Any local summary that is substantially smaller than the raw input is insufficient.

### Formal definition

\[
y = \mathbf{1}\{H(x) \in S\}
\]

### Config

```python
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

### Raw structured input

```json
{
  "tokens": [4, 2, 9, 1, 7],
  "hash_rule": {
    "A": 7,
    "B": 3,
    "modulus": 97,
    "accept_set": [4, 19, 23]
  }
}
```

### Intermediate targets
Usually omitted except for oracle analysis:

```json
{
  "state_trace": [0, 4, 30, 12, 81, 19]
}
```

### Oracle structure

```json
{
  "global_only": true
}
```

### Verifier info

```json
{
  "verifier_type": "exact_hash_evaluator"
}
```

---

## 6. Realistic family specifications

These should use the same top-level schema, but their raw structured input and budget annotations will be richer.

---

## 6A. Long-context evidence aggregation QA

### Core idea
Many documents, few decisive evidence pieces, many distractors.

### Config

```python
EvidenceQAConfig(
    num_docs: int,
    doc_length: int,
    num_support_docs: int,
    num_conflict_docs: int,
    evidence_style: str,          # "quote", "table", "fact_span", "structured_field"
    aggregator_rule: str,         # "exists", "threshold", "consistency"
    distractor_style: str,
    citation_required: bool,
    seed: int
)
```

### Required outputs
- final answer
- supporting evidence doc ids / spans
- optional contradiction flags

### Key metadata
- support doc count
- conflict doc count
- evidence dispersion
- answer ambiguity level

---

## 6B. Agentic long-document clarification and synthesis

### Config

```python
ClarificationSynthesisConfig(
    num_docs: int,
    ambiguity_level: float,
    clarification_depth: int,
    num_relevant_sections: int,
    evidence_dispersion: float,
    seed: int
)
```

### Required outputs
- final answer
- clarification trace
- grounded notes / references

---

## 6C. Repo-scale bug localization and repair

### Config

```python
RepoRepairConfig(
    repo_size_bucket: str,        # "small", "medium", "large"
    num_candidate_files: int,
    num_relevant_files: int,
    test_harness_complexity: str,
    localization_noise: float,
    patch_difficulty: str,
    seed: int
)
```

### Required outputs
- final patch or diagnosis
- localized files
- test outcomes

---

## 6D. Tool-augmented research / synthesis

### Config

```python
ResearchSynthesisConfig(
    num_sources: int,
    source_quality_mix: str,
    num_required_subclaims: int,
    tool_requirements: list[str],   # ["search", "calc", "code", "table"]
    ambiguity_level: float,
    contradiction_rate: float,
    seed: int
)
```

### Required outputs
- final grounded answer
- source usage record
- tool trace

---

## 6E. Realistic negative controls

### Suggested variants
- cross-document hidden pairing
- global dispersed-constraint consistency
- globally mixed checksum over multi-doc content

These should include enough structured metadata to validate final correctness exactly or near-exactly.

---

## 7. Frontier-oriented evaluation requirements

Each generator family should ship with:

### 7.1 Default sweep grid
A method returning the recommended parameter grid for:

- IID runs
- length extrapolation
- noise extrapolation
- structure extrapolation

Example:

```python
{
  "iid": {"num_blocks": [4, 8], "distractor_ratio": [0.1, 0.3]},
  "length": {"num_blocks": [4, 8, 16, 32]},
  "noise": {"distractor_ratio": [0.1, 0.3, 0.5, 0.7]},
  "structure": {"tree_depth": [1, 2, 3, 4]}
}
```

### 7.2 Threshold targets
Recommended default thresholds:
- 0.70
- 0.80
- 0.90
- 0.95

### 7.3 Cost-relevant annotations
Each family should expose enough metadata to plot:
- accuracy vs cost
- accuracy vs active-state proxy
- accuracy vs latency
- accuracy vs structure depth
- accuracy vs noise

---

## 8. Repository layout expectation

```text
han-benchmark/
  ROADMAP.md
  GENERATOR_SPEC.md
  configs/
    synthetic/
    realistic/
  src/
    generators/
      base.py
      synthetic/
      realistic/
    verifiers/
    metrics/
    evaluation/
    plotting/
  data/
  scripts/
```

---

## 9. Implementation order

### Phase 1
- Tree-of-Parities with Distractors
- Segmented Addition
- Cross-Block Random Matching

### Phase 2
- Tree Formula
- Global Pseudohash
- Sparse Certificate Retrieval

### Phase 3
- Long-context evidence QA
- Repo-scale repair
- One realistic negative control

### Phase 4
- clarification-heavy agentic tasks
- tool-augmented synthesis
- richer realistic negatives

---

## 10. Final rule

Every generator should make it possible to answer all three of the following:

1. Is this task **summary-compatible**?
2. If yes, what is the intended **summary type**?
3. Which budget frontier should show the gain, and which negative control should limit the claim?
