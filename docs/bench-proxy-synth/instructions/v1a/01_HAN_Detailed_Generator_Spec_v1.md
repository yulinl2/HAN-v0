# HAN Detailed Generator Specification (v1)

## Purpose
This document defines the generator layer for the HAN Separation Benchmark.
It is written to be implementation-facing and repo-ready.

It extends earlier generator planning by adding:

1. a common schema across toy and realistic tasks,
2. explicit support for budget-vector evaluation,
3. generator metadata for summary-compatibility and verifiability,
4. negative-control support, and
5. realistic language/agentic task generators in addition to toy symbolic families.

The generator layer should make it easy to build:

- reproducible datasets,
- oracle-HAN inputs,
- flat baselines,
- realistic budget accounting,
- and consistent plots and frontier analyses.

---

## 1. Global design rules

### Rule 1: Every task instance must have both text-facing and structured forms
Each example should contain:

- a human/model-facing `input_text`, and
- a machine-readable `raw_structured_input`.

### Rule 2: Summary type must be explicit
Every family should state the intended local summary type.
If no such local summary should exist, that should be explicit too.

### Rule 3: Verifier hooks must be stored whenever possible
If a local summary is supposed to be verifiable, the raw data needed for verification must be available in the instance record.

### Rule 4: Budget-related metadata must be logged at generation time when possible
This includes known length, structure depth, distractor density, number of relevant regions, and any oracle decomposition information.

### Rule 5: Every family must support positive/negative extrapolation regimes
At minimum: IID, length, noise, and structure extrapolation.

---

## 2. Global data schema

Every example should be stored as a JSON object with this base schema.

```json
{
  "task_layer": "toy",
  "task_polarity": "positive",
  "task_family": "tree_parity",
  "task_name": "tree_parity_depth3_noise20",
  "split": "train",
  "instance_id": "tree_parity_train_000001",
  "input_text": "full prompt shown to the model",
  "target": "1",
  "intermediate_targets": {},
  "oracle_structure": {},
  "verifier_info": {},
  "raw_structured_input": {},
  "meta": {
    "seed": 123,
    "difficulty": "medium",
    "summary_type": "block_parity",
    "summary_exists": true,
    "summary_verifiable": true,
    "length": 0,
    "structure_depth": 0,
    "noise_level": 0.0,
    "num_relevant_regions": 0,
    "budget_tags": {}
  }
}
```

### 2.1 Required top-level fields
- `task_layer`: `toy` or `realistic`
- `task_polarity`: `positive` or `negative`
- `task_family`
- `task_name`
- `split`
- `instance_id`
- `input_text`
- `target`
- `meta`

### 2.2 Recommended optional fields
- `intermediate_targets`
- `oracle_structure`
- `verifier_info`
- `raw_structured_input`
- `generation_trace`

### 2.3 Required meta fields
- `seed`
- `difficulty`
- `summary_type`
- `summary_exists`
- `summary_verifiable`
- `length`
- `structure_depth`
- `noise_level`
- `budget_tags`

### 2.4 Budget tags
`budget_tags` should hold generator-known quantities such as:

```json
{
  "num_regions": 16,
  "num_relevant_regions": 4,
  "distractor_ratio": 0.75,
  "estimated_oracle_steps": 6,
  "estimated_oracle_verifications": 4,
  "estimated_active_state_units": 5
}
```

These are not the final measured runtime metrics, but they provide structural accounting.

---

## 3. Split protocol

Every generator should support a unified split API.

### 3.1 Required split types
- `iid`
- `length_extrapolation`
- `noise_extrapolation`
- `structure_extrapolation`

### 3.2 Optional split types for realistic tasks
- `budget_extrapolation`
- `buried_evidence_shift`
- `distribution_shift`

### 3.3 Split config template

```python
@dataclass
class SplitConfig:
    train_ranges: dict
    val_ranges: dict
    test_ranges: dict
    extrapolation_ranges: dict
    seeds: list[int]
```

### 3.4 Split philosophy
The train/test difference should isolate one axis at a time whenever possible.
For example:
- longer inputs, same logic,
- more distractors, same answer rule,
- deeper tree, same gate set,
- same task form but more buried evidence.

---

## 4. Generator base interface

All families should implement the same basic interface.

```python
class BenchmarkGenerator(Protocol):
    def sample_instance(self, split: str, rng: random.Random) -> dict: ...
    def sample_batch(self, split: str, n: int, seed: int) -> list[dict]: ...
    def verifier(self, instance: dict, candidate_output: Any) -> dict: ...
    def oracle_decompose(self, instance: dict) -> dict: ...
    def perturb(self, instance: dict, perturbation_type: str, **kwargs) -> dict: ...
```

### 4.1 `sample_instance`
Returns one fully populated instance.

### 4.2 `verifier`
Returns exact or approximate correctness information.
Should include local checks if the task is summary-verifiable.

### 4.3 `oracle_decompose`
Returns the oracle partitions, local subproblems, or summary graph required by oracle-HAN.

### 4.4 `perturb`
Applies controlled perturbations for sensitivity evaluation.

---

## 5. Toy family specs

## 5A. Tree-of-Parities with Distractors

### Role
Cleanest positive case for exact local summary algebra.

### Intended summary type
`block_parity`

### Verifiability
Exact local parity recomputation.

### Config

```python
@dataclass
class TreeParityConfig:
    num_blocks: int
    block_size: int
    num_relevant_per_block: int
    distractor_ratio: float
    tree_branching_factor: int
    tree_depth: int
    relevant_marker_mode: str       # explicit / implicit / hidden_rule
    symbol_alphabet_size: int
    distractor_type: str            # random_bits / near_relevant / patterned
    output_mode: str                # bit / text_bit
    seed: int
```

### Recommended ranges
- `num_blocks`: 4, 8, 16, 32
- `block_size`: 8, 16, 32, 64
- `num_relevant_per_block`: 2 to half of block size
- `distractor_ratio`: 0.0 to 0.9
- `tree_depth`: 1 to 5

### Generation algorithm
1. Sample relevant bits in each block.
2. Sample distractor tokens.
3. Place relevant bits according to marker mode.
4. Compute local block parity.
5. Build a tree over block parity bits.
6. Serialize into `input_text` and `raw_structured_input`.

### Required fields
- `intermediate_targets.block_parities`
- `oracle_structure.blocks`
- `oracle_structure.composition_tree`
- `verifier_info.relevant_indices`

### Oracle-HAN local subproblem
Input: one block.
Output: local parity bit plus optional verifier trace.

### Perturbations
- flip one relevant bit,
- flip one distractor token,
- hide marker positions,
- increase distractor density.

### Success signature
Hierarchy should help on distractor robustness, active-state burden, or length extrapolation.

---

## 5B. Segmented Addition / Carry Propagation

### Role
Compact serial-state positive case.

### Intended summary type
`carry_state` or `chunk_transition`

### Verifiability
Exact arithmetic recomputation.

### Config

```python
@dataclass
class SegmentedAdditionConfig:
    total_bits: int
    chunk_size: int
    base: int
    carry_density_mode: str         # low / mixed / high
    formatting_noise: float
    expose_carry_in: bool
    request_intermediate_outputs: bool
    seed: int
```

### Recommended ranges
- `total_bits`: 8, 16, 32, 64, 128, 256
- `chunk_size`: 2, 4, 8, 16
- `base`: 2 initially
- `formatting_noise`: 0.0 to 0.5

### Generation algorithm
1. Sample two numbers.
2. Bias carry patterns if needed.
3. Split into chunks.
4. Compute chunk-level sums and carry chain.
5. Serialize with optional formatting distractors.

### Required fields
- `intermediate_targets.carry_chain`
- `intermediate_targets.chunk_sums`
- `oracle_structure.chunk_order`
- `verifier_info.exact_sum`

### Oracle-HAN local subproblem
Input: one chunk plus carry-in.
Output: sum chunk + carry-out.

### Perturbations
- swap chunk order,
- add distracting numbers,
- suppress carry supervision,
- alter one chunk digit.

### Success signature
Hierarchy or explicit state passing should improve length scaling and heavy-carry robustness.

---

## 5C. Tree Formula / Circuit Value

### Role
General compositional logic family.

### Intended summary type
`subtree_value`

### Verifiability
Exact recursive evaluation.

### Config

```python
@dataclass
class TreeFormulaConfig:
    num_leaves: int
    tree_depth: int
    branching_factor: int
    gate_set: list[str]
    xor_fraction: float
    balanced: bool
    representation_mode: str        # explicit_tree / prefix / infix / parenthesized
    distractor_subtrees: int
    seed: int
```

### Recommended ranges
- `num_leaves`: 8 to 256
- `tree_depth`: 2 to 8
- `branching_factor`: 2 or 3
- `xor_fraction`: 0.0 to 1.0

### Generation algorithm
1. Sample a tree shape.
2. Assign bits to leaves.
3. Assign gates to internal nodes.
4. Evaluate recursively.
5. Serialize into one of the supported formats.

### Required fields
- `intermediate_targets.node_values`
- `oracle_structure.subtrees`
- `verifier_info.root_value`

### Perturbations
- change serialization format,
- increase XOR fraction,
- add irrelevant subtrees,
- flip one leaf value.

### Success signature
Hierarchy should help most when the true factorization is tree-like and depth or XOR fraction grows.

---

## 5D. Sparse Certificate Retrieval with Adversarial Distractors

### Role
Bridge between symbolic toy tasks and realistic long-context reasoning.

### Intended summary type
`verified_certificate`

### Verifiability
Exact local certificate checker.

### Config

```python
@dataclass
class SparseCertConfig:
    num_docs: int
    doc_length: int
    num_relevant_docs: int
    fake_cert_ratio: float
    certificate_type: str           # checksum / key_match / triplet_rule
    aggregator_rule: str            # exists_k / exact_k / all_types / consistency
    distractor_style: str           # random / near_miss / format_clone
    mention_noise: float
    seed: int
```

### Recommended ranges
- `num_docs`: 8, 16, 32, 64, 128
- `doc_length`: 20 to 300 tokens
- `num_relevant_docs`: 1 to 8
- `fake_cert_ratio`: 0.0 to 0.9

### Generation algorithm
1. Sample a set of documents.
2. Insert valid, invalid, or absent certificates.
3. Sample fake and near-miss certificate patterns.
4. Compute global label via aggregator rule.
5. Serialize as text corpus plus structured fields.

### Required fields
- `intermediate_targets.doc_certificate_status`
- `intermediate_targets.valid_doc_ids`
- `verifier_info.certificate_rule`
- `oracle_structure.doc_partition`

### Oracle-HAN local subproblem
Input: one document.
Output: certificate presence/validity/type plus evidence trace.

### Perturbations
- increase fake certificate density,
- bury valid certificates,
- move relevant docs farther apart,
- switch aggregation rule complexity.

### Success signature
Hierarchy should help if local verification is strong and evidence aggregation is sparse.

---

## 5E. Cross-Block Random Matching (Negative Control)

### Role
No-summary control where local summaries are insufficient unless global pairing is known.

### Intended summary type
`none_reliably_local`

### Verifiability
Global only, unless oracle matching is exposed.

### Config

```python
@dataclass
class CrossBlockMatchConfig:
    num_blocks: int
    block_size: int
    interaction_rule: str           # xor_match / equality_match / pair_hash
    reveal_matching: bool
    distractor_ratio: float
    seed: int
```

### Generation algorithm
1. Sample blocks.
2. Sample hidden matching.
3. Compute pairwise interaction labels.
4. Aggregate to final target.
5. Optionally reveal or hide matching structure.

### Required fields
- `oracle_structure.matching`
- `verifier_info.interaction_rule`

### Perturbations
- hide matching,
- change matching sparsity,
- add distractors within blocks.

### Success signature
Hierarchy should not exhibit strong uniform advantage unless oracle structure is exposed.

---

## 5F. Global Pseudohash / Globally Mixed Control (Negative Control)

### Role
No-summary control where global mixing defeats local compression.

### Intended summary type
`none_small_and_sufficient`

### Verifiability
Exact global recurrence.

### Config

```python
@dataclass
class GlobalHashConfig:
    sequence_length: int
    vocab_size: int
    modulus: int
    A: int
    B: int
    accept_set_size: int
    distractor_style: str
    seed: int
```

### Generation algorithm
1. Sample token sequence.
2. Run global recurrence.
3. Mark final state membership in accept set.
4. Serialize recurrence rule and input sequence.

### Required fields
- `verifier_info.hash_rule`
- `verifier_info.final_state`

### Perturbations
- alter one token,
- alter one recurrence constant,
- change sequence length.

### Success signature
Hierarchy should not gain a strong advantage if local summaries are too lossy.

---

## 6. Realistic family specs

These generators should still produce structured oracle fields, even if the surface form is natural language.

## 6A. Long-Context Evidence Aggregation QA

### Role
Realistic positive case for grounded evidence aggregation.

### Intended summary type
`verified_evidence_object`

### Verifiability
Local evidence checker, citation checker, or exact answer support checker when synthetic generation allows.

### Config

```python
@dataclass
class EvidenceAggregationQAConfig:
    num_docs: int
    avg_doc_length: int
    num_support_docs: int
    num_conflict_docs: int
    bury_depth_mode: str            # shallow / mixed / deep
    answer_rule: str                # threshold / consistency / conflict_resolution
    citation_required: bool
    surface_style: str              # synthetic_natural / templated / mixed
    seed: int
```

### Generation sources
- fully synthetic templated corpora,
- optionally semi-synthetic corpora produced from symbolic backbones and language wrappers.

### Required fields
- `intermediate_targets.support_doc_ids`
- `intermediate_targets.conflict_doc_ids`
- `verifier_info.answer_rule`
- `oracle_structure.doc_groups`

### Outputs
- final answer,
- optionally evidence citations.

### Success signature
Hierarchy should help when only a few documents truly matter and the useful unit is verified evidence, not full-context averaging.

---

## 6B. Agentic Long-Document Understanding with Clarification

### Role
Realistic positive case for clarification + routing under ambiguity.

### Intended summary type
`clarification_note` and `grounded_scope_state`

### Verifiability
Partial: answer support and citation support are verifiable; clarification quality may be proxy-evaluated.

### Config

```python
@dataclass
class ClarificationDocTaskConfig:
    num_docs: int
    avg_doc_length: int
    ambiguity_mode: str             # low / medium / high
    clarification_budget: int
    retrieval_budget: int
    evidence_shift_mode: str
    seed: int
```

### Required fields
- `oracle_structure.hidden_relevant_scope`
- `meta.budget_tags.expected_clarification_rounds`

### Success signature
Hierarchy should help when staged clarification and scoped evidence routing reduce wasted active context.

---

## 6C. Repo-Scale Bug Localization and Repair

### Role
Realistic positive case for local diagnosis + global repair validation.

### Intended summary type
`module_level_bug_hypothesis`, `local_patch_candidate`, `local_test_summary`

### Verifiability
Unit tests, file-level checks, and patch validation.

### Config

```python
@dataclass
class RepoRepairConfig:
    repo_size: str                  # tiny / small / medium
    num_files: int
    bug_type: str                   # logic / integration / config / api_mismatch
    num_relevant_files: int
    num_decoy_files: int
    test_budget: int
    localization_noise: float
    seed: int
```

### Required fields
- `intermediate_targets.relevant_files`
- `intermediate_targets.patch_sites`
- `verifier_info.tests`
- `oracle_structure.module_partition`

### Success signature
Hierarchy should help when local diagnosis and partial validation meaningfully reduce global search burden.

---

## 6D. Tool-Augmented Research / Synthesis

### Role
Realistic positive case for multi-step, grounded, tool-using synthesis.

### Intended summary type
`verified_subresult`, `source_grounded_note`, `tool_result_summary`

### Verifiability
Depends on subtask; often via source grounding, deterministic tool outputs, or exact sub-answer checks.

### Config

```python
@dataclass
class ResearchSynthesisConfig:
    num_subquestions: int
    search_budget: int
    retrieval_budget: int
    coding_budget: int
    note_budget: int
    conflict_rate: float
    ambiguity_mode: str
    seed: int
```

### Required fields
- `intermediate_targets.subquestion_answers`
- `intermediate_targets.support_sources`
- `oracle_structure.subquestion_graph`

### Success signature
Hierarchy should help when task progress depends on combining multiple verified subresults rather than holding all raw text jointly active.

---

## 6E. Cross-Document Hidden Pairing (Realistic Negative Control)

### Role
Natural-language wrapped no-summary control.

### Intended summary type
`none_reliably_local`

### Verifiability
Global.

### Config

```python
@dataclass
class CrossDocumentPairingConfig:
    num_docs: int
    avg_doc_length: int
    pairing_rule: str
    reveal_pairing: bool
    decoy_density: float
    seed: int
```

### Success signature
Hierarchy should not dominate unless it effectively preserves nearly the whole global relation structure.

---

## 6F. Global Consistency / Entangled Constraint Control (Realistic Negative Control)

### Role
Realistic no-summary control where dispersed constraints must all remain globally coordinated.

### Intended summary type
`none_small_and_safe`

### Verifiability
Global consistency checker.

### Config

```python
@dataclass
class GlobalConsistencyControlConfig:
    num_constraint_docs: int
    avg_doc_length: int
    contradiction_rate: float
    global_rule_type: str           # hidden_conflict / checksum / exact_reference_consistency
    seed: int
```

### Success signature
Hierarchy should not show systematic advantage if decisive information remains globally entangled.

---

## 7. Oracle-HAN interface schema

Every family should support an oracle decomposition payload.

```json
{
  "local_units": [],
  "summary_type": "...",
  "aggregation_structure": {},
  "verifier_contract": {},
  "expected_dependency_graph": {}
}
```

### 7.1 `local_units`
List of local subproblems for oracle local agents.

### 7.2 `summary_type`
String name for the intended summary object.

### 7.3 `aggregation_structure`
Tree, graph, threshold rule, consistency rule, or ordered chain.

### 7.4 `verifier_contract`
Inputs/outputs of the local or global checker.

### 7.5 `expected_dependency_graph`
Optional structural graph for diagnostics and visualization.

---

## 8. Verifier output schema

All verifier functions should return a normalized record.

```json
{
  "correct": true,
  "final_score": 1.0,
  "local_checks": [],
  "global_checks": [],
  "diagnostics": {}
}
```

### 8.1 `local_checks`
List of local summary checks.

### 8.2 `global_checks`
Final answer checks or cross-local consistency checks.

### 8.3 `diagnostics`
Optional extra info such as which region failed, which constraint broke, or which citation was missing.

---

## 9. Perturbation API

Each family should expose a small set of controlled perturbations for sensitivity analysis.

```python
def perturb(instance: dict, perturbation_type: str, strength: float = 1.0, seed: int | None = None) -> dict:
    ...
```

### 9.1 Required perturbation categories
- decisive local change
- distractor-only change
- structure-preserving surface rewrite
- evidence position shift
- budget stress perturbation

### 9.2 Why this matters
Perturbations let the benchmark distinguish:

- true raw-input sensitivity,
- distractor brittleness,
- surface-form fragility,
- and summary failure modes.

---

## 10. Logging requirements

Every generated instance should make downstream budget accounting easy.

### 10.1 Required generation log fields
- generator version
- config hash
- split name
- family name
- seed
- difficulty tier

### 10.2 Recommended structural logs
- known relevant region ids
- summary depth
- known oracle active-state size
- verifier count needed in oracle mode
- decomposition width/depth

---

## 11. Directory layout recommendation

```text
benchmark/
  schemas/
    instance.schema.json
    verifier_output.schema.json
    oracle_structure.schema.json
  configs/
    toy/
    realistic/
  generators/
    base.py
    toy/
      tree_parity.py
      segmented_addition.py
      tree_formula.py
      sparse_certificate.py
      crossblock_match.py
      global_hash.py
    realistic/
      evidence_aggregation_qa.py
      clarification_docs.py
      repo_repair.py
      research_synthesis.py
      crossdoc_pairing.py
      global_consistency_control.py
```

---

## 12. Recommended implementation order

### Generator MVP
Build these first:

1. `tree_parity.py`
2. `segmented_addition.py`
3. `crossblock_match.py`

### Extended toy phase
Then add:

4. `tree_formula.py`
5. `sparse_certificate.py`
6. `global_hash.py`

### Realistic MVP
Then add:

7. `evidence_aggregation_qa.py`
8. `repo_repair.py`
9. `crossdoc_pairing.py`

### Full realistic phase
Finally add:

10. `clarification_docs.py`
11. `research_synthesis.py`
12. `global_consistency_control.py`

---

## 13. Minimal generator success criteria

The generator layer is successful if:

1. every family produces reproducible structured instances,
2. every positive family exposes a clear summary type and verifier contract,
3. every negative family explicitly denies safe local summarization,
4. oracle-HAN decomposition can be generated automatically,
5. perturbation tests are supported,
6. all instances carry enough metadata for frontier reporting.

---

## 14. One-paragraph summary

> The generator layer of the HAN Separation Benchmark should produce both symbolic and realistic task instances that expose the structure needed for flat, hierarchical, and related strategy comparisons under explicit budget vectors. Every positive family must state its intended sufficient and verifiable summary type; every negative family must make explicit why no such safe local summary exists. The resulting data should support oracle decomposition, controlled perturbations, extrapolation splits, and multi-frontier evaluation.
