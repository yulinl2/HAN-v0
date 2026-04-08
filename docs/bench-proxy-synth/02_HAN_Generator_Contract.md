# HAN Generator Contract

**Date:** 2026-04-08
**Author:** ChatGPT (GPT-5.4 Thinking)


## Purpose

This document defines the benchmark-wide contract for generated task instances.

It specifies:

- the required structure of benchmark examples,
- shared split logic,
- global generator expectations,
- oracle / verifier / perturbation / logging contracts,
- and the per-family fields that must be exposed for consistent evaluation.

This file should be the canonical generator and data-interface reference.

---

## 1. Design rules

### Rule 1 — Every instance must have both text-facing and structured forms

Each task instance must contain:

- a human/model-facing `input_text`,
- and a machine-readable `raw_structured_input`.

### Rule 2 — Summary type must be explicit

Every family must state the intended local summary type.

If a family is a negative control, that should also be explicit.

### Rule 3 — Verifier hooks must be stored whenever possible

If a local summary is supposed to be verifiable, the information needed for that verification must be stored in the instance.

### Rule 4 — Budget-relevant metadata must be logged when known

Generators should record structural descriptors useful for frontier plots.

### Rule 5 — Generators must support extrapolation

Every family must support at least IID, length, noise, and structure extrapolation.

### Rule 6 — Positive and negative families use the same outer contract

The benchmark should not require a different outer format for positive vs negative cases.

---

## 2. Canonical sample schema

Every example should serialize to a JSON object with the following full schema.

```json
{
  "task_layer": "toy",
  "task_polarity": "positive",
  "benchmark_layer": "synthetic",
  "task_family": "tree_parity",
  "task_name": "tree_parity_depth3_noise20",
  "split": "train",
  "instance_id": "tree_parity/train/00000123",
  "input_text": "full prompt shown to the model",
  "target": "1",
  "intermediate_targets": {},
  "oracle_structure": {},
  "verifier_info": {},
  "raw_structured_input": {},
  "budget_annotations": {},
  "meta": {
    "seed": 123,
    "difficulty": "medium",
    "summary_type": "block_parity",
    "summary_exists": true,
    "summary_verifiable": true,
    "generator_version": "v1"
  }
}
```

### 2.1 Required top-level fields

- `task_layer`: `toy` or `realistic`
- `task_polarity`: `positive` or `negative`
- `benchmark_layer`: `synthetic` or `realistic`
- `task_family`
- `task_name`
- `split`
- `instance_id`
- `input_text`
- `target`
- `meta`

### 2.2 Strongly recommended optional fields

- `intermediate_targets`
- `oracle_structure`
- `verifier_info`
- `raw_structured_input`
- `budget_annotations`
- `generation_trace`

### 2.3 Why both `task_layer` and `benchmark_layer` appear

The project historically used both vocabularies.  
The canonical implementation may choose one, but the conceptual information should be preserved:

- whether the family is toy vs realistic,
- and whether the instance belongs to synthetic vs realistic generation logic.

If the project later wants to collapse these fields, that is acceptable as long as the information is not lost.

---

## 3. Canonical metadata

### 3.1 Required `meta` fields

At minimum:

- `seed`
- `difficulty`
- `summary_type`
- `summary_exists`
- `summary_verifiable`

### 3.2 Recommended `meta` fields

When available, also include:

- `length`
- `structure_depth`
- `noise_level`
- `num_relevant_regions`
- `generator_version`
- `config_hash`

### 3.3 Budget annotations

Use `budget_annotations` for generator-known structural quantities such as:

```json
{
  "context_length": 128,
  "num_regions": 16,
  "num_relevant_regions": 4,
  "distractor_ratio": 0.75,
  "active_state_lower_bound_proxy": 8,
  "recommended_branch_budget": 2,
  "recommended_verifier_budget": 4,
  "structure_depth": 3,
  "noise_level": 0.35,
  "global_entanglement_flag": false
}
```

These are not ground-truth intrinsic complexities.  
They are benchmark-facing descriptors.

---

## 4. Shared split contract

Every task family must support the following split types.

### Required split types

- `iid`
- `length_extrapolation`
- `noise_extrapolation`
- `structure_extrapolation`

### Optional split types

Families may also expose:

- `budget_extrapolation`
- `buried_evidence_shift`
- `shifted_evidence_placement`
- `distribution_shift`
- `hard_composition`

### Split philosophy

Whenever possible, split differences should isolate a single axis:

- longer inputs, same logic,
- more distractors, same answer rule,
- deeper composition, same summary type,
- more buried evidence, same semantic task.

---

## 5. Generator base interface

Every task family generator should expose the same high-level API shape.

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

### Required invariants

Every generator must:

1. be deterministic under `(config, seed)`,
2. emit `input_text` and `raw_structured_input`,
3. emit `oracle_structure` if oracle-HAN is meaningful,
4. emit `verifier_info` if local verification is meaningful,
5. validate that `target` matches the structured instance.

---

## 6. Oracle-HAN contract

Every family that meaningfully supports oracle decomposition should expose an `oracle_structure` payload like:

```json
{
  "local_units": [],
  "summary_type": "...",
  "aggregation_structure": {},
  "verifier_contract": {},
  "expected_dependency_graph": {}
}
```

### Field meanings

- `local_units`: local subproblems or partitions
- `summary_type`: intended summary object
- `aggregation_structure`: tree, chain, threshold rule, graph, or other legal aggregator structure
- `verifier_contract`: what can be checked locally or globally
- `expected_dependency_graph`: optional structural graph for debugging or visualization

This should remain benchmark-wide rather than being redefined ad hoc per family.

---

## 7. Verifier output contract

Verifier functions should return a normalized record of the form:

```json
{
  "correct": true,
  "final_score": 1.0,
  "local_checks": [],
  "global_checks": [],
  "diagnostics": {}
}
```

### Semantics

- `correct`: overall pass/fail
- `final_score`: numeric correctness score when useful
- `local_checks`: checks on local summaries or local evidence
- `global_checks`: checks on final aggregation or consistency
- `diagnostics`: optional failure details

This allows task-specific verifiers while preserving a benchmark-wide evaluation interface.

---

## 8. Perturbation contract

Every family should expose a small set of controlled perturbations.

```python
def perturb(instance: dict, perturbation_type: str, strength: float = 1.0, seed: int | None = None) -> dict:
    ...
```

### Required perturbation categories

- decisive local change
- distractor-only change
- structure-preserving surface rewrite
- evidence-position shift
- budget-stress perturbation

### Why perturbations matter

They help distinguish:

- raw-input sensitivity,
- distractor brittleness,
- surface-form fragility,
- and summary failure modes.

---

## 9. Logging contract

Every generated instance should make downstream accounting easy.

### Required logging fields

- generator version
- config hash
- split name
- family name
- seed
- difficulty tier

### Recommended structural logs

- known relevant region ids
- summary depth
- oracle active-state proxy
- verifier count in oracle mode
- decomposition width/depth

These can live either inside each instance or in dataset-level manifests, but they should not disappear.

---

## 10. Synthetic family requirements

## 10.1 Tree-of-Parities with Distractors

Summary type:

- `block_parity`

Required fields:

- `intermediate_targets.block_parities`
- `intermediate_targets.tree_internal_values`
- `oracle_structure.blocks`
- `oracle_structure.composition_tree`
- `verifier_info.relevant_indices_per_block` or equivalent

Expected use:

- first synthetic positive family.

## 10.2 Segmented Addition / Carry Propagation

Summary type:

- `carry_state` or equivalent chunk transition state

Required fields:

- `intermediate_targets.carry_chain`
- `intermediate_targets.chunk_sums`
- `oracle_structure.chunk_boundaries` or chunk order
- `verifier_info.exact_sum`

Expected use:

- second synthetic positive family.

## 10.3 Tree Formula / Circuit Value

Summary type:

- `subtree_value`

Required fields:

- `intermediate_targets.node_values`
- `oracle_structure.subtrees`
- `verifier_info.root_value` or equivalent recursive evaluator info

## 10.4 Sparse Certificate Retrieval with Adversarial Distractors

Summary type:

- `verified_certificate`

Required fields:

- `intermediate_targets.doc_certificate_status`
- `intermediate_targets.valid_doc_ids`
- `oracle_structure.doc_partition` or equivalent
- `verifier_info.certificate_rule`

## 10.5 Cross-Block Random Matching

Summary type:

- `none_reliably_local`

Required fields:

- `oracle_structure.matching` when oracle mode is allowed
- `verifier_info.interaction_rule`

## 10.6 Global Pseudohash / Globally Mixed Control

Summary type:

- `none_small_and_sufficient`

Required fields:

- `verifier_info.hash_rule`
- `verifier_info.final_state` or equivalent exact recurrence info

---

## 11. Realistic family requirements

The same outer schema applies to realistic families.

## 11.1 Long-Context Evidence Aggregation QA

Summary type:

- `verified_evidence_object`

Required fields:

- support document IDs,
- conflict document IDs when relevant,
- answer rule,
- document grouping or evidence grouping structure.

## 11.2 Agentic Long-Document Clarification and Synthesis

Summary type:

- `clarification_note` and/or `grounded_scope_state`

Required fields:

- hidden relevant scope or equivalent oracle scoping signal,
- clarification-budget descriptors.

## 11.3 Repo-Scale Bug Localization and Repair

Summary type:

- module-level bug hypothesis,
- local patch candidate,
- local test summary.

Required fields:

- relevant file IDs,
- patch sites,
- tests,
- module partition or equivalent oracle grouping.

## 11.4 Tool-Augmented Research / Synthesis

Summary type:

- verified subresult,
- source-grounded note,
- tool-result summary.

Required fields:

- subquestion answers,
- support sources,
- subquestion graph or decomposition graph.

## 11.5 Realistic negative controls

These should still expose enough structured metadata to allow exact or near-exact scoring.

Examples include:

- cross-document hidden pairing,
- global dispersed-constraint consistency,
- globally mixed checksum tasks.

---

## 12. Default sweep and frontier support

Every generator family should provide:

### 12.1 Default sweep grid

A recommended parameter grid for:

- IID,
- length extrapolation,
- noise extrapolation,
- structure extrapolation.

### 12.2 Recommended threshold menu

A default threshold menu such as:

- 0.70
- 0.80
- 0.90
- 0.95

These are reporting defaults, not fixed laws.

### 12.3 Cost-relevant annotations

Generators should expose enough metadata to support plots like:

- accuracy vs cost,
- accuracy vs active-state proxy,
- accuracy vs latency,
- accuracy vs structure depth,
- accuracy vs noise.

---

## 13. Recommended directory-level expectations

The exact repo layout may evolve, but generator logic should be able to live inside a structure like:

```text
benchmark/
  schemas/
  configs/
    toy/
    realistic/
  generators/
    base.py
    toy/
    realistic/
```

or an equivalent package structure in the main source tree.

The important thing is contract stability, not one exact folder spelling.

---

## 14. Final rule

Every generator should make it possible to answer all three of the following:

1. Is this task **summary-compatible**?
2. If yes, what is the intended **summary type**?
3. Which budget frontier should show the gain, and which negative control should limit the claim?

That is the generator layer’s scientific job.
