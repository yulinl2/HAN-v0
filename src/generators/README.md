# `generators/` — Task Family Data Generators

## Overview

Each task family has its own generator module plus a shared `base.py` defining the `Example` dataclass and `BaseGenerator` ABC.

## Task Families

### Positive Cases (local summaries are sufficient)

| # | Module | Task | Local Summary | Aggregation |
|---|--------|------|---------------|-------------|
| 1 | `tree_parity.py` | Tree-of-Parities with Distractors | Block parity (1 bit) | XOR tree |
| 2 | `segmented_addition.py` | Binary Addition with Carry Propagation | (partial_sum, carry_out) per chunk | Serial carry threading |
| 3 | `tree_formula.py` | Recursive Boolean Circuit Evaluation | Subtree value (1 bit) | Root gate application |
| 4 | `sparse_certificate.py` | Certificate Retrieval with Adversarial Distractors | Certificate validity (boolean) | Count / consistency rule |

### Negative Controls (local summaries are NOT sufficient)

| # | Module | Task | Why Local Summaries Fail |
|---|--------|------|--------------------------|
| 5A | `crossblock_match.py` | Cross-Block Random Matching | Interaction depends on hidden global pairing |
| 5B | `global_hash.py` | Global Pseudohash | Hash state is globally mixing; M possible carry-in values |

## Mathematical Definitions

For positive cases, the target function admits:

$$f(x) = A\bigl( s_1(x_{C_1}),\; \ldots,\; s_m(x_{C_m}) \bigr)$$

where each s_j is a local summary over sub-context C_j, and A is the aggregator.

For negative controls, no such decomposition exists — the effective dependency graph remains dense regardless of conditioning.

## Data Format

Every example is a JSON object with fields:
- `input_text` — Natural-language prompt shown to the model
- `target` — Ground-truth answer string
- `intermediate_targets` — Local summary ground truth (block parities, carry chains, etc.)
- `oracle_structure` — Segment boundaries for Oracle-HTN
- `verifier_info` — Self-contained data for independent verification
- `raw_structured_input` — Pre-serialised structured data
- `meta` — Seed, difficulty, config parameters

## Determinism

Each example is generated with an independent RNG seeded to `base_seed + i`.  Adding or removing examples does not cascade changes.  Different splits use non-overlapping seed ranges (offsets of 100k, 200k, etc.).

## Verified Properties (259 tests)

- All verifiers pass on 500+ examples per task family (zero false positives/negatives)
- Label distributions are balanced (both classes appear with non-trivial frequency)
- Positive-case targets are compositionally decomposable (recomputing target from local summaries matches)
- Negative-control targets depend on global structure (permuting matching / flipping early tokens changes target)
- All generators are deterministic (same seed → same output)
