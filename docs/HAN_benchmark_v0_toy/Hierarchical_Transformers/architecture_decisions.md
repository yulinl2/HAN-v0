# Architecture Decision Records (ADRs)

## Document Purpose
Records architectural decisions made during implementation, including alternatives considered and reasons for the chosen approach.

---

## ADR-001: Example Dataclass Design

**Status:** Accepted  
**Date:** 2026-04-06

### Context
Each benchmark example must serve multiple consumers: models (input/target), Oracle-HTN (segment boundaries), verifiers (re-derivation data), and analysis scripts (structured data).

### Decision
Use a single `Example` dataclass with separate dict fields for each consumer:
- `input_text` / `target` → models
- `oracle_structure` → Oracle-HTN
- `verifier_info` → verification
- `intermediate_targets` → intermediate supervision
- `raw_structured_input` → analysis
- `meta` → metadata

### Alternatives Considered
- **Separate classes per consumer:** Rejected — would require conversions and risk data drift.
- **Flat dict without typed fields:** Rejected — no schema enforcement.

### Consequences
- Single serialisation format (JSONL) for all purposes.
- Each field is self-contained and independently useful.
- Slight redundancy (some data appears in multiple fields) accepted for clarity.

---

## ADR-002: JSONL Data Format

**Status:** Accepted  
**Date:** 2026-04-06

### Context
Need a data format that is streamable, appendable, human-readable, and supports nested structures.

### Decision
Use newline-delimited JSON (JSONL): one `Example` per line.

### Alternatives Considered
- **Parquet:** Better for columnar queries but opaque and harder to debug.
- **CSV:** Cannot represent nested dicts (oracle_structure, verifier_info).
- **SQLite:** Overkill for sequential access patterns.

### Consequences
- Easy to inspect with `head`, `jq`, etc.
- Streamable generation (no need to hold full dataset in memory).
- No indexing — random access requires scanning. Acceptable for benchmark scale.

---

## ADR-003: Shared LocalAgent Weights

**Status:** Accepted  
**Date:** 2026-04-06

### Context
Oracle-HTN processes each segment with a local transformer.  Should each segment type get its own weights?

### Decision
All segments share a single LocalAgent with shared weights.

### Rationale
- Weight sharing forces the model to learn a *universal* summarisation function.
- Reduces parameter count (fair comparison with flat baselines).
- Reflects the HAN hypothesis: the local summary function should be the same for all segments within a task family.

### Alternatives Considered
- **Per-segment-type agents:** Would give unfair advantage and break the parameter count comparison.
- **Mixture-of-experts routing:** Interesting extension but adds confounding complexity.

---

## ADR-004: SimpleTokenizer (No BPE)

**Status:** Accepted  
**Date:** 2026-04-06

### Context
Need to tokenise the natural-language-style prompts for model consumption.

### Decision
Use a minimal word-level tokeniser with sequential ID assignment.  No sub-word tokenisation (BPE, SentencePiece).

### Rationale
The benchmark tasks use controlled vocabularies (R0, R1, D0, D1, region/block markers).  Sub-word tokenisation would split these meaningful tokens into uninformative sub-tokens, making the task artificially harder in a way that doesn't test the hierarchical hypothesis.

### Consequences
- Vocabulary size scales with the number of unique tokens in training data.
- Out-of-vocabulary tokens fall back to <UNK>.
- No language-model pre-training benefits — the models learn from scratch.

---

## ADR-005: Fixed Summary Dimension

**Status:** Accepted  
**Date:** 2026-04-06

### Context
The LocalAgent in Oracle-HTN and Learned-HTN must produce a fixed-size summary.  How large should the summary be?

### Decision
Default `summary_dim=32`.  Configurable via model config.

### Rationale
- For positive-case tasks, the true local summary is 1-2 bits (parity, carry, validity).  32 dimensions is far more than needed.
- A too-small summary would artificially handicap HAN on tasks where it should succeed.
- A too-large summary would weaken the bottleneck effect that makes HAN diagnostic on negative controls.
- 32 is a reasonable default: enough capacity for real tasks, small enough to create meaningful compression.

---

## ADR-006: Auxiliary Loss Weight

**Status:** Accepted  
**Date:** 2026-04-06

### Context
FlatTransformerIntermediate and Oracle-HTN both support auxiliary losses on intermediate predictions.

### Decision
Fixed weight of 0.5 for auxiliary losses: `total_loss = main_loss + 0.5 * aux_loss`.

### Alternatives Considered
- **Learned weighting:** Adds complexity, risk of degenerate solutions.
- **Scheduled annealing:** Interesting but adds a confounding hyperparameter.
- **Higher weight (1.0):** Risks overwhelming the main task objective.

### Consequences
The auxiliary loss provides meaningful gradient signal for intermediate representations without dominating the main classification objective.  ("Auxiliary supervision" is preferred over "intermediate supervision" as the standard ML term; the loss supervises auxiliary prediction heads, not the main task.)
