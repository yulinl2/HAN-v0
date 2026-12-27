# HAN Separation Benchmark

**Testing when a supplied decomposition helps, and what remains unidentified**

## Purpose

This benchmark tests a specific claim:

> Hierarchical architectures are not universally better than flat models.
> They should outperform flat models specifically on tasks where the target
> computation admits a **sufficient, verifiable, compositional summary**.

The six synthetic task families were designed to vary compositional structure; the labels “positive” and “negative” are design labels, not demonstrated impossibility claims. The archived experiment does **not** isolate the causal effect of hierarchy. See the [2026-12-25 source-pinned actor/channel audit](docs/evidence/2026-12-25-actor-channel/audit.md) and [current correction](reports/BENCHMARK_REPORT.md#current-interpretation-and-next-decision).

## Key Findings

### 1. Supplied decomposition and observation channels differ

| Model | tree_parity | Status |
|---|---|---|
| Oracle-HTN | **1.000** | Observed perfect accuracy with supplied boundaries |
| Flat Transformer | 0.515 | Near chance in this run; no impossibility result |
| Learned-HTN | 0.515 | Near chance in this run |
| Two-Stage Learned | 0.515 | Near chance in this run |

In the [2026-04-08 benchmark](reports/BENCHMARK_REPORT.md#63-separation-summary),
Oracle-HTN reached 1.000 on tree parity and sparse certificate retrieval.
Its mean best accuracy across the four positive tasks was 0.883 (“Positive Avg”).

**How much work buys the same accuracy?** In the retained tree formula
histories, both flat models ended at 67%. One reached 67% earlier, while
the other was ahead at 200 seconds. [Replay the comparison, 2026-12-22](docs/accuracy_and_work.md)
and see why the archived “test_acc” also influenced when training stopped.

### 2. Learned routing is an unresolved mechanism

Learned-HTN (Gumbel-softmax routing) degenerates to a flat transformer.
The two-stage experiment (pre-train LocalAgent to 1.000 on isolated blocks,
freeze, train router) documents a failed optimization attempt, not proof that gradient-based routing cannot discover discrete boundaries. Match information, supervision, and costs before attributing the gap to routing.
See [`docs/two_stage_training_thesis.md`](docs/two_stage_training_thesis.md).

### 3. Supplied features reduce measured sample requirements in this fixture

Classical ML baselines reveal the fundamental structure:

| Feature representation | DT accuracy (n=1k) | DT accuracy (n=50k) |
|---|---|---|
| 4 block parities (the decomposition) | **1.000** | **1.000** |
| 12 relevant bits (no decomposition) | 0.497 | 1.000 |
| 32 data bits (with noise) | 0.501 | 1.000 |
| Logistic Regression (4 parities) | 0.506 | 0.515 |

Decision trees with pre-computed block parities solve tree_parity with 1k
examples. Without decomposition, they need 50k (50×). Logistic regression
fails at the reported feature levels. Linear logistic regression lacks the required interaction representation here; this is not an impossibility result for smooth optimization or nonlinear learners.
See [`scripts/run_rf_experiment.py`](scripts/run_rf_experiment.py).

### 4. Theoretical Grounding

Our results match established complexity theory on parity learning:

| Setting | Sample complexity | Our result |
|---|---|---|
| Restricted SQ parity-learning setting | SQ bounds under their stated assumptions | Flat transformer ≈ 0.50 (not proof that the bound applies) |
| SGD + CoT supervision | Polynomial (Kim & Suzuki 2025) | Oracle-HTN = 1.000 |
| Decision tree, with decomposition | O(2^k_local) | DT(4 parities) = 1.000 |
| Decision tree, without | O(2^k_total) | DT(12 bits) needs 50k |
| Linear model, any features | Impossible (XOR ∉ linear) | LogReg ≈ 0.50 always |

Full theoretical analysis with citations:
[`docs/parity_learning_complexity.md`](docs/parity_learning_complexity.md).

### 5. Connection to Established Ensemble Methods

HAN's architecture — weak local models composed via coordination — belongs
to a lineage including Mixture of Experts (Jacobs et al. 1991), Hierarchical
MoE (Jordan & Jacobs 1994), Stacking (Wolpert 1992), and Boosting (Schapire
1990). The literature survey motivates a question, not an exhaustive impossibility result: can task-loss-only learning discover spatial decomposition at small scale? Methods that
succeed either don't decompose the input (boosting), have decomposition
given externally (Oracle-HTN, co-training), or use massive scale with
heuristics (Switch Transformer). The routing problem was already visible
in the HME literature 30 years ago. Full survey in
[`docs/parity_learning_complexity.md`](docs/parity_learning_complexity.md)
(Section 8).

## Task Families

| # | Family | Type | Summary Type |
|---|--------|------|-------------|
| 1 | Tree-of-Parities with Distractors | Positive | Block parity bit |
| 2 | Segmented Addition / Carry Propagation | Positive | Partial sum + carry |
| 3 | Tree Formula / Circuit Value | Positive | Subtree value |
| 4 | Sparse Certificate Retrieval | Positive | Certificate validity |
| 5 | Cross-Block Random Matching | Negative design label | Hidden pairing; nontrivial conditional MAP |
| 6 | Global Pseudohash Control | Negative design label | Global mixing; exact recurrence baseline |

## Current scope and engineering use

```bash
python -m src.research_scope --status   # no research launch
pytest tests/                        # local engineering checks
```

The archived runners require an explicit `--historical-reproduction /absolute/existing/output-dir` outside this checkout. This does not confer current scientific admission and does not modify the archived source results. See [historical reproduction commands](scripts/README.md). Default launches fail closed until a separately reviewed matched-information protocol exists.

## Models

- **Flat Transformer**: Encoder-only, [CLS] pooling. The null hypothesis.
- **Flat + Intermediate**: Same architecture + auxiliary intermediate heads.
- **Oracle-HTN**: LocalAgent per segment + GlobalAggregator, given ground-truth
  boundaries and task-specific extra channels. An oracle configuration, not an architecture-independent upper bound.
- **Learned-HTN**: Same architecture but must discover segments via
  Gumbel-softmax routing. Archived attempts did not isolate the mechanism.

## Documentation

| Document | Contents |
|---|---|
| [`reports/BENCHMARK_REPORT.md`](reports/BENCHMARK_REPORT.md) | Historical report, corrected interpretation and statistical decision plan |
| [`docs/model_internals_deep_dive.md`](docs/model_internals_deep_dive.md) | Verbatim samples, architectures, training milestones, weight evolution, classical ML baselines |
| [`docs/two_stage_training_thesis.md`](docs/two_stage_training_thesis.md) | Two-stage training insight + experimental results |
| [`docs/parity_learning_complexity.md`](docs/parity_learning_complexity.md) | Theoretical complexity of parity learning (SQ bounds, leap complexity, CoT, DT/RF) |
| [`docs/meta_han_demo_story.md`](docs/meta_han_demo_story.md) | Historical report-writing anecdote, not causal HAN evidence |
| [`CLAUDE.md`](CLAUDE.md) | Developer context for AI-assisted sessions |

## Project Structure

```
src/
  generators/     # 6 task families
  models/         # 4 model architectures
  training/       # Training loop, datasets, tokenizer
  metrics/        # Accuracy and routing metrics
  plots/          # Visualization utilities
scripts/
  run_full_benchmark.py      # Archived: 6 tasks × 4 models × 3 seeds
  run_two_stage_experiment.py # Two-stage Learned-HTN experiment
  run_rf_experiment.py        # Classical ML baselines (DT/RF/LogReg)
  generate_analysis.py        # Plots + significance tests
docs/             # Research docs, theses, theory
reports/          # Benchmark results (JSON) + plots + reports
configs/          # YAML configs
tests/            # pytest suite
```

## Historical evaluation protocol (not untouched heldout inference)

- **Splits:** IID, length extrapolation, noise extrapolation, structure extrapolation
- **Seeds:** 42, 1042, 2042 (95% CI via t-distribution, df=2)
- **Hardware:** CPU-only (intentional — removes GPU non-determinism)
- **Training:** AdamW (lr=1e-3), cosine annealing, early stopping (patience 10)

## License

MIT
