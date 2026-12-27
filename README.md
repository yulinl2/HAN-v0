# HAN Separation Benchmark

**Testing when a supplied decomposition helps, and what remains unidentified**

## Purpose

The archived benchmark was designed around a specific hypothesis:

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

### 2. Learned routing remains unidentified

In the archived runs, Learned-HTN (Gumbel-softmax routing) scored close to the flat transformer. Similar accuracy does not establish architectural equivalence or identify the mechanism.
The two-stage experiment (pre-train LocalAgent to 1.000 on isolated blocks,
freeze, train router) documents a failed optimization attempt, not proof that gradient-based routing cannot discover discrete boundaries. Match information, supervision, and costs before attributing the gap to routing.
See [`docs/two_stage_training_thesis.md`](docs/two_stage_training_thesis.md).

### 3. Supplied features change observed scores on the archived sample-size grid

The archived classical ML configurations produced the following observed scores:

| Feature representation | DT accuracy (n=1k) | DT accuracy (n=50k) |
|---|---|---|
| 4 block parities (the decomposition) | **1.000** | **1.000** |
| 12 relevant bits (no decomposition) | 0.497 | 1.000 |
| 32 data bits (with noise) | 0.501 | 1.000 |
| Logistic Regression (4 parities) | 0.506 | 0.515 |

Decision trees with supplied block parities achieved 1.000 at the 1k grid point, while the raw-feature configurations achieved 1.000 at the 50k grid point. The measured grid points differ by 50×; neither identifies a necessary training-set size, an exponential scaling law, nor a causal architecture effect. Linear logistic regression on the listed feature vectors lacks the XOR interaction representation; suitable nonlinear features can represent XOR. This is not an impossibility result for smooth optimization or nonlinear learners.
See [`scripts/run_rf_experiment.py`](scripts/run_rf_experiment.py).

### 4. What established parity theory does and does not predict

| Setting | Scope of established fact | Archived observation |
|---|---|---|
| Statistical-query parity learning | Lower bounds under restricted SQ assumptions; applicability to these trainers not established | Flat transformer ≈ 0.50 |
| Parity with intermediate supervision | Prior work studies specific supervised constructions under stated assumptions; not a matched comparison to this oracle | Oracle-HTN = 1.000 |
| Exact parity decision tree on k independent binary inputs | Depth k and 2^k leaves in a full binary tree; representational complexity, not a training-sample lower bound | DT with 4 supplied parities scores 1.000 at n=1k |
| Exact parity decision tree on 12 relevant raw bits | Same representational fact for k=12; no empirical proof of necessary sample size | DT on raw 12 bits scores 1.000 at n=50k |
| Affine classifier on raw parity inputs, k≥2 | XOR is not linearly separable in those inputs; interaction features alter the representation | Archived LogReg on listed features near chance |

These facts motivate a successor matched-information experiment, not a proof that the experiments realize known lower bounds. The [historical literature and conjectures](docs/parity_learning_complexity.md) retain their original source references, with the accepted correction governing interpretation.

### 5. Connections worth investigating

Mixture of Experts, hierarchical gating, stacking and boosting are relevant historical literature. Their relationship to learned spatial decomposition is a research question, not a classification proving all methods require external decomposition or massive scale. The [historical literature discussion](docs/parity_learning_complexity.md#8-hierarchical-ensembles-composing-weak-models) records the earlier working hypotheses; the accepted actor/channel audit and current interpretation govern the admitted conclusions.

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

- **Flat Transformer**: Encoder-only, [CLS] pooling. Historical baseline.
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
| [`docs/two_stage_training_thesis.md`](docs/two_stage_training_thesis.md) | Archived two-stage design and observations; mechanism remains unidentified |
| [`docs/parity_learning_complexity.md`](docs/parity_learning_complexity.md) | Historical literature and conjectures, not admitted lower bounds for these experiments |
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
