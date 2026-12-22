# CLAUDE.md — HAN Separation Benchmark

## What This Project Is

A scientific benchmark testing **when hierarchical agentic networks (HAN) help
and when they don't**. The thesis: hierarchy helps only on tasks with
*sufficient, locally verifiable, compositional summaries* — and must show gains
on positive tasks AND no gains on negative controls.

## Project Structure

```
src/
  generators/     # 6 task families (tree_parity, segmented_addition, tree_formula,
                  #   sparse_certificate, crossblock_match, global_hash)
  models/         # 4 model types (flat_transformer, flat_intermediate, htn_oracle, htn_learned)
  training/       # train.py (training loop), dataset.py (tokenizer, datasets)
  metrics/        # accuracy, routing metrics
  plots/          # visualization utilities
scripts/
  run_full_benchmark.py      # Main: 6 tasks × 4 models × 3 seeds = 72 runs
  run_experiments.py          # Flexible single-task/model runner
  run_two_stage_experiment.py # Two-stage Learned-HTN experiment
  generate_analysis.py        # Plots + significance tests from results JSON
docs/             # Research docs, theses, deep dives
reports/          # Benchmark results (JSON) + plots + reports
configs/          # YAML configs
tests/            # pytest suite (7 test files)
```

## Key Commands

```bash
# Run full benchmark (CPU, ~2h with early stopping)
python scripts/run_full_benchmark.py

# Run two-stage experiment
python scripts/run_two_stage_experiment.py

# Generate analysis plots from results
python scripts/generate_analysis.py

# Run tests
pytest tests/
```

## Architecture Quick Reference

- **Flat Transformer**: Encoder-only, [CLS] pooling, no hierarchy. Null hypothesis.
- **Flat Intermediate**: Same + auxiliary intermediate prediction heads.
- **Oracle-HTN**: Shared LocalAgent per segment + GlobalAggregator. Gets ground-truth
  segment boundaries. Upper bound.
- **Learned-HTN**: Same architecture but must discover segments via Gumbel-softmax
  routing. The critical test — currently fails (degenerates to flat model).

## Current Status and Key Findings

### Benchmark Results (tree_parity)

| Model | Accuracy | Status |
|---|---|---|
| Oracle-HTN | 1.000 | Perfect — hierarchy works when given boundaries |
| Flat Transformer | 0.515 | Chance — can't solve compositional XOR |
| Learned-HTN | 0.515 | Chance — routing never learned |
| Two-Stage Learned | 0.515 | Chance — even pre-trained agent + learned router fails |

### Key Insight: The Routing Problem

End-to-end Learned-HTN degenerates to a flat transformer because
Gumbel-softmax routing cannot discover discrete partitions via gradient
descent. The two-stage experiment (pre-train LocalAgent to 1.000 on isolated
blocks, then freeze and train router) confirms routing is the fundamental
bottleneck — not agent capability.

### Classical ML Baselines (Decision Trees vs Gradient Models)

Decision trees with pre-computed block parities solve tree_parity perfectly
(1.000) with just 1k examples. Without decomposition (12 raw R-bits), DT
needs 50k examples. With noise (32 data bits), DT needs 50k+. Logistic
regression fails at ALL feature levels — even with 4 pre-computed parities
(~0.50). This proves: (1) decomposition provides exponential data efficiency,
(2) smooth optimization (LogReg, transformers) cannot learn XOR regardless of
features. See `scripts/run_rf_experiment.py`.

### Positive vs Negative Controls

Positive tasks (oracle should beat flat): tree_parity, segmented_addition,
tree_formula, sparse_certificate.

Negative controls (oracle should NOT beat flat): crossblock_match, global_hash.

## Important Technical Details

- **Tokenizer**: SimpleTokenizer — whitespace split, no BPE. Vocab ~82 tokens.
  These are NOT language models. No pre-training, no language understanding.
- **Training**: AdamW (lr=1e-3), CosineAnnealingLR, grad clip 1.0, batch 64.
- **Gumbel-softmax**: τ anneals from 1.0→0.1 via `max(0.1, 1.0 × 0.9^epoch)`.
- **Hungarian matching**: Permutation-invariant aux loss for Learned-HTN
  (scipy.optimize.linear_sum_assignment).
- **Load balance loss**: Switch Transformer-style, weight 0.1.
- **Early stopping**: Patience 10, min delta 0.005.

## What's Been Tried on Learned-HTN (All Failed)

1. Added auxiliary loss with Hungarian matching
2. Added load-balance loss (Switch Transformer style)
3. Temperature annealing for Gumbel-softmax
4. Removed entropy regularization (caused mode collapse)
5. Two-stage training (pre-train agent, freeze, train router)
6. Classical ML baselines (DT/RF solve with decomposition, fail without)

All gradient-based approaches produce ~0.52 accuracy (chance). Decision
trees solve it with decomposition (4 parities) but need 50× more data
without. Logistic regression fails at all feature levels (XOR ∉ linear).

## Open Research Directions

1. **Extrapolation splits**: Longer sequences, more noise, deeper trees
2. **Alternative routing**: RL-based, evolutionary, program search
3. **GPU scale-up**: Current results are CPU-only, small models.
   See `docs/gpu_rental_guide.md` for rental options.
4. **Connection to LLMs**: Real HAN works because LLMs bring structural
   knowledge from pre-training — they don't learn routing end-to-end.

## Key Documentation

- `docs/model_internals_deep_dive.md` — Verbatim samples, architecture
  details, training milestones, weight evolution, classical ML baselines
- `docs/two_stage_training_thesis.md` — Two-stage training insight + results
- `docs/parity_learning_complexity.md` — Theoretical complexity of parity
  learning: SQ bounds, leap complexity, CoT, DT/RF, Fourier analysis
- [Accuracy and work, 2026-12-22](docs/accuracy_and_work.md) — budget comparisons,
  retained history vs. top-level seed fields, and what counts as learned structure
- [Report writing, 2026-04-09](docs/meta_han_demo_story.md) — two “Timed out”
  attempts and one hierarchical completion
- `reports/BENCHMARK_REPORT.md` — Full scientific report with plots

## Code Conventions

- Models return dicts: `{"logits": ..., "local_logits": ..., "summaries": ...}`
- Datasets: `BenchmarkDataset` for flat models, `OracleHTNDataset` for Oracle-HTN
- Intermediate targets padded with -1 (masked in loss computation)
- All generators produce `Example` dataclass with `input_text`, `target`,
  `oracle_structure`, `intermediate_targets`
- Suppress tqdm with `TQDM_DISABLE=1` env var
- CPU threading: `OMP_NUM_THREADS=1` for parallel benchmark runs

## Standing Maintenance Requirements

- **Keep README.md updated** — whenever new findings, experiments, or
  insights are added, update the project README to point to them.
- **Keep math/theory insights documented and curated** — new theoretical
  results, complexity bounds, or connections to established literature
  should be added to `docs/parity_learning_complexity.md` (or a new
  doc if the topic is distinct). Keep these curated, not just appended.
- **Keep CLAUDE.md updated** — when the user establishes new standing
  guidelines, conventions, or ongoing requirements, add them here so
  future sessions inherit them.

## Git Workflow

- Main development branch: `claude/review-and-iterate-u4jmA`
- Commit messages: descriptive, explain "why" not "what"
- Don't amend — always new commits
