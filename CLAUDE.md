# CLAUDE.md — HAN Separation Benchmark

## Current research admission (accepted 2026-12-26 correction)

This is an archived train-time synthetic HTN proxy, not a causal demonstration of real HAN. [Accepted #31](https://github.com/yulinl2/HAN-v0/pull/31), [actor/channel audit](docs/evidence/2026-12-25-actor-channel/audit.md), and [current interpretation](reports/BENCHMARK_REPORT.md#current-interpretation-and-next-decision) supersede earlier architecture, routing, exponential-data and negative-control claims.

The shared `python -m src.research_scope --status` reader verifies the accepted source and reports zero active research launches. The old benchmark implementation is retained solely as explicit historical reproduction. No automatic GPU rental, scale-up, training or new experiment follows from archived results.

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
  run_full_benchmark.py      # Archived runner: 6 tasks × 4 models × 3 seeds
  run_experiments.py          # Historical single-task/model runner
  run_two_stage_experiment.py # Two-stage Learned-HTN experiment
  generate_analysis.py        # Plots + significance tests from results JSON
docs/             # Research docs, theses, deep dives
reports/          # Benchmark results (JSON) + plots + reports
configs/          # YAML configs
tests/            # engineering regression suite
```

## Current and historical commands

```bash
# Current scope, no experiments
python -m src.research_scope --status

# Engineering tests (not new research)
pytest tests/
```

Archived commands require `--historical-reproduction /absolute/existing/output-dir` outside the checkout; see [scripts](scripts/README.md). Default launchers fail before generating data or training. Results are not current causal evidence even when reproduced.

## Historical observations and unresolved successor

The retained tree-parity comparisons measure unequal supplied boundaries, feature visibility, supervision and test-selected outcomes, not causal hierarchy. Oracle scored 1.000; flat/learned/two-stage scored near chance in the retained runs. An affine classifier on the specified parity inputs cannot represent XOR for k≥2; suitable interaction features can. This observation does not establish a general learning impossibility or exponential sample-complexity law. Failed routing variants do not identify the cause. Crossblock matching has a nontrivial conditional MAP baseline, and sparse certificate visibility differs under truncation. Preserve these source-backed observations, not the prior interpretation.

A genuine successor must equalize actor observation and supervision, freeze train-only vocabulary, separate validation stopping, retain paired unseen test worlds and all trajectories/failures, and preregister practical margins and resource cost. No such current experiment is authorized here. See the exact old [startup snapshot](https://github.com/yulinl2/HAN-v0/blob/2bc80609e3a5799c3b2684e561ebbbf1c7aab26e/CLAUDE.md) for archived reasoning only.

## Important Technical Details

- **Tokenizer**: SimpleTokenizer — whitespace split, no BPE. Vocab ~82 tokens.
  These are NOT language models. No pre-training, no language understanding.
- **Training**: AdamW (lr=1e-3), CosineAnnealingLR, grad clip 1.0, batch 64.
- **Gumbel-softmax**: τ anneals from 1.0→0.1 via `max(0.1, 1.0 × 0.9^epoch)`.
- **Hungarian matching**: Permutation-invariant aux loss for Learned-HTN
  (scipy.optimize.linear_sum_assignment).
- **Load balance loss**: Switch Transformer-style, weight 0.1.
- **Early stopping**: Patience 10, min delta 0.005.

## Historical method notes

Gumbel-softmax, auxiliary Hungarian matching, balancing loss, annealing, entropy changes, two-stage training and feature-level baselines are preserved attempts, not proof of an optimization impossibility. The historical protocol used train+test vocabulary and test-selected stopping, as documented by the accepted audit. Do not relaunch these to assert a new causal result.

## Key Documentation

- `docs/model_internals_deep_dive.md` — Verbatim samples, architecture
  details, training milestones, weight evolution, classical ML baselines
- `docs/two_stage_training_thesis.md` — historical design and results, not a causal routing proof
- `docs/parity_learning_complexity.md` — historical literature and hypotheses;
  no transfer of SQ/representation bounds to an empirical sample requirement
- [Accuracy and work, 2026-12-22](docs/accuracy_and_work.md) — budget comparisons,
  retained history vs. top-level seed fields, and what counts as learned structure
- [Report writing, 2026-04-09](docs/meta_han_demo_story.md) — two “Timed out”
  attempts and one hierarchical completion
- `reports/BENCHMARK_REPORT.md` — Historical report + accepted current interpretation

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
  must retain their stated assumptions and admission status. Do not promote archival conjectures or new experiments without independent evidence; keep historical material source-pinned.
- **Keep CLAUDE.md updated** — when the user establishes new standing
  guidelines, conventions, or ongoing requirements, add them here so
  future sessions inherit them.

## Git Workflow

- Main development branch: `claude/review-and-iterate-u4jmA`
- Commit messages: descriptive, explain "why" not "what"
- Don't amend — always new commits
