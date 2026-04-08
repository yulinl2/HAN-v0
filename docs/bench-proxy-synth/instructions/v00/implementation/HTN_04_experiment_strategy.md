# Experiment Execution Strategy

## The Problem: CPU Timeouts in LLM-Driven Development

When running training experiments from within an LLM coding assistant session (e.g., Claude Code), there are two competing constraints:

1. **LLM session timeouts** — The assistant's shell commands typically have a 2-10 minute timeout. A full benchmark run (6 tasks x 4 models x N epochs) can easily take 30-60 minutes on CPU.
2. **No persistent background process** — Background processes may be killed when the session context rotates or the environment resets.

## Strategies for Long-Running Experiments

### 1. Reduce Experiment Scale for Validation Runs

The current `scripts/run_experiments.py` uses deliberately small configs for in-session validation:

| Parameter | Full Run | Validation Run |
|-----------|----------|----------------|
| Training examples | 1000+ | 100 |
| Test examples | 500+ | 50 |
| Epochs | 50+ | 10 |
| Model dimension | 128+ | 32-64 |

These small runs confirm that the pipeline works end-to-end and that qualitative separation patterns are present.  Full-scale experiments should be run outside the LLM session.

### 2. Checkpoint-and-Resume Architecture

For full-scale runs, the experiment script should:

- Save partial results after each (task, model) pair completes
- Check for existing partial results on startup and skip completed pairs
- Use `reports/experiment_results_partial.json` during runs, rename to `experiment_results.json` on completion

This is not yet implemented but is the recommended next step.

### 3. Per-Task Parallelism

Since each task family is independent, full-scale experiments can be parallelised:

```bash
# Run each task in a separate process
for task in tree_parity segmented_addition tree_formula sparse_certificate crossblock_match global_hash; do
    python scripts/run_single_task.py --task $task --output reports/${task}_results.json &
done
wait
python scripts/merge_results.py reports/*_results.json > reports/experiment_results.json
```

This is not yet implemented but would reduce wall-clock time by ~6x on multi-core machines.

### 4. GPU Acceleration

All models are standard PyTorch and will automatically use CUDA if available:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

The current script hard-codes `device = torch.device("cpu")`.  To enable GPU, change this line to the snippet above.  On a GPU, the full benchmark typically runs in <5 minutes.

### 5. Running Outside the LLM Session

For production experiments, run the script directly in a terminal:

```bash
# tmux or screen for persistence
tmux new -s experiments
cd /path/to/HAN
python scripts/run_experiments.py 2>&1 | tee reports/experiment_log.txt
```

The LLM assistant can then read and analyse the results afterwards.

## Current Configuration Rationale

The validation run uses intentionally small models (d_model=32-64, 1-2 layers) because:

1. **Diagnostic purpose** — We're testing whether the *qualitative pattern* (HAN > Flat on positive tasks, HAN ~ Flat on negative controls) appears, not optimising for absolute accuracy.
2. **Speed** — Each (task, model) pair completes in 30-90 seconds on CPU.
3. **Reproducibility** — Small models train deterministically on CPU (no GPU non-determinism).

For publication-quality results, scale up model size, dataset size, and epochs, and run on GPU with multiple seeds for confidence intervals.

## Recommended Workflow

1. **In-session:** Run `scripts/run_experiments.py` with small configs (current defaults) to validate the pipeline and check qualitative patterns.
2. **Out-of-session:** Run full-scale experiments in a persistent terminal (tmux/screen) with larger configs.
3. **Analysis:** Use the LLM session to read `reports/experiment_results.json` and generate analysis / plots.
