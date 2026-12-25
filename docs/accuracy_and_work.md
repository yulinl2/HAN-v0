# How much work buys the same accuracy?

**HAN research note · 2026-12-22** · Retrospective calculation on archived runs

On `tree_formula`, two flat models ended with 67% accuracy. The one without
auxiliary supervision first reached that mark about 48.5 seconds earlier.
At 200 seconds, the model with auxiliary supervision was ahead
by 12.5 percentage points. A final score alone hides both comparisons.

[HAN issue 6, 2026-02-24](https://github.com/yulinl2/HAN-v0/issues/6) asks for “practical estimates of all costs.”
Start with the part we can measure. How long before a run first reaches a
specified accuracy? At a fixed time, how accurate is its last completed
epoch? Keep failed attempts in both comparisons.

## What the archived runs show

The [HAN benchmark, run 2026-04-08](https://github.com/yulinl2/HAN-v0/blob/c36185728cb386c6c15732cc0c1daf25782f5476/reports/results/latest.json#L1208-L1457)
records “epoch_time_s” and “test_acc”. The table uses one retained history
per model. Times include epoch training and evaluation, rounded per epoch.

| Model on `tree_formula` | First ≥67% (s) | Accuracy by 200 s | End accuracy | Training loop (s) |
|---|---:|---:|---:|---:|
| Oracle-HTN, given boundaries | 18.1 | 68.0% | 68.0% | 150.1 |
| Learned-HTN, predicted boundaries | 140.8 | 66.5% | 66.5% | 520.5 |
| Flat | 214.6 | 49.5% | 67.0% | 461.5 |
| Flat + auxiliary targets | 263.1 | 62.0% | 67.0% | 864.5 |

These are illustrative cuts chosen after seeing the data. A crossing may
be temporary. Learned-HTN crossed 67% and then fell below it. Oracle-HTN
had already stopped by 200 s, so its last score carries forward. On the
[2026-04-08 negative control “crossblock_match”](https://github.com/yulinl2/HAN-v0/blob/c36185728cb386c6c15732cc0c1daf25782f5476/reports/results/latest.json#L3038-L3059)
none crossed 67%. Their recorded training times still range from 35.2 to
284.6 s. A run that stops short leaves the time required to succeed unknown.

### Reproduce the comparison

From the repository root, with the [2026-04-08 results snapshot, “timestamp”](https://github.com/yulinl2/HAN-v0/blob/c36185728cb386c6c15732cc0c1daf25782f5476/reports/results/latest.json#L4196-L4207)
saved as `reports/results/latest.json`, run this in Python 3.
Change either cutoff to see which comparisons persist.

```python
import json
from pathlib import Path

results = json.loads(Path("reports/results/latest.json").read_text())
threshold, budget_s = 0.67, 200
for task in ("tree_formula", "crossblock_match"):
    for name, run in results[task]["models"].items():
        ticks = 0  # archived epoch durations have 0.1 s precision
        first = at_budget = None
        for row in run["history"]:
            ticks += round(10 * row["epoch_time_s"])
            if first is None and row["test_acc"] >= threshold:
                first = ticks / 10
            if ticks <= 10 * budget_s:
                at_budget = row["test_acc"]
        print(task, name, first, at_budget, run["history"][-1]["test_acc"],
              run["cost_vector"]["training_time_s"])
```

Here `None` means no crossing or no completed epoch within the budget.
No interpolation or retrospective choice of the best epoch is needed.

### Which costs and claims survive inspection?

- **Whose trajectory?** The [HAN aggregation code, snapshot 2026-04-15](https://github.com/yulinl2/HAN-v0/blob/c36185728cb386c6c15732cc0c1daf25782f5476/scripts/run_full_benchmark.py#L275-L296)
  starts with “base = dict(runs[0])” and then replaces the history and cost
  vector with those of a median run by best accuracy. Even the top-level
  seed and final score can belong to a different run. The table pairs the
  retained history with its own cost vector. It cannot estimate a mean time
  to success over seeds.
- **What was held out?** The [runner, snapshot 2026-04-15](https://github.com/yulinl2/HAN-v0/blob/c36185728cb386c6c15732cc0c1daf25782f5476/scripts/run_full_benchmark.py#L193-L226)
  uses “best_test_acc” to decide when to stop. These scores describe the
  selection process. A transfer estimate needs a fresh split after freezing
  the policy and stopping rule, plus the complete trajectory of every run.
- **Which resources?** The [timer, snapshot 2026-04-15](https://github.com/yulinl2/HAN-v0/blob/c36185728cb386c6c15732cc0c1daf25782f5476/scripts/run_full_benchmark.py#L193-L264)
  starts at “t0 = time.time()” after dataset and model setup. Supplying true
  boundaries has an unmeasured price. Inference, retries, maintenance and
  parallel worker time also matter for deployment. For example, the
  [HAN report-writing trial, 2026-04-09](https://github.com/yulinl2/HAN-v0/blob/c36185728cb386c6c15732cc0c1daf25782f5476/docs/meta_han_demo_story.md#L71-L79)
  recorded two “Timed out” attempts and a successful 14-agent pipeline.
  It measured one completion time. We cannot compute a ratio between
  completion times. About 150 tool calls versus 45 and 42
  also make elapsed time and total work different comparisons.

## When would a useful structure count as learned?

[HAN's original design, 2025-11-26](https://github.com/yulinl2/HAN-v0/blob/cd52e9e8d52a2424f540793fd1d72fb15d30dcc1/README.md#L48-L90)
proposed “Progressive aesthetic improvement” in program synthesis. A direct
test is whether a new maintainer can correctly change generated code with
less inspection, fewer failed edits or fewer test queries. Start from
solutions passing the same visible tests. Hide the next requirement during
generation, then give it to independent maintainers with equal access to
tools. Check their changes on unseen cases. Record incomplete attempts and
resources spent. Repeat across changes to see whether any savings repay the
cost of creating and revising the code. Human preferences need their own
measurement.

Two distinctions already matter in this repository.

- The [v1 design, snapshot 2026-02-26](https://github.com/yulinl2/HAN-v0/blob/5aed523ced5688eddc30ddab94f41abab0702170/docs/theory.md#L23-L31)
  includes “redundancy_weight × redundancy”. Its [episode implementation,
  snapshot 2026-02-26](https://github.com/yulinl2/HAN-v0/blob/5aed523ced5688eddc30ddab94f41abab0702170/han/core/episode.py#L142-L160)
  passes “redundancy=0.0”. Compare the feedback actually received with
  the intended signal before attributing a learned preference to it.
- The [benchmark trainer, snapshot 2026-04-15](https://github.com/yulinl2/HAN-v0/blob/c36185728cb386c6c15732cc0c1daf25782f5476/src/training/train.py#L174-L214)
  uses “Hungarian-matched local prediction loss” and a load-balancing term
  in Learned-HTN. Boundary discovery and supervision of local outputs can
  coexist. To isolate discovery from task consequences, vary these signals
  separately under matched resources. A fixed architecture also constrains
  which solutions can emerge.

Does the same preference survive a change in memory or communication cost?
Compare independent starts, an unchanged policy and equally many random
attempts. Withhold readability, reuse and hierarchy ratings from the
learning signal when testing whether they arise spontaneously. An equally
effective solution with different structure is evidence against necessity.


## 2026-12-25 independent observation-channel and archive audit

[Exact source and all 24 group replays](evidence/2026-12-25-actor-channel/audit.md). The latest April benchmark artifact combines the original run and a separate tree-formula rerun under a changed observation channel; the retained history and top-level scalar can refer to different runs. The conditional hidden-matching Bayes baseline is 349/525; 97 of 297 positive sparse cases retain two visible certificates under flat truncation, versus all 297 under oracle segment input. These are source-derived deterministic controls and retrospective recorded results, not new training or matched-channel architectural superiority. See the explicit limitations and prospective matched-information design.
