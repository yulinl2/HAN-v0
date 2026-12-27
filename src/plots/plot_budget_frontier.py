"""Plot accuracy vs parameter budget with Pareto frontiers.

Motivation
----------
The budget frontier is the central reporting object for the benchmark.
Rather than a single accuracy number, it shows the trade-off between
model capacity (parameter count) and reported performance. Parameter count is
not the same as compute, latency or training cost. The runner reports the maximum test accuracy observed across epochs for each
seed; current results report the mean across completed seeds. Neither is an
independent held-out estimate.

For design-positive tasks (selected as candidates for supplied summaries),
the benchmark hypothesizes a hierarchical advantage at matched parameter
budgets, because the hierarchical bottleneck concentrates capacity on the
relevant local-to-global pathway.

For design-negative tasks (historical design hypothesis, not impossibility),
hierarchical models should show *no* Pareto advantage, because the
bottleneck discards the globally entangled information needed for
the target.

Two plot variants are provided:

``plot_budget_frontier``
    Single-panel scatter plot of all (param_count, accuracy) points with
    per-model-type Pareto frontier overlays.  Quick diagnostic view.

``plot_budget_frontier_by_task_type``
    Two-panel plot separating positive-case and negative-control tasks.
    This view separates the benchmark's two task categories. Pooled
    per-model envelopes are descriptive, not matched-task comparisons or
    evidence that hierarchy improves real agents.
"""

from __future__ import annotations

from ..research_scope import require_historical_cli
if __name__ == "__main__":
    require_historical_cli()

import argparse
import json
import math
import numbers
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _pareto_frontier(
    params: list[int | float],
    accs: list[float],
) -> tuple[list[int | float], list[float]]:
    """Compute the Pareto frontier (lower params, higher accuracy is better).

    Returns sorted (params, accs) for the non-dominated points.
    A point is dominated by another with no more parameters and no lower
    accuracy, with at least one strict improvement. Identical coordinates
    appear once. Sorting equal budgets by decreasing accuracy removes
    dominated ties regardless of input order.
    """
    if len(params) != len(accs):
        raise ValueError("parameter and accuracy arrays must have equal length")
    for p, a in zip(params, accs):
        if isinstance(p, bool) or not isinstance(p, numbers.Real) or not math.isfinite(p) or p <= 0:
            raise ValueError("parameter counts must be finite and positive")
        if isinstance(a, bool) or not isinstance(a, numbers.Real) or not math.isfinite(a) or not 0 <= a <= 1:
            raise ValueError("accuracies must be finite and in [0, 1]")
    if not params:
        return [], []

    paired = sorted(zip(params, accs), key=lambda x: (x[0], -x[1]))
    frontier_params = []
    frontier_accs = []
    best_acc = float("-inf")

    for p, a in paired:
        if a > best_acc:
            frontier_params.append(p)
            frontier_accs.append(a)
            best_acc = a

    return frontier_params, frontier_accs


def _split_task_types(results):
    """Separate runner task records; never relabel unknown tasks as positive."""
    positive, negative = {}, {}
    for task_name, task_data in results.items():
        if task_name.startswith("_"):
            continue
        task_type = task_data.get("task_type")
        if task_type == "positive":
            positive[task_name] = task_data
        elif task_type in ("negative_control", "negative"):
            # "negative" is accepted for legacy callers; the runner emits
            # the canonical "negative_control".
            negative[task_name] = task_data
        else:
            raise ValueError(f"{task_name}: unknown or missing task_type {task_type!r}")
    return positive, negative


def _seed_ids(value, name):
    if (not isinstance(value, list) or not value or
            any(type(seed) is not int for seed in value) or len(set(value)) != len(value)):
        raise ValueError(f"{name}: seed IDs must be a nonempty list of unique integers")
    return set(value)


def _prepare_results(results):
    """Validate all rows before drawing; normalize current and legacy runner metrics."""
    if not isinstance(results, dict) or not all(isinstance(k, str) for k in results):
        raise ValueError("results must be a task-name mapping")
    metadata = results.get("_metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("_metadata must be a mapping")
    expected = metadata.get("n_seeds")
    if expected is not None and (type(expected) is not int or expected <= 0):
        raise ValueError("metadata n_seeds must be a positive integer")
    requested_ids = None
    if metadata.get("seeds") is not None:
        requested_ids = _seed_ids(metadata["seeds"], "metadata seeds")
        if expected is not None and len(requested_ids) != expected:
            raise ValueError("metadata seed IDs disagree with declared n_seeds")
        expected = len(requested_ids)
    for name, task in results.items():
        if not name.startswith("_") and not isinstance(task, dict):
            raise ValueError(f"{name}: task must be a mapping")
    positive, negative = _split_task_types(results)
    normalized, summaries = {}, {}
    for label, group in (("positive", positive), ("negative_control", negative)):
        good = failed = incomplete = actual_seeds = expected_seeds = unknown_expected = 0
        for name, task in group.items():
            models = task.get("models")
            if not isinstance(models, dict):
                raise ValueError(f"{name}: models must be a mapping")
            normalized[name] = {"task_type": label, "models": {}}
            for model, row in models.items():
                key = f"{name}/{model}"
                if not isinstance(model, str) or not isinstance(row, dict):
                    raise ValueError(f"{key}: model result must be a mapping")
                if "error" in row:
                    metric_keys = {"param_count", "n_seeds", "best_epoch", "history", "cost_vector", "seeds", "completed_seeds"}
                    if (not isinstance(row["error"], str) or
                            any(k in metric_keys or k.startswith(("best_test_acc", "final_")) for k in row)):
                        raise ValueError(f"{key}: contradictory or malformed error record")
                    failed += 1
                    reason = row["error"].strip() or "unspecified worker error"
                    print(f"OMITTED failed model: {key}: {reason}", file=sys.stderr)
                    if expected is not None:
                        expected_seeds += expected
                    else:
                        unknown_expected += 1
                    continue
                p = row.get("param_count")
                if type(p) is not int or p <= 0:
                    raise ValueError(f"{key}: param_count must be a positive integer")
                if "best_test_acc_mean" in row:
                    a = row["best_test_acc_mean"]
                    n = row.get("n_seeds")
                    values = row.get("best_test_accs")
                    if type(n) is not int or n <= 0 or not isinstance(values, list) or len(values) != n:
                        raise ValueError(f"{key}: malformed aggregate seed count")
                    _pareto_frontier([p] * n, values)
                    _pareto_frontier([p], [a])
                    if abs(a - sum(values) / n) > 0.000101:
                        raise ValueError(f"{key}: mean disagrees with completed seeds")
                    row_expected = expected
                    if "best_test_acc" in row:
                        _pareto_frontier([p], [row["best_test_acc"]])
                    if "seed" in row and (type(row["seed"]) is not int or
                            (requested_ids is not None and row["seed"] not in requested_ids)):
                        raise ValueError(f"{key}: representative seed not in requested IDs")
                    completed_ids = None
                    for field in ("seeds", "completed_seeds"):
                        if field in row:
                            ids = _seed_ids(row[field], f"{key}/{field}")
                            if len(ids) != n or (requested_ids is not None and not ids <= requested_ids):
                                raise ValueError(f"{key}: completed seed IDs disagree with aggregate/requested seeds")
                            if completed_ids is not None and completed_ids != ids:
                                raise ValueError(f"{key}: conflicting completed seed IDs")
                            completed_ids = ids
                    if completed_ids is not None and "seed" in row and row["seed"] not in completed_ids:
                        raise ValueError(f"{key}: representative seed not in completed IDs")
                else:
                    if any(k in row for k in ("n_seeds", "best_test_accs", "best_test_acc_std", "best_test_acc_ci95", "seeds", "completed_seeds")) or expected is not None:
                        raise ValueError(f"{key}: aggregate metrics missing")
                    a, n, row_expected = row.get("best_test_acc"), 1, 1
                    _pareto_frontier([p], [a])
                if row_expected is not None and n > row_expected:
                    raise ValueError(f"{key}: completed seeds exceed requested seeds")
                if row_expected is not None and n < row_expected:
                    incomplete += 1
                    print(f"INCOMPLETE model: {key}: {n}/{row_expected} completed seeds", file=sys.stderr)
                if row_expected is None:
                    unknown_expected += 1
                    print(f"UNKNOWN requested seed count: {key}: {n} completed seeds", file=sys.stderr)
                else:
                    expected_seeds += row_expected
                good += 1
                actual_seeds += n
                normalized[name]["models"][model] = {"param_count": p, "best_test_acc": a}
        summaries[label] = (good, failed, incomplete, actual_seeds, expected_seeds, unknown_expected)
    return normalized, summaries


def _summary_text(values):
    good, failed, incomplete, actual, expected, unknown = values
    if unknown:
        seed_text = f"Seeds: {actual} completed; requested total unknown ({unknown} rows)"
    elif not good and not failed:
        seed_text = "Seeds: no model rows"
    else:
        seed_text = f"Seeds: {actual}/{expected} completed / expected (legacy: one per row)"
    return (f"Model rows: {good} plotted · {failed} failed (omitted) · {incomplete} partial\n"
            + seed_text)


_PLOT_NOTE = ("Pooled task envelopes, descriptive only; parameters are not compute. "
              "Accuracy averages max test accuracy across completed seeds (legacy: one seed); "
              "test-selected, unmatched channels; not causal or current research evidence.")



def plot_budget_frontier(
    results: dict[str, dict[str, dict]],
    output_path: str = "results/plots/budget_frontier.png",
    title: str = "Accuracy vs Parameter Budget",
):
    """Plot reported accuracy vs parameter counts, pooled across tasks.

    Args:
        results: Nested dict with structure::

            {task_name: {"task_type": str,
                         "models": {model_name: {"param_count": int,
                                                 "best_test_acc": float}}}}

        output_path: Path to save the PNG figure.
        title: Plot title.
    """
    results, summaries = _prepare_results(results)
    fig, ax = plt.subplots(figsize=(10, 6))

    # Collect points per model type
    model_points: dict[str, list[tuple[int, float]]] = {}
    for task_name, task_data in results.items():
        if task_name.startswith("_"):
            continue
        models = task_data.get("models", {})
        for model_name, model_data in models.items():
            if "param_count" not in model_data or "best_test_acc" not in model_data:
                continue
            model_points.setdefault(model_name, []).append(
                (model_data["param_count"], model_data["best_test_acc"])
            )

    colors = plt.cm.Set2(np.linspace(0, 1, max(len(model_points), 1)))

    for (model_name, points), color in zip(sorted(model_points.items()), colors):
        params = [p for p, _ in points]
        accs = [a for _, a in points]

        ax.scatter(params, accs, color=color, s=60, label=model_name,
                   edgecolors="white", linewidth=0.5, zorder=3)

        # Pareto frontier overlay
        fp, fa = _pareto_frontier(params, accs)
        if len(fp) > 1:
            ax.plot(fp, fa, color=color, linewidth=1.5, alpha=0.6,
                    linestyle="--", zorder=2)

    ax.set_xlabel("Parameter Count")
    ax.set_ylabel("Mean Max Test Accuracy (completed seeds)")
    ax.set_title(title)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    if model_points:
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(True, alpha=0.3)

    # Chance baseline
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, alpha=0.5,
               label="_chance")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.text(0.5, 0.01, _PLOT_NOTE + "\n" + _summary_text(tuple(sum(v) for v in zip(*summaries.values()))), ha="center", fontsize=8, wrap=True)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_budget_frontier_by_task_type(
    results: dict[str, dict[str, dict]],
    output_path: str = "results/plots/budget_frontier_by_type.png",
    title: str = "Budget Frontier: Positive vs Negative Control",
):
    """Two-panel budget frontier separating positive and negative-control tasks.

    The two panels show the reported benchmark results by task category.
    Cross-task envelopes can reflect task difficulty; comparisons of
    hierarchical advantage require matched tasks and budgets.

    Args:
        results: Same format as :func:`plot_budget_frontier`.
        output_path: Path to save the PNG figure.
        title: Overall figure title.
    """
    results, summaries = _prepare_results(results)
    positive_results, negative_results = _split_task_types(results)

    fig, (ax_pos, ax_neg) = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)

    # Collect all model names for consistent coloring
    all_models: set[str] = set()
    for task_name, task_data in results.items():
        if not task_name.startswith("_") and isinstance(task_data, dict) and "models" in task_data:
            all_models.update(task_data["models"].keys())
    model_list = sorted(all_models)
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(model_list), 1)))
    color_map = dict(zip(model_list, colors))

    for ax, subset, panel_title in [
        (ax_pos, positive_results, "Design-positive tasks"),
        (ax_neg, negative_results, "Design-negative tasks"),
    ]:
        model_points: dict[str, list[tuple[int, float]]] = {}
        for task_name, task_data in subset.items():
            models = task_data.get("models", {})
            for model_name, model_data in models.items():
                if "param_count" not in model_data or "best_test_acc" not in model_data:
                    continue
                model_points.setdefault(model_name, []).append(
                    (model_data["param_count"], model_data["best_test_acc"])
                )

        for model_name in model_list:
            points = model_points.get(model_name, [])
            if not points:
                continue
            params = [p for p, _ in points]
            accs = [a for _, a in points]
            color = color_map[model_name]

            ax.scatter(params, accs, color=color, s=60, label=model_name,
                       edgecolors="white", linewidth=0.5, zorder=3)

            fp, fa = _pareto_frontier(params, accs)
            if len(fp) > 1:
                ax.plot(fp, fa, color=color, linewidth=1.5, alpha=0.6,
                        linestyle="--", zorder=2)

        ax.set_xlabel("Parameter Count")
        label = "positive" if ax is ax_pos else "negative_control"
        ax.set_title(panel_title + "\n" + _summary_text(summaries[label]), fontsize=10)
        if not model_points:
            ax.text(.5, .55, "No successful results", ha="center", va="center", transform=ax.transAxes)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)

    ax_pos.set_ylabel("Mean Max Test Accuracy (completed seeds)")
    # Include models present in either panel, including positive-only models.
    legend = {}
    for ax in (ax_pos, ax_neg):
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    if legend:
        ax_neg.legend(legend.values(), legend.keys(), bbox_to_anchor=(1.05, 1), loc="upper left")
    fig.suptitle(title, fontsize=14)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.text(0.5, 0.01, _PLOT_NOTE, ha="center", fontsize=8, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot accuracy vs parameter budget with Pareto frontiers."
    )
    parser.add_argument(
        "--results-file", type=str, required=True,
        help="Path to experiment_results.json (output of run_experiments.py)",
    )
    parser.add_argument(
        "--output", type=str, default="results/plots/budget_frontier.png",
        help="Output path for the single-panel plot",
    )
    parser.add_argument(
        "--output-by-type", type=str,
        default="results/plots/budget_frontier_by_type.png",
        help="Output path for the two-panel (positive/negative) plot",
    )
    parser.add_argument("--title", type=str, default="Accuracy vs Parameter Budget")
    args = parser.parse_args()

    with open(args.results_file) as f:
        results = json.load(f)
    # Validate both views before the first PNG can be written.
    _prepare_results(results)

    plot_budget_frontier(results, args.output, "Historical proxy: "+args.title)
    plot_budget_frontier_by_task_type(results, args.output_by_type)


if __name__ == "__main__":
    main()
