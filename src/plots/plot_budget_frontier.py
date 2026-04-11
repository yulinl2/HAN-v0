"""Plot accuracy vs parameter budget with Pareto frontiers.

Motivation
----------
The budget frontier is the central reporting object for the benchmark.
Rather than a single accuracy number, it shows the trade-off between
model capacity (parameter count) and performance — answering the question
"at the same computational budget, does hierarchy achieve better accuracy?"

For positive-case tasks (where local summaries provably suffice),
hierarchical models should Pareto-dominate flat models: they achieve equal
or higher accuracy with fewer parameters, because the hierarchical
bottleneck concentrates capacity on the relevant local-to-global pathway.

For negative-control tasks (where local summaries are insufficient),
hierarchical models should show *no* Pareto advantage, because the
bottleneck discards the globally entangled information needed for
the target.

Two plot variants are provided:

``plot_budget_frontier``
    Single-panel scatter plot of all (param_count, accuracy) points with
    per-model-type Pareto frontier overlays.  Quick diagnostic view.

``plot_budget_frontier_by_task_type``
    Two-panel plot separating positive-case and negative-control tasks.
    This is the publication-ready view that directly visualises the
    benchmark's core hypothesis: Pareto dominance should appear only
    in the positive panel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _pareto_frontier(
    params: list[int | float],
    accs: list[float],
) -> tuple[list[int | float], list[float]]:
    """Compute the Pareto frontier (lower params, higher accuracy is better).

    Returns sorted (params, accs) for the non-dominated points.
    A point is Pareto-optimal if no other point has both fewer (or equal)
    parameters *and* higher accuracy.
    """
    if not params:
        return [], []

    # Sort by param count ascending
    paired = sorted(zip(params, accs), key=lambda x: x[0])
    frontier_params = []
    frontier_accs = []
    best_acc = -1.0

    for p, a in paired:
        if a > best_acc:
            frontier_params.append(p)
            frontier_accs.append(a)
            best_acc = a

    return frontier_params, frontier_accs


def plot_budget_frontier(
    results: dict[str, dict[str, dict]],
    output_path: str = "results/plots/budget_frontier.png",
    title: str = "Accuracy vs Parameter Budget",
):
    """Plot accuracy vs parameter count for all models, with Pareto frontiers.

    Args:
        results: Nested dict with structure::

            {task_name: {"task_type": str,
                         "models": {model_name: {"param_count": int,
                                                 "best_test_acc": float}}}}

        output_path: Path to save the PNG figure.
        title: Plot title.
    """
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
    ax.set_ylabel("Best Test Accuracy")
    ax.set_title(title)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(True, alpha=0.3)

    # Chance baseline
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, alpha=0.5,
               label="_chance")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_budget_frontier_by_task_type(
    results: dict[str, dict[str, dict]],
    output_path: str = "results/plots/budget_frontier_by_type.png",
    title: str = "Budget Frontier: Positive vs Negative Control",
):
    """Two-panel budget frontier separating positive and negative-control tasks.

    This is the publication-ready plot that directly tests the benchmark
    hypothesis: hierarchical Pareto dominance should appear only on
    positive-case tasks (left panel) and vanish on negative controls
    (right panel).

    Args:
        results: Same format as :func:`plot_budget_frontier`.
        output_path: Path to save the PNG figure.
        title: Overall figure title.
    """
    # Split tasks by type
    positive_results: dict[str, dict] = {}
    negative_results: dict[str, dict] = {}
    for task_name, task_data in results.items():
        if task_name.startswith("_"):
            continue
        task_type = task_data.get("task_type", "positive")
        if task_type == "negative":
            negative_results[task_name] = task_data
        else:
            positive_results[task_name] = task_data

    fig, (ax_pos, ax_neg) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    # Collect all model names for consistent coloring
    all_models: set[str] = set()
    for task_data in results.values():
        if isinstance(task_data, dict) and "models" in task_data:
            all_models.update(task_data["models"].keys())
    model_list = sorted(all_models)
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(model_list), 1)))
    color_map = dict(zip(model_list, colors))

    for ax, subset, panel_title in [
        (ax_pos, positive_results, "Positive Cases (local summaries suffice)"),
        (ax_neg, negative_results, "Negative Controls (global entanglement)"),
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
        ax.set_title(panel_title)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)

    ax_pos.set_ylabel("Best Test Accuracy")
    # Single legend on the right panel
    ax_neg.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    fig.suptitle(title, fontsize=14)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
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

    plot_budget_frontier(results, args.output, args.title)
    plot_budget_frontier_by_task_type(results, args.output_by_type)


if __name__ == "__main__":
    main()
