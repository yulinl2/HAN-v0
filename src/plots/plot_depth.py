"""Plot accuracy vs structural depth/complexity across models.

Motivation
----------
Structural depth is the primary axis along which hierarchical models
should outperform flat models on positive-case tasks.  As the
compositional depth increases (deeper XOR trees, more carry-propagation
steps, deeper circuit trees), a flat model must perform more sequential
reasoning steps within its fixed-depth transformer, while a hierarchical
model decomposes the problem into local + aggregation sub-problems whose
depth remains constant.

This module produces two types of plots:

``plot_accuracy_vs_depth``
    Line plot of accuracy vs. depth/complexity bins.  Each model gets a
    separate line.  The expected pattern on positive-case tasks is that
    HAN lines stay flat while flat-model lines decline.

``plot_comparison_grid``
    Side-by-side bar charts comparing all models across all task families.
    One subplot per task family, with grouped bars for each data split.
    This provides the high-level "dashboard" view of the benchmark.
"""

from __future__ import annotations

from ..research_scope import require_historical_cli
if __name__ == "__main__":
    require_historical_cli()

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_accuracy_vs_depth(
    results: dict[str, dict],
    output_path: str = "results/plots/accuracy_vs_depth.png",
    title: str = "Accuracy vs Structural Depth",
):
    """Plot accuracy bucketed by depth/complexity.

    Expects results to have a 'structure_extrapolation' key with depth bins.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))

    for (model_name, model_results), color in zip(results.items(), colors):
        for split_name, split_metrics in model_results.items():
            if "structure_extrapolation" not in split_metrics:
                continue
            se = split_metrics["structure_extrapolation"]
            bins = sorted(se.keys())
            midpoints = []
            accs = []
            for b in bins:
                parts = b.split("-")
                if len(parts) == 2:
                    mid = (float(parts[0]) + float(parts[1])) / 2
                else:
                    mid = float(parts[0])
                midpoints.append(mid)
                accs.append(se[b])

            label = f"{model_name} ({split_name})"
            ax.plot(midpoints, accs, marker="D", label=label, color=color)

    ax.set_xlabel("Structural Depth / Complexity")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_comparison_grid(
    results: dict[str, dict[str, dict]],
    output_path: str = "results/plots/comparison_grid.png",
    title: str = "Model Comparison Across Task Families",
):
    """Plot a grid comparing models across task families and split types."""
    task_families = sorted(set(
        tf for model_results in results.values()
        for tf in model_results.keys()
    ))
    model_names = sorted(results.keys())

    if not task_families or not model_names:
        print("No data for comparison grid.")
        return

    fig, axes = plt.subplots(1, len(task_families), figsize=(5 * len(task_families), 5), sharey=True)
    if len(task_families) == 1:
        axes = [axes]

    colors = plt.cm.Set2(np.linspace(0, 1, len(model_names)))

    for ax, task_family in zip(axes, task_families):
        for model_name, color in zip(model_names, colors):
            if task_family not in results.get(model_name, {}):
                continue
            task_results = results[model_name][task_family]
            splits = sorted(task_results.keys())
            accs = [task_results[s].get("accuracy", 0) for s in splits]

            x = np.arange(len(splits))
            width = 0.8 / len(model_names)
            offset = model_names.index(model_name) * width
            ax.bar(x + offset, accs, width, label=model_name, color=color)

        ax.set_title(task_family.replace("_", " ").title())
        ax.set_xticks(np.arange(len(splits)) + 0.4)
        ax.set_xticklabels(splits, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, axis="y")

    axes[0].set_ylabel("Accuracy")
    axes[-1].legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    fig.suptitle(title, fontsize=14)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--output", type=str, default="results/plots/accuracy_vs_depth.png")
    parser.add_argument("--title", type=str, default="Accuracy vs Structural Depth")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    all_results = {}
    for model_dir in results_dir.iterdir():
        if not model_dir.is_dir():
            continue
        eval_file = model_dir / "eval_results.json"
        if eval_file.exists():
            with open(eval_file) as f:
                all_results[model_dir.name] = json.load(f)

    if all_results:
        plot_accuracy_vs_depth(all_results, args.output, "Historical proxy: "+args.title)


if __name__ == "__main__":
    main()
