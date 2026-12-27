"""Plot accuracy vs training set size (sample efficiency) across models.

Motivation
----------
Sample efficiency measures how quickly each model converges as a
function of training data.  The hierarchical inductive bias should
provide a stronger learning signal per example on positive-case tasks:
each segment independently provides supervision for the local agent,
effectively multiplying the training signal by the number of segments.

The plot uses a log-scale x-axis (training set size) and linear y-axis
(test accuracy), so a model with better sample efficiency appears as a
line that rises earlier and steeper.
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


def plot_sample_efficiency(
    results: dict[str, dict[str, float]],
    output_path: str = "results/plots/sample_efficiency.png",
    title: str = "Sample Efficiency",
):
    """Plot accuracy as a function of training set size.

    Args:
        results: {model_name: {train_size_str: accuracy}}
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))

    for (model_name, data), color in zip(results.items(), colors):
        sizes = sorted(int(k) for k in data.keys())
        accs = [data[str(s)] for s in sizes]
        ax.plot(sizes, accs, marker="^", label=model_name, color=color, linewidth=2)

    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("Test Accuracy")
    ax.set_title(title)
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--output", type=str, default="results/plots/sample_efficiency.png")
    parser.add_argument("--title", type=str, default="Sample Efficiency")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    all_results = {}
    for model_dir in results_dir.iterdir():
        if not model_dir.is_dir():
            continue
        eff_file = model_dir / "sample_efficiency.json"
        if eff_file.exists():
            with open(eff_file) as f:
                all_results[model_dir.name] = json.load(f)

    if all_results:
        plot_sample_efficiency(all_results, args.output, "Historical proxy: "+args.title)
    else:
        print("No sample efficiency results found.")


if __name__ == "__main__":
    main()
