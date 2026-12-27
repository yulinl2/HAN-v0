"""Plot accuracy vs distractor/noise ratio across models.

Motivation
----------
Noise robustness measures whether models can separate signal from noise.
As the distractor ratio increases (more irrelevant tokens per block,
more fake certificates per document, higher carry density), a model must
more precisely identify and attend to the relevant information.

Hierarchical models that learn to filter distractors at the local agent
level should show flatter degradation curves than flat models, which must
filter distractors at the global attention level over the full sequence.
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


def plot_accuracy_vs_noise(
    results: dict[str, dict],
    output_path: str = "results/plots/accuracy_vs_noise.png",
    title: str = "Accuracy vs Distractor Ratio",
):
    """Plot accuracy vs noise level for multiple models."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))

    for (model_name, model_results), color in zip(results.items(), colors):
        for split_name, split_metrics in model_results.items():
            if "noise_robustness" not in split_metrics:
                continue
            nr = split_metrics["noise_robustness"]
            bins = sorted(nr.keys())
            midpoints = []
            accs = []
            for b in bins:
                parts = b.replace("noise_", "").split("-")
                if len(parts) == 2:
                    mid = (float(parts[0]) + float(parts[1])) / 2
                else:
                    mid = float(parts[0])
                midpoints.append(mid)
                accs.append(nr[b])

            label = f"{model_name} ({split_name})"
            ax.plot(midpoints, accs, marker="s", label=label, color=color)

    ax.set_xlabel("Noise / Distractor Ratio")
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--output", type=str, default="results/plots/accuracy_vs_noise.png")
    parser.add_argument("--title", type=str, default="Accuracy vs Distractor Ratio")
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
        plot_accuracy_vs_noise(all_results, args.output, "Historical proxy: "+args.title)
    else:
        print("No evaluation results found.")


if __name__ == "__main__":
    main()
