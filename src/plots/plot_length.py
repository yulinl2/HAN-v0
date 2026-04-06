"""Plot accuracy vs input length across models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_accuracy_vs_length(
    results: dict[str, dict],
    output_path: str = "results/plots/accuracy_vs_length.png",
    title: str = "Accuracy vs Input Length",
):
    """Plot accuracy vs length for multiple models.

    Args:
        results: {model_name: {split_name: {length_extrapolation: {bin: acc}}}}
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))

    for (model_name, model_results), color in zip(results.items(), colors):
        # Collect length-bucketed accuracies across splits
        for split_name, split_metrics in model_results.items():
            if "length_extrapolation" not in split_metrics:
                continue
            le = split_metrics["length_extrapolation"]
            bins = sorted(le.keys())
            midpoints = []
            accs = []
            for b in bins:
                parts = b.split("-")
                if len(parts) == 2:
                    mid = (int(parts[0]) + int(parts[1])) / 2
                else:
                    mid = float(parts[0])
                midpoints.append(mid)
                accs.append(le[b])

            label = f"{model_name} ({split_name})"
            ax.plot(midpoints, accs, marker="o", label=label, color=color)

    ax.set_xlabel("Input Length (tokens)")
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
    parser.add_argument("--output", type=str, default="results/plots/accuracy_vs_length.png")
    parser.add_argument("--title", type=str, default="Accuracy vs Input Length")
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
        plot_accuracy_vs_length(all_results, args.output, args.title)
    else:
        print("No evaluation results found.")


if __name__ == "__main__":
    main()
