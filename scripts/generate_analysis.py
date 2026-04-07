#!/usr/bin/env python3
"""Generate all analysis figures from experiment_results.json.

Produces:
  reports/plots/fig1_accuracy_overview.png   — Best test accuracy bar chart
  reports/plots/fig2_training_curves.png     — Loss curves (6 tasks × 4 models)
  reports/plots/fig3_test_accuracy_curves.png — Test acc over epochs
  reports/plots/fig4_overfitting_diagnostic.png — Train-test loss gap
  reports/plots/fig5_convergence_speed.png   — Epochs to 90%+ train acc
  reports/plots/fig6_loss_landscape.png      — Final train vs test loss scatter
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Styling
plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# Canonical ordering and display names
TASK_ORDER = [
    "tree_parity", "segmented_addition", "tree_formula",
    "sparse_certificate", "crossblock_match", "global_hash",
]
TASK_DISPLAY = {
    "tree_parity": "Tree Parity",
    "segmented_addition": "Seg. Addition",
    "tree_formula": "Tree Formula",
    "sparse_certificate": "Sparse Cert.",
    "crossblock_match": "Cross-Block\n(neg. ctrl)",
    "global_hash": "Global Hash\n(neg. ctrl)",
}
TASK_TYPE = {
    "tree_parity": "positive",
    "segmented_addition": "positive",
    "tree_formula": "positive",
    "sparse_certificate": "positive",
    "crossblock_match": "negative",
    "global_hash": "negative",
}

# Model key mapping (JSON has old han_oracle/han_learned keys)
MODEL_KEY_MAP = {
    "flat_transformer": "flat_transformer",
    "flat_intermediate": "flat_intermediate",
    "han_oracle": "han_oracle",
    "han_learned": "han_learned",
}
MODEL_ORDER = ["flat_transformer", "flat_intermediate", "han_oracle", "han_learned"]
MODEL_DISPLAY = {
    "flat_transformer": "Flat",
    "flat_intermediate": "Flat+Aux",
    "han_oracle": "Oracle-HTN",
    "han_learned": "Learned-HTN",
}
MODEL_COLORS = {
    "flat_transformer": "#4C72B0",
    "flat_intermediate": "#55A868",
    "han_oracle": "#C44E52",
    "han_learned": "#8172B2",
}
MODEL_MARKERS = {
    "flat_transformer": "o",
    "flat_intermediate": "s",
    "han_oracle": "^",
    "han_learned": "D",
}


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def binomial_ci_95(n: int, p: float = 0.5) -> float:
    """Approximate 95% CI half-width for binomial proportion."""
    return 1.96 * np.sqrt(p * (1 - p) / n)


# ─── Figure 1: Best Test Accuracy Overview ────────────────────────────
def fig1_accuracy_overview(results: dict, outdir: Path):
    fig, ax = plt.subplots(figsize=(12, 5))

    n_tasks = len(TASK_ORDER)
    n_models = len(MODEL_ORDER)
    bar_width = 0.18
    x = np.arange(n_tasks)

    # 95% CI band for chance (n=50, p=0.5)
    ci = binomial_ci_95(50)

    for i, model in enumerate(MODEL_ORDER):
        accs = []
        for task in TASK_ORDER:
            task_data = results.get(task, {})
            model_data = task_data.get("models", {}).get(model, {})
            accs.append(model_data.get("best_test_acc", 0))

        bars = ax.bar(
            x + i * bar_width, accs, bar_width,
            label=MODEL_DISPLAY[model],
            color=MODEL_COLORS[model],
            edgecolor="white", linewidth=0.5,
        )
        # Value labels on bars
        for bar, acc in zip(bars, accs):
            if acc > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{acc:.2f}", ha="center", va="bottom", fontsize=7,
                )

    # Chance line + CI band
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Chance (0.50)")
    ax.axhspan(0.5 - ci, 0.5 + ci, alpha=0.08, color="gray", label=f"95% CI (n=50)")

    # Separator between positive and negative tasks
    ax.axvline(3.5 + bar_width * 1.5, color="black", linestyle=":", linewidth=1, alpha=0.4)
    ax.text(1.5, 1.03, "POSITIVE (decomposable)", ha="center", fontsize=9,
            fontstyle="italic", color="#333")
    ax.text(4.5, 1.03, "NEGATIVE\n(non-decomposable)", ha="center", fontsize=8,
            fontstyle="italic", color="#333")

    ax.set_xticks(x + bar_width * (n_models - 1) / 2)
    ax.set_xticklabels([TASK_DISPLAY[t] for t in TASK_ORDER])
    ax.set_ylabel("Best Test Accuracy")
    ax.set_ylim(0, 1.12)
    ax.set_title("Figure 1: Best Test Accuracy by Task and Model (n_train=100, n_test=50, 10 epochs)")
    ax.legend(loc="upper right", ncol=3, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(outdir / "fig1_accuracy_overview.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved fig1_accuracy_overview.png")


# ─── Figure 2: Training Loss Curves ──────────────────────────────────
def fig2_training_curves(results: dict, outdir: Path):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=False)
    axes = axes.flatten()

    for idx, task in enumerate(TASK_ORDER):
        ax = axes[idx]
        task_data = results.get(task, {})

        for model in MODEL_ORDER:
            model_data = task_data.get("models", {}).get(model, {})
            history = model_data.get("history", [])
            if not history:
                continue
            epochs = [h["epoch"] for h in history]
            train_loss = [h["train_loss"] for h in history]
            test_loss = [h["test_loss"] for h in history]

            ax.plot(epochs, train_loss, color=MODEL_COLORS[model],
                    linestyle="-", linewidth=1.5, alpha=0.9,
                    label=f"{MODEL_DISPLAY[model]} (train)")
            ax.plot(epochs, test_loss, color=MODEL_COLORS[model],
                    linestyle="--", linewidth=1.2, alpha=0.6,
                    label=f"{MODEL_DISPLAY[model]} (test)")

        # Reference line: -ln(0.5) = 0.693 (chance-level CE)
        ax.axhline(0.6931, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)

        task_label = TASK_DISPLAY[task].replace("\n", " ")
        task_type = "+" if TASK_TYPE[task] == "positive" else "−"
        ax.set_title(f"{task_label} [{task_type}]")
        ax.set_xlabel("Epoch")
        if idx % 3 == 0:
            ax.set_ylabel("Loss")

    # Single legend for all subplots
    handles, labels = axes[0].get_legend_handles_labels()
    # De-duplicate
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(),
               loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Figure 2: Training & Test Loss Curves (solid=train, dashed=test, dotted=chance CE)",
                 fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(outdir / "fig2_training_curves.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved fig2_training_curves.png")


# ─── Figure 3: Test Accuracy Over Epochs ─────────────────────────────
def fig3_test_accuracy_curves(results: dict, outdir: Path):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    ci = binomial_ci_95(50)

    for idx, task in enumerate(TASK_ORDER):
        ax = axes[idx]
        task_data = results.get(task, {})

        for model in MODEL_ORDER:
            model_data = task_data.get("models", {}).get(model, {})
            history = model_data.get("history", [])
            if not history:
                continue
            epochs = [h["epoch"] for h in history]
            test_acc = [h["test_acc"] for h in history]

            ax.plot(epochs, test_acc, color=MODEL_COLORS[model],
                    marker=MODEL_MARKERS[model], markersize=4,
                    linewidth=1.5, label=MODEL_DISPLAY[model])

        # Chance band
        ax.axhspan(0.5 - ci, 0.5 + ci, alpha=0.08, color="gray")
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

        task_label = TASK_DISPLAY[task].replace("\n", " ")
        task_type = "+" if TASK_TYPE[task] == "positive" else "−"
        ax.set_title(f"{task_label} [{task_type}]")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0.25, 1.05)
        if idx % 3 == 0:
            ax.set_ylabel("Test Accuracy")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Figure 3: Test Accuracy Over Epochs (shaded band = 95% CI at chance, n=50)",
                 fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(outdir / "fig3_test_accuracy_curves.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved fig3_test_accuracy_curves.png")


# ─── Figure 4: Overfitting Diagnostic ────────────────────────────────
def fig4_overfitting_diagnostic(results: dict, outdir: Path):
    """Plot (final_train_loss - final_test_loss) per model per task.
    Negative = test loss > train loss = generalisation gap (underfitting or overfitting).
    Positive = train loss > test loss (possible with auxiliary losses).
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    n_tasks = len(TASK_ORDER)
    n_models = len(MODEL_ORDER)
    bar_width = 0.18
    x = np.arange(n_tasks)

    for i, model in enumerate(MODEL_ORDER):
        gaps = []
        for task in TASK_ORDER:
            task_data = results.get(task, {})
            model_data = task_data.get("models", {}).get(model, {})
            history = model_data.get("history", [])
            if history:
                final = history[-1]
                gap = final["test_loss"] - final["train_loss"]
            else:
                gap = 0
            gaps.append(gap)

        ax.bar(
            x + i * bar_width, gaps, bar_width,
            label=MODEL_DISPLAY[model],
            color=MODEL_COLORS[model],
            edgecolor="white", linewidth=0.5,
        )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x + bar_width * (n_models - 1) / 2)
    ax.set_xticklabels([TASK_DISPLAY[t] for t in TASK_ORDER])
    ax.set_ylabel("Generalisation Gap (test_loss − train_loss)")
    ax.set_title("Figure 4: Generalisation Gap — Positive = test worse than train (overfitting signal)")

    ax.legend(loc="upper right", ncol=2, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(outdir / "fig4_overfitting_diagnostic.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved fig4_overfitting_diagnostic.png")


# ─── Figure 5: Convergence Speed on Segmented Addition ───────────────
def fig5_convergence_speed(results: dict, outdir: Path):
    """Segmented addition is the only task where all models succeed.
    Compare loss convergence speed — the interesting signal here.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    task_data = results.get("segmented_addition", {})

    for model in MODEL_ORDER:
        model_data = task_data.get("models", {}).get(model, {})
        history = model_data.get("history", [])
        if not history:
            continue
        epochs = [h["epoch"] for h in history]
        train_loss = [h["train_loss"] for h in history]
        test_loss = [h["test_loss"] for h in history]

        ax1.plot(epochs, train_loss, color=MODEL_COLORS[model],
                 marker=MODEL_MARKERS[model], markersize=5,
                 linewidth=2, label=MODEL_DISPLAY[model])
        ax2.plot(epochs, test_loss, color=MODEL_COLORS[model],
                 marker=MODEL_MARKERS[model], markersize=5,
                 linewidth=2, label=MODEL_DISPLAY[model])

    ax1.set_title("Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_yscale("log")
    ax1.legend()

    ax2.set_title("Test Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_yscale("log")
    ax2.legend()

    fig.suptitle("Figure 5: Segmented Addition — Convergence Speed (log scale)\n"
                 "All models reach 100% accuracy; loss reveals learning dynamics",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / "fig5_convergence_speed.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved fig5_convergence_speed.png")


# ─── Figure 6: Parameter Count vs Best Test Accuracy ─────────────────
def fig6_params_vs_accuracy(results: dict, outdir: Path):
    """Scatter plot: each dot = one (task, model) pair."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for model in MODEL_ORDER:
        params_list = []
        acc_list = []
        task_labels = []
        for task in TASK_ORDER:
            task_data = results.get(task, {})
            model_data = task_data.get("models", {}).get(model, {})
            if "param_count" in model_data and "best_test_acc" in model_data:
                params_list.append(model_data["param_count"])
                acc_list.append(model_data["best_test_acc"])
                task_labels.append(task)

        ax.scatter(
            params_list, acc_list,
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            s=80, label=MODEL_DISPLAY[model],
            edgecolors="white", linewidth=0.5,
            zorder=3,
        )

    # Chance line
    ci = binomial_ci_95(50)
    ax.axhspan(0.5 - ci, 0.5 + ci, alpha=0.08, color="gray")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

    ax.set_xlabel("Parameter Count")
    ax.set_ylabel("Best Test Accuracy")
    ax.set_title("Figure 6: Parameter Count vs Best Test Accuracy\n"
                 "(each point = one task×model pair)")
    ax.set_xscale("log")
    ax.legend()
    ax.set_ylim(0.35, 1.1)

    fig.tight_layout()
    fig.savefig(outdir / "fig6_params_vs_accuracy.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved fig6_params_vs_accuracy.png")


# ─── Summary Statistics ──────────────────────────────────────────────
def print_statistics(results: dict):
    """Print key statistics for the report."""
    print("\n" + "=" * 70)
    print("STATISTICAL SUMMARY")
    print("=" * 70)

    ci = binomial_ci_95(50)
    print(f"\n95% CI half-width at chance (n=50): ±{ci:.3f}")
    print(f"Chance band: [{0.5-ci:.3f}, {0.5+ci:.3f}]")
    print(f"Any best_test_acc within this band is indistinguishable from chance.\n")

    # Per-task summary
    for task in TASK_ORDER:
        task_data = results.get(task, {})
        print(f"\n--- {task} ({TASK_TYPE[task]}) ---")
        for model in MODEL_ORDER:
            md = task_data.get("models", {}).get(model, {})
            if not md or "history" not in md:
                continue
            h = md["history"]
            best_test = md.get("best_test_acc", 0)
            final_train = h[-1]["train_acc"]
            final_test = h[-1]["test_acc"]
            final_train_loss = h[-1]["train_loss"]
            final_test_loss = h[-1]["test_loss"]
            gap = final_test_loss - final_train_loss
            params = md.get("param_count", 0)

            above_chance = "***" if best_test > 0.5 + ci else ("*" if best_test > 0.5 else "")
            print(f"  {MODEL_DISPLAY[model]:15s}  params={params:>7,}  "
                  f"best_test={best_test:.2f}{above_chance:3s}  "
                  f"final_train={final_train:.2f}  final_test={final_test:.2f}  "
                  f"gen_gap={gap:+.4f}")

    # Summary table: how many tasks does each model beat chance on?
    print("\n\nTasks where best_test_acc > chance + 95% CI:")
    for model in MODEL_ORDER:
        count = 0
        tasks_above = []
        for task in TASK_ORDER:
            md = results.get(task, {}).get("models", {}).get(model, {})
            if md.get("best_test_acc", 0) > 0.5 + ci:
                count += 1
                tasks_above.append(task)
        print(f"  {MODEL_DISPLAY[model]:15s}: {count}/6  {tasks_above}")


def main():
    results_path = Path("reports/experiment_results.json")
    if not results_path.exists():
        print(f"ERROR: {results_path} not found")
        sys.exit(1)

    results = load_results(results_path)

    # Remove metadata key
    results = {k: v for k, v in results.items() if not k.startswith("_")}

    outdir = Path("reports/plots")
    outdir.mkdir(parents=True, exist_ok=True)

    print("Generating analysis figures...")
    fig1_accuracy_overview(results, outdir)
    fig2_training_curves(results, outdir)
    fig3_test_accuracy_curves(results, outdir)
    fig4_overfitting_diagnostic(results, outdir)
    fig5_convergence_speed(results, outdir)
    fig6_params_vs_accuracy(results, outdir)
    print_statistics(results)
    print(f"\nAll figures saved to {outdir}/")


if __name__ == "__main__":
    main()
