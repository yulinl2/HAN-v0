#!/usr/bin/env python3
"""Generate all analysis figures and statistical summaries.

Reads multi-seed experiment results from reports/results/latest.json and
produces the full set of plots specified in the benchmark program:

  1. Fixed-budget accuracy comparison (bar chart with CI)
  2. Training curves (accuracy per task)
  3. Separation diagnostic (positive vs negative tasks)
  4. Pareto frontier (accuracy vs cost vector components)
  5. Cost breakdown (param count, FLOPs, latency, active-state)
  6. Convergence speed (epochs to threshold)
  7. Statistical significance table

Follows the methodology in docs/bench-proxy-synth/01_HAN_Benchmark_Program.md.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.research_scope import require_historical_cli, ROOT, ARCHIVE_LABEL
if __name__ == "__main__":
    require_historical_cli()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as scipy_stats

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
MODEL_ORDER = ["flat_transformer", "flat_intermediate", "htn_oracle", "htn_learned"]
MODEL_DISPLAY = {
    "flat_transformer": "Flat",
    "flat_intermediate": "Flat+Aux",
    "htn_oracle": "Oracle-HTN",
    "htn_learned": "Learned-HTN",
}
MODEL_COLORS = {
    "flat_transformer": "#4C72B0",
    "flat_intermediate": "#55A868",
    "htn_oracle": "#C44E52",
    "htn_learned": "#8172B2",
}
MODEL_MARKERS = {
    "flat_transformer": "o",
    "flat_intermediate": "s",
    "htn_oracle": "^",
    "htn_learned": "D",
}


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _get_acc(results, task, model, key="best_test_acc_mean"):
    """Get accuracy, falling back to single-seed key."""
    md = results.get(task, {}).get("models", {}).get(model, {})
    return md.get(key, md.get("best_test_acc", 0.0))


def _get_ci(results, task, model):
    md = results.get(task, {}).get("models", {}).get(model, {})
    return md.get("best_test_acc_ci95", 0.0)


def _get_cost(results, task, model, cost_key):
    md = results.get(task, {}).get("models", {}).get(model, {})
    cv = md.get("cost_vector", {})
    return cv.get(cost_key, 0)


def _available_tasks(results):
    return [t for t in TASK_ORDER if t in results and "models" in results[t]]


def _available_models(results):
    models = set()
    for task in _available_tasks(results):
        models.update(results[task].get("models", {}).keys())
    return [m for m in MODEL_ORDER if m in models]


# ─── Figure 1: Fixed-Budget Accuracy Comparison (with CI) ─────────────
def _save_archival(fig, path, **kwargs):
    fig.text(0.5, -0.035, ARCHIVE_LABEL, ha="center", fontsize=8, wrap=True)
    fig.savefig(path, **kwargs)


def fig1_accuracy_overview(results, outdir):
    tasks = _available_tasks(results)
    models = _available_models(results)
    n_tasks = len(tasks)
    n_models = len(models)
    bar_width = 0.8 / n_models
    x = np.arange(n_tasks)

    fig, ax = plt.subplots(figsize=(max(10, n_tasks * 2), 5))

    n_test = results.get("_metadata", {}).get("n_test", 500)
    chance_ci = 1.96 * np.sqrt(0.5 * 0.5 / n_test)

    for i, model in enumerate(models):
        accs = [_get_acc(results, t, model) for t in tasks]
        cis = [_get_ci(results, t, model) for t in tasks]

        bars = ax.bar(
            x + i * bar_width, accs, bar_width,
            yerr=cis, capsize=3,
            label=MODEL_DISPLAY.get(model, model),
            color=MODEL_COLORS.get(model, f"C{i}"),
            edgecolor="white", linewidth=0.5,
        )
        for bar, acc in zip(bars, accs):
            if acc > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f"{acc:.2f}", ha="center", va="bottom", fontsize=7)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax.axhspan(0.5 - chance_ci, 0.5 + chance_ci, alpha=0.08, color="gray",
               label=f"Chance 95% CI (n={n_test})")

    # Positive/negative separator
    n_pos = sum(1 for t in tasks if TASK_TYPE.get(t) == "positive")
    if 0 < n_pos < n_tasks:
        ax.axvline(n_pos - 0.5 + bar_width * (n_models - 1) / 2,
                   color="black", linestyle=":", linewidth=1, alpha=0.4)

    meta = results.get("_metadata", {})
    n_seeds = meta.get("n_seeds", 1)
    ax.set_xticks(x + bar_width * (n_models - 1) / 2)
    ax.set_xticklabels([TASK_DISPLAY.get(t, t) for t in tasks])
    ax.set_ylabel("Best Test Accuracy")
    ax.set_ylim(0, 1.15)
    ax.set_title(f"Fig 1: Fixed-Budget Accuracy (n_train={meta.get('n_train','?')}, "
                 f"n_test={meta.get('n_test','?')}, {meta.get('n_epochs','?')} epochs, "
                 f"{n_seeds} seeds)")
    ax.legend(loc="upper right", ncol=3, framealpha=0.9)
    fig.tight_layout()
    _save_archival(fig, outdir / "fig1_accuracy_overview.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig1_accuracy_overview.png")


# ─── Figure 2: Training Curves ────────────────────────────────────────
def fig2_training_curves(results, outdir):
    tasks = _available_tasks(results)
    models = _available_models(results)
    n = len(tasks)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

    for idx, task in enumerate(tasks):
        ax = axes[idx // ncols][idx % ncols]
        task_data = results.get(task, {})

        for model in models:
            md = task_data.get("models", {}).get(model, {})
            history = md.get("history", [])
            if not history:
                continue
            epochs = [h["epoch"] for h in history]
            ax.plot(epochs, [h["train_acc"] for h in history],
                    color=MODEL_COLORS.get(model, "gray"),
                    linestyle="-", linewidth=1.5, alpha=0.9,
                    label=f"{MODEL_DISPLAY.get(model, model)} (train)")
            ax.plot(epochs, [h["test_acc"] for h in history],
                    color=MODEL_COLORS.get(model, "gray"),
                    linestyle="--", linewidth=1.2, alpha=0.6,
                    label=f"{MODEL_DISPLAY.get(model, model)} (test)")

        ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
        task_label = TASK_DISPLAY.get(task, task).replace("\n", " ")
        sign = "+" if TASK_TYPE.get(task) == "positive" else "−"
        ax.set_title(f"{task_label} [{sign}]")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0.3, 1.05)
        if idx % ncols == 0:
            ax.set_ylabel("Accuracy")

    # Hide unused axes
    for idx in range(len(tasks), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    handles, labels = axes[0][0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(),
               loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Fig 2: Training & Test Accuracy (solid=train, dashed=test)", fontsize=12, y=1.01)
    fig.tight_layout()
    _save_archival(fig, outdir / "fig2_training_curves.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig2_training_curves.png")


# ─── Figure 3: Separation Diagnostic ──────────────────────────────────
def fig3_separation_diagnostic(results, outdir):
    """Core scientific plot: positive vs negative tasks per model.
    For each model, shows avg accuracy on positive tasks vs negative tasks.
    HAN models should show a large gap; flat models should show a small gap.
    """
    models = _available_models(results)
    tasks = _available_tasks(results)
    pos_tasks = [t for t in tasks if TASK_TYPE.get(t) == "positive"]
    neg_tasks = [t for t in tasks if TASK_TYPE.get(t) == "negative"]

    if not pos_tasks or not neg_tasks:
        print("  Skipping fig3 (need both positive and negative tasks)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: grouped bar chart
    x = np.arange(len(models))
    width = 0.35
    pos_means = []
    neg_means = []
    for model in models:
        pos_accs = [_get_acc(results, t, model) for t in pos_tasks]
        neg_accs = [_get_acc(results, t, model) for t in neg_tasks]
        pos_means.append(np.mean(pos_accs))
        neg_means.append(np.mean(neg_accs))

    ax1.bar(x - width/2, pos_means, width, label="Design-positive tasks (avg)",
            color="#55A868", edgecolor="white")
    ax1.bar(x + width/2, neg_means, width, label="Design-negative tasks (avg)",
            color="#C44E52", edgecolor="white")
    ax1.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_DISPLAY.get(m, m) for m in models], rotation=15)
    ax1.set_ylabel("Mean Best Test Accuracy")
    ax1.set_ylim(0, 1.1)
    ax1.set_title("Design-positive vs design-negative scores")
    ax1.legend()

    for i, (p, n) in enumerate(zip(pos_means, neg_means)):
        ax1.text(i - width/2, p + 0.02, f"{p:.2f}", ha="center", fontsize=8)
        ax1.text(i + width/2, n + 0.02, f"{n:.2f}", ha="center", fontsize=8)

    # Right: separation gap (positive - negative)
    gaps = [p - n for p, n in zip(pos_means, neg_means)]
    colors = [MODEL_COLORS.get(m, "gray") for m in models]
    ax2.bar(x, gaps, 0.6, color=colors, edgecolor="white")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_DISPLAY.get(m, m) for m in models], rotation=15)
    ax2.set_ylabel("Separation Gap (positive − negative)")
    ax2.set_title("Descriptive contrast — channels unmatched")

    for i, g in enumerate(gaps):
        ax2.text(i, g + 0.01 * (1 if g >= 0 else -1), f"{g:+.2f}",
                 ha="center", fontsize=9, fontweight="bold")

    fig.suptitle("Fig 3: Historical score contrast — not causal hierarchy evidence",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    _save_archival(fig, outdir / "fig3_separation_diagnostic.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig3_separation_diagnostic.png")


# ─── Figure 4: Pareto Frontier (Accuracy vs Cost) ─────────────────────
def fig4_pareto_frontier(results, outdir):
    """Pareto frontier: accuracy vs param count and inference latency."""
    tasks = _available_tasks(results)
    models = _available_models(results)

    cost_keys = [
        ("param_count", "Parameter Count", True),
        ("inference_latency_ms", "Inference Latency (ms)", False),
        ("active_state_tokens", "Active-State Tokens", False),
    ]

    fig, axes = plt.subplots(1, len(cost_keys), figsize=(6 * len(cost_keys), 5))
    if len(cost_keys) == 1:
        axes = [axes]

    for ax_idx, (cost_key, cost_label, use_log) in enumerate(cost_keys):
        ax = axes[ax_idx]
        for model in models:
            costs = []
            accs = []
            for task in tasks:
                cost = _get_cost(results, task, model, cost_key)
                acc = _get_acc(results, task, model)
                if cost > 0 and acc > 0:
                    costs.append(cost)
                    accs.append(acc)

            if costs:
                avg_cost = np.mean(costs)
                avg_acc = np.mean(accs)
                ax.scatter(
                    costs, accs,
                    color=MODEL_COLORS.get(model, "gray"),
                    marker=MODEL_MARKERS.get(model, "o"),
                    s=60, alpha=0.5,
                )
                ax.scatter(
                    [avg_cost], [avg_acc],
                    color=MODEL_COLORS.get(model, "gray"),
                    marker=MODEL_MARKERS.get(model, "o"),
                    s=200, edgecolors="black", linewidth=1.5,
                    label=MODEL_DISPLAY.get(model, model),
                    zorder=5,
                )

        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_xlabel(cost_label)
        ax.set_ylabel("Best Test Accuracy")
        if use_log:
            ax.set_xscale("log")
        ax.set_ylim(0.35, 1.1)
        ax.legend(fontsize=7)

    fig.suptitle("Fig 4: Pareto Frontier — Accuracy vs Cost Vector Components\n"
                 "(small dots = per-task, large = average across tasks)", fontsize=11, y=1.02)
    fig.tight_layout()
    _save_archival(fig, outdir / "fig4_pareto_frontier.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig4_pareto_frontier.png")


# ─── Figure 5: Convergence Speed ──────────────────────────────────────
def fig5_convergence_speed(results, outdir):
    """Epochs to reach various accuracy thresholds, by model."""
    tasks = _available_tasks(results)
    models = _available_models(results)
    thresholds = [0.6, 0.7, 0.8, 0.9]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(thresholds))
    width = 0.8 / len(models)

    for i, model in enumerate(models):
        avg_epochs = []
        for thresh in thresholds:
            epochs_list = []
            for task in tasks:
                md = results.get(task, {}).get("models", {}).get(model, {})
                history = md.get("history", [])
                epoch_hit = None
                for h in history:
                    if h["test_acc"] >= thresh:
                        epoch_hit = h["epoch"]
                        break
                if epoch_hit is not None:
                    epochs_list.append(epoch_hit)
            avg_epochs.append(np.mean(epochs_list) if epochs_list else float("nan"))

        ax.bar(x + i * width, avg_epochs, width,
               label=MODEL_DISPLAY.get(model, model),
               color=MODEL_COLORS.get(model, f"C{i}"),
               edgecolor="white")

    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels([f"{t:.0%}" for t in thresholds])
    ax.set_xlabel("Accuracy Threshold")
    ax.set_ylabel("Avg Epochs to Reach Threshold")
    ax.set_title("Fig 5: Convergence Speed — Epochs to Reach Accuracy Thresholds")
    ax.legend()
    fig.tight_layout()
    _save_archival(fig, outdir / "fig5_convergence_speed.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig5_convergence_speed.png")


# ─── Figure 6: Loss Landscape ─────────────────────────────────────────
def fig6_loss_landscape(results, outdir):
    """Final train loss vs final test loss scatter — overfitting diagnostic."""
    tasks = _available_tasks(results)
    models = _available_models(results)

    fig, ax = plt.subplots(figsize=(8, 8))

    for model in models:
        train_losses = []
        test_losses = []
        for task in tasks:
            md = results.get(task, {}).get("models", {}).get(model, {})
            history = md.get("history", [])
            if history:
                train_losses.append(history[-1]["train_loss"])
                test_losses.append(history[-1]["test_loss"])

        if train_losses:
            ax.scatter(train_losses, test_losses,
                       color=MODEL_COLORS.get(model, "gray"),
                       marker=MODEL_MARKERS.get(model, "o"),
                       s=100, label=MODEL_DISPLAY.get(model, model),
                       edgecolors="white", linewidth=0.5, zorder=3)

    # y=x line (perfect generalization)
    lims = [0, max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, "k--", alpha=0.3, label="y=x (no gap)")
    ax.set_xlabel("Final Train Loss")
    ax.set_ylabel("Final Test Loss")
    ax.set_title("Fig 6: Train vs Test Loss — Overfitting Diagnostic")
    ax.legend()
    fig.tight_layout()
    _save_archival(fig, outdir / "fig6_loss_landscape.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig6_loss_landscape.png")


# ─── Statistical Significance Report ──────────────────────────────────
def significance_report(results, outdir):
    """Compute pairwise significance tests and generate report."""
    tasks = _available_tasks(results)
    models = _available_models(results)

    lines = []
    lines.append("=" * 80)
    lines.append("HISTORICAL NUMERICAL REPORT — DESCRIPTIVE ONLY")
    lines.append(ARCHIVE_LABEL)
    lines.append("Legacy p-values/CIs condition on test-selected, unmatched channel scores; not confirmatory evidence, equivalence, or causal inference.")
    lines.append("=" * 80)

    meta = results.get("_metadata", {})
    n_test = meta.get("n_test", 500)
    n_seeds = meta.get("n_seeds", 1)
    chance_ci = 1.96 * np.sqrt(0.5 * 0.5 / n_test)
    lines.append(f"\nChance: 0.500 ± {chance_ci:.3f} (95% CI, n_test={n_test})")
    lines.append(f"Seeds: {n_seeds}")

    # Per-task significance
    for task in tasks:
        sign = "+" if TASK_TYPE.get(task) == "positive" else "−"
        lines.append(f"\n--- {task} [{sign}] ---")
        for model in models:
            md = results.get(task, {}).get("models", {}).get(model, {})
            mean = md.get("best_test_acc_mean", md.get("best_test_acc", 0))
            ci = md.get("best_test_acc_ci95", 0)
            std = md.get("best_test_acc_std", 0)
            accs = md.get("best_test_accs", [mean])
            params = md.get("param_count", md.get("cost_vector", {}).get("param_count", 0))

            # Test against chance (one-sample t-test)
            if len(accs) > 1:
                t_stat, p_val = scipy_stats.ttest_1samp(accs, 0.5)
                sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
            else:
                sig = ">" if mean > 0.5 + chance_ci else "ns"
                p_val = float("nan")

            lines.append(
                f"  {MODEL_DISPLAY.get(model, model):15s} "
                f"mean={mean:.3f}±{ci:.3f}  std={std:.3f}  "
                f"params={params:>8,}  "
                f"p={p_val:.4f} {sig}"
            )

    # Pairwise comparisons (Oracle-HTN vs Flat on positive tasks)
    lines.append("\n\n--- PAIRWISE: Oracle-HTN vs Flat Transformer ---")
    for task in tasks:
        oracle_md = results.get(task, {}).get("models", {}).get("htn_oracle", {})
        flat_md = results.get(task, {}).get("models", {}).get("flat_transformer", {})
        oracle_accs = oracle_md.get("best_test_accs", [oracle_md.get("best_test_acc", 0)])
        flat_accs = flat_md.get("best_test_accs", [flat_md.get("best_test_acc", 0)])

        if len(oracle_accs) > 1 and len(flat_accs) > 1:
            t_stat, p_val = scipy_stats.ttest_ind(oracle_accs, flat_accs)
            diff = np.mean(oracle_accs) - np.mean(flat_accs)
            sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
        else:
            diff = np.mean(oracle_accs) - np.mean(flat_accs)
            p_val = float("nan")
            sig = "N/A"

        sign = "+" if TASK_TYPE.get(task) == "positive" else "−"
        lines.append(
            f"  {task:25s} [{sign}]  diff={diff:+.3f}  p={p_val:.4f}  {sig}"
        )

    # Summary: separation signal
    lines.append("\n\n--- HISTORICAL DESCRIPTIVE SUMMARY; NOT CAUSAL OR CURRENT DISPATCH ---")
    for model in models:
        pos_accs = [_get_acc(results, t, model) for t in tasks if TASK_TYPE.get(t) == "positive"]
        neg_accs = [_get_acc(results, t, model) for t in tasks if TASK_TYPE.get(t) == "negative"]
        if pos_accs and neg_accs:
            gap = np.mean(pos_accs) - np.mean(neg_accs)
            lines.append(
                f"  {MODEL_DISPLAY.get(model, model):15s}  "
                f"pos_avg={np.mean(pos_accs):.3f}  neg_avg={np.mean(neg_accs):.3f}  "
                f"gap={gap:+.3f}"
            )

    report_text = "\n".join(lines)
    print(report_text)

    # Save report
    report_path = outdir / "significance_report.txt"
    with open(report_path, "w") as f:
        f.write(report_text)
    print(f"\n  Saved {report_path}")


def _estimate_flops(param_count, avg_seq_len, n_epochs, n_train, batch_size=64):
    """Rough FLOPs estimate: ~6 * params * tokens_seen (forward+backward)."""
    tokens_seen = n_epochs * n_train * avg_seq_len
    return int(6 * param_count * tokens_seen)


# ─── Figure 7: Same-Performance Minimum Budget (Threshold Frontier) ──
def fig7_threshold_frontier(results, outdir):
    """For each accuracy threshold, show minimum param_count and training time
    needed by each model.  This is the 'same-performance minimum budget' view
    prescribed by the benchmark methodology."""
    tasks = _available_tasks(results)
    models = _available_models(results)
    pos_tasks = [t for t in tasks if TASK_TYPE.get(t) == "positive"]
    thresholds = [0.6, 0.7, 0.8, 0.9, 0.95]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: min param_count to reach threshold (across positive tasks)
    ax = axes[0]
    x = np.arange(len(thresholds))
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        min_params = []
        for thresh in thresholds:
            reached = False
            for task in pos_tasks:
                md = results.get(task, {}).get("models", {}).get(model, {})
                acc = md.get("best_test_acc_mean", md.get("best_test_acc", 0))
                if acc >= thresh:
                    reached = True
                    break
            if reached:
                # Get param count for this model (same across tasks)
                for task in pos_tasks:
                    md = results.get(task, {}).get("models", {}).get(model, {})
                    pc = md.get("param_count", md.get("cost_vector", {}).get("param_count", 0))
                    if pc > 0:
                        min_params.append(pc)
                        break
                else:
                    min_params.append(float("nan"))
            else:
                min_params.append(float("nan"))
        ax.bar(x + i * width, min_params, width,
               label=MODEL_DISPLAY.get(model, model),
               color=MODEL_COLORS.get(model, f"C{i}"),
               edgecolor="white")
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels([f"{t:.0%}" for t in thresholds])
    ax.set_xlabel("Accuracy Threshold")
    ax.set_ylabel("Parameter Count (to reach threshold)")
    ax.set_yscale("log")
    ax.set_title("Min Parameters to Reach Threshold")
    ax.legend(fontsize=7)

    # Right: min epochs to reach threshold (per model, averaged over positive tasks)
    ax = axes[1]
    for i, model in enumerate(models):
        min_epochs = []
        for thresh in thresholds:
            ep_list = []
            for task in pos_tasks:
                md = results.get(task, {}).get("models", {}).get(model, {})
                history = md.get("history", [])
                for h in history:
                    if h.get("test_acc", 0) >= thresh:
                        ep_list.append(h["epoch"])
                        break
            if ep_list:
                min_epochs.append(np.mean(ep_list))
            else:
                min_epochs.append(float("nan"))
        ax.bar(x + i * width, min_epochs, width,
               label=MODEL_DISPLAY.get(model, model),
               color=MODEL_COLORS.get(model, f"C{i}"),
               edgecolor="white")
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels([f"{t:.0%}" for t in thresholds])
    ax.set_xlabel("Accuracy Threshold")
    ax.set_ylabel("Avg Epochs to Reach Threshold")
    ax.set_title("Min Training Epochs to Reach Threshold")
    ax.legend(fontsize=7)

    fig.suptitle("Fig 7: Same-Performance Minimum Budget — Resources Required per Accuracy Level\n"
                 "(positive tasks only)", fontsize=11, y=1.02)
    fig.tight_layout()
    _save_archival(fig, outdir / "fig7_threshold_frontier.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig7_threshold_frontier.png")


# ─── Figure 8: FLOPs-Adjusted Pareto Frontier ───────────────────────
def fig8_flops_pareto(results, outdir):
    """Pareto frontier with estimated FLOPs on x-axis."""
    tasks = _available_tasks(results)
    models = _available_models(results)
    meta = results.get("_metadata", {})
    n_train = meta.get("n_train", 1000)
    n_epochs = meta.get("n_epochs", 40)

    fig, ax = plt.subplots(figsize=(8, 6))
    for model in models:
        flops_list = []
        accs = []
        for task in tasks:
            md = results.get(task, {}).get("models", {}).get(model, {})
            pc = md.get("param_count", md.get("cost_vector", {}).get("param_count", 0))
            acc = md.get("best_test_acc_mean", md.get("best_test_acc", 0))
            ds = results.get(task, {}).get("data_stats", {})
            avg_len = ds.get("avg_input_len", 50)
            if pc > 0 and acc > 0:
                flops = _estimate_flops(pc, avg_len, n_epochs, n_train)
                flops_list.append(flops)
                accs.append(acc)
        if flops_list:
            avg_f = np.mean(flops_list)
            avg_a = np.mean(accs)
            ax.scatter(flops_list, accs,
                       color=MODEL_COLORS.get(model, "gray"),
                       marker=MODEL_MARKERS.get(model, "o"),
                       s=60, alpha=0.5)
            ax.scatter([avg_f], [avg_a],
                       color=MODEL_COLORS.get(model, "gray"),
                       marker=MODEL_MARKERS.get(model, "o"),
                       s=200, edgecolors="black", linewidth=1.5,
                       label=MODEL_DISPLAY.get(model, model), zorder=5)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlabel("Estimated Training FLOPs")
    ax.set_ylabel("Best Test Accuracy")
    ax.set_ylim(0.35, 1.1)
    ax.set_title("Fig 8: FLOPs-Adjusted Pareto Frontier")
    ax.legend()
    fig.tight_layout()
    _save_archival(fig, outdir / "fig8_flops_pareto.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig8_flops_pareto.png")


def main():
    require_historical_cli()
    # Try latest.json first, then fall back to experiment_results.json
    candidates = [
        Path("reports/results/latest.json"),
        Path("reports/experiment_results.json"),
        ROOT / "reports/results/latest.json",
        ROOT / "reports/experiment_results.json",
    ]
    # Also accept command-line argument
    if len(sys.argv) > 1:
        candidates.insert(0, Path(sys.argv[1]))

    results_path = None
    for p in candidates:
        if p.exists():
            results_path = p
            break

    if results_path is None:
        print("ERROR: No historical result file found; no experiment launched.")
        sys.exit(1)

    print(ARCHIVE_LABEL)
    print(f"Loading historical results from {results_path}")
    results = load_results(str(results_path))

    outdir = Path("reports/plots")
    outdir.mkdir(parents=True, exist_ok=True)

    print("\nGenerating analysis figures...")
    fig1_accuracy_overview(results, outdir)
    fig2_training_curves(results, outdir)
    fig3_separation_diagnostic(results, outdir)
    fig4_pareto_frontier(results, outdir)
    fig5_convergence_speed(results, outdir)
    fig6_loss_landscape(results, outdir)
    fig7_threshold_frontier(results, outdir)
    fig8_flops_pareto(results, outdir)
    print("\nRunning statistical significance tests...")
    significance_report(results, outdir)
    print(f"\nAll figures saved to {outdir}/")


if __name__ == "__main__":
    main()
