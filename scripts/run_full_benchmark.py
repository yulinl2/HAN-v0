#!/usr/bin/env python3
"""Streamlined full benchmark: all 6 tasks x 4 models x 3 seeds.

Optimized for CPU execution: task-specific model/data configs sized to
match actual data dimensions (no wasted compute on padding).

Produces: reports/results/latest.json + reports/plots/
"""

import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.research_scope import require_historical_cli, ARCHIVE_LABEL, CORRECTION
if __name__ == "__main__":
    require_historical_cli()
import numpy as np


# --------------------------------------------------------------------------
# Task-specific configurations (tuned to actual data dimensions)
# --------------------------------------------------------------------------

TASKS = {
    "tree_parity": {
        "gen_cls": "src.generators.tree_parity.TreeParityGenerator",
        "cfg_cls": "src.generators.tree_parity.TreeParityConfig",
        "cfg_kwargs": {"num_blocks": 4, "block_size": 8, "num_relevant_per_block": 3},
        "type": "positive",
        # Oracle: 4 segments of ~8 tokens each (tight fit)
        "oracle_max_segs": 4, "oracle_seg_len": 16,
    },
    "segmented_addition": {
        "gen_cls": "src.generators.segmented_addition.SegmentedAdditionGenerator",
        "cfg_cls": "src.generators.segmented_addition.SegmentedAdditionConfig",
        "cfg_kwargs": {"total_bits": 16, "chunk_size": 4, "carry_density_mode": "mixed"},
        "type": "positive",
        # Oracle: 4 chunks with ~8 tokens each
        "oracle_max_segs": 4, "oracle_seg_len": 16,
    },
    "tree_formula": {
        "gen_cls": "src.generators.tree_formula.TreeFormulaGenerator",
        "cfg_cls": "src.generators.tree_formula.TreeFormulaConfig",
        "cfg_kwargs": {"tree_depth": 3, "branching_factor": 2, "xor_fraction": 0.3},
        "type": "positive",
        # Oracle: 2 subtrees (children of root), each depth-2 formula
        "oracle_max_segs": 8, "oracle_seg_len": 64,
    },
    "sparse_certificate": {
        "gen_cls": "src.generators.sparse_certificate.SparseCertificateGenerator",
        "cfg_cls": "src.generators.sparse_certificate.SparseCertConfig",
        "cfg_kwargs": {"num_docs": 8, "num_relevant_docs": 3, "certificate_type": "checksum",
                       "aggregator_rule": "exists_k", "aggregator_k": 2},
        "type": "positive",
        # Oracle: 8 docs
        "oracle_max_segs": 8, "oracle_seg_len": 64,
    },
    "crossblock_match": {
        "gen_cls": "src.generators.crossblock_match.CrossBlockMatchGenerator",
        "cfg_cls": "src.generators.crossblock_match.CrossBlockMatchConfig",
        "cfg_kwargs": {"num_blocks": 8, "block_size": 8, "interaction_rule": "popcount_mod3"},
        "type": "negative_control",
        # Oracle: 4 pairs (8 blocks / 2)
        "oracle_max_segs": 4, "oracle_seg_len": 32,
    },
    "global_hash": {
        "gen_cls": "src.generators.global_hash.GlobalHashGenerator",
        "cfg_cls": "src.generators.global_hash.GlobalHashConfig",
        "cfg_kwargs": {"sequence_length": 32, "vocab_size": 16, "modulus": 97},
        "type": "negative_control",
        # Oracle: 4-8 chunks (fallback: split by newlines)
        "oracle_max_segs": 8, "oracle_seg_len": 32,
    },
}

# Model configs: balanced for convergence vs speed on CPU
FLAT_CONFIG = {
    "d_model": 64, "nhead": 4, "num_layers": 2,
    "dim_feedforward": 256, "num_classes": 2,
    "max_len": 256, "dropout": 0.1, "pooling": "cls",
}
FLAT_INTER_CONFIG = {
    **FLAT_CONFIG,
    "num_intermediate_slots": 8, "intermediate_classes": 2,
    "intermediate_loss_weight": 0.5,
}
ORACLE_CONFIG = {
    "local_d_model": 64, "local_nhead": 4, "local_num_layers": 2,
    "local_dim_feedforward": 128, "summary_dim": 32,
    "global_d_model": 64, "global_nhead": 4, "global_num_layers": 2,
    "global_dim_feedforward": 128, "num_classes": 2,
    "dropout": 0.1,
}
LEARNED_CONFIG = {
    "d_model": 64, "nhead": 4, "num_layers": 2,
    "dim_feedforward": 256, "summary_dim": 32, "max_segments": 8,
    "global_d_model": 64, "global_nhead": 4, "global_num_layers": 2,
    "global_dim_feedforward": 128, "num_classes": 2,
    "max_len": 256, "dropout": 0.1,
}

N_TRAIN = 1000
N_TEST = 200
N_EPOCHS = 40  # Upper bound; early stopping (patience=10) typically halts sooner
BATCH_SIZE = 64
LR = 1e-3


def _import_class(dotted_path):
    module_path, class_name = dotted_path.rsplit(".", 1)
    import importlib
    return getattr(importlib.import_module(module_path), class_name)


def run_one(task_name, task_def, model_type, seed):
    """Train and evaluate one (task, model, seed) triple."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["TQDM_DISABLE"] = "1"

    import torch
    from torch.utils.data import DataLoader
    torch.set_num_threads(1)
    torch.manual_seed(seed)

    from src.training.dataset import SimpleTokenizer, BenchmarkDataset, OracleHTNDataset
    from src.training.train import build_model, train_epoch, evaluate

    device = torch.device("cpu")

    # Generate data
    gen_cls = _import_class(task_def["gen_cls"])
    cfg_cls = _import_class(task_def["cfg_cls"])
    gen = gen_cls(cfg_cls(**task_def["cfg_kwargs"]), seed=seed)

    train_data = gen.generate_dataset("train", N_TRAIN, base_seed=seed)
    test_data = gen.generate_dataset("test", N_TEST, base_seed=seed + 100000)

    # Quick verification
    for ex in train_data[:10]:
        assert gen.verify(ex), f"Verification failed for {task_name}"

    # Build tokenizer
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(train_data + test_data)

    # Select model config
    if model_type == "flat_transformer":
        config = dict(FLAT_CONFIG)
    elif model_type == "flat_intermediate":
        config = dict(FLAT_INTER_CONFIG)
    elif model_type == "htn_oracle":
        config = dict(ORACLE_CONFIG)
        config["max_local_len"] = task_def["oracle_seg_len"]
        config["max_segments"] = task_def["oracle_max_segs"]
    elif model_type == "htn_learned":
        config = dict(LEARNED_CONFIG)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    config["vocab_size"] = tokenizer.vocab_size

    # Build datasets
    if model_type == "htn_oracle":
        train_ds = OracleHTNDataset(
            train_data, tokenizer,
            max_seg_len=task_def["oracle_seg_len"],
            max_segments=task_def["oracle_max_segs"],
        )
        test_ds = OracleHTNDataset(
            test_data, tokenizer,
            max_seg_len=task_def["oracle_seg_len"],
            max_segments=task_def["oracle_max_segs"],
        )
    else:
        train_ds = BenchmarkDataset(train_data, tokenizer, max_len=256)
        test_ds = BenchmarkDataset(test_data, tokenizer, max_len=256)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Build model
    model = build_model(model_type, config).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)

    # Train with early stopping (patience=10 epochs)
    PATIENCE = 10
    history = []
    best_test_acc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0
    t0 = time.time()

    for epoch in range(N_EPOCHS):
        t_ep = time.time()
        train_metrics = train_epoch(model, train_loader, optimizer, device, model_type,
                                    epoch=epoch, n_epochs=N_EPOCHS)
        test_metrics = evaluate(model, test_loader, device, model_type)
        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 4),
            "train_acc": round(train_metrics["accuracy"], 4),
            "test_loss": round(test_metrics["loss"], 4),
            "test_acc": round(test_metrics["accuracy"], 4),
            "epoch_time_s": round(time.time() - t_ep, 1),
        })
        if test_metrics["accuracy"] > best_test_acc + 0.005:
            best_test_acc = test_metrics["accuracy"]
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            break

    elapsed = time.time() - t0

    # Inference latency
    model.eval()
    with torch.no_grad():
        b = next(iter(test_loader))
        t_inf = time.time()
        for _ in range(10):
            if model_type == "htn_oracle":
                model(b["segment_ids"], b["segment_masks"], b["segment_count_mask"])
            else:
                model(b["input_ids"], b["attention_mask"])
        inf_ms = (time.time() - t_inf) / 10 * 1000

    avg_len = float(np.mean([len(ex.input_text.split()) for ex in train_data]))
    train_labels = [ex.target for ex in train_data]
    test_labels = [ex.target for ex in test_data]

    return {
        "task": task_name,
        "task_type": task_def["type"],
        "model_type": model_type,
        "seed": seed,
        "param_count": param_count,
        "best_test_acc": round(best_test_acc, 4),
        "best_epoch": best_epoch,
        "final_train_acc": round(history[-1]["train_acc"], 4),
        "final_test_acc": round(history[-1]["test_acc"], 4),
        "final_train_loss": round(history[-1]["train_loss"], 4),
        "final_test_loss": round(history[-1]["test_loss"], 4),
        "history": history,
        "elapsed_seconds": round(elapsed, 1),
        "cost_vector": {
            "param_count": param_count,
            "flops_estimate": int(6 * param_count * N_EPOCHS * N_TRAIN * (task_def["oracle_seg_len"] if model_type == "htn_oracle" else avg_len)),
            "active_state_tokens": task_def["oracle_seg_len"] if model_type == "htn_oracle" else int(avg_len),
            "inference_latency_ms": round(inf_ms, 2),
            "training_time_s": round(elapsed, 1),
        },
        "data_stats": {
            "n_train": N_TRAIN, "n_test": N_TEST,
            "avg_input_len": round(avg_len, 1),
            "vocab_size": tokenizer.vocab_size,
            "train_label_dist": {str(k): int(v) for k, v in zip(*np.unique(train_labels, return_counts=True))},
            "test_label_dist": {str(k): int(v) for k, v in zip(*np.unique(test_labels, return_counts=True))},
        },
    }


def aggregate_seeds(runs):
    from scipy.stats import t as t_dist
    accs = [r["best_test_acc"] for r in runs]
    n = len(accs)
    mean = float(np.mean(accs))
    std = float(np.std(accs, ddof=1)) if n > 1 else 0.0
    t_crit = t_dist.ppf(0.975, df=n - 1) if n > 1 else 0.0
    ci = t_crit * std / np.sqrt(n) if n > 1 else 0.0

    base = dict(runs[0])
    base.update({
        "best_test_acc_mean": round(mean, 4),
        "best_test_acc_std": round(std, 4),
        "best_test_acc_ci95": round(ci, 4),
        "best_test_accs": [round(a, 4) for a in accs],
        "final_test_acc_mean": round(float(np.mean([r["final_test_acc"] for r in runs])), 4),
        "n_seeds": n,
    })
    median_idx = int(np.argsort(accs)[n // 2])
    base["history"] = runs[median_idx]["history"]
    base["cost_vector"] = runs[median_idx]["cost_vector"]
    return base


def main():
    require_historical_cli()
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--max-workers", type=int, default=0)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import multiprocessing
    cpu_count = multiprocessing.cpu_count()
    if args.max_workers > 0:
        max_workers = args.max_workers
    else:
        max_workers = max(1, min(cpu_count - 1, 4))

    seeds = [args.seed + i * 1000 for i in range(args.n_seeds)]
    task_names = args.tasks or list(TASKS.keys())
    model_names = args.models or ["flat_transformer", "flat_intermediate", "htn_oracle", "htn_learned"]

    # Interleave models across tasks for better utilization:
    # Oracle-HTN jobs finish fast (~3 min); flat jobs take longer (~30 min).
    # Ordering by (seed, task, model) ensures a mix of fast/slow jobs.
    jobs = []
    for s in seeds:
        for t in task_names:
            for m in model_names:
                jobs.append((t, m, s))

    print("=" * 70)
    print("HAN SEPARATION BENCHMARK")
    print("=" * 70)
    print(f"  Tasks:   {len(task_names)} ({', '.join(task_names)})")
    print(f"  Models:  {len(model_names)} ({', '.join(model_names)})")
    print(f"  Seeds:   {args.n_seeds}")
    print(f"  Data:    {N_TRAIN} train / {N_TEST} test / {N_EPOCHS} epochs")
    print(f"  Workers: {max_workers}")
    print(f"  Jobs:    {len(jobs)}")
    print("=" * 70)

    t0 = time.time()
    raw = []
    done = 0

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {}
        for t, m, s in jobs:
            f = pool.submit(run_one, t, TASKS[t], m, s)
            futures[f] = (t, m, s)

        for f in as_completed(futures):
            t, m, s = futures[f]
            done += 1
            try:
                r = f.result()
                raw.append(r)
                print(f"  [{done}/{len(jobs)}] {t:>20}/{m:<20} seed={s} "
                      f"best={r['best_test_acc']:.3f} ({r['elapsed_seconds']:.0f}s)")
            except Exception as e:
                print(f"  [{done}/{len(jobs)}] {t:>20}/{m:<20} seed={s} ERROR: {e}")
                raw.append({"task": t, "model_type": m, "seed": s, "error": str(e)})

    total = time.time() - t0

    # Aggregate
    grouped = defaultdict(list)
    for r in raw:
        if "error" not in r:
            grouped[(r["task"], r["model_type"])].append(r)

    results = {}
    for (task, model), runs in grouped.items():
        if task not in results:
            results[task] = {"task_type": TASKS[task]["type"], "models": {}}
            if runs:
                results[task]["data_stats"] = runs[0]["data_stats"]
        results[task]["models"][model] = aggregate_seeds(runs)

    results["_metadata"] = {
        "research_scope": "historical_reproduction", "correction_commit": CORRECTION, "interpretation": ARCHIVE_LABEL,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(total, 1),
        "n_train": N_TRAIN, "n_test": N_TEST, "n_epochs": N_EPOCHS,
        "batch_size": BATCH_SIZE, "seeds": seeds, "n_seeds": args.n_seeds,
        "max_workers": max_workers, "device": "cpu",
    }

    out = Path("reports/results")
    out.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M")
    versioned = out / f"{ts}_benchmark_s{args.n_seeds}.json"
    with open(versioned, "w") as f:
        json.dump(results, f, indent=2)
    with open(out / "latest.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"DONE in {total:.0f}s — {versioned}")
    print(f"{'=' * 70}")

    # Summary table
    print(f"\n{'Model':<25}", end="")
    for t in task_names:
        print(f"{t[:16]:>18}", end="")
    print()
    print("-" * (25 + 18 * len(task_names)))
    for m in model_names:
        print(f"  {m:<23}", end="")
        for t in task_names:
            md = results.get(t, {}).get("models", {}).get(m, {})
            if "best_test_acc_mean" in md:
                print(f"  {md['best_test_acc_mean']:.3f}±{md['best_test_acc_ci95']:.3f}", end="")
            elif "error" in md:
                print(f"       ERROR", end="")
            else:
                print(f"        N/A", end="")
        print()

    return results


if __name__ == "__main__":
    main()
