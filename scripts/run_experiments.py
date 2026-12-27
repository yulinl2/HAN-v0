#!/usr/bin/env python3
"""Run benchmark experiments across all task families and models.

Generates data, trains models, evaluates across splits, and stores all
results in reports/experiment_results.json for analysis.

Supports three scale presets:
- small:  500 train / 100 test / 30 epochs   (quick validation, ~5 min)
- medium: 2000 train / 500 test / 80 epochs  (clear signal, ~30 min)
- full:   5000 train / 1000 test / 100 epochs (historical replay scale)

Features:
- Multi-seed runs for statistical significance (default: 3 seeds).
- Cost vector tracking: param count, FLOPs estimate, training/inference
  latency, peak active-state tokens.
- Adaptive parallelism across CPU cores and available memory.
- Per-(task, model, seed) worker dispatching via ProcessPoolExecutor.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.research_scope import require_historical_cli, ARCHIVE_LABEL, CORRECTION
if __name__ == "__main__":
    require_historical_cli()

import numpy as np


# ---------------------------------------------------------------------------
# Scale presets
# ---------------------------------------------------------------------------

SCALE_PRESETS = {
    "small": {
        "n_train": 500, "n_test": 100, "n_epochs": 30,
        "batch_size": 32, "lr": 1e-3,
        "note": "Quick validation run.",
    },
    "medium": {
        "n_train": 2000, "n_test": 500, "n_epochs": 80,
        "batch_size": 64, "lr": 1e-3,
        "note": "Historical measurement control.",
    },
    "full": {
        "n_train": 5000, "n_test": 1000, "n_epochs": 100,
        "batch_size": 64, "lr": 5e-4,
        "note": "Historical reproduction only; no causal separation claim.",
    },
}

# ---------------------------------------------------------------------------
# Model configs — larger for full scale
# ---------------------------------------------------------------------------

MODEL_CONFIGS_SMALL = {
    "flat_transformer": {
        "d_model": 64, "nhead": 4, "num_layers": 3,
        "dim_feedforward": 256, "num_classes": 2, "max_len": 512,
        "dropout": 0.1, "pooling": "cls",
    },
    "flat_intermediate": {
        "d_model": 64, "nhead": 4, "num_layers": 3,
        "dim_feedforward": 256, "num_classes": 2, "max_len": 512,
        "dropout": 0.1, "pooling": "cls",
        "num_intermediate_slots": 8, "intermediate_classes": 2,
        "intermediate_loss_weight": 0.5,
    },
    "htn_oracle": {
        "local_d_model": 64, "local_nhead": 4, "local_num_layers": 2,
        "local_dim_feedforward": 128, "summary_dim": 32,
        "global_d_model": 64, "global_nhead": 4, "global_num_layers": 2,
        "global_dim_feedforward": 128, "num_classes": 2,
        "max_local_len": 64, "max_segments": 16, "dropout": 0.1,
    },
    "htn_learned": {
        "d_model": 64, "nhead": 4, "num_layers": 2,
        "dim_feedforward": 256, "summary_dim": 32, "max_segments": 8,
        "global_d_model": 64, "global_nhead": 4, "global_num_layers": 2,
        "global_dim_feedforward": 128, "num_classes": 2,
        "max_len": 512, "dropout": 0.1,
    },
}

MODEL_CONFIGS_MEDIUM = {
    "flat_transformer": {
        "d_model": 128, "nhead": 4, "num_layers": 4,
        "dim_feedforward": 256, "num_classes": 2, "max_len": 512,
        "dropout": 0.1, "pooling": "cls",
    },
    "flat_intermediate": {
        "d_model": 128, "nhead": 4, "num_layers": 4,
        "dim_feedforward": 256, "num_classes": 2, "max_len": 512,
        "dropout": 0.1, "pooling": "cls",
        "num_intermediate_slots": 8, "intermediate_classes": 2,
        "intermediate_loss_weight": 0.5,
    },
    "htn_oracle": {
        "local_d_model": 64, "local_nhead": 4, "local_num_layers": 2,
        "local_dim_feedforward": 128, "summary_dim": 32,
        "global_d_model": 64, "global_nhead": 4, "global_num_layers": 2,
        "global_dim_feedforward": 128, "num_classes": 2,
        "max_local_len": 128, "max_segments": 16, "dropout": 0.1,
    },
    "htn_learned": {
        "d_model": 128, "nhead": 4, "num_layers": 2,
        "dim_feedforward": 256, "summary_dim": 32, "max_segments": 8,
        "global_d_model": 64, "global_nhead": 4, "global_num_layers": 2,
        "global_dim_feedforward": 128, "num_classes": 2,
        "max_len": 512, "dropout": 0.1,
    },
}

MODEL_CONFIGS_FULL = {
    "flat_transformer": {
        "d_model": 128, "nhead": 4, "num_layers": 6,
        "dim_feedforward": 512, "num_classes": 2, "max_len": 1024,
        "dropout": 0.1, "pooling": "cls",
    },
    "flat_intermediate": {
        "d_model": 128, "nhead": 4, "num_layers": 6,
        "dim_feedforward": 512, "num_classes": 2, "max_len": 1024,
        "dropout": 0.1, "pooling": "cls",
        "num_intermediate_slots": 16, "intermediate_classes": 2,
        "intermediate_loss_weight": 0.5,
    },
    "htn_oracle": {
        "local_d_model": 64, "local_nhead": 4, "local_num_layers": 2,
        "local_dim_feedforward": 256, "summary_dim": 64,
        "global_d_model": 128, "global_nhead": 4, "global_num_layers": 3,
        "global_dim_feedforward": 256, "num_classes": 2,
        "max_local_len": 128, "max_segments": 32, "dropout": 0.1,
    },
    "htn_learned": {
        "d_model": 128, "nhead": 4, "num_layers": 3,
        "dim_feedforward": 512, "summary_dim": 64, "max_segments": 16,
        "global_d_model": 128, "global_nhead": 4, "global_num_layers": 3,
        "global_dim_feedforward": 256, "num_classes": 2,
        "max_len": 1024, "dropout": 0.1,
    },
}


# ---------------------------------------------------------------------------
# Task definitions (pure data — safe to pickle across processes)
# ---------------------------------------------------------------------------

TASK_DEFS = {
    "tree_parity": {
        "gen_cls": "src.generators.tree_parity.TreeParityGenerator",
        "cfg_cls": "src.generators.tree_parity.TreeParityConfig",
        "cfg_kwargs": {
            "num_blocks": 4, "block_size": 8, "num_relevant_per_block": 3,
            "distractor_type": "random_bits", "relevant_marker_mode": "explicit",
        },
        "type": "positive",
    },
    "segmented_addition": {
        "gen_cls": "src.generators.segmented_addition.SegmentedAdditionGenerator",
        "cfg_cls": "src.generators.segmented_addition.SegmentedAdditionConfig",
        "cfg_kwargs": {
            "total_bits": 16, "chunk_size": 4, "carry_density_mode": "mixed",
        },
        "type": "positive",
    },
    "tree_formula": {
        "gen_cls": "src.generators.tree_formula.TreeFormulaGenerator",
        "cfg_cls": "src.generators.tree_formula.TreeFormulaConfig",
        "cfg_kwargs": {
            "tree_depth": 3, "branching_factor": 2, "xor_fraction": 0.3,
        },
        "type": "positive",
    },
    "sparse_certificate": {
        "gen_cls": "src.generators.sparse_certificate.SparseCertificateGenerator",
        "cfg_cls": "src.generators.sparse_certificate.SparseCertConfig",
        "cfg_kwargs": {
            "num_docs": 8, "num_relevant_docs": 3, "certificate_type": "checksum",
            "aggregator_rule": "exists_k", "aggregator_k": 2,
        },
        "type": "positive",
    },
    "crossblock_match": {
        "gen_cls": "src.generators.crossblock_match.CrossBlockMatchGenerator",
        "cfg_cls": "src.generators.crossblock_match.CrossBlockMatchConfig",
        "cfg_kwargs": {
            "num_blocks": 8, "block_size": 8, "interaction_rule": "popcount_mod3",
        },
        "type": "negative_control",
    },
    "global_hash": {
        "gen_cls": "src.generators.global_hash.GlobalHashGenerator",
        "cfg_cls": "src.generators.global_hash.GlobalHashConfig",
        "cfg_kwargs": {
            "sequence_length": 32, "vocab_size": 16, "modulus": 97,
        },
        "type": "negative_control",
    },
}


# ---------------------------------------------------------------------------
# Resource detection
# ---------------------------------------------------------------------------

def detect_resources():
    """Auto-detect available CPU cores and memory."""
    import multiprocessing
    cpu_count = multiprocessing.cpu_count()

    # Available memory in GB
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    mem_gb = int(line.split()[1]) / (1024 * 1024)
                    break
            else:
                mem_gb = 8.0  # conservative default
    except OSError:
        mem_gb = 8.0

    return cpu_count, mem_gb


def compute_max_workers(cpu_count, mem_gb, scale):
    """Decide how many parallel workers to use.

    Each training worker needs ~0.5-1.5 GB depending on scale.
    We leave 1 GB headroom for the OS and orchestrator.
    """
    mem_per_worker = {"small": 0.5, "medium": 1.0, "full": 1.5}[scale]
    mem_workers = max(1, int((mem_gb - 1.0) / mem_per_worker))
    return min(cpu_count, mem_workers)


# ---------------------------------------------------------------------------
# Worker function — runs in a separate process
# ---------------------------------------------------------------------------

def _import_class(dotted_path):
    """Import a class from a dotted module path like 'pkg.mod.Class'."""
    module_path, class_name = dotted_path.rsplit(".", 1)
    import importlib
    mod = importlib.import_module(module_path)
    return getattr(mod, class_name)


def _estimate_flops(model_type, config, seq_len, batch_size=1):
    """Rough FLOPs estimate for a single forward pass (inference)."""
    d = config.get("d_model", config.get("local_d_model", 64))
    L = config.get("num_layers", config.get("local_num_layers", 2))
    ff = config.get("dim_feedforward", config.get("local_dim_feedforward", 128))
    n = seq_len

    # Attention: 4*n*d^2 (Q,K,V projections + output) + 2*n^2*d (attn scores + weighted sum)
    # FFN: 2*n*d*ff
    # Per layer, per batch element
    attn_flops = 4 * n * d * d + 2 * n * n * d
    ffn_flops = 2 * n * d * ff
    per_layer = attn_flops + ffn_flops
    total = per_layer * L * batch_size

    if model_type in ("htn_oracle", "htn_learned"):
        # Add global aggregator cost
        gd = config.get("global_d_model", 64)
        gL = config.get("global_num_layers", 2)
        gff = config.get("global_dim_feedforward", 128)
        ns = config.get("max_segments", 16)
        g_attn = 4 * ns * gd * gd + 2 * ns * ns * gd
        g_ffn = 2 * ns * gd * gff
        total += (g_attn + g_ffn) * gL * batch_size

    return int(total)


def _worker_run_model(
    task_name, task_def, model_type, model_config,
    n_train, n_test, n_epochs, batch_size, lr, seed,
):
    """Train and evaluate a single (task, model, seed) triple.

    This function runs in a child process. It imports torch lazily,
    pins to 1 intra-op thread, and returns a serialisable result dict
    including cost vector metrics.
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    import torch
    from torch.utils.data import DataLoader

    torch.set_num_threads(1)
    device = torch.device("cpu")

    from src.training.dataset import SimpleTokenizer, BenchmarkDataset, OracleHTNDataset
    from src.training.train import build_model, train_epoch, evaluate

    # Build generator
    gen_cls = _import_class(task_def["gen_cls"])
    cfg_cls = _import_class(task_def["cfg_cls"])
    gen = gen_cls(cfg_cls(**task_def["cfg_kwargs"]), seed=seed)

    # Generate data
    train_data = gen.generate_dataset("train", n_train, base_seed=seed)
    test_data = gen.generate_dataset("test", n_test, base_seed=seed + 100000)

    # Verify a sample
    for ex in train_data[:20] + test_data[:20]:
        if not gen.verify(ex):
            return {
                "task": task_name, "model_type": model_type, "seed": seed,
                "error": "Verification failed",
            }

    # Build tokenizer
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(train_data + test_data)

    config = dict(model_config)
    config["vocab_size"] = tokenizer.vocab_size

    # Build datasets
    if model_type == "htn_oracle":
        oracle_seg_len = config.get("max_local_len", 64)
        oracle_max_segs = config.get("max_segments", 16)
        train_ds = OracleHTNDataset(train_data, tokenizer, max_seg_len=oracle_seg_len, max_segments=oracle_max_segs)
        test_ds = OracleHTNDataset(test_data, tokenizer, max_seg_len=oracle_seg_len, max_segments=oracle_max_segs)
    else:
        max_len = config.get("max_len", 512)
        train_ds = BenchmarkDataset(train_data, tokenizer, max_len=max_len)
        test_ds = BenchmarkDataset(test_data, tokenizer, max_len=max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Build model
    model = build_model(model_type, config).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    # Cost vector: use the sequence length basis actually seen by the model
    avg_input_len = float(np.mean([len(ex.input_text.split()) for ex in train_data]))
    if model_type == "htn_oracle":
        flops_seq_len = int(config.get("max_local_len", 64))
    else:
        flops_seq_len = int(avg_input_len)
    flops_estimate = _estimate_flops(model_type, config, flops_seq_len)

    # Train
    history = []
    best_test_acc = 0.0
    best_epoch = 0
    t0 = time.time()

    for epoch in range(n_epochs):
        t_train_start = time.time()
        train_metrics = train_epoch(model, train_loader, optimizer, device, model_type,
                                    epoch=epoch, n_epochs=n_epochs)
        t_train_end = time.time()
        test_metrics = evaluate(model, test_loader, device, model_type)
        t_eval_end = time.time()
        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 4),
            "train_acc": round(train_metrics["accuracy"], 4),
            "test_loss": round(test_metrics["loss"], 4),
            "test_acc": round(test_metrics["accuracy"], 4),
            "train_time_s": round(t_train_end - t_train_start, 2),
            "eval_time_s": round(t_eval_end - t_train_end, 2),
        })
        if test_metrics["accuracy"] > best_test_acc:
            best_test_acc = test_metrics["accuracy"]
            best_epoch = epoch

    elapsed = time.time() - t0

    # Measure inference latency on a single batch
    model.eval()
    with torch.no_grad():
        batch0 = next(iter(test_loader))
        t_inf_start = time.time()
        for _ in range(10):
            if model_type == "htn_oracle":
                model(batch0["segment_ids"], batch0["segment_masks"],
                      batch0["segment_count_mask"])
            else:
                model(batch0["input_ids"], batch0["attention_mask"])
        t_inf_end = time.time()
    inference_latency_ms = (t_inf_end - t_inf_start) / 10 * 1000

    # Data stats
    train_labels = [ex.target for ex in train_data]
    test_labels = [ex.target for ex in test_data]

    # Active-state burden: for flat = seq_len tokens; for oracle = max_seg_len tokens
    if model_type == "htn_oracle":
        active_state_tokens = config.get("max_local_len", 64)
    elif model_type == "htn_learned":
        active_state_tokens = int(avg_input_len)  # still processes full input
    else:
        active_state_tokens = int(avg_input_len)

    return {
        "task": task_name,
        "task_type": task_def["type"],
        "model_type": model_type,
        "seed": seed,
        "param_count": param_count,
        "n_epochs": n_epochs,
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
            "flops_per_example": flops_estimate,
            "active_state_tokens": active_state_tokens,
            "inference_latency_ms": round(inference_latency_ms, 2),
            "training_time_s": round(elapsed, 1),
        },
        "data_stats": {
            "n_train": len(train_data),
            "n_test": len(test_data),
            "train_label_dist": {
                str(k): int(v)
                for k, v in zip(*np.unique(train_labels, return_counts=True))
            },
            "test_label_dist": {
                str(k): int(v)
                for k, v in zip(*np.unique(test_labels, return_counts=True))
            },
            "avg_input_len": avg_input_len,
            "vocab_size": tokenizer.vocab_size,
        },
    }


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def _select_model_configs(scale):
    """Select model configs appropriate for the given scale."""
    if scale == "full":
        return MODEL_CONFIGS_FULL
    elif scale == "medium":
        return MODEL_CONFIGS_MEDIUM
    else:
        return MODEL_CONFIGS_SMALL


def _aggregate_seeds(seed_results):
    """Aggregate results across multiple seeds into mean ± CI."""
    if not seed_results:
        return {}
    accs = [r["best_test_acc"] for r in seed_results]
    final_accs = [r["final_test_acc"] for r in seed_results]
    mean_acc = float(np.mean(accs))
    std_acc = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
    # 95% CI via t-distribution
    n = len(accs)
    from scipy.stats import t as t_dist
    t_crit = t_dist.ppf(0.975, df=n - 1) if n > 1 else 0.0
    ci_half = t_crit * std_acc / np.sqrt(n) if n > 1 else 0.0

    base = dict(seed_results[0])  # copy first run as template
    base.update({
        "best_test_acc_mean": round(mean_acc, 4),
        "best_test_acc_std": round(std_acc, 4),
        "best_test_acc_ci95": round(ci_half, 4),
        "best_test_accs": [round(a, 4) for a in accs],
        "final_test_acc_mean": round(float(np.mean(final_accs)), 4),
        "n_seeds": n,
    })
    # Keep the best single-seed history for plotting (the one with median accuracy)
    median_idx = int(np.argsort(accs)[n // 2])
    base["history"] = seed_results[median_idx]["history"]
    base["cost_vector"] = seed_results[median_idx]["cost_vector"]
    return base


def main():
    require_historical_cli()
    parser = argparse.ArgumentParser(
        description="HAN Separation Benchmark — parallel experiment runner",
    )
    parser.add_argument(
        "--scale", choices=["small", "medium", "full"], default="small",
        help="Preset controlling dataset size, epochs, model capacity (default: small)",
    )
    parser.add_argument(
        "--max-workers", type=int, default=0,
        help="Max parallel workers (0 = auto-detect from CPU/memory)",
    )
    parser.add_argument(
        "--tasks", nargs="*", default=None,
        help="Subset of tasks to run (default: all)",
    )
    parser.add_argument(
        "--models", nargs="*", default=None,
        help="Subset of models to run (default: all four)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n-seeds", type=int, default=3,
        help="Number of random seeds for statistical significance (default: 3)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSON path (default: auto-versioned in reports/results/)",
    )
    args = parser.parse_args()

    scale = SCALE_PRESETS[args.scale]
    model_configs = _select_model_configs(args.scale)
    seeds = [args.seed + i * 1000 for i in range(args.n_seeds)]

    # Auto-generate versioned output path if not specified
    if args.output is None:
        timestamp = time.strftime("%Y%m%d_%H%M")
        args.output = (
            f"reports/results/{timestamp}_{args.scale}"
            f"_{scale['n_train']}x{scale['n_test']}x{scale['n_epochs']}"
            f"_s{args.n_seeds}.json"
        )

    # Resource detection
    cpu_count, mem_gb = detect_resources()
    if args.max_workers > 0:
        max_workers = args.max_workers
    else:
        max_workers = compute_max_workers(cpu_count, mem_gb, args.scale)

    # Select tasks and models
    task_names = args.tasks if args.tasks else list(TASK_DEFS.keys())
    model_names = args.models if args.models else list(model_configs.keys())

    # Build job list: every (task, model, seed) triple
    jobs = []
    for task_name in task_names:
        if task_name not in TASK_DEFS:
            print(f"WARNING: Unknown task '{task_name}', skipping.")
            continue
        for model_type in model_names:
            if model_type not in model_configs:
                print(f"WARNING: Unknown model '{model_type}', skipping.")
                continue
            for seed in seeds:
                jobs.append((task_name, model_type, seed))

    total_jobs = len(jobs)

    print("=" * 70)
    print("HAN SEPARATION BENCHMARK — PARALLEL EXPERIMENT RUN")
    print("=" * 70)
    print(f"  Scale:       {args.scale} ({scale['note']})")
    print(f"  Dataset:     {scale['n_train']} train / {scale['n_test']} test")
    print(f"  Epochs:      {scale['n_epochs']}")
    print(f"  Seeds:       {args.n_seeds} ({seeds})")
    print(f"  CPUs:        {cpu_count}")
    print(f"  Memory:      {mem_gb:.1f} GB available")
    print(f"  Workers:     {max_workers} (parallel processes)")
    valid_tasks = len(set(t for t, _, _ in jobs))
    valid_models = len(set(m for _, m, _ in jobs))
    print(f"  Jobs:        {total_jobs} ({valid_tasks} tasks x {valid_models} models x {args.n_seeds} seeds)")
    print("=" * 70)

    start_time = time.time()
    completed = 0
    # Collect raw per-seed results
    raw_results = []  # list of dicts

    # Dispatch all jobs to the process pool
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        future_to_job = {}
        for task_name, model_type, seed in jobs:
            future = pool.submit(
                _worker_run_model,
                task_name=task_name,
                task_def=TASK_DEFS[task_name],
                model_type=model_type,
                model_config=dict(model_configs[model_type]),
                n_train=scale["n_train"],
                n_test=scale["n_test"],
                n_epochs=scale["n_epochs"],
                batch_size=scale["batch_size"],
                lr=scale["lr"],
                seed=seed,
            )
            future_to_job[future] = (task_name, model_type, seed)

        for future in as_completed(future_to_job):
            task_name, model_type, seed = future_to_job[future]
            completed += 1
            try:
                result = future.result()
            except Exception as e:
                result = {
                    "task": task_name, "model_type": model_type, "seed": seed,
                    "error": str(e),
                }

            raw_results.append(result)

            if "error" in result:
                print(
                    f"  [{completed}/{total_jobs}] ERROR  {task_name:>20}/{model_type:<20} seed={seed} "
                    f"{result['error']}"
                )
            else:
                acc_str = f"best={result['best_test_acc']:.4f}"
                elapsed_str = f"{result.get('elapsed_seconds', 0):.0f}s"
                print(
                    f"  [{completed}/{total_jobs}] {task_name:>20}/{model_type:<20} seed={seed} "
                    f"{acc_str}  ({elapsed_str})"
                )

    total_elapsed = time.time() - start_time

    # Aggregate by (task, model) across seeds
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in raw_results:
        if "error" not in r:
            grouped[(r["task"], r["model_type"])].append(r)

    results_by_task = {}
    for (task_name, model_type), seed_runs in grouped.items():
        if task_name not in results_by_task:
            results_by_task[task_name] = {
                "task_type": TASK_DEFS[task_name]["type"],
                "models": {},
            }
        if "data_stats" not in results_by_task[task_name]:
            results_by_task[task_name]["data_stats"] = seed_runs[0]["data_stats"]
        results_by_task[task_name]["models"][model_type] = _aggregate_seeds(seed_runs)

    # Store any errors
    for r in raw_results:
        if "error" in r:
            task_name = r["task"]
            model_type = r["model_type"]
            if task_name not in results_by_task:
                results_by_task[task_name] = {
                    "task_type": TASK_DEFS.get(task_name, {}).get("type", "unknown"),
                    "models": {},
                }
            if model_type not in results_by_task[task_name]["models"]:
                results_by_task[task_name]["models"][model_type] = {"error": r["error"]}

    # Metadata
    results_by_task["_metadata"] = {
        "research_scope": "historical_reproduction", "correction_commit": CORRECTION, "interpretation": ARCHIVE_LABEL,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(total_elapsed, 1),
        "scale": args.scale,
        "n_train": scale["n_train"],
        "n_test": scale["n_test"],
        "n_epochs": scale["n_epochs"],
        "batch_size": scale["batch_size"],
        "max_workers": max_workers,
        "cpu_count": cpu_count,
        "mem_gb": round(mem_gb, 1),
        "device": "cpu",
        "seeds": seeds,
        "n_seeds": args.n_seeds,
        "note": scale["note"],
    }

    # Save versioned results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results_by_task, f, indent=2)

    # Also write latest.json as a stable pointer for downstream tools
    latest_path = output_path.parent / "latest.json"
    with open(latest_path, "w") as f:
        json.dump(results_by_task, f, indent=2)

    # Summary
    print(f"\n{'=' * 70}")
    print(f"COMPLETE — {total_elapsed:.1f}s total  "
          f"({max_workers} workers, {cpu_count} CPUs, {args.scale} scale, {args.n_seeds} seeds)")
    print(f"Results: {output_path}")
    print(f"Latest:  {latest_path}")
    print(f"{'=' * 70}")

    # Summary table with mean ± CI
    header_tasks = [t for t in task_names if t in results_by_task]
    print(f"\n{'Model':<25} ", end="")
    for task in header_tasks:
        print(f"{task[:14]:>18}", end="")
    print()
    print("-" * (25 + 18 * len(header_tasks)))

    for model_type in model_names:
        print(f"  {model_type:<23} ", end="")
        for task in header_tasks:
            t = results_by_task.get(task, {})
            m = t.get("models", {}).get(model_type, {})
            if "best_test_acc_mean" in m:
                mean = m["best_test_acc_mean"]
                ci = m["best_test_acc_ci95"]
                print(f"  {mean:.3f}±{ci:.3f}", end="")
            elif "best_test_acc" in m:
                print(f"  {m['best_test_acc']:>11.4f}", end="")
            elif "error" in m:
                print(f"  {'ERROR':>11}", end="")
            else:
                print(f"  {'N/A':>11}", end="")
        print()

    return results_by_task


if __name__ == "__main__":
    main()
