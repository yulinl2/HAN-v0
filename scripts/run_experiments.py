#!/usr/bin/env python3
"""Run benchmark experiments across all task families and models.

Generates data, trains models, evaluates across splits, and stores all
results in reports/experiment_results.json for analysis.

Supports three scale presets:
- small:  100 train / 50 test / 10 epochs   (quick validation, ~2 min)
- medium: 1000 train / 200 test / 30 epochs (reasonable signal, ~15 min)
- full:   5000 train / 1000 test / 50 epochs (publication-quality separations)

Adaptive parallelism:
- Auto-detects CPU cores and available memory.
- Dispatches independent (task, model) training runs across a process pool.
- Each worker pins to 1 PyTorch thread to avoid cross-process contention.
- Adjustable via --max-workers (default: auto).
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

import numpy as np


# ---------------------------------------------------------------------------
# Scale presets
# ---------------------------------------------------------------------------

SCALE_PRESETS = {
    "small": {
        "n_train": 100, "n_test": 50, "n_epochs": 10,
        "batch_size": 32, "lr": 1e-3,
        "note": "Quick validation run.",
    },
    "medium": {
        "n_train": 1000, "n_test": 200, "n_epochs": 30,
        "batch_size": 64, "lr": 1e-3,
        "note": "Moderate run with reasonable signal.",
    },
    "full": {
        "n_train": 5000, "n_test": 1000, "n_epochs": 50,
        "batch_size": 64, "lr": 1e-3,
        "note": "Publication-quality. Expect clear separations.",
    },
}

# ---------------------------------------------------------------------------
# Model configs — larger for full scale
# ---------------------------------------------------------------------------

MODEL_CONFIGS_SMALL = {
    "flat_transformer": {
        "d_model": 64, "nhead": 4, "num_layers": 2,
        "dim_feedforward": 128, "num_classes": 2, "max_len": 512,
        "dropout": 0.1, "pooling": "cls",
    },
    "flat_intermediate": {
        "d_model": 64, "nhead": 4, "num_layers": 2,
        "dim_feedforward": 128, "num_classes": 2, "max_len": 512,
        "dropout": 0.1, "pooling": "cls",
        "num_intermediate_slots": 8, "intermediate_classes": 2,
        "intermediate_loss_weight": 0.5,
    },
    "htn_oracle": {
        "local_d_model": 32, "local_nhead": 2, "local_num_layers": 1,
        "local_dim_feedforward": 64, "summary_dim": 16,
        "global_d_model": 32, "global_nhead": 2, "global_num_layers": 1,
        "global_dim_feedforward": 64, "num_classes": 2,
        "max_local_len": 64, "max_segments": 16, "dropout": 0.1,
    },
    "htn_learned": {
        "d_model": 64, "nhead": 4, "num_layers": 1,
        "dim_feedforward": 128, "summary_dim": 16, "max_segments": 8,
        "global_d_model": 32, "global_nhead": 2, "global_num_layers": 1,
        "global_dim_feedforward": 64, "num_classes": 2,
        "max_len": 512, "dropout": 0.1,
    },
}

MODEL_CONFIGS_FULL = {
    "flat_transformer": {
        "d_model": 128, "nhead": 4, "num_layers": 4,
        "dim_feedforward": 256, "num_classes": 2, "max_len": 1024,
        "dropout": 0.1, "pooling": "cls",
    },
    "flat_intermediate": {
        "d_model": 128, "nhead": 4, "num_layers": 4,
        "dim_feedforward": 256, "num_classes": 2, "max_len": 1024,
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


def _worker_run_model(
    task_name, task_def, model_type, model_config,
    n_train, n_test, n_epochs, batch_size, lr, seed,
):
    """Train and evaluate a single (task, model) pair.

    This function runs in a child process. It imports torch lazily,
    pins to 1 intra-op thread, and returns a serialisable result dict.
    """
    # Set thread limits via env vars BEFORE importing torch.
    # This is process-safe and idempotent (unlike torch.set_num_interop_threads
    # which can only be called once per process lifetime).
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    import torch
    from torch.utils.data import DataLoader

    torch.set_num_threads(1)
    device = torch.device("cpu")

    # Import project modules inside the worker to avoid pickling issues
    from src.training.dataset import SimpleTokenizer, BenchmarkDataset, OracleHTNDataset
    from src.training.train import build_model, train_epoch, evaluate

    # Build generator
    gen_cls = _import_class(task_def["gen_cls"])
    cfg_cls = _import_class(task_def["cfg_cls"])
    gen = gen_cls(cfg_cls(**task_def["cfg_kwargs"]), seed=seed)

    # Generate data
    train_data = gen.generate_dataset("train", n_train, base_seed=seed)
    test_data = gen.generate_dataset("test", n_test, base_seed=seed + 100000)

    # Verify
    for ex in train_data + test_data:
        if not gen.verify(ex):
            return {
                "task": task_name, "model_type": model_type,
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    # Train
    history = []
    best_test_acc = 0.0
    t0 = time.time()

    for epoch in range(n_epochs):
        train_metrics = train_epoch(model, train_loader, optimizer, device, model_type)
        test_metrics = evaluate(model, test_loader, device, model_type)
        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 4),
            "train_acc": round(train_metrics["accuracy"], 4),
            "test_loss": round(test_metrics["loss"], 4),
            "test_acc": round(test_metrics["accuracy"], 4),
        })
        best_test_acc = max(best_test_acc, test_metrics["accuracy"])

    elapsed = time.time() - t0

    # Data stats
    train_labels = [ex.target for ex in train_data]
    test_labels = [ex.target for ex in test_data]

    return {
        "task": task_name,
        "task_type": task_def["type"],
        "model_type": model_type,
        "param_count": param_count,
        "n_epochs": n_epochs,
        "best_test_acc": round(best_test_acc, 4),
        "final_train_acc": round(history[-1]["train_acc"], 4),
        "final_test_acc": round(history[-1]["test_acc"], 4),
        "final_train_loss": round(history[-1]["train_loss"], 4),
        "final_test_loss": round(history[-1]["test_loss"], 4),
        "history": history,
        "elapsed_seconds": round(elapsed, 1),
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
            "avg_input_len": float(
                np.mean([len(ex.input_text.split()) for ex in train_data])
            ),
            "vocab_size": tokenizer.vocab_size,
        },
    }


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main():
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
        "--output", type=str, default=None,
        help="Output JSON path (default: auto-versioned in reports/results/)",
    )
    args = parser.parse_args()

    scale = SCALE_PRESETS[args.scale]
    model_configs = MODEL_CONFIGS_FULL if args.scale == "full" else MODEL_CONFIGS_SMALL

    # Auto-generate versioned output path if not specified
    if args.output is None:
        timestamp = time.strftime("%Y%m%d")
        args.output = (
            f"reports/results/{timestamp}_{args.scale}"
            f"_{scale['n_train']}x{scale['n_test']}x{scale['n_epochs']}.json"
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

    # Build job list: every (task, model) pair
    jobs = []
    for task_name in task_names:
        if task_name not in TASK_DEFS:
            print(f"WARNING: Unknown task '{task_name}', skipping.")
            continue
        for model_type in model_names:
            if model_type not in model_configs:
                print(f"WARNING: Unknown model '{model_type}', skipping.")
                continue
            jobs.append((task_name, model_type))

    total_jobs = len(jobs)

    print("=" * 70)
    print("HAN SEPARATION BENCHMARK — PARALLEL EXPERIMENT RUN")
    print("=" * 70)
    print(f"  Scale:       {args.scale} ({scale['note']})")
    print(f"  Dataset:     {scale['n_train']} train / {scale['n_test']} test")
    print(f"  Epochs:      {scale['n_epochs']}")
    print(f"  CPUs:        {cpu_count}")
    print(f"  Memory:      {mem_gb:.1f} GB available")
    print(f"  Workers:     {max_workers} (parallel processes)")
    valid_tasks = len(set(t for t, _ in jobs))
    valid_models = len(set(m for _, m in jobs))
    print(f"  Jobs:        {total_jobs} ({valid_tasks} tasks x {valid_models} models)")
    print(f"  Seed:        {args.seed}")
    print("=" * 70)

    start_time = time.time()
    completed = 0
    results_by_task = {}

    # Dispatch all jobs to the process pool
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        future_to_job = {}
        for task_name, model_type in jobs:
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
                seed=args.seed,
            )
            future_to_job[future] = (task_name, model_type)

        for future in as_completed(future_to_job):
            task_name, model_type = future_to_job[future]
            completed += 1
            try:
                result = future.result()
            except Exception as e:
                result = {
                    "task": task_name, "model_type": model_type,
                    "error": str(e),
                }

            # Accumulate into per-task structure
            if task_name not in results_by_task:
                results_by_task[task_name] = {
                    "task_type": TASK_DEFS[task_name]["type"],
                    "models": {},
                }
            if "error" in result:
                results_by_task[task_name]["models"][model_type] = {
                    "error": result["error"],
                }
                print(
                    f"  [{completed}/{total_jobs}] ERROR  {task_name:>22}/{model_type:<22} "
                    f"{result['error']}"
                )
                continue

            # Store data stats once per task (first model to finish sets it)
            if "data_stats" not in results_by_task[task_name]:
                results_by_task[task_name]["data_stats"] = result["data_stats"]

            results_by_task[task_name]["models"][model_type] = {
                "param_count": result["param_count"],
                "n_epochs": result["n_epochs"],
                "best_test_acc": result["best_test_acc"],
                "final_train_acc": result["final_train_acc"],
                "final_test_acc": result["final_test_acc"],
                "final_train_loss": result["final_train_loss"],
                "final_test_loss": result["final_test_loss"],
                "history": result["history"],
                "elapsed_seconds": result["elapsed_seconds"],
            }

            acc_str = (
                f"best={result['best_test_acc']:.4f}"
                if "best_test_acc" in result
                else "ERROR"
            )
            elapsed_str = f"{result.get('elapsed_seconds', 0):.0f}s"
            print(
                f"  [{completed}/{total_jobs}] {task_name:>22}/{model_type:<22} "
                f"{acc_str}  ({elapsed_str})"
            )

    total_elapsed = time.time() - start_time

    # Metadata
    results_by_task["_metadata"] = {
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
        "seed": args.seed,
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
          f"({max_workers} workers, {cpu_count} CPUs, {args.scale} scale)")
    print(f"Results: {output_path}")
    print(f"Latest:  {latest_path}")
    print(f"{'=' * 70}")

    # Summary table
    print(f"\n{'Model':<25} ", end="")
    for task in task_names:
        print(f"{task[:14]:>15}", end="")
    print()
    print("-" * (25 + 15 * len(task_names)))

    for model_type in model_names:
        print(f"  {model_type:<23} ", end="")
        for task in task_names:
            t = results_by_task.get(task, {})
            m = t.get("models", {}).get(model_type, {})
            if "best_test_acc" in m:
                print(f"{m['best_test_acc']:>15.4f}", end="")
            elif "error" in m:
                print(f"{'ERROR':>15}", end="")
            else:
                print(f"{'N/A':>15}", end="")
        print()

    return results_by_task


if __name__ == "__main__":
    main()
