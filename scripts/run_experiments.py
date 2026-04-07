#!/usr/bin/env python3
"""Run benchmark experiments across all task families and models.

Generates data, trains models, evaluates across splits, and stores all
results in reports/experiment_results.json for analysis.

This script runs small-scale experiments suitable for validation:
- 100 train / 50 test examples per split
- 10 epochs per model
- All 4 model types on all 6 task families (IID split)
"""

import json
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from torch.utils.data import DataLoader

from src.generators.tree_parity import TreeParityGenerator, TreeParityConfig
from src.generators.segmented_addition import SegmentedAdditionGenerator, SegmentedAdditionConfig
from src.generators.tree_formula import TreeFormulaGenerator, TreeFormulaConfig
from src.generators.sparse_certificate import SparseCertificateGenerator, SparseCertConfig
from src.generators.crossblock_match import CrossBlockMatchGenerator, CrossBlockMatchConfig
from src.generators.global_hash import GlobalHashGenerator, GlobalHashConfig
from src.training.dataset import SimpleTokenizer, BenchmarkDataset, OracleHTNDataset
from src.training.train import build_model, train_epoch, evaluate


def generate_task_data(task_name, gen, n_train=100, n_test=50, seed=42):
    """Generate train/test data for a task."""
    train = gen.generate_dataset("train", n_train, base_seed=seed)
    test = gen.generate_dataset("test", n_test, base_seed=seed + 100000)

    # Verify all examples
    for ex in train + test:
        if not gen.verify(ex):
            raise ValueError(f"Verification failed for {task_name}")

    # Label distribution
    train_labels = [ex.target for ex in train]
    test_labels = [ex.target for ex in test]

    return {
        "train": train,
        "test": test,
        "stats": {
            "n_train": len(train),
            "n_test": len(test),
            "train_label_dist": {str(k): int(v) for k, v in zip(*np.unique(train_labels, return_counts=True))},
            "test_label_dist": {str(k): int(v) for k, v in zip(*np.unique(test_labels, return_counts=True))},
            "verification": "PASS (all examples verified)",
            "avg_input_len": float(np.mean([len(ex.input_text.split()) for ex in train])),
        }
    }


def run_model_experiment(model_type, train_data, test_data, tokenizer,
                         model_config, n_epochs=10, batch_size=32, lr=1e-3):
    """Train and evaluate a single model."""
    torch.set_num_threads(1)  # Prevent thread contention on CPU
    device = torch.device("cpu")

    # Build datasets
    if model_type == "htn_oracle":
        train_ds = OracleHTNDataset(train_data, tokenizer, max_seg_len=64, max_segments=16)
        test_ds = OracleHTNDataset(test_data, tokenizer, max_seg_len=64, max_segments=16)
    else:
        train_ds = BenchmarkDataset(train_data, tokenizer, max_len=512)
        test_ds = BenchmarkDataset(test_data, tokenizer, max_len=512)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Build model
    model = build_model(model_type, model_config).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    # Training loop
    history = []
    best_test_acc = 0.0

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

    return {
        "model_type": model_type,
        "param_count": param_count,
        "n_epochs": n_epochs,
        "best_test_acc": round(best_test_acc, 4),
        "final_train_acc": round(history[-1]["train_acc"], 4),
        "final_test_acc": round(history[-1]["test_acc"], 4),
        "final_train_loss": round(history[-1]["train_loss"], 4),
        "final_test_loss": round(history[-1]["test_loss"], 4),
        "history": history,
    }


def main():
    print("=" * 70)
    print("HAN SEPARATION BENCHMARK — FULL EXPERIMENT RUN")
    print("=" * 70)

    start_time = time.time()
    results = {}

    # Define task families
    tasks = {
        "tree_parity": {
            "generator": TreeParityGenerator(TreeParityConfig(
                num_blocks=4, block_size=8, num_relevant_per_block=3,
                distractor_type="random_bits", relevant_marker_mode="explicit"
            ), seed=42),
            "type": "positive",
        },
        "segmented_addition": {
            "generator": SegmentedAdditionGenerator(SegmentedAdditionConfig(
                total_bits=16, chunk_size=4, carry_density_mode="mixed"
            ), seed=42),
            "type": "positive",
        },
        "tree_formula": {
            "generator": TreeFormulaGenerator(TreeFormulaConfig(
                tree_depth=3, branching_factor=2, xor_fraction=0.3
            ), seed=42),
            "type": "positive",
        },
        "sparse_certificate": {
            "generator": SparseCertificateGenerator(SparseCertConfig(
                num_docs=8, num_relevant_docs=3, certificate_type="checksum",
                aggregator_rule="exists_k", aggregator_k=2
            ), seed=42),
            "type": "positive",
        },
        "crossblock_match": {
            "generator": CrossBlockMatchGenerator(CrossBlockMatchConfig(
                num_blocks=8, block_size=8, interaction_rule="popcount_mod3"
            ), seed=42),
            "type": "negative_control",
        },
        "global_hash": {
            "generator": GlobalHashGenerator(GlobalHashConfig(
                sequence_length=32, vocab_size=16, modulus=97
            ), seed=42),
            "type": "negative_control",
        },
    }

    # Model configs
    base_model_configs = {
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

    for task_name, task_info in tasks.items():
        print(f"\n{'='*60}")
        print(f"Task: {task_name} ({task_info['type']})")
        print(f"{'='*60}")

        gen = task_info["generator"]
        data = generate_task_data(task_name, gen, n_train=100, n_test=50)

        print(f"  Data: {data['stats']['n_train']} train, {data['stats']['n_test']} test")
        print(f"  Avg input length: {data['stats']['avg_input_len']:.0f} tokens")
        print(f"  Label dist (train): {data['stats']['train_label_dist']}")
        print(f"  Verification: {data['stats']['verification']}")

        # Build tokenizer
        tokenizer = SimpleTokenizer()
        tokenizer.build_vocab(data["train"] + data["test"])

        task_results = {
            "task_type": task_info["type"],
            "data_stats": {k: v for k, v in data["stats"].items()
                          if k != "train_label_dist" and k != "test_label_dist"},
            "train_label_dist": {str(k): int(v) for k, v in data["stats"]["train_label_dist"].items()},
            "test_label_dist": {str(k): int(v) for k, v in data["stats"]["test_label_dist"].items()},
            "vocab_size": tokenizer.vocab_size,
            "models": {},
        }

        for model_type, model_config in base_model_configs.items():
            print(f"\n  Training {model_type}...")
            config = dict(model_config)
            config["vocab_size"] = tokenizer.vocab_size

            try:
                model_result = run_model_experiment(
                    model_type, data["train"], data["test"], tokenizer,
                    config, n_epochs=10, batch_size=32, lr=1e-3,
                )
                task_results["models"][model_type] = model_result
                print(f"    Params: {model_result['param_count']:,}")
                print(f"    Best test acc: {model_result['best_test_acc']:.4f}")
                print(f"    Final: train_acc={model_result['final_train_acc']:.4f}, "
                      f"test_acc={model_result['final_test_acc']:.4f}")
            except Exception as e:
                print(f"    ERROR: {e}")
                task_results["models"][model_type] = {"error": str(e)}

        results[task_name] = task_results

    elapsed = time.time() - start_time

    # Save results
    results["_metadata"] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(elapsed, 1),
        "n_train": 100,
        "n_test": 50,
        "n_epochs": 10,
        "device": "cpu",
        "note": "Small-scale validation run. For publication, use larger datasets and more epochs.",
    }

    output_path = Path("reports/experiment_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*70}")
    print(f"EXPERIMENT COMPLETE — {elapsed:.1f}s elapsed")
    print(f"Results saved to: {output_path}")
    print(f"{'='*70}")

    # Print summary table
    print(f"\n{'Model':<25} ", end="")
    for task in tasks:
        print(f"{task[:12]:>13}", end="")
    print()
    print("-" * 105)

    for model_type in base_model_configs:
        print(f"  {model_type:<23} ", end="")
        for task in tasks:
            if task in results and model_type in results[task].get("models", {}):
                m = results[task]["models"][model_type]
                if "best_test_acc" in m:
                    print(f"{m['best_test_acc']:>13.4f}", end="")
                else:
                    print(f"{'ERROR':>13}", end="")
            else:
                print(f"{'N/A':>13}", end="")
        print()

    return results


if __name__ == "__main__":
    main()
