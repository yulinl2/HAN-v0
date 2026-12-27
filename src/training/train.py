"""Training loop for all models in the benchmark.

Motivation
----------
This module provides a unified training pipeline that handles all four
model architectures with appropriate data routing, loss computation,
and auxiliary supervision.

Architecture
------------
The training pipeline consists of:

1. **Model factory** (``build_model``) — Instantiates the correct model
   class from a string type name and config dict.  Supports
   ``flat_transformer``, ``flat_intermediate``, ``htn_oracle``, and
   ``htn_learned``.

2. **Training loop** (``train_epoch``) — One epoch of gradient descent:
   - Routes batches appropriately (flat models receive ``input_ids`` +
     ``attention_mask``; Oracle-HTN receives ``segment_ids`` +
     ``segment_masks`` + ``segment_count_mask``).
   - Computes main cross-entropy loss on final logits.
   - Optionally adds auxiliary intermediate loss for
     FlatTransformerIntermediate and Oracle-HTN (weighted 0.5x), masked
     to ignore -1 padding in intermediate targets.
   - Applies gradient clipping (max norm 1.0) for training stability.

3. **Evaluation** (``evaluate``) — Inference-only pass with
   ``@torch.no_grad()``.  Same batch routing as training but without
   gradient computation or auxiliary loss.

4. **Full pipeline** (``train``) — End-to-end experiment runner:
   - Loads JSONL data and builds tokeniser vocabulary.
   - Constructs the appropriate Dataset class (flat or oracle).
   - Trains with AdamW optimiser and cosine-annealing LR schedule.
   - Saves best model (by test accuracy), periodic checkpoints (every
     10 epochs), final model, training history, and config.

Design Decisions
----------------
* **Cosine annealing** — Smooth LR decay to zero, standard for
  transformer training.
* **Gradient clipping** — Max norm 1.0 prevents instability from the
  Gumbel-softmax sampling in Learned-HTN.
* **Auxiliary loss weight 0.5** — Balances the main task signal with
  intermediate supervision without overwhelming the primary objective.
* **No data augmentation** — The benchmark controls data variation
  through generator parameters; augmentation would confound results.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from ..research_scope import require_historical_cli
if __name__ == "__main__":
    require_historical_cli()

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..generators.base import Example
from ..metrics.accuracy import accuracy_from_logits, exact_match
from .dataset import BenchmarkDataset, OracleHTNDataset, SimpleTokenizer


def build_model(model_type: str, config: dict) -> nn.Module:
    """Instantiate a model from a type string and config dict.

    Supported types: "flat_transformer", "flat_intermediate",
    "htn_oracle", "htn_learned".  Raises ValueError for unknown types.
    The config dict is passed as **kwargs to the model constructor.
    """
    if model_type == "flat_transformer":
        from ..models.flat_transformer import FlatTransformer
        return FlatTransformer(**config)
    elif model_type == "flat_intermediate":
        from ..models.flat_intermediate import FlatTransformerIntermediate
        return FlatTransformerIntermediate(**config)
    elif model_type == "htn_oracle":
        from ..models.htn_oracle import OracleHTN
        return OracleHTN(**config)
    elif model_type == "htn_learned":
        from ..models.htn_learned import LearnedHTN
        return LearnedHTN(**config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def load_examples(path: str | Path) -> list[Example]:
    """Load examples from JSONL."""
    examples = []
    with open(path) as f:
        for line in f:
            examples.append(Example.from_dict(json.loads(line)))
    return examples


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    model_type: str,
    epoch: int = 0,
    n_epochs: int = 40,
) -> dict[str, float]:
    """Run one training epoch and return loss and accuracy.

    Handles batch routing for both flat models (input_ids + mask) and
    Oracle-HTN (segment_ids + segment_masks + segment_count_mask).
    Adds auxiliary intermediate loss (weight 0.5) for flat_intermediate,
    htn_oracle, and htn_learned when intermediate targets are available.
    Applies gradient clipping (max norm 1.0).
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in tqdm(dataloader, desc="Training", leave=False, disable=os.environ.get("TQDM_DISABLE")):
        optimizer.zero_grad()

        if model_type in ("htn_oracle",):
            segment_ids = batch["segment_ids"].to(device)
            segment_masks = batch["segment_masks"].to(device)
            segment_count_mask = batch["segment_count_mask"].to(device)
            targets = batch["target"].to(device)

            out = model(segment_ids, segment_masks, segment_count_mask)
            logits = out["logits"]
            loss = nn.functional.cross_entropy(logits, targets)

            # Add local loss if available
            if "local_logits" in out and "intermediate_targets" in batch:
                int_targets = batch["intermediate_targets"].to(device)
                local_logits = out["local_logits"]
                bs, ns, nc = local_logits.shape
                flat_logits = local_logits.reshape(-1, nc)
                flat_targets = int_targets[:, :ns].reshape(-1)
                valid = flat_targets >= 0
                if valid.any():
                    local_loss = nn.functional.cross_entropy(flat_logits[valid], flat_targets[valid])
                    loss = loss + 0.5 * local_loss
        else:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["target"].to(device)

            # Temperature annealing for htn_learned: 1.0 -> 0.1
            if model_type == "htn_learned":
                tau = max(0.1, 1.0 * (0.9 ** epoch))
                out = model(input_ids, attention_mask, tau=tau)
            else:
                out = model(input_ids, attention_mask)
            logits = out["logits"]
            loss = nn.functional.cross_entropy(logits, targets)

            # Intermediate loss for flat_intermediate
            if model_type == "flat_intermediate" and "intermediate_logits" in out:
                int_targets = batch["intermediate_targets"].to(device)
                int_logits = out["intermediate_logits"]
                bs, ns, nc = int_logits.shape
                flat_logits = int_logits.reshape(-1, nc)
                flat_targets = int_targets[:, :ns].reshape(-1)
                valid = flat_targets >= 0
                if valid.any():
                    aux_loss = nn.functional.cross_entropy(flat_logits[valid], flat_targets[valid])
                    loss = loss + 0.5 * aux_loss

            # Auxiliary loss + load balance for htn_learned
            if model_type == "htn_learned":
                # Hungarian-matched local prediction loss: find the best
                # permutation between model segments and block targets,
                # so the model can discover any block→segment mapping.
                if "local_logits" in out and "intermediate_targets" in batch:
                    from scipy.optimize import linear_sum_assignment
                    int_targets = batch["intermediate_targets"].to(device)
                    local_logits = out["local_logits"]  # (bs, n_segs, n_classes)
                    bs, n_segs, nc = local_logits.shape
                    n_tgt = int_targets.shape[1]

                    matched_loss = torch.tensor(0.0, device=device)
                    n_matched = 0
                    for b in range(bs):
                        valid_tgts = []
                        for j in range(min(n_tgt, n_segs)):
                            if int_targets[b, j].item() >= 0:
                                valid_tgts.append(j)
                        if not valid_tgts:
                            continue
                        # Cost matrix: CE of each (segment, target) pair
                        cost = torch.zeros(n_segs, len(valid_tgts))
                        for si in range(n_segs):
                            for ti_idx, ti in enumerate(valid_tgts):
                                tgt_val = int_targets[b, ti]
                                cost[si, ti_idx] = nn.functional.cross_entropy(
                                    local_logits[b, si].unsqueeze(0), tgt_val.unsqueeze(0)
                                )
                        # Hungarian matching
                        row_ind, col_ind = linear_sum_assignment(cost.detach().cpu().numpy())
                        for r, c in zip(row_ind, col_ind):
                            matched_loss = matched_loss + cost[r, c]
                            n_matched += 1
                    if n_matched > 0:
                        loss = loss + 0.5 * (matched_loss / n_matched)

                # Load-balancing loss: prevent segment mode collapse
                if "load_balance_loss" in out:
                    loss = loss + 0.1 * out["load_balance_loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * targets.size(0)
        preds = logits.argmax(dim=-1)
        total_correct += (preds == targets).sum().item()
        total_samples += targets.size(0)

    return {
        "loss": total_loss / max(total_samples, 1),
        "accuracy": total_correct / max(total_samples, 1),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    model_type: str,
) -> dict[str, float]:
    """Evaluate the model on a dataset (no gradient computation).

    Returns loss and accuracy.  Uses the same batch routing logic as
    ``train_epoch`` but without backward passes or optimiser steps.
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in tqdm(dataloader, desc="Evaluating", leave=False, disable=os.environ.get("TQDM_DISABLE")):
        if model_type in ("htn_oracle",):
            segment_ids = batch["segment_ids"].to(device)
            segment_masks = batch["segment_masks"].to(device)
            segment_count_mask = batch["segment_count_mask"].to(device)
            targets = batch["target"].to(device)
            out = model(segment_ids, segment_masks, segment_count_mask)
        else:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["target"].to(device)
            out = model(input_ids, attention_mask)

        logits = out["logits"]
        loss = nn.functional.cross_entropy(logits, targets)

        total_loss += loss.item() * targets.size(0)
        preds = logits.argmax(dim=-1)
        total_correct += (preds == targets).sum().item()
        total_samples += targets.size(0)

    return {
        "loss": total_loss / max(total_samples, 1),
        "accuracy": total_correct / max(total_samples, 1),
    }


def train(
    model_type: str,
    train_path: str,
    test_path: str,
    model_config: dict,
    output_dir: str,
    num_epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    device_str: str = "auto",
    max_len: int = 1024,
    encode_mode: str = "word",
):
    """Full end-to-end training pipeline.

    Loads data, builds tokeniser and datasets, trains the model with
    AdamW + cosine annealing, evaluates every epoch, saves best/periodic
    checkpoints and training history.

    Saves to ``output_dir``:
    - ``tokenizer.json`` — Vocabulary mapping.
    - ``best_model.pt`` — Checkpoint with highest test accuracy.
    - ``checkpoint_epoch{N}.pt`` — Periodic snapshots every 10 epochs.
    - ``final_model.pt`` — Last-epoch checkpoint.
    - ``history.json`` — Per-epoch train/test loss, accuracy, and LR.
    - ``config.json`` — Model type and config for reproducibility.
    """
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load data
    train_examples = load_examples(train_path)
    test_examples = load_examples(test_path)

    # Build tokenizer
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(train_examples + test_examples)
    tokenizer.save(output_path / "tokenizer.json")

    model_config["vocab_size"] = tokenizer.vocab_size

    # Build datasets
    if model_type == "htn_oracle":
        train_dataset = OracleHTNDataset(train_examples, tokenizer, encode_mode=encode_mode)
        test_dataset = OracleHTNDataset(test_examples, tokenizer, encode_mode=encode_mode)
    else:
        train_dataset = BenchmarkDataset(train_examples, tokenizer, max_len, encode_mode)
        test_dataset = BenchmarkDataset(test_examples, tokenizer, max_len, encode_mode)

    # Determine DataLoader num_workers:
    # - TRAIN_NUM_WORKERS env var overrides everything.
    # - Default to 0 in multi-process environments (distributed or parallel
    #   script runs) to avoid CPU/process oversubscription.
    # - Otherwise use a small heuristic for single-process runs.
    def _safe_int_env(name: str, default: int) -> int:
        """Return int value of env var, falling back to default on missing/invalid."""
        raw = os.getenv(name)
        if raw is None:
            return default
        try:
            return int(raw)
        except ValueError:
            raise ValueError(
                f"Environment variable {name!r} must be an integer, got {raw!r}"
            )

    env_num_workers = os.getenv("TRAIN_NUM_WORKERS")
    if env_num_workers is not None:
        dl_workers = max(0, _safe_int_env("TRAIN_NUM_WORKERS", 0))
    else:
        world_size = max(
            _safe_int_env("WORLD_SIZE", 1),
            _safe_int_env("LOCAL_WORLD_SIZE", 1),
            _safe_int_env("SLURM_NTASKS", 1),
        )
        multi_process = os.getenv("TRAIN_MULTI_PROCESS", "").lower() in {"1", "true", "yes", "on"}
        if world_size > 1 or multi_process:
            dl_workers = 0
        else:
            dl_workers = min(2, max(0, (os.cpu_count() or 1) - 1))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=dl_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=dl_workers)

    # Build model
    model = build_model(model_type, model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    print(f"Model: {model_type}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Train: {len(train_dataset)} | Test: {len(test_dataset)}")
    print(f"Device: {device}")

    # Training loop
    best_acc = 0.0
    history = []

    for epoch in range(num_epochs):
        train_metrics = train_epoch(model, train_loader, optimizer, device, model_type,
                                    epoch=epoch, n_epochs=num_epochs)
        test_metrics = evaluate(model, test_loader, device, model_type)
        scheduler.step()

        epoch_results = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["accuracy"],
            "test_loss": test_metrics["loss"],
            "test_acc": test_metrics["accuracy"],
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(epoch_results)

        print(
            f"Epoch {epoch:3d} | "
            f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.4f} | "
            f"Test Loss: {test_metrics['loss']:.4f} Acc: {test_metrics['accuracy']:.4f}"
        )

        if test_metrics["accuracy"] > best_acc:
            best_acc = test_metrics["accuracy"]
            torch.save(model.state_dict(), output_path / "best_model.pt")

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), output_path / f"checkpoint_epoch{epoch}.pt")

    # Save final model and history
    torch.save(model.state_dict(), output_path / "final_model.pt")
    with open(output_path / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(output_path / "config.json", "w") as f:
        json.dump({"model_type": model_type, "model_config": model_config}, f, indent=2)

    print(f"\nBest test accuracy: {best_acc:.4f}")
    return history


def main():
    require_historical_cli()
    parser = argparse.ArgumentParser(description="Train a benchmark model")
    parser.add_argument("--model", type=str, required=True,
                        choices=["flat_transformer", "flat_intermediate", "htn_oracle", "htn_learned"])
    parser.add_argument("--train-data", type=str, required=True)
    parser.add_argument("--test-data", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="results/")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    model_config = {
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.num_layers,
    }

    train(
        model_type=args.model,
        train_path=args.train_data,
        test_path=args.test_data,
        model_config=model_config,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_str=args.device,
        max_len=args.max_len,
    )


if __name__ == "__main__":
    main()
