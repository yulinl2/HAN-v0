"""Evaluation script for trained models across all data splits.

Motivation
----------
This module runs a trained checkpoint against multiple data splits
(IID, length extrapolation, noise extrapolation, structure extrapolation)
and produces a single ``eval_results.json`` file that is consumed by the
plotting modules.

Unlike the in-training ``evaluate()`` function in ``train.py`` (which
only computes loss and accuracy), this module:

1. Converts integer predictions back to string labels (using the inverse
   of ``target_map``) for ``exact_match`` computation.
2. Extracts per-example metadata (lengths, noise levels) from the
   ``Example`` objects for bucketed metrics.
3. Runs the full ``compute_all_metrics`` suite including length
   extrapolation accuracy, noise robustness curves, and intermediate
   state accuracy.

Usage
-----
The evaluation script is designed to be run from the command line::

    python -m src.training.evaluate \\
        --model flat_transformer \\
        --checkpoint results/flat_transformer/best_model.pt \\
        --data-dir data/tree_parity/ \\
        --output-dir results/eval/tree_parity/flat_transformer/

It automatically discovers all JSONL files in ``data-dir`` and evaluates
each as a separate split.  The tokeniser is loaded from the checkpoint
directory if available; otherwise, a new one is built from the evaluation
data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..research_scope import require_historical_cli
if __name__ == "__main__":
    require_historical_cli()

import torch
from torch.utils.data import DataLoader

from ..generators.base import Example
from ..metrics.accuracy import compute_all_metrics
from .dataset import BenchmarkDataset, OracleHTNDataset, SimpleTokenizer
from .train import build_model, load_examples


@torch.no_grad()
def run_evaluation(
    model_type: str,
    model_config: dict,
    checkpoint_path: str,
    data_paths: dict[str, str],
    output_dir: str,
    batch_size: int = 64,
    max_len: int = 1024,
    device_str: str = "auto",
    encode_mode: str = "word",
    tokenizer_path: str | None = None,
):
    """Run evaluation on multiple data splits."""
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load all examples for tokenizer
    all_examples = []
    for name, path in data_paths.items():
        all_examples.extend(load_examples(path))

    # Build or load tokenizer
    if tokenizer_path and Path(tokenizer_path).exists():
        tokenizer = SimpleTokenizer.load(tokenizer_path)
    else:
        tokenizer = SimpleTokenizer()
        tokenizer.build_vocab(all_examples)

    model_config["vocab_size"] = tokenizer.vocab_size

    # Load model
    model = build_model(model_type, model_config).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    results = {}
    target_map = {"0": 0, "1": 1, "FALSE": 0, "TRUE": 1}
    id_to_target = {v: k for k, v in target_map.items()}

    for split_name, data_path in data_paths.items():
        examples = load_examples(data_path)

        if model_type == "htn_oracle":
            dataset = OracleHTNDataset(examples, tokenizer, encode_mode=encode_mode)
        else:
            dataset = BenchmarkDataset(examples, tokenizer, max_len, encode_mode)

        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        all_preds = []
        all_targets = []
        all_lengths = []

        for batch in dataloader:
            if model_type == "htn_oracle":
                out = model(
                    batch["segment_ids"].to(device),
                    batch["segment_masks"].to(device),
                    batch["segment_count_mask"].to(device),
                )
            else:
                out = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                )

            preds = out["logits"].argmax(dim=-1).cpu().tolist()
            targets = batch["target"].tolist()
            lengths = batch.get("length", torch.zeros(len(targets))).tolist()

            all_preds.extend(preds)
            all_targets.extend(targets)
            all_lengths.extend(lengths)

        # Convert numeric predictions back to strings
        pred_strs = [id_to_target.get(p, str(p)) for p in all_preds]
        target_strs = [id_to_target.get(t, str(t)) for t in all_targets]

        # Get noise levels from examples if available
        noise_levels = []
        for ex in examples:
            nr = ex.meta.get("distractor_ratio", ex.meta.get("fake_cert_ratio", 0.0))
            noise_levels.append(nr)

        metrics = compute_all_metrics(
            pred_strs, target_strs,
            lengths=[int(l) for l in all_lengths] if any(all_lengths) else None,
            noise_levels=noise_levels if any(noise_levels) else None,
        )

        results[split_name] = metrics
        print(f"{split_name}: accuracy={metrics['accuracy']:.4f} (n={metrics['n_samples']})")

    # Save results
    with open(output_path / "eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


def main():
    require_historical_cli()
    parser = argparse.ArgumentParser(description="Evaluate a trained model")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="results/eval/")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_paths = {}
    for f in data_dir.glob("*.jsonl"):
        data_paths[f.stem] = str(f)

    # Load model config
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        model_config = cfg.get("model_config", {})
    else:
        model_config = {"d_model": 128, "nhead": 4, "num_layers": 4}

    tokenizer_path = str(Path(args.checkpoint).parent / "tokenizer.json")

    run_evaluation(
        model_type=args.model,
        model_config=model_config,
        checkpoint_path=args.checkpoint,
        data_paths=data_paths,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        device_str=args.device,
        tokenizer_path=tokenizer_path,
    )


if __name__ == "__main__":
    main()
