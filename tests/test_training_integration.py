"""Integration tests for the training pipeline.

Tests that the full pipeline (generate -> tokenize -> train -> evaluate)
works end-to-end for all model types, on a tiny scale.
"""

import json
import tempfile
from pathlib import Path

import pytest
import torch

from src.generators.tree_parity import TreeParityGenerator
from src.generators.crossblock_match import CrossBlockMatchGenerator
from src.training.dataset import SimpleTokenizer, BenchmarkDataset, OracleHTNDataset
from src.training.train import build_model, train_epoch, evaluate


@pytest.fixture
def tiny_tree_parity_data():
    """Generate a tiny dataset for integration tests."""
    gen = TreeParityGenerator(seed=42)
    train_exs = gen.generate_dataset("train", 32, base_seed=0)
    test_exs = gen.generate_dataset("test", 16, base_seed=1000)
    tok = SimpleTokenizer()
    tok.build_vocab(train_exs + test_exs)
    return train_exs, test_exs, tok


class TestBuildModel:
    def test_flat_transformer(self):
        m = build_model("flat_transformer", {"vocab_size": 64, "d_model": 32,
                                              "nhead": 2, "num_layers": 1})
        assert m is not None

    def test_flat_intermediate(self):
        m = build_model("flat_intermediate", {"vocab_size": 64, "d_model": 32,
                                               "nhead": 2, "num_layers": 1})
        assert m is not None

    def test_htn_oracle(self):
        m = build_model("htn_oracle", {"vocab_size": 64, "local_d_model": 32,
                                        "summary_dim": 16, "global_d_model": 32})
        assert m is not None

    def test_htn_learned(self):
        m = build_model("htn_learned", {"vocab_size": 64, "d_model": 32,
                                         "nhead": 2, "num_layers": 1,
                                         "summary_dim": 16, "max_segments": 4})
        assert m is not None

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError):
            build_model("nonexistent_model", {})


class TestTrainEpoch:
    """Test one epoch of training for each model type."""

    def test_flat_transformer_one_epoch(self, tiny_tree_parity_data):
        train_exs, _, tok = tiny_tree_parity_data
        ds = BenchmarkDataset(train_exs, tok, max_len=64)
        loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
        model = build_model("flat_transformer", {
            "vocab_size": tok.vocab_size, "d_model": 32, "nhead": 2,
            "num_layers": 1, "max_len": 64,
        })
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        metrics = train_epoch(model, loader, opt, torch.device("cpu"), "flat_transformer")
        assert "loss" in metrics
        assert "accuracy" in metrics
        assert 0 <= metrics["accuracy"] <= 1
        assert metrics["loss"] > 0

    def test_flat_intermediate_one_epoch(self, tiny_tree_parity_data):
        train_exs, _, tok = tiny_tree_parity_data
        ds = BenchmarkDataset(train_exs, tok, max_len=64)
        loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
        model = build_model("flat_intermediate", {
            "vocab_size": tok.vocab_size, "d_model": 32, "nhead": 2,
            "num_layers": 1, "max_len": 64, "num_intermediate_slots": 4,
        })
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        metrics = train_epoch(model, loader, opt, torch.device("cpu"), "flat_intermediate")
        assert metrics["loss"] > 0

    def test_htn_oracle_one_epoch(self, tiny_tree_parity_data):
        train_exs, _, tok = tiny_tree_parity_data
        ds = OracleHTNDataset(train_exs, tok, max_seg_len=32, max_segments=8)
        loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
        model = build_model("htn_oracle", {
            "vocab_size": tok.vocab_size, "local_d_model": 32, "local_nhead": 2,
            "local_num_layers": 1, "summary_dim": 16,
            "global_d_model": 32, "global_nhead": 2, "global_num_layers": 1,
            "max_local_len": 32, "max_segments": 8,
        })
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        metrics = train_epoch(model, loader, opt, torch.device("cpu"), "htn_oracle")
        assert metrics["loss"] > 0

    def test_htn_learned_one_epoch(self, tiny_tree_parity_data):
        train_exs, _, tok = tiny_tree_parity_data
        ds = BenchmarkDataset(train_exs, tok, max_len=64)
        loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
        model = build_model("htn_learned", {
            "vocab_size": tok.vocab_size, "d_model": 32, "nhead": 2,
            "num_layers": 1, "summary_dim": 16, "max_segments": 4,
            "global_d_model": 32, "global_nhead": 2, "global_num_layers": 1,
            "max_len": 64,
        })
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        metrics = train_epoch(model, loader, opt, torch.device("cpu"), "htn_learned")
        assert metrics["loss"] > 0


class TestEvaluate:
    def test_evaluate_flat(self, tiny_tree_parity_data):
        _, test_exs, tok = tiny_tree_parity_data
        ds = BenchmarkDataset(test_exs, tok, max_len=64)
        loader = torch.utils.data.DataLoader(ds, batch_size=8)
        model = build_model("flat_transformer", {
            "vocab_size": tok.vocab_size, "d_model": 32, "nhead": 2,
            "num_layers": 1, "max_len": 64,
        })
        metrics = evaluate(model, loader, torch.device("cpu"), "flat_transformer")
        assert "loss" in metrics
        assert "accuracy" in metrics
        assert 0 <= metrics["accuracy"] <= 1

    def test_evaluate_oracle_han(self, tiny_tree_parity_data):
        _, test_exs, tok = tiny_tree_parity_data
        ds = OracleHTNDataset(test_exs, tok, max_seg_len=32, max_segments=8)
        loader = torch.utils.data.DataLoader(ds, batch_size=8)
        model = build_model("htn_oracle", {
            "vocab_size": tok.vocab_size, "local_d_model": 32, "local_nhead": 2,
            "local_num_layers": 1, "summary_dim": 16,
            "global_d_model": 32, "global_nhead": 2, "global_num_layers": 1,
            "max_local_len": 32, "max_segments": 8,
        })
        metrics = evaluate(model, loader, torch.device("cpu"), "htn_oracle")
        assert 0 <= metrics["accuracy"] <= 1


class TestMultiEpochLearning:
    """Verify that loss decreases over multiple epochs on a tiny dataset."""

    def test_loss_decreases_flat(self, tiny_tree_parity_data):
        train_exs, _, tok = tiny_tree_parity_data
        ds = BenchmarkDataset(train_exs, tok, max_len=64)
        # Seed for reproducibility — avoids flaky failures from unlucky
        # batch orderings on a tiny (32-example) dataset.
        torch.manual_seed(42)
        loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True)
        model = build_model("flat_transformer", {
            "vocab_size": tok.vocab_size, "d_model": 64, "nhead": 2,
            "num_layers": 2, "max_len": 64, "dropout": 0.0,
        })
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        losses = []
        for _ in range(10):
            m = train_epoch(model, loader, opt, torch.device("cpu"), "flat_transformer")
            losses.append(m["loss"])
        # The minimum loss across training should be below the initial loss.
        # Using min() instead of losses[-1] because the final epoch can be
        # slightly worse than the best epoch due to batch-shuffling noise.
        assert min(losses) < losses[0], \
            f"Loss did not decrease: first={losses[0]:.4f}, min={min(losses):.4f}"
