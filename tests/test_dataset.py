"""Unit tests for dataset/tokenizer pipeline."""

import json
import tempfile
from pathlib import Path

import pytest
import torch

from src.generators.base import Example
from src.generators.tree_parity import TreeParityGenerator
from src.generators.segmented_addition import SegmentedAdditionGenerator, SegmentedAdditionConfig
from src.generators.crossblock_match import CrossBlockMatchGenerator
from src.training.dataset import SimpleTokenizer, BenchmarkDataset, OracleHTNDataset


# ═══════════════════════════════════════════════════════════════════════════
# Test: SimpleTokenizer
# ═══════════════════════════════════════════════════════════════════════════

class TestSimpleTokenizer:
    def test_init_has_pad_unk(self):
        tok = SimpleTokenizer()
        assert tok.pad_id == 0
        assert tok.token_to_id["<PAD>"] == 0
        assert tok.token_to_id["<UNK>"] == 1

    def test_build_vocab(self):
        tok = SimpleTokenizer()
        exs = [Example("f", "n", "t", "hello world foo", "1")]
        tok.build_vocab(exs)
        assert "hello" in tok.token_to_id
        assert "world" in tok.token_to_id
        assert tok.vocab_size > 2

    def test_encode_decode_roundtrip(self):
        tok = SimpleTokenizer()
        exs = [Example("f", "n", "t", "R1 D0 R0 D1", "1")]
        tok.build_vocab(exs)
        ids = tok.encode("R1 D0 R0 D1")
        decoded = tok.decode(ids)
        assert decoded == "R1 D0 R0 D1"

    def test_unknown_token(self):
        tok = SimpleTokenizer()
        exs = [Example("f", "n", "t", "hello", "1")]
        tok.build_vocab(exs)
        ids = tok.encode("hello unknown_token_xyz")
        assert ids[1] == 1  # UNK

    def test_save_load_roundtrip(self):
        tok = SimpleTokenizer()
        exs = [Example("f", "n", "t", "R1 D0 R0", "0")]
        tok.build_vocab(exs)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        tok.save(path)
        tok2 = SimpleTokenizer.load(path)
        assert tok.token_to_id == tok2.token_to_id
        assert tok.vocab_size == tok2.vocab_size
        Path(path).unlink()

    def test_char_mode(self):
        tok = SimpleTokenizer()
        exs = [Example("f", "n", "t", "abc", "1")]
        tok.build_vocab(exs)
        ids = tok.encode("abc", mode="char")
        assert len(ids) == 3
        decoded = tok.decode(ids, mode="char")
        assert decoded == "abc"

    def test_empty_input(self):
        tok = SimpleTokenizer()
        ids = tok.encode("")
        assert ids == []

    def test_vocab_size_grows(self):
        tok = SimpleTokenizer()
        assert tok.vocab_size == 2  # PAD + UNK
        exs = [Example("f", "n", "t", "a b c", "1")]
        tok.build_vocab(exs)
        assert tok.vocab_size > 2


# ═══════════════════════════════════════════════════════════════════════════
# Test: BenchmarkDataset
# ═══════════════════════════════════════════════════════════════════════════

class TestBenchmarkDataset:
    def _make_dataset(self, n=10) -> tuple[BenchmarkDataset, list[Example]]:
        gen = TreeParityGenerator(seed=42)
        examples = gen.generate_dataset("train", n, base_seed=42)
        tok = SimpleTokenizer()
        tok.build_vocab(examples)
        ds = BenchmarkDataset(examples, tok, max_len=128)
        return ds, examples

    def test_length(self):
        ds, exs = self._make_dataset(20)
        assert len(ds) == 20

    def test_item_shapes(self):
        ds, _ = self._make_dataset()
        item = ds[0]
        assert item["input_ids"].shape == (128,)
        assert item["attention_mask"].shape == (128,)
        assert item["target"].shape == ()
        assert item["intermediate_targets"].shape == (32,)
        assert item["length"].shape == ()

    def test_target_values(self):
        ds, exs = self._make_dataset()
        for i in range(len(ds)):
            item = ds[i]
            assert item["target"].item() in (0, 1)

    def test_padding(self):
        ds, _ = self._make_dataset()
        item = ds[0]
        length = item["length"].item()
        # After length, should be pad tokens
        assert (item["input_ids"][length:] == 0).all()
        assert (item["attention_mask"][length:] == 0).all()
        assert (item["attention_mask"][:length] == 1).all()

    def test_intermediate_padding(self):
        ds, _ = self._make_dataset()
        item = ds[0]
        # Intermediate targets should have -1 padding
        inter = item["intermediate_targets"]
        # Some should be valid (0 or 1), rest -1
        valid = (inter >= 0).sum().item()
        assert valid > 0

    def test_target_map_bool(self):
        gen = CrossBlockMatchGenerator(seed=42)
        examples = gen.generate_dataset("train", 10, base_seed=42)
        tok = SimpleTokenizer()
        tok.build_vocab(examples)
        ds = BenchmarkDataset(examples, tok, max_len=128)
        # Targets are "0"/"1", should map correctly
        for i in range(len(ds)):
            item = ds[i]
            assert item["target"].item() in (0, 1)

    def test_from_jsonl(self):
        gen = TreeParityGenerator(seed=42)
        examples = gen.generate_dataset("train", 5, base_seed=42)
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, mode="w") as f:
            for ex in examples:
                f.write(ex.to_json() + "\n")
            path = f.name
        tok = SimpleTokenizer()
        tok.build_vocab(examples)
        ds = BenchmarkDataset.from_jsonl(path, tok, max_len=128)
        assert len(ds) == 5
        Path(path).unlink()


# ═══════════════════════════════════════════════════════════════════════════
# Test: OracleHTNDataset
# ═══════════════════════════════════════════════════════════════════════════

class TestOracleHTNDataset:
    def _make_dataset(self, n=10) -> tuple[OracleHTNDataset, list[Example]]:
        gen = TreeParityGenerator(seed=42)
        examples = gen.generate_dataset("train", n, base_seed=42)
        tok = SimpleTokenizer()
        tok.build_vocab(examples)
        ds = OracleHTNDataset(examples, tok, max_seg_len=64, max_segments=8)
        return ds, examples

    def test_length(self):
        ds, _ = self._make_dataset(15)
        assert len(ds) == 15

    def test_item_shapes(self):
        ds, _ = self._make_dataset()
        item = ds[0]
        assert item["segment_ids"].shape == (8, 64)
        assert item["segment_masks"].shape == (8, 64)
        assert item["segment_count_mask"].shape == (8,)
        assert item["target"].shape == ()
        assert item["intermediate_targets"].shape == (8,)

    def test_segment_count_mask(self):
        ds, exs = self._make_dataset()
        item = ds[0]
        # Tree parity with 4 blocks -> 4 active segments
        active = item["segment_count_mask"].sum().item()
        assert active == 4

    def test_segment_padding(self):
        ds, _ = self._make_dataset()
        item = ds[0]
        # Inactive segments should have all-zero masks
        scm = item["segment_count_mask"]
        for i in range(scm.shape[0]):
            if scm[i] == 0:
                assert (item["segment_masks"][i] == 0).all()

    def test_segmented_addition_segments(self):
        cfg = SegmentedAdditionConfig(total_bits=16, chunk_size=4, seed=42)
        gen = SegmentedAdditionGenerator(cfg, seed=42)
        examples = gen.generate_dataset("train", 5, base_seed=42)
        tok = SimpleTokenizer()
        tok.build_vocab(examples)
        ds = OracleHTNDataset(examples, tok, max_seg_len=32, max_segments=8)
        item = ds[0]
        assert item["segment_ids"].shape[0] == 8
        active = item["segment_count_mask"].sum().item()
        assert active > 0
