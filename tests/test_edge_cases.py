"""Edge-case tests derived from code audit.

These test boundary conditions, input validation, and corner cases
identified by automated code review.
"""

import pytest

from src.generators.tree_parity import TreeParityGenerator, TreeParityConfig
from src.generators.segmented_addition import SegmentedAdditionGenerator, SegmentedAdditionConfig
from src.generators.tree_formula import TreeFormulaGenerator, TreeFormulaConfig
from src.generators.sparse_certificate import SparseCertificateGenerator, SparseCertConfig
from src.generators.crossblock_match import CrossBlockMatchGenerator, CrossBlockMatchConfig
from src.generators.global_hash import GlobalHashGenerator, GlobalHashConfig


# ═══════════════════════════════════════════════════════════════════════════
# Input Validation
# ═══════════════════════════════════════════════════════════════════════════

class TestInputValidation:
    def test_tree_parity_relevant_exceeds_block_size(self):
        with pytest.raises(ValueError, match="num_relevant_per_block"):
            TreeParityConfig(num_blocks=4, block_size=4, num_relevant_per_block=5)

    def test_tree_parity_zero_blocks(self):
        with pytest.raises(ValueError, match="num_blocks"):
            TreeParityConfig(num_blocks=0)

    def test_tree_parity_zero_block_size(self):
        with pytest.raises(ValueError, match="block_size"):
            TreeParityConfig(block_size=0)

    def test_segmented_addition_zero_bits(self):
        with pytest.raises(ValueError, match="total_bits"):
            SegmentedAdditionConfig(total_bits=0)

    def test_segmented_addition_zero_chunk(self):
        with pytest.raises(ValueError, match="chunk_size"):
            SegmentedAdditionConfig(chunk_size=0)

    def test_sparse_cert_relevant_exceeds_docs(self):
        with pytest.raises(ValueError, match="num_relevant_docs"):
            SparseCertConfig(num_docs=4, num_relevant_docs=5)


# ═══════════════════════════════════════════════════════════════════════════
# Tree Parity Edge Cases
# ═══════════════════════════════════════════════════════════════════════════

class TestTreeParityEdgeCases:
    def test_all_relevant_no_distractors(self):
        """Block where every token is relevant (num_relevant == block_size)."""
        cfg = TreeParityConfig(num_blocks=4, block_size=4, num_relevant_per_block=4)
        gen = TreeParityGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 20, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_single_relevant_per_block(self):
        """Minimum relevant bits per block."""
        cfg = TreeParityConfig(num_blocks=4, block_size=8, num_relevant_per_block=1)
        gen = TreeParityGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 20, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)
            # Single bit parity = the bit itself
            for bp, bits in zip(
                ex.intermediate_targets["block_parities"],
                ex.verifier_info["block_relevant_bits"]
            ):
                assert bp == bits[0]

    def test_branching_factor_3(self):
        """Non-binary tree."""
        cfg = TreeParityConfig(num_blocks=9, block_size=4,
                               num_relevant_per_block=2, tree_branching_factor=3)
        gen = TreeParityGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 20, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_hidden_rule_mode_correctness(self):
        """Hidden-rule mode should still produce verifiable examples."""
        cfg = TreeParityConfig(num_blocks=4, block_size=8,
                               num_relevant_per_block=3,
                               relevant_marker_mode="hidden-rule")
        gen = TreeParityGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 50, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_large_block_size(self):
        """Large blocks with many distractors."""
        cfg = TreeParityConfig(num_blocks=2, block_size=64, num_relevant_per_block=3)
        gen = TreeParityGenerator(cfg, seed=42)
        ex = gen.generate_one()
        assert gen.verify(ex)


# ═══════════════════════════════════════════════════════════════════════════
# Segmented Addition Edge Cases
# ═══════════════════════════════════════════════════════════════════════════

class TestSegmentedAdditionEdgeCases:
    def test_chunk_larger_than_total(self):
        """Chunk size exceeding total bits (should pad to single chunk)."""
        cfg = SegmentedAdditionConfig(total_bits=4, chunk_size=8)
        gen = SegmentedAdditionGenerator(cfg, seed=42)
        ex = gen.generate_one()
        assert gen.verify(ex)

    def test_non_divisible_chunk(self):
        """total_bits not divisible by chunk_size."""
        cfg = SegmentedAdditionConfig(total_bits=15, chunk_size=4)
        gen = SegmentedAdditionGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 50, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_max_carry_all_ones(self):
        """Both numbers all 1s: maximum carry propagation."""
        cfg = SegmentedAdditionConfig(total_bits=8, chunk_size=4,
                                      carry_density_mode="high")
        gen = SegmentedAdditionGenerator(cfg, seed=42)
        # Generate many and check all verify
        ds = gen.generate_dataset("test", 50, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_large_total_bits(self):
        """256-bit addition: carry-out target should be 0 or 1."""
        cfg = SegmentedAdditionConfig(total_bits=256, chunk_size=8)
        gen = SegmentedAdditionGenerator(cfg, seed=42)
        ex = gen.generate_one()
        assert gen.verify(ex)
        assert ex.target in ("0", "1"), f"Expected binary target, got: {ex.target}"


# ═══════════════════════════════════════════════════════════════════════════
# Tree Formula Edge Cases
# ═══════════════════════════════════════════════════════════════════════════

class TestTreeFormulaEdgeCases:
    def test_xor_only_gate_set(self):
        """Only XOR gates available."""
        cfg = TreeFormulaConfig(tree_depth=3, gate_set=["XOR"], xor_fraction=1.0)
        gen = TreeFormulaGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 20, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_single_gate_and_or(self):
        """Only AND and OR gates."""
        cfg = TreeFormulaConfig(tree_depth=2, gate_set=["AND", "OR"], xor_fraction=0.0)
        gen = TreeFormulaGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 20, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_branching_factor_1_chain(self):
        """Degenerate chain tree (branching=1)."""
        cfg = TreeFormulaConfig(tree_depth=4, branching_factor=1)
        gen = TreeFormulaGenerator(cfg, seed=42)
        ex = gen.generate_one()
        assert gen.verify(ex)
        # Should have only 1 leaf (chain of gates on single input)
        assert ex.meta["num_leaves"] == 1

    def test_deep_tree(self):
        """Deep tree (depth 6, bf 2 = 64 leaves)."""
        cfg = TreeFormulaConfig(tree_depth=6, branching_factor=2)
        gen = TreeFormulaGenerator(cfg, seed=42)
        ex = gen.generate_one()
        assert gen.verify(ex)
        assert ex.meta["num_leaves"] == 64


# ═══════════════════════════════════════════════════════════════════════════
# Sparse Certificate Edge Cases
# ═══════════════════════════════════════════════════════════════════════════

class TestSparseCertEdgeCases:
    def test_single_doc(self):
        """Minimum number of documents."""
        cfg = SparseCertConfig(num_docs=1, num_relevant_docs=1)
        gen = SparseCertificateGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 20, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_zero_relevant_docs(self):
        """No relevant documents."""
        cfg = SparseCertConfig(num_docs=8, num_relevant_docs=0)
        gen = SparseCertificateGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 20, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)
            # With 0 max relevant docs, target should always be FALSE for exists_k>=1
            if cfg.aggregator_k >= 1:
                assert ex.target == "FALSE"

    def test_all_docs_relevant(self):
        """All documents contain valid certificates."""
        cfg = SparseCertConfig(num_docs=4, num_relevant_docs=4)
        gen = SparseCertificateGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 20, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_high_fake_ratio(self):
        """Nearly all non-relevant docs have fake certs."""
        cfg = SparseCertConfig(num_docs=16, num_relevant_docs=2, fake_cert_ratio=0.9)
        gen = SparseCertificateGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 30, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_consistency_aggregator(self):
        """Consistency rule with multiple cert types."""
        cfg = SparseCertConfig(num_docs=8, num_relevant_docs=3,
                               aggregator_rule="consistency")
        gen = SparseCertificateGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 30, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)


# ═══════════════════════════════════════════════════════════════════════════
# Cross-Block Match Edge Cases
# ═══════════════════════════════════════════════════════════════════════════

class TestCrossBlockEdgeCases:
    def test_two_blocks_minimum(self):
        """Minimum matching: 1 pair."""
        cfg = CrossBlockMatchConfig(num_blocks=2, block_size=4)
        gen = CrossBlockMatchGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 20, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_large_blocks(self):
        """Large block size."""
        cfg = CrossBlockMatchConfig(num_blocks=4, block_size=64)
        gen = CrossBlockMatchGenerator(cfg, seed=42)
        ex = gen.generate_one()
        assert gen.verify(ex)

    def test_many_blocks(self):
        """Many blocks."""
        cfg = CrossBlockMatchConfig(num_blocks=32, block_size=4)
        gen = CrossBlockMatchGenerator(cfg, seed=42)
        ex = gen.generate_one()
        assert gen.verify(ex)
        assert len(ex.verifier_info["matching"]) == 16  # 32/2 pairs


# ═══════════════════════════════════════════════════════════════════════════
# Global Hash Edge Cases
# ═══════════════════════════════════════════════════════════════════════════

class TestGlobalHashEdgeCases:
    def test_modulus_1(self):
        """Modulus 1: all states reduce to 0."""
        cfg = GlobalHashConfig(sequence_length=8, modulus=1, accept_set_size=1)
        gen = GlobalHashGenerator(cfg, seed=42)
        ex = gen.generate_one()
        assert gen.verify(ex)
        assert ex.intermediate_targets["final_state"] == 0

    def test_vocab_size_1(self):
        """All tokens are 0."""
        cfg = GlobalHashConfig(sequence_length=8, vocab_size=1)
        gen = GlobalHashGenerator(cfg, seed=42)
        ex = gen.generate_one()
        assert gen.verify(ex)

    def test_A_equals_1(self):
        """Multiplication by 1 (identity)."""
        cfg = GlobalHashConfig(sequence_length=16, A=1)
        gen = GlobalHashGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 30, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_B_equals_0(self):
        """Position doesn't affect hash."""
        cfg = GlobalHashConfig(sequence_length=16, B=0)
        gen = GlobalHashGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 30, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_large_accept_set(self):
        """Accept set size close to modulus."""
        cfg = GlobalHashConfig(sequence_length=16, modulus=10, accept_set_size=8)
        gen = GlobalHashGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 30, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)
        # Most should be TRUE with large accept set
        true_count = sum(1 for ex in ds if ex.target == "TRUE")
        assert true_count > 15, f"Expected mostly TRUE, got {true_count}/30"


# ═══════════════════════════════════════════════════════════════════════════
# Cross-cutting: JSON serialization edge cases
# ═══════════════════════════════════════════════════════════════════════════

class TestSerializationEdgeCases:
    def test_special_characters_in_input(self):
        """Verify JSON handles special characters."""
        from src.generators.base import Example
        ex = Example("fam", "name", "train",
                     'input with "quotes" and \n newlines',
                     "1")
        js = ex.to_json()
        ex2 = Example.from_dict(__import__("json").loads(js))
        assert ex.input_text == ex2.input_text

    def test_large_intermediate_targets(self):
        """Many intermediate values."""
        from src.generators.base import Example
        ex = Example("fam", "name", "train", "input", "1",
                     intermediate_targets={"values": list(range(1000))})
        js = ex.to_json()
        ex2 = Example.from_dict(__import__("json").loads(js))
        assert len(ex2.intermediate_targets["values"]) == 1000

    def test_nested_oracle_structure(self):
        """Deeply nested oracle structure."""
        from src.generators.base import Example
        deep = {"a": {"b": {"c": {"d": [1, 2, 3]}}}}
        ex = Example("fam", "name", "train", "input", "1",
                     oracle_structure=deep)
        js = ex.to_json()
        ex2 = Example.from_dict(__import__("json").loads(js))
        assert ex2.oracle_structure["a"]["b"]["c"]["d"] == [1, 2, 3]
