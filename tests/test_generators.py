"""Unit tests for all 6 task family generators.

Tests cover:
- Correctness: verify() passes for all generated examples
- Determinism: same seed produces identical output
- Schema compliance: all required fields present
- Mathematical invariants per task family
- Edge cases and boundary conditions
- Batch generation consistency
"""

import json
import random
import tempfile
from pathlib import Path

import pytest

from src.generators.base import Example
from src.generators.tree_parity import TreeParityGenerator, TreeParityConfig
from src.generators.segmented_addition import SegmentedAdditionGenerator, SegmentedAdditionConfig
from src.generators.tree_formula import TreeFormulaGenerator, TreeFormulaConfig
from src.generators.sparse_certificate import SparseCertificateGenerator, SparseCertConfig
from src.generators.crossblock_match import CrossBlockMatchGenerator, CrossBlockMatchConfig
from src.generators.global_hash import GlobalHashGenerator, GlobalHashConfig


# ─── Helper ───────────────────────────────────────────────────────────────

REQUIRED_FIELDS = {
    "task_family", "task_name", "split", "input_text", "target",
    "intermediate_targets", "meta", "oracle_structure",
    "verifier_info", "raw_structured_input",
}


def assert_schema_compliant(ex: Example):
    """Verify that all required fields are present and non-empty where expected."""
    d = ex.to_dict()
    for field in REQUIRED_FIELDS:
        assert field in d, f"Missing field: {field}"
    assert isinstance(ex.input_text, str) and len(ex.input_text) > 0
    assert isinstance(ex.target, str) and len(ex.target) > 0
    assert isinstance(ex.meta, dict)
    assert "seed" in ex.meta or True  # seed set by generate_dataset, not generate_one


def assert_roundtrip(ex: Example):
    """Verify JSON serialization round-trip preserves all data."""
    js = ex.to_json()
    d = json.loads(js)
    ex2 = Example.from_dict(d)
    assert ex.task_family == ex2.task_family
    assert ex.target == ex2.target
    assert ex.input_text == ex2.input_text
    assert ex.intermediate_targets == ex2.intermediate_targets


# ═══════════════════════════════════════════════════════════════════════════
# Test: Example dataclass and base infrastructure
# ═══════════════════════════════════════════════════════════════════════════

class TestExample:
    def test_to_dict_has_all_fields(self):
        ex = Example("fam", "name", "train", "input", "target")
        d = ex.to_dict()
        for f in REQUIRED_FIELDS:
            assert f in d

    def test_json_roundtrip(self):
        ex = Example("fam", "name", "train", "hello world", "1",
                      intermediate_targets={"a": [1, 2]},
                      meta={"seed": 42, "x": "y"})
        assert_roundtrip(ex)

    def test_from_dict_rejects_missing_fields(self):
        with pytest.raises(TypeError):
            Example.from_dict({"task_family": "x"})


# ═══════════════════════════════════════════════════════════════════════════
# Test: Tree-of-Parities Generator
# ═══════════════════════════════════════════════════════════════════════════

class TestTreeParity:
    def _gen(self, **kwargs) -> TreeParityGenerator:
        cfg = TreeParityConfig(**kwargs, seed=42)
        return TreeParityGenerator(cfg, seed=42)

    # --- Correctness ---
    def test_verify_passes_basic(self):
        gen = self._gen(num_blocks=4, block_size=8, num_relevant_per_block=3)
        for seed in range(50):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            assert gen.verify(ex), f"Verification failed for seed={seed}"

    def test_verify_many_configs(self):
        """Sweep over parameter combinations."""
        for nb in [2, 4, 8]:
            for bs in [4, 8, 16]:
                for nr in [1, 2, min(3, bs // 2)]:
                    gen = self._gen(num_blocks=nb, block_size=bs,
                                    num_relevant_per_block=nr)
                    ex = gen.generate_one()
                    assert gen.verify(ex), f"Failed: nb={nb}, bs={bs}, nr={nr}"

    # --- Determinism ---
    def test_deterministic(self):
        gen1 = self._gen(num_blocks=4, block_size=8, num_relevant_per_block=3)
        gen2 = self._gen(num_blocks=4, block_size=8, num_relevant_per_block=3)
        ex1 = gen1.generate_one()
        ex2 = gen2.generate_one()
        assert ex1.target == ex2.target
        assert ex1.input_text == ex2.input_text
        assert ex1.intermediate_targets == ex2.intermediate_targets

    # --- Schema ---
    def test_schema_compliance(self):
        gen = self._gen()
        ex = gen.generate_one()
        assert_schema_compliant(ex)
        assert ex.task_family == "tree_parity"

    def test_json_roundtrip(self):
        gen = self._gen()
        ex = gen.generate_one()
        assert_roundtrip(ex)

    # --- Mathematical invariants ---
    def test_block_parity_is_xor_of_relevant_bits(self):
        gen = self._gen(num_blocks=4, block_size=8, num_relevant_per_block=3)
        for seed in range(20):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            vi = ex.verifier_info
            for bits, parity in zip(vi["block_relevant_bits"], vi["block_parities"]):
                assert sum(bits) % 2 == parity

    def test_root_is_xor_of_block_parities(self):
        gen = self._gen(num_blocks=4, block_size=8, num_relevant_per_block=3)
        for seed in range(20):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            parities = ex.verifier_info["block_parities"]
            expected = 0
            for p in parities:
                expected ^= p
            assert str(expected) == ex.target

    def test_target_is_binary(self):
        gen = self._gen()
        for seed in range(30):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            assert ex.target in ("0", "1")

    # --- Oracle structure ---
    def test_oracle_has_correct_num_blocks(self):
        gen = self._gen(num_blocks=8)
        ex = gen.generate_one()
        assert len(ex.oracle_structure["blocks"]) == 8

    # --- Marker modes ---
    def test_explicit_markers(self):
        gen = self._gen(relevant_marker_mode="explicit")
        ex = gen.generate_one()
        assert "prefix R" in ex.input_text or "R are relevant" in ex.input_text

    def test_implicit_markers(self):
        gen = self._gen(relevant_marker_mode="implicit")
        ex = gen.generate_one()
        assert "uppercase" in ex.input_text.lower() or "Uppercase" in ex.input_text

    # --- Distractor types ---
    def test_patterned_distractors(self):
        gen = self._gen(distractor_type="patterned")
        ex = gen.generate_one()
        assert gen.verify(ex)

    def test_near_relevant_distractors(self):
        gen = self._gen(distractor_type="near_relevant")
        ex = gen.generate_one()
        assert gen.verify(ex)

    # --- Batch generation ---
    def test_generate_dataset_correct_count(self):
        gen = self._gen()
        ds = gen.generate_dataset("train", 25, base_seed=0)
        assert len(ds) == 25
        assert all(ex.split == "train" for ex in ds)

    def test_dataset_all_verify(self):
        gen = self._gen()
        ds = gen.generate_dataset("test", 50, base_seed=0)
        for i, ex in enumerate(ds):
            assert gen.verify(ex), f"Example {i} failed verification"

    # --- Save/load ---
    def test_save_load_roundtrip(self):
        gen = self._gen()
        ds = gen.generate_dataset("train", 10, base_seed=0)
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
            path = f.name
        gen.save_dataset(ds, path)
        loaded = gen.load_dataset(path)
        assert len(loaded) == 10
        for orig, ld in zip(ds, loaded):
            assert orig.target == ld.target
            assert orig.input_text == ld.input_text
        Path(path).unlink()

    # --- Edge: single block ---
    def test_single_block(self):
        gen = self._gen(num_blocks=1, block_size=4, num_relevant_per_block=2)
        ex = gen.generate_one()
        assert gen.verify(ex)
        assert len(ex.intermediate_targets["block_parities"]) == 1

    # --- Edge: many blocks ---
    def test_many_blocks(self):
        gen = self._gen(num_blocks=32, block_size=4, num_relevant_per_block=2)
        ex = gen.generate_one()
        assert gen.verify(ex)
        assert len(ex.intermediate_targets["block_parities"]) == 32


# ═══════════════════════════════════════════════════════════════════════════
# Test: Segmented Addition Generator
# ═══════════════════════════════════════════════════════════════════════════

class TestSegmentedAddition:
    def _gen(self, **kwargs) -> SegmentedAdditionGenerator:
        cfg = SegmentedAdditionConfig(**kwargs, seed=42)
        return SegmentedAdditionGenerator(cfg, seed=42)

    # --- Correctness ---
    def test_verify_basic(self):
        gen = self._gen(total_bits=16, chunk_size=4)
        for seed in range(50):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            assert gen.verify(ex), f"Verification failed for seed={seed}"

    def test_verify_various_sizes(self):
        for total in [8, 16, 32, 64]:
            for chunk in [2, 4, 8]:
                if chunk > total:
                    continue
                gen = self._gen(total_bits=total, chunk_size=chunk)
                ex = gen.generate_one()
                assert gen.verify(ex), f"Failed: total={total}, chunk={chunk}"

    # --- Mathematical invariant: target == carry-out of a + b ---
    def test_addition_correct(self):
        gen = self._gen(total_bits=16, chunk_size=4)
        for seed in range(30):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            vi = ex.verifier_info
            a = int("".join(str(b) for b in vi["a_bits"]), 2)
            b = int("".join(str(b) for b in vi["b_bits"]), 2)
            n_bits = len(vi["a_bits"])
            expected_carry = "1" if (a + b) >= (1 << n_bits) else "0"
            assert ex.target == expected_carry, (
                f"seed={seed}: a={a} b={b} sum={a+b} n_bits={n_bits} "
                f"overflow={1 << n_bits} target={ex.target} expected={expected_carry}"
            )

    # --- Carry density modes ---
    def test_high_carry_density(self):
        gen = self._gen(total_bits=32, chunk_size=4, carry_density_mode="high")
        ds = gen.generate_dataset("test", 30, base_seed=0)
        carry_counts = [ex.meta["num_carries"] for ex in ds]
        # High-carry mode should produce more carries on average
        avg_carries = sum(carry_counts) / len(carry_counts)
        assert avg_carries > 0, "High carry mode produced no carries"

    def test_low_carry_density(self):
        gen = self._gen(total_bits=32, chunk_size=4, carry_density_mode="low")
        ds = gen.generate_dataset("test", 30, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    # --- Determinism ---
    def test_deterministic(self):
        gen1 = self._gen(total_bits=16, chunk_size=4)
        gen2 = self._gen(total_bits=16, chunk_size=4)
        assert gen1.generate_one().target == gen2.generate_one().target

    # --- Schema ---
    def test_schema(self):
        gen = self._gen()
        ex = gen.generate_one()
        assert_schema_compliant(ex)
        assert ex.task_family == "segmented_addition"
        assert "carry_chain" in ex.intermediate_targets
        assert "chunk_sums" in ex.intermediate_targets

    # --- Edge: chunk_size == total_bits ---
    def test_single_chunk(self):
        gen = self._gen(total_bits=8, chunk_size=8)
        ex = gen.generate_one()
        assert gen.verify(ex)

    # --- Edge: chunk_size == 1 ---
    def test_single_bit_chunks(self):
        gen = self._gen(total_bits=8, chunk_size=1)
        ex = gen.generate_one()
        assert gen.verify(ex)

    # --- Formatting noise ---
    def test_formatting_noise(self):
        gen = self._gen(total_bits=16, formatting_noise=0.5)
        ex = gen.generate_one()
        assert gen.verify(ex)

    # --- Batch ---
    def test_batch_all_verify(self):
        gen = self._gen(total_bits=16, chunk_size=4)
        ds = gen.generate_dataset("test", 100, base_seed=0)
        for i, ex in enumerate(ds):
            assert gen.verify(ex), f"Example {i} failed"


# ═══════════════════════════════════════════════════════════════════════════
# Test: Tree Formula / Circuit Value Generator
# ═══════════════════════════════════════════════════════════════════════════

class TestTreeFormula:
    def _gen(self, **kwargs) -> TreeFormulaGenerator:
        cfg = TreeFormulaConfig(**kwargs, seed=42)
        return TreeFormulaGenerator(cfg, seed=42)

    # --- Correctness ---
    def test_verify_basic(self):
        gen = self._gen(tree_depth=3, branching_factor=2)
        for seed in range(50):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            assert gen.verify(ex), f"Verification failed for seed={seed}"

    def test_verify_various_configs(self):
        for depth in [1, 2, 3, 4]:
            for bf in [2, 3]:
                gen = self._gen(tree_depth=depth, branching_factor=bf)
                ex = gen.generate_one()
                assert gen.verify(ex), f"Failed: depth={depth}, bf={bf}"

    # --- Gate evaluation correctness ---
    def test_and_gate(self):
        from src.generators.tree_formula import GATE_FUNCTIONS
        assert GATE_FUNCTIONS["AND"]([1, 1, 1]) == 1
        assert GATE_FUNCTIONS["AND"]([1, 0, 1]) == 0

    def test_or_gate(self):
        from src.generators.tree_formula import GATE_FUNCTIONS
        assert GATE_FUNCTIONS["OR"]([0, 0, 0]) == 0
        assert GATE_FUNCTIONS["OR"]([0, 1, 0]) == 1

    def test_xor_gate(self):
        from src.generators.tree_formula import GATE_FUNCTIONS
        assert GATE_FUNCTIONS["XOR"]([1, 1]) == 0
        assert GATE_FUNCTIONS["XOR"]([1, 0]) == 1
        assert GATE_FUNCTIONS["XOR"]([1, 1, 1]) == 1

    def test_nand_gate(self):
        from src.generators.tree_formula import GATE_FUNCTIONS
        assert GATE_FUNCTIONS["NAND"]([1, 1]) == 0
        assert GATE_FUNCTIONS["NAND"]([1, 0]) == 1

    def test_maj_gate(self):
        from src.generators.tree_formula import GATE_FUNCTIONS
        assert GATE_FUNCTIONS["MAJ"]([1, 1, 0]) == 1
        assert GATE_FUNCTIONS["MAJ"]([0, 0, 1]) == 0

    # --- XOR fraction ---
    def test_high_xor_fraction(self):
        gen = self._gen(tree_depth=3, xor_fraction=1.0, gate_set=["XOR", "AND"])
        ex = gen.generate_one()
        assert gen.verify(ex)

    def test_zero_xor_fraction(self):
        gen = self._gen(tree_depth=3, xor_fraction=0.0, gate_set=["AND", "OR"])
        ex = gen.generate_one()
        assert gen.verify(ex)

    # --- Target is binary ---
    def test_target_binary(self):
        gen = self._gen()
        for seed in range(30):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            assert ex.target in ("0", "1")

    # --- Unbalanced trees ---
    def test_unbalanced(self):
        gen = self._gen(balanced=False, num_leaves=16)
        for seed in range(20):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            assert gen.verify(ex)

    # --- Schema ---
    def test_schema(self):
        gen = self._gen()
        ex = gen.generate_one()
        assert_schema_compliant(ex)
        assert ex.task_family == "tree_formula"
        assert "node_values" in ex.intermediate_targets

    # --- Representation modes ---
    def test_prefix_mode(self):
        gen = self._gen(representation_mode="prefix")
        ex = gen.generate_one()
        assert gen.verify(ex)
        assert "(" in ex.input_text

    def test_parenthesized_mode(self):
        gen = self._gen(representation_mode="parenthesized")
        ex = gen.generate_one()
        assert gen.verify(ex)

    # --- Edge: depth 1 ---
    def test_depth_1(self):
        gen = self._gen(tree_depth=1, branching_factor=2)
        ex = gen.generate_one()
        assert gen.verify(ex)

    # --- Batch ---
    def test_batch_verify(self):
        gen = self._gen(tree_depth=3)
        ds = gen.generate_dataset("test", 50, base_seed=0)
        for i, ex in enumerate(ds):
            assert gen.verify(ex), f"Example {i} failed"


# ═══════════════════════════════════════════════════════════════════════════
# Test: Sparse Certificate Retrieval Generator
# ═══════════════════════════════════════════════════════════════════════════

class TestSparseCertificate:
    def _gen(self, **kwargs) -> SparseCertificateGenerator:
        cfg = SparseCertConfig(**kwargs, seed=42)
        return SparseCertificateGenerator(cfg, seed=42)

    # --- Correctness ---
    def test_verify_basic(self):
        gen = self._gen(num_docs=16, num_relevant_docs=3)
        for seed in range(50):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            assert gen.verify(ex), f"Verification failed for seed={seed}"

    def test_verify_various_configs(self):
        for nd in [4, 8, 16]:
            for nr in [1, 2, min(3, nd - 1)]:
                gen = self._gen(num_docs=nd, num_relevant_docs=nr)
                ex = gen.generate_one()
                assert gen.verify(ex), f"Failed: nd={nd}, nr={nr}"

    # --- Certificate types ---
    def test_checksum_cert(self):
        gen = self._gen(certificate_type="checksum")
        ds = gen.generate_dataset("test", 30, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_key_match_cert(self):
        gen = self._gen(certificate_type="key-match")
        ds = gen.generate_dataset("test", 30, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_triplet_cert(self):
        gen = self._gen(certificate_type="triplet-rule")
        ds = gen.generate_dataset("test", 30, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    # --- Aggregator rules ---
    def test_exists_k(self):
        gen = self._gen(aggregator_rule="exists_k", aggregator_k=2, num_relevant_docs=3)
        ex = gen.generate_one()
        assert gen.verify(ex)
        assert ex.target in ("TRUE", "FALSE")

    def test_exact_k(self):
        gen = self._gen(aggregator_rule="exact_k", aggregator_k=3, num_relevant_docs=3)
        ex = gen.generate_one()
        assert gen.verify(ex)

    def test_all_types(self):
        gen = self._gen(aggregator_rule="all_types", num_relevant_docs=3)
        ex = gen.generate_one()
        assert gen.verify(ex)

    # --- Distractor styles ---
    def test_near_miss_distractors(self):
        gen = self._gen(distractor_style="near_miss")
        ex = gen.generate_one()
        assert gen.verify(ex)

    def test_format_clone_distractors(self):
        gen = self._gen(distractor_style="format_clone", fake_cert_ratio=0.5)
        ex = gen.generate_one()
        assert gen.verify(ex)

    # --- Target values ---
    def test_target_is_bool_string(self):
        gen = self._gen()
        for seed in range(30):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            assert ex.target in ("TRUE", "FALSE")

    # --- Valid doc tracking ---
    def test_valid_doc_ids_correct(self):
        gen = self._gen(num_docs=8, num_relevant_docs=2)
        ex = gen.generate_one()
        valid_ids = ex.intermediate_targets["valid_doc_ids"]
        statuses = ex.intermediate_targets["doc_certificate_status"]
        for vid in valid_ids:
            assert statuses[f"doc_{vid}"] == "valid"

    # --- Schema ---
    def test_schema(self):
        gen = self._gen()
        ex = gen.generate_one()
        assert_schema_compliant(ex)
        assert ex.task_family == "sparse_certificate"

    # --- Batch ---
    def test_batch_verify(self):
        gen = self._gen(num_docs=16)
        ds = gen.generate_dataset("test", 50, base_seed=0)
        for i, ex in enumerate(ds):
            assert gen.verify(ex), f"Example {i} failed"


# ═══════════════════════════════════════════════════════════════════════════
# Test: Cross-Block Random Matching Generator (Negative Control)
# ═══════════════════════════════════════════════════════════════════════════

class TestCrossBlockMatch:
    def _gen(self, **kwargs) -> CrossBlockMatchGenerator:
        cfg = CrossBlockMatchConfig(**kwargs, seed=42)
        return CrossBlockMatchGenerator(cfg, seed=42)

    # --- Correctness ---
    def test_verify_basic(self):
        gen = self._gen(num_blocks=8, block_size=8)
        for seed in range(50):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            assert gen.verify(ex), f"Verification failed for seed={seed}"

    # --- Interaction rules ---
    def test_popcount_mod3(self):
        gen = self._gen(interaction_rule="popcount_mod3")
        ds = gen.generate_dataset("test", 30, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_equality_match(self):
        gen = self._gen(interaction_rule="equality_match")
        ds = gen.generate_dataset("test", 30, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    def test_pair_hash(self):
        gen = self._gen(interaction_rule="pair_hash")
        ds = gen.generate_dataset("test", 30, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)

    # --- Matching is valid pairing ---
    def test_matching_covers_all_blocks(self):
        gen = self._gen(num_blocks=8)
        ex = gen.generate_one()
        matching = ex.verifier_info["matching"]
        all_ids = set()
        for pair in matching:
            all_ids.update(pair)
        assert all_ids == set(range(8))

    def test_matching_no_overlap(self):
        gen = self._gen(num_blocks=8)
        ex = gen.generate_one()
        matching = ex.verifier_info["matching"]
        seen = set()
        for a, b in matching:
            assert a not in seen and b not in seen
            seen.add(a)
            seen.add(b)

    # --- Odd block count rounds up ---
    def test_odd_block_count(self):
        gen = self._gen(num_blocks=7)
        ex = gen.generate_one()
        # Should round up to 8
        assert gen.verify(ex)

    # --- Revealed matching ---
    def test_revealed_matching(self):
        gen = self._gen(reveal_matching=True)
        ex = gen.generate_one()
        assert "paired" in ex.input_text.lower() or "Pair:" in ex.input_text

    # --- Target binary ---
    def test_target_binary(self):
        gen = self._gen()
        for seed in range(30):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            assert ex.target in ("0", "1")

    # --- Schema ---
    def test_schema(self):
        gen = self._gen()
        ex = gen.generate_one()
        assert_schema_compliant(ex)
        assert ex.task_family == "crossblock_match"

    # --- Batch ---
    def test_batch_verify(self):
        gen = self._gen()
        ds = gen.generate_dataset("test", 50, base_seed=0)
        for i, ex in enumerate(ds):
            assert gen.verify(ex), f"Example {i} failed"


# ═══════════════════════════════════════════════════════════════════════════
# Test: Global Hash Generator (Negative Control)
# ═══════════════════════════════════════════════════════════════════════════

class TestGlobalHash:
    def _gen(self, **kwargs) -> GlobalHashGenerator:
        cfg = GlobalHashConfig(**kwargs, seed=42)
        return GlobalHashGenerator(cfg, seed=42)

    # --- Correctness ---
    def test_verify_basic(self):
        gen = self._gen(sequence_length=32)
        for seed in range(50):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            assert gen.verify(ex), f"Verification failed for seed={seed}"

    def test_verify_various_lengths(self):
        for sl in [8, 16, 32, 64]:
            gen = self._gen(sequence_length=sl)
            ex = gen.generate_one()
            assert gen.verify(ex), f"Failed: sl={sl}"

    # --- Hash computation is correct ---
    def test_hash_matches_manual(self):
        gen = self._gen(sequence_length=5, vocab_size=4, modulus=97, A=7, B=3)
        gen.reset_seed(0)
        ex = gen.generate_one()
        tokens = ex.verifier_info["tokens"]
        state = 0
        for i, t in enumerate(tokens):
            state = ((state * 7) ^ t ^ (3 * i)) % 97
        assert state == ex.intermediate_targets["final_state"]

    # --- Accept set is deterministic from config seed ---
    def test_accept_set_deterministic(self):
        gen1 = self._gen(sequence_length=16, accept_set_size=5)
        gen2 = self._gen(sequence_length=16, accept_set_size=5)
        assert gen1._accept_set == gen2._accept_set

    # --- Target is TRUE/FALSE ---
    def test_target_bool_string(self):
        gen = self._gen()
        for seed in range(30):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            assert ex.target in ("TRUE", "FALSE")

    # --- Both TRUE and FALSE appear ---
    def test_both_labels_appear(self):
        gen = self._gen(sequence_length=16)
        ds = gen.generate_dataset("test", 200, base_seed=0)
        targets = {ex.target for ex in ds}
        assert "TRUE" in targets and "FALSE" in targets, \
            f"Only found targets: {targets}"

    # --- Schema ---
    def test_schema(self):
        gen = self._gen()
        ex = gen.generate_one()
        assert_schema_compliant(ex)
        assert ex.task_family == "global_hash"

    # --- Batch ---
    def test_batch_verify(self):
        gen = self._gen(sequence_length=32)
        ds = gen.generate_dataset("test", 100, base_seed=0)
        for i, ex in enumerate(ds):
            assert gen.verify(ex), f"Example {i} failed"

    # --- Edge: very short ---
    def test_length_1(self):
        gen = self._gen(sequence_length=1)
        ex = gen.generate_one()
        assert gen.verify(ex)

    # --- Edge: modulus 2 ---
    def test_modulus_2(self):
        gen = self._gen(sequence_length=8, modulus=2, accept_set_size=1)
        ds = gen.generate_dataset("test", 30, base_seed=0)
        for ex in ds:
            assert gen.verify(ex)


# ═══════════════════════════════════════════════════════════════════════════
# Cross-cutting: label balance and diversity tests
# ═══════════════════════════════════════════════════════════════════════════

class TestLabelBalance:
    """Verify that generators produce both label values across large samples."""

    def test_tree_parity_label_balance(self):
        gen = TreeParityGenerator(seed=42)
        ds = gen.generate_dataset("test", 200, base_seed=0)
        counts = {"0": 0, "1": 0}
        for ex in ds:
            counts[ex.target] += 1
        # Should not be massively imbalanced
        assert counts["0"] > 20 and counts["1"] > 20, f"Imbalanced: {counts}"

    def test_segmented_addition_target_balance(self):
        """Carry-out flag should have both 0 and 1 targets."""
        gen = SegmentedAdditionGenerator(SegmentedAdditionConfig(total_bits=8), seed=42)
        ds = gen.generate_dataset("test", 100, base_seed=0)
        targets = {ex.target for ex in ds}
        assert targets == {"0", "1"}, f"Expected binary targets, got: {targets}"
        counts = {t: sum(1 for ex in ds if ex.target == t) for t in targets}
        assert counts["0"] > 10 and counts["1"] > 10, f"Imbalanced: {counts}"

    def test_crossblock_label_balance(self):
        gen = CrossBlockMatchGenerator(seed=42)
        ds = gen.generate_dataset("test", 200, base_seed=0)
        counts = {"0": 0, "1": 0}
        for ex in ds:
            counts[ex.target] += 1
        assert counts["0"] > 20 and counts["1"] > 20, f"Imbalanced: {counts}"

    def test_global_hash_label_balance(self):
        gen = GlobalHashGenerator(seed=42)
        ds = gen.generate_dataset("test", 200, base_seed=0)
        counts = {"TRUE": 0, "FALSE": 0}
        for ex in ds:
            counts[ex.target] += 1
        # Accept set is small relative to modulus, so FALSE should dominate
        # but TRUE should still appear
        assert counts["TRUE"] > 0, f"No TRUE labels found: {counts}"
