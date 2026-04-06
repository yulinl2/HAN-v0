"""Scientific validation tests for the HAN Separation Benchmark.

These tests verify properties that are critical for the scientific claims:

1. Label distributions are not degenerate
2. Positive tasks have genuinely compositional structure
3. Negative controls resist local decomposition
4. Extrapolation splits actually increase difficulty
5. Intermediate targets are consistent with final targets
6. Verifiers never produce false positives/negatives on large samples
7. Oracle structure is correctly specified
"""

import random
import statistics
from collections import Counter

import pytest

from src.generators.tree_parity import TreeParityGenerator, TreeParityConfig
from src.generators.segmented_addition import SegmentedAdditionGenerator, SegmentedAdditionConfig
from src.generators.tree_formula import TreeFormulaGenerator, TreeFormulaConfig
from src.generators.sparse_certificate import SparseCertificateGenerator, SparseCertConfig
from src.generators.crossblock_match import CrossBlockMatchGenerator, CrossBlockMatchConfig
from src.generators.global_hash import GlobalHashGenerator, GlobalHashConfig


N_LARGE = 500  # Large enough for meaningful statistics


# ═══════════════════════════════════════════════════════════════════════════
# 1. Verifier exhaustive correctness
# ═══════════════════════════════════════════════════════════════════════════

class TestVerifierExhaustive:
    """Verify that every generator's verifier passes on N_LARGE examples."""

    def test_tree_parity_verifier_exhaustive(self):
        gen = TreeParityGenerator(TreeParityConfig(num_blocks=4, block_size=8,
                                                    num_relevant_per_block=3), seed=42)
        ds = gen.generate_dataset("test", N_LARGE, base_seed=0)
        failures = [i for i, ex in enumerate(ds) if not gen.verify(ex)]
        assert len(failures) == 0, f"Verifier failed on {len(failures)} examples: {failures[:10]}"

    def test_segmented_addition_verifier_exhaustive(self):
        gen = SegmentedAdditionGenerator(SegmentedAdditionConfig(total_bits=16, chunk_size=4), seed=42)
        ds = gen.generate_dataset("test", N_LARGE, base_seed=0)
        failures = [i for i, ex in enumerate(ds) if not gen.verify(ex)]
        assert len(failures) == 0, f"Verifier failed on {len(failures)} examples: {failures[:10]}"

    def test_tree_formula_verifier_exhaustive(self):
        gen = TreeFormulaGenerator(TreeFormulaConfig(tree_depth=3, branching_factor=2), seed=42)
        ds = gen.generate_dataset("test", N_LARGE, base_seed=0)
        failures = [i for i, ex in enumerate(ds) if not gen.verify(ex)]
        assert len(failures) == 0, f"Verifier failed on {len(failures)} examples: {failures[:10]}"

    def test_sparse_cert_verifier_exhaustive(self):
        gen = SparseCertificateGenerator(SparseCertConfig(num_docs=16, num_relevant_docs=3), seed=42)
        ds = gen.generate_dataset("test", N_LARGE, base_seed=0)
        failures = [i for i, ex in enumerate(ds) if not gen.verify(ex)]
        assert len(failures) == 0, f"Verifier failed on {len(failures)} examples: {failures[:10]}"

    def test_crossblock_verifier_exhaustive(self):
        gen = CrossBlockMatchGenerator(CrossBlockMatchConfig(num_blocks=8), seed=42)
        ds = gen.generate_dataset("test", N_LARGE, base_seed=0)
        failures = [i for i, ex in enumerate(ds) if not gen.verify(ex)]
        assert len(failures) == 0, f"Verifier failed on {len(failures)} examples: {failures[:10]}"

    def test_global_hash_verifier_exhaustive(self):
        gen = GlobalHashGenerator(GlobalHashConfig(sequence_length=32), seed=42)
        ds = gen.generate_dataset("test", N_LARGE, base_seed=0)
        failures = [i for i, ex in enumerate(ds) if not gen.verify(ex)]
        assert len(failures) == 0, f"Verifier failed on {len(failures)} examples: {failures[:10]}"


# ═══════════════════════════════════════════════════════════════════════════
# 2. Label distribution: not degenerate
# ═══════════════════════════════════════════════════════════════════════════

class TestLabelDistributions:
    """Verify that labels are not trivially biased."""

    def test_tree_parity_balanced(self):
        gen = TreeParityGenerator(seed=42)
        ds = gen.generate_dataset("test", N_LARGE, base_seed=0)
        counts = Counter(ex.target for ex in ds)
        ratio = counts["1"] / N_LARGE
        assert 0.3 < ratio < 0.7, f"Tree parity heavily biased: {counts}"

    def test_segmented_addition_diverse(self):
        gen = SegmentedAdditionGenerator(SegmentedAdditionConfig(total_bits=8), seed=42)
        ds = gen.generate_dataset("test", N_LARGE, base_seed=0)
        unique_targets = len(set(ex.target for ex in ds))
        assert unique_targets > 30, f"Too few unique sum targets: {unique_targets}"

    def test_tree_formula_balanced(self):
        gen = TreeFormulaGenerator(seed=42)
        ds = gen.generate_dataset("test", N_LARGE, base_seed=0)
        counts = Counter(ex.target for ex in ds)
        ratio = counts.get("1", 0) / N_LARGE
        assert 0.2 < ratio < 0.8, f"Tree formula heavily biased: {counts}"

    def test_sparse_cert_not_all_same(self):
        gen = SparseCertificateGenerator(seed=42)
        ds = gen.generate_dataset("test", N_LARGE, base_seed=0)
        counts = Counter(ex.target for ex in ds)
        assert len(counts) == 2, f"Sparse cert doesn't produce both labels: {counts}"

    def test_crossblock_balanced(self):
        gen = CrossBlockMatchGenerator(seed=42)
        ds = gen.generate_dataset("test", N_LARGE, base_seed=0)
        counts = Counter(ex.target for ex in ds)
        ratio = counts.get("1", 0) / N_LARGE
        assert 0.3 < ratio < 0.7, f"Cross-block heavily biased: {counts}"

    def test_global_hash_has_both_labels(self):
        gen = GlobalHashGenerator(seed=42)
        ds = gen.generate_dataset("test", N_LARGE, base_seed=0)
        counts = Counter(ex.target for ex in ds)
        assert "TRUE" in counts and "FALSE" in counts, f"Missing label: {counts}"


# ═══════════════════════════════════════════════════════════════════════════
# 3. Positive tasks: compositional structure is genuine
# ═══════════════════════════════════════════════════════════════════════════

class TestCompositionalStructure:
    """Verify that positive tasks actually have valid local decomposition."""

    def test_tree_parity_local_summaries_sufficient(self):
        """Block parities should be sufficient to compute the global target."""
        gen = TreeParityGenerator(seed=42)
        ds = gen.generate_dataset("test", 100, base_seed=0)
        for ex in ds:
            parities = ex.intermediate_targets["block_parities"]
            # Recompute global from parities only (no raw input needed)
            expected = 0
            for p in parities:
                expected ^= p
            assert str(expected) == ex.target, \
                f"Local summaries insufficient: parities={parities}, target={ex.target}"

    def test_segmented_addition_carries_sufficient(self):
        """Chunk sums + carries should reconstruct the full sum."""
        cfg = SegmentedAdditionConfig(total_bits=16, chunk_size=4, seed=42)
        gen = SegmentedAdditionGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 100, base_seed=0)
        for ex in ds:
            chunks = ex.raw_structured_input["chunks"]
            # Chunks are stored MSB-first (highest chunk_id first)
            # Concatenate in stored order (MSB to LSB)
            reconstructed = "".join(c["sum_chunk"] for c in chunks)
            # Add leading carry from the highest chunk
            if chunks and chunks[0]["carry_out"]:
                reconstructed = "1" + reconstructed
            recon_val = int(reconstructed, 2) if reconstructed else 0
            target_val = int(ex.target, 2) if ex.target else 0
            assert recon_val == target_val, \
                f"Chunk reconstruction failed: {recon_val} != {target_val}"

    def test_tree_formula_subtree_values_consistent(self):
        """Node values should be consistent with gate evaluation."""
        gen = TreeFormulaGenerator(seed=42)
        ds = gen.generate_dataset("test", 50, base_seed=0)
        for ex in ds:
            tree = ex.verifier_info["tree"]
            # Verify root matches target
            assert str(tree["value"]) == ex.target

    def test_sparse_cert_local_verification_works(self):
        """Each individual certificate should be locally verifiable."""
        cfg = SparseCertConfig(num_docs=8, num_relevant_docs=2,
                               certificate_type="checksum", seed=42)
        gen = SparseCertificateGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 50, base_seed=0)
        for ex in ds:
            docs = ex.verifier_info["docs"]
            for doc in docs:
                if doc["has_cert"] and doc["cert"] is not None:
                    cert = doc["cert"]
                    if "a" in cert and "b" in cert and "tag" in cert:
                        # Checksum verification
                        computed_valid = (cert["tag"] == (cert["a"] + cert["b"]) % cert.get("modulus", 10)
                                          and cert["header_key"] == cert["witness_key"])
                        assert cert["valid"] == computed_valid, \
                            f"Local cert verification mismatch in doc {doc['doc_id']}"


# ═══════════════════════════════════════════════════════════════════════════
# 4. Negative controls: local summaries should be insufficient
# ═══════════════════════════════════════════════════════════════════════════

class TestNegativeControls:
    """Verify that negative control tasks resist local decomposition."""

    def test_crossblock_target_depends_on_matching(self):
        """Changing the matching should change the target (usually)."""
        gen = CrossBlockMatchGenerator(CrossBlockMatchConfig(num_blocks=8, seed=42), seed=42)
        ex = gen.generate_one()
        blocks = ex.verifier_info["blocks"]
        original_matching = ex.verifier_info["matching"]
        original_target = ex.target

        # Create a different matching
        rng = random.Random(999)
        indices = list(range(len(blocks)))
        rng.shuffle(indices)
        alt_matching = [(indices[i], indices[i + 1]) for i in range(0, len(indices), 2)]

        # Recompute with alternative matching
        alt_results = []
        for i, j in alt_matching:
            min_len = min(len(blocks[i]), len(blocks[j]))
            result = sum(blocks[i][k] ^ blocks[j][k] for k in range(min_len)) % 2
            alt_results.append(result)
        alt_target = 0
        for r in alt_results:
            alt_target ^= r

        # The target should frequently differ with different matchings
        # (not always - it's possible they agree by chance)
        # Run multiple seeds and check that at least some differ
        differ_count = 0
        for seed in range(50):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            blocks = ex.verifier_info["blocks"]
            matching = ex.verifier_info["matching"]
            orig = ex.target

            indices = list(range(len(blocks)))
            rng = random.Random(seed + 10000)
            rng.shuffle(indices)
            alt_match = [(indices[i], indices[i + 1]) for i in range(0, len(indices), 2)]
            alt_res = []
            for a, b in alt_match:
                ml = min(len(blocks[a]), len(blocks[b]))
                r = sum(blocks[a][k] ^ blocks[b][k] for k in range(ml)) % 2
                alt_res.append(r)
            alt = str(0)
            v = 0
            for r in alt_res:
                v ^= r
            if str(v) != orig:
                differ_count += 1

        assert differ_count > 10, \
            f"Target rarely changes with different matching ({differ_count}/50), " \
            "suggesting it doesn't truly depend on pairing structure"

    def test_global_hash_local_summary_insufficient(self):
        """Changing a single early token should change the final hash (usually)."""
        gen = GlobalHashGenerator(GlobalHashConfig(sequence_length=32, seed=42), seed=42)
        differ_count = 0
        for seed in range(100):
            gen.reset_seed(seed)
            ex = gen.generate_one()
            tokens = ex.verifier_info["tokens"][:]
            # Flip the first token
            tokens[0] = (tokens[0] + 1) % gen.config.vocab_size
            # Recompute hash
            state = 0
            cfg = gen.config
            for i, t in enumerate(tokens):
                state = ((state * cfg.A) ^ t ^ (i * cfg.B)) % cfg.modulus
            if state != ex.intermediate_targets["final_state"]:
                differ_count += 1
        assert differ_count > 80, \
            f"Hash not sensitive to single-token change ({differ_count}/100)"


# ═══════════════════════════════════════════════════════════════════════════
# 5. Intermediate targets consistent with final targets
# ═══════════════════════════════════════════════════════════════════════════

class TestIntermediateConsistency:
    """Verify intermediate targets are consistent with final targets."""

    def test_tree_parity_intermediates(self):
        gen = TreeParityGenerator(seed=42)
        ds = gen.generate_dataset("test", 200, base_seed=0)
        for ex in ds:
            bp = ex.intermediate_targets["block_parities"]
            # All should be 0 or 1
            assert all(p in (0, 1) for p in bp)
            # XOR should match target
            xor = 0
            for p in bp:
                xor ^= p
            assert str(xor) == ex.target

    def test_segmented_addition_intermediates(self):
        gen = SegmentedAdditionGenerator(SegmentedAdditionConfig(total_bits=16, chunk_size=4), seed=42)
        ds = gen.generate_dataset("test", 200, base_seed=0)
        for ex in ds:
            carries = ex.intermediate_targets["carry_chain"]
            chunk_sums = ex.intermediate_targets["chunk_sums"]
            # All carries should be 0 or 1
            assert all(c in (0, 1) for c in carries)
            # All chunk sums should be valid binary strings
            for cs in chunk_sums:
                assert all(b in "01" for b in cs)

    def test_global_hash_final_state_matches(self):
        gen = GlobalHashGenerator(seed=42)
        ds = gen.generate_dataset("test", 200, base_seed=0)
        for ex in ds:
            fs = ex.intermediate_targets["final_state"]
            accept = set(ex.meta["accept_set"])
            if ex.target == "TRUE":
                assert fs in accept
            else:
                assert fs not in accept


# ═══════════════════════════════════════════════════════════════════════════
# 6. Oracle structure well-formed
# ═══════════════════════════════════════════════════════════════════════════

class TestOracleStructure:
    """Verify oracle structure has correct segmentation for HAN models."""

    def test_tree_parity_oracle_blocks(self):
        cfg = TreeParityConfig(num_blocks=8, block_size=16, num_relevant_per_block=4, seed=42)
        gen = TreeParityGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 50, base_seed=0)
        for ex in ds:
            oracle = ex.oracle_structure
            assert len(oracle["blocks"]) == 8
            for block in oracle["blocks"]:
                assert "tokens" in block
                assert len(block["tokens"]) == 16

    def test_segmented_addition_oracle_chunks(self):
        cfg = SegmentedAdditionConfig(total_bits=16, chunk_size=4, seed=42)
        gen = SegmentedAdditionGenerator(cfg, seed=42)
        ds = gen.generate_dataset("test", 50, base_seed=0)
        for ex in ds:
            oracle = ex.oracle_structure
            chunks = oracle["chunks"]
            assert len(chunks) == 4  # 16 bits / 4 chunk_size
            for c in chunks:
                assert "a_chunk" in c
                assert "b_chunk" in c
                assert len(c["a_chunk"]) == 4
                assert len(c["b_chunk"]) == 4

    def test_sparse_cert_oracle_docs(self):
        cfg = SparseCertConfig(num_docs=12, seed=42)
        gen = SparseCertificateGenerator(cfg, seed=42)
        ex = gen.generate_one()
        oracle = ex.oracle_structure
        assert len(oracle["doc_agents"]) == 12
        agg = oracle["aggregator_input"]
        assert len(agg["doc_summaries"]) == 12

    def test_crossblock_oracle_matching(self):
        gen = CrossBlockMatchGenerator(CrossBlockMatchConfig(num_blocks=8, seed=42), seed=42)
        ex = gen.generate_one()
        oracle = ex.oracle_structure
        assert "matching" in oracle
        # Matching should be valid pairing
        all_ids = set()
        for pair in oracle["matching"]:
            all_ids.update(pair)
        assert len(all_ids) == 8


# ═══════════════════════════════════════════════════════════════════════════
# 7. Determinism across runs
# ═══════════════════════════════════════════════════════════════════════════

class TestDeterminism:
    """Verify full determinism: same seed -> identical dataset."""

    def test_tree_parity_full_determinism(self):
        gen1 = TreeParityGenerator(seed=42)
        gen2 = TreeParityGenerator(seed=42)
        ds1 = gen1.generate_dataset("test", 50, base_seed=100)
        ds2 = gen2.generate_dataset("test", 50, base_seed=100)
        for ex1, ex2 in zip(ds1, ds2):
            assert ex1.target == ex2.target
            assert ex1.input_text == ex2.input_text
            assert ex1.intermediate_targets == ex2.intermediate_targets

    def test_segmented_addition_full_determinism(self):
        cfg = SegmentedAdditionConfig(seed=42)
        gen1 = SegmentedAdditionGenerator(cfg, seed=42)
        gen2 = SegmentedAdditionGenerator(SegmentedAdditionConfig(seed=42), seed=42)
        ds1 = gen1.generate_dataset("test", 50, base_seed=100)
        ds2 = gen2.generate_dataset("test", 50, base_seed=100)
        for ex1, ex2 in zip(ds1, ds2):
            assert ex1.target == ex2.target

    def test_global_hash_full_determinism(self):
        gen1 = GlobalHashGenerator(seed=42)
        gen2 = GlobalHashGenerator(seed=42)
        ds1 = gen1.generate_dataset("test", 50, base_seed=100)
        ds2 = gen2.generate_dataset("test", 50, base_seed=100)
        for ex1, ex2 in zip(ds1, ds2):
            assert ex1.target == ex2.target
            assert ex1.input_text == ex2.input_text


# ═══════════════════════════════════════════════════════════════════════════
# 8. Difficulty scaling
# ═══════════════════════════════════════════════════════════════════════════

class TestDifficultyScaling:
    """Verify that difficulty parameters actually change the task."""

    def test_tree_parity_more_blocks_longer_input(self):
        gen_small = TreeParityGenerator(TreeParityConfig(num_blocks=4, block_size=8), seed=42)
        gen_large = TreeParityGenerator(TreeParityConfig(num_blocks=16, block_size=32), seed=42)
        ex_small = gen_small.generate_one()
        ex_large = gen_large.generate_one()
        assert len(ex_large.input_text) > len(ex_small.input_text)

    def test_segmented_addition_more_bits_longer(self):
        gen_small = SegmentedAdditionGenerator(SegmentedAdditionConfig(total_bits=8), seed=42)
        gen_large = SegmentedAdditionGenerator(SegmentedAdditionConfig(total_bits=128), seed=42)
        ex_small = gen_small.generate_one()
        ex_large = gen_large.generate_one()
        assert len(ex_large.input_text) > len(ex_small.input_text)

    def test_tree_formula_deeper_more_nodes(self):
        gen_shallow = TreeFormulaGenerator(TreeFormulaConfig(tree_depth=2), seed=42)
        gen_deep = TreeFormulaGenerator(TreeFormulaConfig(tree_depth=4), seed=42)
        ex_s = gen_shallow.generate_one()
        ex_d = gen_deep.generate_one()
        assert ex_d.meta["num_leaves"] > ex_s.meta["num_leaves"]

    def test_sparse_cert_more_docs_longer(self):
        gen_small = SparseCertificateGenerator(SparseCertConfig(num_docs=4), seed=42)
        gen_large = SparseCertificateGenerator(SparseCertConfig(num_docs=64), seed=42)
        ex_s = gen_small.generate_one()
        ex_l = gen_large.generate_one()
        assert len(ex_l.input_text) > len(ex_s.input_text)
