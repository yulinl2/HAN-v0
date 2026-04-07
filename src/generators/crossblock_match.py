"""Cross-Block Random Matching — negative control (Task Family 5A).

Motivation
----------
This is a *negative control* task designed to test the complementary
hypothesis: hierarchical models should *not* help when the task lacks
compositional structure.

The key property of this task is that the target depends on a hidden
*random perfect matching* between blocks.  No individual block can
compute a useful local summary because its contribution to the global
answer depends on *which other block* it is paired with — and the
pairing is not known to the model (unless ``reveal_matching=True``).

This creates a fundamental information-theoretic bottleneck for
hierarchical models: any fixed-size per-block summary must discard
information about the block's content, but the interaction function
requires joint access to both paired blocks.  In contrast, a flat model
with full attention can in principle learn the matching by attending
across all blocks.

Compositional Structure (Intentionally Absent)
-----------------------------------------------
Given blocks b_1, ..., b_K and a hidden matching M = {(i_1, j_1), ...}:

    For each pair (i, j) in M:
        pair_result = interaction(b_i, b_j, rule)

    target = XOR(pair_result_1, ..., pair_result_{K/2})

The interaction function is deliberately *non-linear* and
*matching-dependent*:

* ``popcount_mod3`` — ``int((popcount(b_i) + popcount(b_j)) % 3 == 0)``.
  This depends on the *joint* popcount of the paired blocks, which
  cannot be decomposed into independent per-block functions.
* ``equality_match`` — ``int(b_i == b_j)``.  Requires exact comparison.
* ``pair_hash`` — A non-linear rolling hash over aligned bit pairs:
  ``h = (h * 5 + a[k] * 3 + b[k] * 7 + k) % 11; result = int(h < 5)``.

Bug History
-----------
The original XOR-based rule used ``sum(a_i XOR b_i) mod 2``, which
is mathematically equivalent to ``XOR(all_bits)`` — completely
independent of the matching.  This was caught during scientific
validation testing and replaced with the popcount-mod-3 rule above.

Expected Behaviour
------------------
* Oracle-HTN with revealed matching should succeed (it can route paired
  blocks to the same agent).
* Oracle-HTN with hidden matching should fail (per-block summaries
  cannot capture the joint interaction).
* Flat models may or may not succeed depending on sequence length, but
  the hierarchical bottleneck should provide *no advantage*.

Extrapolation Axes
------------------
* **Length** — Increase ``num_blocks``.
* **Reveal** — Compare hidden vs. revealed matching performance.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

from .base import BaseGenerator, Example


@dataclass
class CrossBlockMatchConfig:
    """Configuration for the Cross-Block Random Matching generator.

    Parameters
    ----------
    num_blocks : int
        Number of blocks.  Must be even (rounded up if odd) because
        the matching requires pairs.
    block_size : int
        Number of bits per block.
    interaction_rule : str
        How paired blocks interact: "popcount_mod3" (popcount-mod-3),
        "equality_match" (exact bit equality), "pair_hash" (non-linear
        rolling hash).
    reveal_matching : bool
        If True, the prompt reveals which blocks are paired.  This
        converts the task from a negative control (impossible to
        decompose) to a positive case (each pair can be processed by
        one agent).
    distractor_ratio : float
        Reserved for future use.
    seed : int
        Random seed for reproducibility.
    """
    num_blocks: int = 8
    block_size: int = 8
    interaction_rule: str = "popcount_mod3"  # "popcount_mod3", "equality_match", "pair_hash"
    reveal_matching: bool = False
    distractor_ratio: float = 0.0
    seed: int = 42


class CrossBlockMatchGenerator(BaseGenerator):
    """Generator for the Cross-Block Random Matching negative control.

    Produces examples where blocks are randomly paired via a hidden
    perfect matching, and the target depends on a non-linear interaction
    between paired blocks.  No per-block summary can capture the
    interaction without knowing the pairing, making this task
    fundamentally incompatible with hierarchical decomposition.
    """
    task_family = "crossblock_match"

    def __init__(self, config: CrossBlockMatchConfig | None = None, seed: int = 42):
        super().__init__(seed)
        self.config = config or CrossBlockMatchConfig(seed=seed)

    def _generate_block(self, block_id: int, size: int) -> dict:
        bits = [self.rng.randint(0, 1) for _ in range(size)]
        return {"block_id": block_id, "bits": bits}

    def _generate_matching(self, n: int) -> list[tuple[int, int]]:
        """Generate random perfect matching on n blocks (n must be even)."""
        indices = list(range(n))
        self.rng.shuffle(indices)
        pairs = []
        for i in range(0, n, 2):
            pairs.append((indices[i], indices[i + 1]))
        return pairs

    def _interaction(self, block_a: list[int], block_b: list[int], rule: str) -> int:
        if rule == "popcount_mod3":
            # Compare popcount parity of the two blocks — this is NOT
            # decomposable into a global linear function because it
            # depends on which specific blocks are paired.
            count_a = sum(block_a)
            count_b = sum(block_b)
            return int((count_a + count_b) % 3 == 0)
        elif rule == "equality_match":
            return int(block_a == block_b)
        elif rule == "pair_hash":
            # Non-linear hash: depends on joint statistics of the pair
            min_len = min(len(block_a), len(block_b))
            h = 0
            for i in range(min_len):
                h = (h * 5 + block_a[i] * 3 + block_b[i] * 7 + i) % 11
            return int(h < 5)
        return 0

    def generate_one(self, **params) -> Example:
        cfg = self.config
        for k, v in params.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)

        # Ensure even number of blocks
        num_blocks = cfg.num_blocks if cfg.num_blocks % 2 == 0 else cfg.num_blocks + 1

        blocks = [self._generate_block(i, cfg.block_size) for i in range(num_blocks)]
        matching = self._generate_matching(num_blocks)

        # Compute pair results
        pair_results = []
        for i, j in matching:
            result = self._interaction(blocks[i]["bits"], blocks[j]["bits"], cfg.interaction_rule)
            pair_results.append({"pair": (i, j), "result": result})

        # Global answer: XOR of all pair results
        final = 0
        for pr in pair_results:
            final ^= pr["result"]

        # Build prompt
        lines = [
            f"You are given {num_blocks} blocks.",
            "Each block contains a bit string.",
        ]

        if cfg.reveal_matching:
            lines.append("The blocks are paired as follows:")
            for i, j in matching:
                lines.append(f"  Pair: Block {i} <-> Block {j}")
            lines.append(f"For each pair, compute the {cfg.interaction_rule} of the two blocks.")
        else:
            lines.append("The final answer depends on hidden pairings between blocks.")
            lines.append(f"For each hidden pair, compute whether the two blocks satisfy the {cfg.interaction_rule} rule.")

        lines.append("Then XOR all pair results.")
        lines.append("")

        for block in blocks:
            bits_str = "".join(str(b) for b in block["bits"])
            lines.append(f"Block {block['block_id']}: {bits_str}")

        lines.append("")
        lines.append("Return the final bit.")

        input_text = "\n".join(lines)

        task_name = f"crossblock_{cfg.interaction_rule}_b{num_blocks}_s{cfg.block_size}"
        if cfg.reveal_matching:
            task_name += "_revealed"

        return Example(
            task_family=self.task_family,
            task_name=task_name,
            split="",
            input_text=input_text,
            target=str(final),
            intermediate_targets={
                "pair_results": [{"pair": list(pr["pair"]), "result": pr["result"]} for pr in pair_results],
            },
            meta={
                "seed": self.seed,
                "num_blocks": num_blocks,
                "block_size": cfg.block_size,
                "interaction_rule": cfg.interaction_rule,
                "reveal_matching": cfg.reveal_matching,
                "difficulty": "easy" if num_blocks <= 4 else ("medium" if num_blocks <= 16 else "hard"),
            },
            oracle_structure={
                "matching": [list(p) for p in matching],
                "pair_agents": [
                    {
                        "pair": list(p),
                        "block_a": blocks[p[0]]["bits"],
                        "block_b": blocks[p[1]]["bits"],
                        "task": f"Compute {cfg.interaction_rule} for this pair.",
                    }
                    for p in matching
                ],
                "aggregator_input": {
                    "pair_results": [pr["result"] for pr in pair_results],
                    "rule": "xor_all",
                },
            },
            verifier_info={
                "blocks": [b["bits"] for b in blocks],
                "matching": [list(p) for p in matching],
                "pair_results": [pr["result"] for pr in pair_results],
                "final": final,
            },
            raw_structured_input={
                "blocks": [{"block_id": b["block_id"], "bits": b["bits"]} for b in blocks],
                "matching": [list(p) for p in matching],
            },
        )

    def verify(self, example: Example) -> bool:
        vi = example.verifier_info
        return str(vi["final"]) == example.target


def main():
    parser = argparse.ArgumentParser(description="Generate Cross-Block Matching dataset")
    parser.add_argument("--output", type=str, default="data/crossblock_match/")
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-blocks", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--interaction", type=str, default="popcount_mod3")
    parser.add_argument("--reveal", action="store_true")
    args = parser.parse_args()

    cfg = CrossBlockMatchConfig(
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        interaction_rule=args.interaction,
        reveal_matching=args.reveal,
        seed=args.seed,
    )
    gen = CrossBlockMatchGenerator(cfg, seed=args.seed)
    output = Path(args.output)

    train = gen.generate_dataset("train", args.n_train, base_seed=args.seed)
    test = gen.generate_dataset("test", args.n_test, base_seed=args.seed + 100000)
    gen.save_dataset(train, output / "iid_train.jsonl")
    gen.save_dataset(test, output / "iid_test.jsonl")

    # More blocks extrapolation
    cfg_small = CrossBlockMatchConfig(**{**cfg.__dict__, "num_blocks": 4})
    cfg_large = CrossBlockMatchConfig(**{**cfg.__dict__, "num_blocks": 32})
    gen_s = CrossBlockMatchGenerator(cfg_small, seed=args.seed)
    gen_l = CrossBlockMatchGenerator(cfg_large, seed=args.seed + 200000)
    gen.save_dataset(gen_s.generate_dataset("train", args.n_train), output / "length_extrap_train.jsonl")
    gen.save_dataset(gen_l.generate_dataset("test", args.n_test, base_seed=args.seed + 200000), output / "length_extrap_test.jsonl")

    # Revealed vs hidden matching
    cfg_revealed = CrossBlockMatchConfig(**{**cfg.__dict__, "reveal_matching": True})
    gen_r = CrossBlockMatchGenerator(cfg_revealed, seed=args.seed)
    gen.save_dataset(gen_r.generate_dataset("test", args.n_test, base_seed=args.seed + 300000), output / "revealed_test.jsonl")

    print(f"Generated Cross-Block Matching dataset in {output}")


if __name__ == "__main__":
    main()
