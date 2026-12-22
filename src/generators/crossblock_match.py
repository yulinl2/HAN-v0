"""Cross-Block Random Matching — negative control (Task Family 5A).

Motivation
----------
This control asks whether the evidence delivered to a model determines
the answer. A hidden, independently sampled pairing can yield different
targets for the very same prompt. A reader with access to the entire
prompt can still be missing information.

Pairwise computation
--------------------
Given blocks b_1, ..., b_K and a hidden matching M = {(i_1, j_1), ...}:

    For each pair (i, j) in M:
        pair_result = interaction(b_i, b_j, rule)

    target = XOR(pair_result_1, ..., pair_result_{K/2})

The interaction function is deliberately *non-linear* and
*matching-dependent*:

* ``popcount_mod3`` — ``int((popcount(b_i) + popcount(b_j)) % 3 == 0)``.
  Once the pairing is available, one residue modulo 3 per block suffices.
* ``equality_match`` — ``int(b_i == b_j)``.  Requires exact comparison.
* ``pair_hash`` — A non-linear rolling hash over aligned bit pairs:
  ``h = (h * 5 + a[k] * 3 + b[k] * 7 + k) % 11; result = int(h < 5)``.

Bug History
-----------
The original XOR-based rule used ``sum(a_i XOR b_i) mod 2``, which
is mathematically equivalent to ``XOR(all_bits)`` — completely
independent of the matching.  This was caught during scientific
validation testing and replaced with the popcount-mod-3 rule above.

What each reader receives
-------------------------
With four one-bit blocks 0, 0, 1, 1 and the default rule, pairing the
two zeros together yields target 1. Either mixed pairing yields target 0.
Under a uniform draw over the three matchings, a prompt-only reader
has minimum conditional error 1/3 on these fixed blocks. This calculation
assumes no seed, metadata or other side information.

The reveal flag controls the text only. OracleHTNDataset in
src/training/dataset.py takes already paired blocks from pair_agents
in either condition. Compare accuracy at a fixed budget or minimum
budget at a target error within each information condition. A gap across
conditions can reflect access to the pairing itself.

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
        If True, the prompt reveals which blocks are paired. The oracle
        structure always contains this information.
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
    perfect matching. The target combines pairwise interactions by XOR.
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
            # Each block can be reduced to its count modulo three.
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
