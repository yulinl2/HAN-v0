"""Cross-Block Random Matching negative control generator.

Task Family 5A: Negative control where local summaries are insufficient.

The target depends on hidden random pairings across distant blocks.
No local block summary is sufficient without knowing the global partner assignment.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

from .base import BaseGenerator, Example


@dataclass
class CrossBlockMatchConfig:
    num_blocks: int = 8
    block_size: int = 8
    interaction_rule: str = "xor_match"  # "xor_match", "equality_match", "pair_hash"
    reveal_matching: bool = False
    distractor_ratio: float = 0.0
    seed: int = 42


class CrossBlockMatchGenerator(BaseGenerator):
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
        if rule == "xor_match":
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
    parser.add_argument("--interaction", type=str, default="xor_match")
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
