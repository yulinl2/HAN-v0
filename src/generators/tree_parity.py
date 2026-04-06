"""Tree-of-Parities with Distractors generator (Task Family 1).

Motivation
----------
This is the *cleanest* positive-case task in the benchmark.  It is
designed to produce a problem where:

* The input is naturally partitioned into independent *blocks*.
* Each block contains a mix of *relevant* bits and *distractor* bits.
* A compact *local summary* (the parity of the relevant bits) is both
  sufficient and verifiable per block.
* The *global target* is a deterministic function (XOR tree) of the
  local summaries.

Because XOR is associative and the block parities are independent, a
hierarchical model that correctly identifies and summarises each block
can solve the task with O(B) local work (B = block size) regardless of
the total input length, while a flat model must attend over all N tokens
simultaneously.

Compositional Structure
-----------------------
Given blocks b_1, ..., b_K with relevant bits R_i per block:

    local_summary_i  =  sum(R_i) mod 2          (block parity)
    target           =  XOR-tree(local_summary_1, ..., local_summary_K)

The XOR tree groups summaries by a configurable branching factor and
recursively XORs groups until a single root bit remains.

Marker Modes
------------
Three modes control how the model distinguishes relevant from distractor
tokens, creating a difficulty gradient:

* ``explicit`` — Relevant tokens are prefixed "R", distractors "D".
  The model just needs to filter by prefix.
* ``implicit`` — Relevant tokens use uppercase prefix ("A"), distractors
  lowercase ("a").  Slightly harder to learn but still deterministic.
* ``hidden-rule`` — All tokens share the same "T" prefix.  Relevant
  positions are chosen randomly per block and are not marked.  The model
  must learn the positional rule from the data distribution.

Extrapolation Axes
------------------
* **Length** — Increase ``num_blocks`` and/or ``block_size``.
* **Noise** — Decrease the ratio of relevant bits to total block size.
* **Structure** — Vary ``tree_branching_factor`` and tree depth.

Scientific Implication
----------------------
If Oracle-HAN achieves near-perfect accuracy while the flat transformer
degrades with increasing length or noise, it demonstrates that
hierarchical processing with correct routing exploits compositional
structure.  If Learned-HAN also succeeds, it shows that the routing can
be discovered from data.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from .base import BaseGenerator, Example


@dataclass
class TreeParityConfig:
    """Configuration for the Tree-of-Parities generator.

    Parameters
    ----------
    num_blocks : int
        Number of independent blocks (K).  Each block is processed by
        one local agent in the Oracle-HAN.  More blocks = longer input.
    block_size : int
        Total tokens per block (relevant + distractor).
    num_relevant_per_block : int
        Number of relevant bits per block.  Must be <= block_size.
        The parity is computed over these bits only.
    distractor_ratio : float
        Reserved for future use (ratio derived from block_size and
        num_relevant_per_block).
    tree_branching_factor : int
        Branching factor of the XOR reduction tree.  Default 2 gives a
        binary tree; 3 or higher gives wider, shallower trees.
    tree_depth : int or None
        If None, depth is determined automatically from num_blocks and
        branching_factor.
    relevant_marker_mode : str
        How relevant tokens are distinguished: "explicit" (R/D prefix),
        "implicit" (uppercase/lowercase), "hidden-rule" (uniform prefix,
        random positions).
    symbol_alphabet_size : int
        Currently fixed at 2 (binary bits).
    distractor_type : str
        How distractor bits are generated: "random_bits" (uniform),
        "near_relevant" (same distribution), "patterned" (alternating).
    output_mode : str
        Output format for the target (currently "bit": single 0/1).
    seed : int
        Random seed for reproducibility.
    """
    num_blocks: int = 4
    block_size: int = 8
    num_relevant_per_block: int = 3
    distractor_ratio: float = 0.5
    tree_branching_factor: int = 2
    tree_depth: int | None = None  # auto from num_blocks if None
    relevant_marker_mode: str = "explicit"  # "explicit", "implicit", "hidden-rule"
    symbol_alphabet_size: int = 2
    distractor_type: str = "random_bits"  # "random_bits", "near_relevant", "patterned"
    output_mode: str = "bit"
    seed: int = 42

    def __post_init__(self):
        if self.num_relevant_per_block > self.block_size:
            raise ValueError(
                f"num_relevant_per_block ({self.num_relevant_per_block}) "
                f"must be <= block_size ({self.block_size})"
            )
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {self.num_blocks}")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")


class TreeParityGenerator(BaseGenerator):
    """Generator for the Tree-of-Parities with Distractors task.

    Produces examples where:
    1. The input contains K blocks, each with relevant and distractor bits.
    2. The local summary per block is the parity (mod-2 sum) of relevant bits.
    3. The global target is the XOR-tree reduction of all block parities.

    The generator populates all ``Example`` fields including
    ``oracle_structure`` (block boundaries and per-block task descriptions)
    and ``verifier_info`` (relevant bits per block, block parities, root
    value) for independent verification.
    """
    task_family = "tree_parity"

    def __init__(self, config: TreeParityConfig | None = None, seed: int = 42):
        super().__init__(seed)
        self.config = config or TreeParityConfig(seed=seed)

    def _make_block(self, block_id: int) -> dict:
        """Generate a single block with relevant bits and distractors."""
        cfg = self.config
        relevant_bits = [self.rng.randint(0, 1) for _ in range(cfg.num_relevant_per_block)]
        num_distractors = cfg.block_size - cfg.num_relevant_per_block

        if cfg.distractor_type == "random_bits":
            distractors = [self.rng.randint(0, 1) for _ in range(num_distractors)]
        elif cfg.distractor_type == "near_relevant":
            distractors = [self.rng.randint(0, 1) for _ in range(num_distractors)]
        elif cfg.distractor_type == "patterned":
            distractors = [(i % 2) for i in range(num_distractors)]
        else:
            distractors = [self.rng.randint(0, 1) for _ in range(num_distractors)]

        # Build token list with markers
        tokens = []
        relevant_positions = []
        if cfg.relevant_marker_mode == "explicit":
            rel_tokens = [f"R{b}" for b in relevant_bits]
            dis_tokens = [f"D{d}" for d in distractors]
            all_tokens = rel_tokens + dis_tokens
            self.rng.shuffle(all_tokens)
            tokens = all_tokens
            relevant_positions = [i for i, t in enumerate(tokens) if t.startswith("R")]
        elif cfg.relevant_marker_mode == "implicit":
            # Relevant tokens use uppercase, distractors lowercase
            rel_tokens = [f"A{b}" for b in relevant_bits]
            dis_tokens = [f"a{d}" for d in distractors]
            all_tokens = rel_tokens + dis_tokens
            self.rng.shuffle(all_tokens)
            tokens = all_tokens
            relevant_positions = [i for i, t in enumerate(tokens) if t[0].isupper()]
        elif cfg.relevant_marker_mode == "hidden-rule":
            # Relevant tokens are placed at randomly chosen positions.
            # All tokens share the same "T" prefix, so the model must
            # learn which positions are relevant from the data distribution.
            all_bits = relevant_bits + distractors
            self.rng.shuffle(all_bits)
            tokens = [f"T{b}" for b in all_bits]
            positions = sorted(self.rng.sample(range(len(tokens)), cfg.num_relevant_per_block))
            for idx, pos in enumerate(positions):
                tokens[pos] = f"T{relevant_bits[idx]}"
            relevant_positions = positions

        block_parity = sum(relevant_bits) % 2
        return {
            "block_id": block_id,
            "tokens": tokens,
            "relevant_bits": relevant_bits,
            "relevant_positions": relevant_positions,
            "block_parity": block_parity,
        }

    def _build_xor_tree(self, parities: list[int]) -> tuple[int, dict]:
        """Build a binary XOR tree over block parities. Returns (root_value, tree_structure)."""
        bf = self.config.tree_branching_factor
        level = list(parities)
        tree_levels = [level[:]]
        while len(level) > 1:
            next_level = []
            for i in range(0, len(level), bf):
                group = level[i : i + bf]
                val = 0
                for g in group:
                    val ^= g
                next_level.append(val)
            level = next_level
            tree_levels.append(level[:])
        root = level[0] if level else 0
        tree_structure = {"levels": tree_levels, "branching_factor": bf}
        return root, tree_structure

    def generate_one(self, **params) -> Example:
        cfg = self.config
        # Override config with params
        for k, v in params.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)

        blocks = [self._make_block(i) for i in range(cfg.num_blocks)]
        block_parities = [b["block_parity"] for b in blocks]
        root_value, tree_structure = self._build_xor_tree(block_parities)

        # Build input text
        lines = []
        lines.append(f"You are given {cfg.num_blocks} regions.")
        lines.append("Each region contains many symbols.")
        if cfg.relevant_marker_mode == "explicit":
            lines.append("Only symbols with prefix R are relevant. Symbols with prefix D are distractors.")
        elif cfg.relevant_marker_mode == "implicit":
            lines.append("Only uppercase-prefixed symbols are relevant. Lowercase-prefixed symbols are distractors.")
        elif cfg.relevant_marker_mode == "hidden-rule":
            lines.append("Some symbols are relevant based on a positional rule. Determine which are relevant.")
        lines.append("")

        for block in blocks:
            lines.append(f"Region {block['block_id'] + 1}: {' '.join(block['tokens'])}")
        lines.append("")
        lines.append("First compute the parity bit of each region using only the relevant symbols.")
        lines.append("Then compute the parity of those region parity bits.")
        lines.append("Return only the final bit.")

        input_text = "\n".join(lines)

        # Build oracle structure
        oracle_blocks = []
        for block in blocks:
            oracle_blocks.append({
                "block_id": block["block_id"],
                "tokens": block["tokens"],
                "task": "Compute block parity using relevant symbols only.",
            })

        # Build intermediate targets
        tree_internal = []
        for level in tree_structure["levels"][1:]:
            tree_internal.extend(level)

        task_name = (
            f"tree_parity_b{cfg.num_blocks}_s{cfg.block_size}"
            f"_r{cfg.num_relevant_per_block}_d{cfg.distractor_type}"
        )

        return Example(
            task_family=self.task_family,
            task_name=task_name,
            split="",
            input_text=input_text,
            target=str(root_value),
            intermediate_targets={
                "block_parities": block_parities,
                "tree_internal_values": tree_internal,
            },
            meta={
                "seed": self.seed,
                "num_blocks": cfg.num_blocks,
                "block_size": cfg.block_size,
                "num_relevant_per_block": cfg.num_relevant_per_block,
                "distractor_type": cfg.distractor_type,
                "relevant_marker_mode": cfg.relevant_marker_mode,
                "difficulty": self._difficulty_label(cfg),
            },
            oracle_structure={
                "blocks": oracle_blocks,
                "composition_tree": {
                    "type": "xor_tree",
                    "structure": tree_structure,
                },
                "aggregator_input": {
                    "block_summaries": block_parities,
                    "composition_tree": tree_structure,
                },
            },
            verifier_info={
                "block_relevant_bits": [b["relevant_bits"] for b in blocks],
                "block_parities": block_parities,
                "root_value": root_value,
            },
            raw_structured_input={
                "blocks": [
                    {
                        "block_id": b["block_id"],
                        "tokens": b["tokens"],
                        "relevant_bits": b["relevant_bits"],
                        "relevant_positions": b["relevant_positions"],
                    }
                    for b in blocks
                ],
                "tree_structure": tree_structure,
            },
        )

    def verify(self, example: Example) -> bool:
        """Verify the example target by recomputing from relevant bits."""
        vi = example.verifier_info
        block_bits = vi["block_relevant_bits"]
        expected_parities = [sum(bits) % 2 for bits in block_bits]
        if expected_parities != vi["block_parities"]:
            return False
        # Recompute tree
        root, _ = self._build_xor_tree(expected_parities)
        return str(root) == example.target

    def _difficulty_label(self, cfg: TreeParityConfig) -> str:
        total = cfg.num_blocks * cfg.block_size
        if total <= 32:
            return "easy"
        elif total <= 128:
            return "medium"
        else:
            return "hard"


def main():
    parser = argparse.ArgumentParser(description="Generate Tree-of-Parities dataset")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output", type=str, default="data/tree_parity/")
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    # IID params
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--num-relevant", type=int, default=3)
    parser.add_argument("--distractor-type", type=str, default="random_bits")
    parser.add_argument("--marker-mode", type=str, default="explicit")
    args = parser.parse_args()

    if args.config:
        import yaml
        with open(args.config) as f:
            raw_config = yaml.safe_load(f)
        # Use config file params
        gen_params = raw_config.get("generator", {})
        cfg = TreeParityConfig(**gen_params)
    else:
        cfg = TreeParityConfig(
            num_blocks=args.num_blocks,
            block_size=args.block_size,
            num_relevant_per_block=args.num_relevant,
            distractor_type=args.distractor_type,
            relevant_marker_mode=args.marker_mode,
            seed=args.seed,
        )

    gen = TreeParityGenerator(cfg, seed=args.seed)
    output = Path(args.output)

    # IID split
    train = gen.generate_dataset("train", args.n_train, base_seed=args.seed)
    test = gen.generate_dataset("test", args.n_test, base_seed=args.seed + 100000)
    gen.save_dataset(train, output / "iid_train.jsonl")
    gen.save_dataset(test, output / "iid_test.jsonl")

    # Length extrapolation: train on small, test on large
    cfg_short = TreeParityConfig(**{**cfg.__dict__, "num_blocks": 4, "block_size": 8})
    cfg_long = TreeParityConfig(**{**cfg.__dict__, "num_blocks": 16, "block_size": 32})
    gen_short = TreeParityGenerator(cfg_short, seed=args.seed)
    gen_long = TreeParityGenerator(cfg_long, seed=args.seed + 200000)
    gen.save_dataset(
        gen_short.generate_dataset("train", args.n_train, base_seed=args.seed),
        output / "length_extrap_train.jsonl",
    )
    gen.save_dataset(
        gen_long.generate_dataset("test", args.n_test, base_seed=args.seed + 200000),
        output / "length_extrap_test.jsonl",
    )

    # Noise extrapolation: train low distractor, test high distractor
    cfg_low = TreeParityConfig(**{**cfg.__dict__, "num_relevant_per_block": 4, "block_size": 8})
    cfg_high = TreeParityConfig(**{**cfg.__dict__, "num_relevant_per_block": 2, "block_size": 16})
    gen_low = TreeParityGenerator(cfg_low, seed=args.seed)
    gen_high = TreeParityGenerator(cfg_high, seed=args.seed + 300000)
    gen.save_dataset(
        gen_low.generate_dataset("train", args.n_train, base_seed=args.seed),
        output / "noise_extrap_train.jsonl",
    )
    gen.save_dataset(
        gen_high.generate_dataset("test", args.n_test, base_seed=args.seed + 300000),
        output / "noise_extrap_test.jsonl",
    )

    print(f"Generated Tree-of-Parities dataset in {output}")


if __name__ == "__main__":
    main()
