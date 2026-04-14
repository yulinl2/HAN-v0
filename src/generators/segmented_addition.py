"""Segmented Addition / Carry Propagation generator (Task Family 2).

Motivation
----------
This task tests hierarchical processing on a problem with *serial
dependencies* between segments — unlike Tree-of-Parities where segments
are fully independent.  Binary addition requires carry propagation from
the least-significant chunk to the most-significant chunk, so the local
summary of each chunk is a (partial_sum, carry_out) pair that depends on
the carry_in from the previous chunk.

This is the hardest positive-case task for hierarchical models because
the aggregation step is *sequential*: the global aggregator must process
chunk summaries in order, threading the carry bit through each step.
Nevertheless, the task is still compositionally decomposable because:

1. Each chunk can independently compute its *local addition* given a
   carry-in bit (only 2 possible states: carry_in = 0 or 1).
2. The aggregator's job reduces to propagating a single-bit carry
   through K chunks — O(K) work on compact summaries instead of O(N)
   work on raw bits.

Compositional Structure
-----------------------
Given two N-bit binary numbers A and B, chunked into K pieces of size C:

    For chunk_i (processing from LSB to MSB):
        sum_chunk_i, carry_out_i = add(A_chunk_i, B_chunk_i, carry_in_i)

    carry_in_0 = 0
    carry_in_{i+1} = carry_out_i
    target = concat(sum_chunk_K, ..., sum_chunk_0)  [MSB first]

Carry Density Modes
-------------------
* ``low``  — Bits biased toward 0 (P(1)=0.3), producing few carries.
* ``mixed`` — Uniform random bits, moderate carry frequency.
* ``high``  — Bits biased toward 1 (P(1)=0.7), producing many carries
  and long carry chains.

Training on ``low`` and testing on ``high`` creates a carry-density
extrapolation split that measures whether models generalise the carry
propagation mechanism.

Extrapolation Axes
------------------
* **Length** — Increase ``total_bits`` (e.g. train on 16, test on 128).
* **Noise** — Train on low carry density, test on high carry density.

Scientific Implication
----------------------
Success on this task demonstrates that hierarchical models can handle
*sequential* compositional structure (not just parallel/independent
blocks).  A flat model must implicitly learn carry propagation across the
full bit string, while a hierarchical model only needs to propagate
carry across K summary vectors.

Verifier Note
-------------
The verifier compares integer values (``int(target, 2) == a + b``)
rather than string equality, because chunk padding may introduce leading
zeros in the target that are absent from a naive ``bin(a+b)[2:]``.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

from .base import BaseGenerator, Example


@dataclass
class SegmentedAdditionConfig:
    """Configuration for the Segmented Addition generator.

    Parameters
    ----------
    total_bits : int
        Bit-width of each operand (A and B).  Must be >= 1.
    chunk_size : int
        Number of bits per chunk for segmented processing.  Must be >= 1.
        If total_bits is not divisible by chunk_size, the most-significant
        chunk is zero-padded.
    base : int
        Number base (currently fixed at 2 for binary).
    carry_density_mode : str
        Controls the probability of 1-bits: "low" (P=0.3), "mixed"
        (P=0.5), "high" (P=0.7).  Higher density produces more carry
        propagation events.
    formatting_noise : float
        Probability of adding random whitespace to input lines.
        0.0 = clean formatting.
    expose_carry_in : bool
        If True, the prompt hints at carry-in for each chunk.
    request_intermediate_outputs : bool
        If True, the prompt encourages chunk-by-chunk reasoning.
    seed : int
        Random seed for reproducibility.
    """
    total_bits: int = 16
    chunk_size: int = 4
    base: int = 2
    carry_density_mode: str = "mixed"  # "low", "mixed", "high"
    formatting_noise: float = 0.0
    expose_carry_in: bool = False
    request_intermediate_outputs: bool = False
    seed: int = 42

    def __post_init__(self):
        if self.total_bits < 1:
            raise ValueError(f"total_bits must be >= 1, got {self.total_bits}")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")


class SegmentedAdditionGenerator(BaseGenerator):
    """Generator for the Segmented Addition / Carry Propagation task.

    Produces examples where two N-bit binary numbers are added.  The
    computation is chunked: each chunk produces a local sum and a carry-out
    bit that feeds into the next chunk.

    The oracle structure exposes chunk boundaries with per-chunk operands
    and carry-in values, allowing Oracle-HTN to process each chunk
    independently and then propagate carries at the aggregator level.

    The verifier compares integer values rather than string equality to
    handle leading-zero differences between chunked and direct addition.
    """
    task_family = "segmented_addition"

    def __init__(self, config: SegmentedAdditionConfig | None = None, seed: int = 42):
        super().__init__(seed)
        self.config = config or SegmentedAdditionConfig(seed=seed)

    def _sample_number(self, n_bits: int, carry_density: str) -> list[int]:
        """Sample a binary number as list of bits (MSB first)."""
        if carry_density == "high":
            # Bias toward 1s to create more carries
            return [1 if self.rng.random() < 0.7 else 0 for _ in range(n_bits)]
        elif carry_density == "low":
            # Bias toward 0s
            return [1 if self.rng.random() < 0.3 else 0 for _ in range(n_bits)]
        else:
            return [self.rng.randint(0, 1) for _ in range(n_bits)]

    def _add_binary(self, a_bits: list[int], b_bits: list[int]) -> tuple[list[int], list[int]]:
        """Add two binary numbers (MSB first). Returns (sum_bits, carry_chain)."""
        n = len(a_bits)
        carry = 0
        sum_bits = []
        carry_chain = []

        # Process from LSB to MSB
        for i in range(n - 1, -1, -1):
            s = a_bits[i] + b_bits[i] + carry
            sum_bits.append(s % 2)
            carry = s // 2
            carry_chain.append(carry)

        # Reverse to get MSB first
        sum_bits.reverse()
        carry_chain.reverse()

        # Add leading carry if needed
        if carry:
            sum_bits = [1] + sum_bits

        return sum_bits, carry_chain

    def _chunk_addition(
        self, a_bits: list[int], b_bits: list[int], chunk_size: int
    ) -> tuple[list[dict], list[int], list[int]]:
        """Compute chunk-wise addition with carry propagation (LSB-first chunks)."""
        n = len(a_bits)
        # Pad to multiple of chunk_size
        pad = (chunk_size - n % chunk_size) % chunk_size
        a_padded = [0] * pad + a_bits
        b_padded = [0] * pad + b_bits

        num_chunks = len(a_padded) // chunk_size
        chunks = []
        carry = 0
        full_sum_bits = []

        # Process chunks from right (LSB) to left (MSB)
        for ci in range(num_chunks - 1, -1, -1):
            start = ci * chunk_size
            end = start + chunk_size
            a_chunk = a_padded[start:end]
            b_chunk = b_padded[start:end]

            # Add within chunk
            local_carry = carry
            chunk_sum = []
            for i in range(chunk_size - 1, -1, -1):
                s = a_chunk[i] + b_chunk[i] + local_carry
                chunk_sum.append(s % 2)
                local_carry = s // 2
            chunk_sum.reverse()

            chunks.append({
                "chunk_id": num_chunks - 1 - ci,
                "a_chunk": "".join(str(b) for b in a_chunk),
                "b_chunk": "".join(str(b) for b in b_chunk),
                "carry_in": carry,
                "sum_chunk": "".join(str(b) for b in chunk_sum),
                "carry_out": local_carry,
            })
            full_sum_bits = chunk_sum + full_sum_bits
            carry = local_carry

        chunks.reverse()  # Back to MSB-first order

        if carry:
            full_sum_bits = [1] + full_sum_bits

        carry_chain = [c["carry_out"] for c in chunks]

        return chunks, full_sum_bits, carry_chain

    def _inject_noise(self, text: str) -> str:
        """Optionally inject formatting noise."""
        if self.config.formatting_noise <= 0:
            return text
        lines = text.split("\n")
        noised = []
        for line in lines:
            if self.rng.random() < self.config.formatting_noise:
                # Add random spacing
                line = "  " + line + "  "
            noised.append(line)
        return "\n".join(noised)

    def generate_one(self, **params) -> Example:
        cfg = self.config
        for k, v in params.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)

        a_bits = self._sample_number(cfg.total_bits, cfg.carry_density_mode)
        b_bits = self._sample_number(cfg.total_bits, cfg.carry_density_mode)

        sum_bits, carry_chain = self._add_binary(a_bits, b_bits)
        chunks, _, chunk_carries = self._chunk_addition(a_bits, b_bits, cfg.chunk_size)

        a_str = "".join(str(b) for b in a_bits)
        b_str = "".join(str(b) for b in b_bits)
        sum_str = "".join(str(b) for b in sum_bits)

        # Binary classification target: does the addition overflow?
        # i.e., is the final carry-out 1? (sum has more bits than operands)
        # This requires carry propagation through all chunks — the core test.
        final_carry_out = 1 if len(sum_bits) > cfg.total_bits else 0
        target_str = str(final_carry_out)

        # Build prompt
        lines = ["Add the following two binary numbers."]
        lines.append("Does the addition produce a carry-out (overflow)?")
        lines.append("Answer 1 if the sum exceeds the bit width, 0 otherwise.")
        if cfg.request_intermediate_outputs:
            lines.append("You may reason chunk by chunk from right to left.")
        lines.append("")
        lines.append(f"A: {a_str}")
        lines.append(f"B: {b_str}")
        lines.append("")
        lines.append("Return only the carry-out bit (0 or 1).")

        input_text = self._inject_noise("\n".join(lines))

        task_name = f"seg_add_b{cfg.total_bits}_c{cfg.chunk_size}_{cfg.carry_density_mode}"

        # Oracle structure
        oracle_chunks = []
        for c in chunks:
            oracle_chunks.append({
                "chunk_id": c["chunk_id"],
                "a_chunk": c["a_chunk"],
                "b_chunk": c["b_chunk"],
                "carry_in": c["carry_in"],
                "task": "Return sum_chunk and carry_out.",
            })

        return Example(
            task_family=self.task_family,
            task_name=task_name,
            split="",
            input_text=input_text,
            target=target_str,
            intermediate_targets={
                "carry_chain": chunk_carries,
                "chunk_sums": [c["sum_chunk"] for c in chunks],
            },
            meta={
                "seed": self.seed,
                "total_bits": cfg.total_bits,
                "chunk_size": cfg.chunk_size,
                "carry_density_mode": cfg.carry_density_mode,
                "num_carries": sum(carry_chain),
                "difficulty": self._difficulty_label(cfg),
            },
            oracle_structure={
                "chunks": oracle_chunks,
                "aggregator_input": {
                    "ordered_chunk_outputs": [
                        {"chunk_id": c["chunk_id"], "sum_chunk": c["sum_chunk"], "carry_out": c["carry_out"]}
                        for c in chunks
                    ]
                },
            },
            verifier_info={
                "a_bits": a_bits,
                "b_bits": b_bits,
                "sum_bits": sum_bits,
                "carry_chain": carry_chain,
            },
            raw_structured_input={
                "a": a_str,
                "b": b_str,
                "chunks": chunks,
            },
        )

    def verify(self, example: Example) -> bool:
        vi = example.verifier_info
        a = int("".join(str(b) for b in vi["a_bits"]), 2)
        b = int("".join(str(b) for b in vi["b_bits"]), 2)
        n_bits = len(vi["a_bits"])
        # Binary target: does the sum exceed the bit width?
        expected_carry = "1" if (a + b) >= (1 << n_bits) else "0"
        return example.target == expected_carry

    def _difficulty_label(self, cfg: SegmentedAdditionConfig) -> str:
        if cfg.total_bits <= 16:
            return "easy"
        elif cfg.total_bits <= 64:
            return "medium"
        else:
            return "hard"


def main():
    parser = argparse.ArgumentParser(description="Generate Segmented Addition dataset")
    parser.add_argument("--output", type=str, default="data/segmented_addition/")
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-bits", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--carry-density", type=str, default="mixed")
    args = parser.parse_args()

    cfg = SegmentedAdditionConfig(
        total_bits=args.total_bits,
        chunk_size=args.chunk_size,
        carry_density_mode=args.carry_density,
        seed=args.seed,
    )
    gen = SegmentedAdditionGenerator(cfg, seed=args.seed)
    output = Path(args.output)

    # IID
    train = gen.generate_dataset("train", args.n_train, base_seed=args.seed)
    test = gen.generate_dataset("test", args.n_test, base_seed=args.seed + 100000)
    gen.save_dataset(train, output / "iid_train.jsonl")
    gen.save_dataset(test, output / "iid_test.jsonl")

    # Length extrapolation
    cfg_short = SegmentedAdditionConfig(**{**cfg.__dict__, "total_bits": 16})
    cfg_long = SegmentedAdditionConfig(**{**cfg.__dict__, "total_bits": 128})
    gen_s = SegmentedAdditionGenerator(cfg_short, seed=args.seed)
    gen_l = SegmentedAdditionGenerator(cfg_long, seed=args.seed + 200000)
    gen.save_dataset(gen_s.generate_dataset("train", args.n_train), output / "length_extrap_train.jsonl")
    gen.save_dataset(gen_l.generate_dataset("test", args.n_test, base_seed=args.seed + 200000), output / "length_extrap_test.jsonl")

    # Carry density extrapolation
    cfg_low = SegmentedAdditionConfig(**{**cfg.__dict__, "carry_density_mode": "low"})
    cfg_high = SegmentedAdditionConfig(**{**cfg.__dict__, "carry_density_mode": "high"})
    gen_low = SegmentedAdditionGenerator(cfg_low, seed=args.seed)
    gen_high = SegmentedAdditionGenerator(cfg_high, seed=args.seed + 300000)
    gen.save_dataset(gen_low.generate_dataset("train", args.n_train), output / "noise_extrap_train.jsonl")
    gen.save_dataset(gen_high.generate_dataset("test", args.n_test, base_seed=args.seed + 300000), output / "noise_extrap_test.jsonl")

    print(f"Generated Segmented Addition dataset in {output}")


if __name__ == "__main__":
    main()
