"""Global Pseudohash negative control generator.

Task Family 5B: Negative control with globally mixing computation.

The target depends on a toy globally mixed hash function.
Local summaries are insufficient because the hash state is globally entangled.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

from .base import BaseGenerator, Example


@dataclass
class GlobalHashConfig:
    sequence_length: int = 32
    vocab_size: int = 16
    modulus: int = 97
    A: int = 7
    B: int = 3
    accept_set_size: int = 3
    distractor_style: str = "none"  # "none", "interleaved", "prefix"
    seed: int = 42


class GlobalHashGenerator(BaseGenerator):
    task_family = "global_hash"

    def __init__(self, config: GlobalHashConfig | None = None, seed: int = 42):
        super().__init__(seed)
        self.config = config or GlobalHashConfig(seed=seed)
        self._accept_set = self._make_accept_set()

    def _make_accept_set(self) -> set[int]:
        """Generate a fixed accept set based on seed."""
        r = random.Random(self.config.seed + 999)
        return set(r.sample(range(self.config.modulus), min(self.config.accept_set_size, self.config.modulus)))

    def _compute_hash(self, tokens: list[int]) -> int:
        cfg = self.config
        state = 0
        for i, token in enumerate(tokens):
            state = ((state * cfg.A) ^ token ^ (i * cfg.B)) % cfg.modulus
        return state

    def generate_one(self, **params) -> Example:
        cfg = self.config
        for k, v in params.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        # Recompute accept set if config changed
        self._accept_set = self._make_accept_set()

        tokens = [self.rng.randint(0, cfg.vocab_size - 1) for _ in range(cfg.sequence_length)]
        final_state = self._compute_hash(tokens)
        label = final_state in self._accept_set

        accept_list = sorted(self._accept_set)

        # Build prompt
        lines = [
            "You are given a sequence of symbols.",
            "Compute the global hash rule described below and return whether the final hash state is in the accept set.",
            "",
            "Rule:",
            "state = 0",
            "for each symbol token_i at position i:",
            f"    state = ((state * {cfg.A}) XOR token_i XOR ({cfg.B} * i)) mod {cfg.modulus}",
            "",
            f"Accept set: {{{', '.join(str(x) for x in accept_list)}}}",
            "",
            "Sequence:",
            " ".join(str(t) for t in tokens),
            "",
            "Return TRUE if final state is in the accept set; else FALSE.",
        ]
        input_text = "\n".join(lines)
        target = "TRUE" if label else "FALSE"

        # Compute intermediate states (chunk-wise)
        chunk_size = max(1, cfg.sequence_length // 4)
        intermediate_states = []
        state = 0
        for i, token in enumerate(tokens):
            state = ((state * cfg.A) ^ token ^ (i * cfg.B)) % cfg.modulus
            if (i + 1) % chunk_size == 0:
                intermediate_states.append({"position": i, "state": state})

        task_name = f"global_hash_len{cfg.sequence_length}_v{cfg.vocab_size}_m{cfg.modulus}"

        return Example(
            task_family=self.task_family,
            task_name=task_name,
            split="",
            input_text=input_text,
            target=target,
            intermediate_targets={
                "final_state": final_state,
                "intermediate_states": intermediate_states,
            },
            meta={
                "seed": self.seed,
                "sequence_length": cfg.sequence_length,
                "vocab_size": cfg.vocab_size,
                "modulus": cfg.modulus,
                "accept_set": accept_list,
                "difficulty": "easy" if cfg.sequence_length <= 16 else ("medium" if cfg.sequence_length <= 64 else "hard"),
            },
            oracle_structure={
                "chunk_agents": [
                    {
                        "chunk_id": ci,
                        "tokens": tokens[ci * chunk_size : (ci + 1) * chunk_size],
                        "start_position": ci * chunk_size,
                        "task": "Compute hash state for this chunk given carry-in state.",
                    }
                    for ci in range(cfg.sequence_length // chunk_size)
                ],
                "aggregator_input": {
                    "intermediate_states": intermediate_states,
                    "accept_set": accept_list,
                },
            },
            verifier_info={
                "tokens": tokens,
                "final_state": final_state,
                "in_accept_set": label,
                "A": cfg.A,
                "B": cfg.B,
                "modulus": cfg.modulus,
                "accept_set": accept_list,
            },
            raw_structured_input={
                "tokens": tokens,
                "hash_params": {"A": cfg.A, "B": cfg.B, "modulus": cfg.modulus},
                "accept_set": accept_list,
            },
        )

    def verify(self, example: Example) -> bool:
        vi = example.verifier_info
        # Recompute
        state = 0
        for i, token in enumerate(vi["tokens"]):
            state = ((state * vi["A"]) ^ token ^ (i * vi["B"])) % vi["modulus"]
        expected = state in set(vi["accept_set"])
        return example.target == ("TRUE" if expected else "FALSE")


def main():
    parser = argparse.ArgumentParser(description="Generate Global Hash dataset")
    parser.add_argument("--output", type=str, default="data/global_hash/")
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq-length", type=int, default=32)
    parser.add_argument("--vocab-size", type=int, default=16)
    parser.add_argument("--modulus", type=int, default=97)
    args = parser.parse_args()

    cfg = GlobalHashConfig(
        sequence_length=args.seq_length,
        vocab_size=args.vocab_size,
        modulus=args.modulus,
        seed=args.seed,
    )
    gen = GlobalHashGenerator(cfg, seed=args.seed)
    output = Path(args.output)

    train = gen.generate_dataset("train", args.n_train, base_seed=args.seed)
    test = gen.generate_dataset("test", args.n_test, base_seed=args.seed + 100000)
    gen.save_dataset(train, output / "iid_train.jsonl")
    gen.save_dataset(test, output / "iid_test.jsonl")

    # Length extrapolation
    cfg_short = GlobalHashConfig(**{**cfg.__dict__, "sequence_length": 16})
    cfg_long = GlobalHashConfig(**{**cfg.__dict__, "sequence_length": 128})
    gen_s = GlobalHashGenerator(cfg_short, seed=args.seed)
    gen_l = GlobalHashGenerator(cfg_long, seed=args.seed + 200000)
    gen.save_dataset(gen_s.generate_dataset("train", args.n_train), output / "length_extrap_train.jsonl")
    gen.save_dataset(gen_l.generate_dataset("test", args.n_test, base_seed=args.seed + 200000), output / "length_extrap_test.jsonl")

    print(f"Generated Global Hash dataset in {output}")


if __name__ == "__main__":
    main()
