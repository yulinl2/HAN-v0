"""Global Pseudohash — negative control (Task Family 5B).

Motivation
----------
This is the second *negative control* task, testing a different failure
mode for hierarchical models than Cross-Block Matching.  Here, the
computation is *inherently sequential and globally mixing*: each token
updates a running hash state that depends on the *entire* prefix seen
so far.

The hash function is:

    state_0 = 0
    state_{i+1} = ((state_i * A) XOR token_i XOR (B * i)) mod M

    target = "TRUE" if state_N in accept_set else "FALSE"

Because the hash mixes multiplicatively (``state * A``) and uses XOR
with position-dependent terms (``B * i``), changing any single early
token cascades through all subsequent states.  This means:

1. **No local summary is sufficient.** A chunk of tokens cannot produce
   a fixed-size summary that is independent of the preceding hash state.
   The chunk's output depends on its carry-in state, and there are M
   possible carry-in values (not just 2 as in binary addition).

2. **The state space is large.** With modulus M (default 97), there are
   97 possible intermediate states — far too many for a small summary
   vector to enumerate.

This is qualitatively different from Segmented Addition, where each
chunk has only 2 possible behaviours (carry_in = 0 or 1).  The hash
modulus creates exponentially many possible state trajectories through
any given chunk.

Scientific Purpose
------------------
If hierarchical models show no advantage (or a disadvantage) on this
task relative to flat models, it confirms that the hierarchical
inductive bias only helps when local summaries are genuinely sufficient.
This validates the benchmark's positive-case results: the HAN advantage
there is not an artifact of the architecture having more parameters or
a different optimisation landscape, but specifically arises from
matching the computational structure.

Accept Set
----------
A random subset of {0, ..., M-1} (default size 48, approximately M/2)
determines whether the final hash state maps to TRUE or FALSE.  The
accept set is fixed per seed to ensure deterministic labels.  The size
should be roughly half the modulus for balanced TRUE/FALSE labels.

Intermediate States
-------------------
Intermediate hash states are recorded at regular chunk boundaries
(every sequence_length/4 tokens) for diagnostic purposes.  These show
how the state evolves and confirm the global mixing property.

Extrapolation Axes
------------------
* **Length** — Increase ``sequence_length`` (train on 16, test on 128).
  Longer sequences have more mixing steps, making the task harder for
  all models but especially for any model that tries to summarise
  locally.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

from .base import BaseGenerator, Example


@dataclass
class GlobalHashConfig:
    """Configuration for the Global Pseudohash generator.

    Parameters
    ----------
    sequence_length : int
        Number of tokens in the input sequence.
    vocab_size : int
        Token values are drawn from {0, ..., vocab_size - 1}.
    modulus : int
        Hash state space size.  Larger moduli create more possible
        intermediate states, making local summarisation harder.
        Default 97 (a prime, ensuring good mixing).
    A : int
        Multiplicative constant in the hash update rule.
    B : int
        Position-dependent XOR constant in the hash update rule.
    accept_set_size : int
        Number of hash states that map to TRUE.  Should be approximately
        modulus/2 for balanced labels.  Default 48 (≈97/2) ensures
        roughly 50% TRUE/FALSE split.
    distractor_style : str
        Reserved for future use: "none", "interleaved", "prefix".
    seed : int
        Random seed for reproducibility.
    """
    sequence_length: int = 32
    vocab_size: int = 16
    modulus: int = 97
    A: int = 7
    B: int = 3
    accept_set_size: int = 48
    distractor_style: str = "none"  # "none", "interleaved", "prefix"
    seed: int = 42


class GlobalHashGenerator(BaseGenerator):
    """Generator for the Global Pseudohash negative control task.

    Produces examples where a sequential hash function is applied over
    all input tokens, and the target depends on whether the final hash
    state falls in a fixed accept set.

    The hash is globally mixing: each token's contribution depends on
    the full prefix state, making it impossible to compute useful local
    summaries from sub-sequences without knowing the carry-in state
    (which has ``modulus`` possible values).

    The verifier independently recomputes the hash from the raw token
    sequence stored in ``verifier_info``.
    """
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
