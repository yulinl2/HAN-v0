"""Base classes and data structures for all task generators.

This module defines the two foundational abstractions used throughout the
benchmark: the ``Example`` dataclass (the universal data record) and the
``BaseGenerator`` abstract base class (the contract every task-family
generator must satisfy).

Design Motivation
-----------------
Every benchmark example must carry enough information to serve four
distinct consumers:

1. **Models** — receive ``input_text`` (the natural-language-style prompt)
   and ``target`` (the ground-truth label string).
2. **Oracle-HTN models** — additionally receive ``oracle_structure``,
   which describes the correct segment boundaries and per-segment tasks
   so that Oracle-HTN can partition the input without learning to route.
3. **Verifiers** — receive ``verifier_info``, a self-contained dict from
   which the generator's ``verify()`` method can re-derive the target
   *without re-running the generation logic*.  This makes scientific
   validation tests independent of generation code paths.
4. **Diagnostics / analysis** — receive ``intermediate_targets`` (the
   ground-truth local summaries: block parities, carry chains, subtree
   values, etc.), ``meta`` (difficulty labels, config parameters, seed),
   and ``raw_structured_input`` (the pre-serialised structured data
   before it was flattened to text).

Separating these concerns into distinct fields avoids conflating training
data with audit/verification data, and keeps the JSONL format
self-documenting.

Implementation
--------------
``Example`` is a frozen-style (though mutable) dataclass that serialises
cleanly to/from JSON via ``to_json()`` / ``from_dict()``.

``BaseGenerator`` enforces three contracts:
  - ``generate_one(**params) -> Example`` — produce a single example.
  - ``verify(example) -> bool`` — independently verify correctness.
  - Deterministic RNG via ``self.rng = random.Random(seed)``.

The ``generate_dataset()`` method reseeds the RNG per example
(``seed + i``) so that adding or removing examples does not cascade
changes to later examples — a critical property for stable
length/noise extrapolation splits.
"""

from __future__ import annotations

import json
import os
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class Example:
    """A single benchmark example carrying input, target, and all metadata.

    Fields
    ------
    task_family : str
        Top-level task family identifier (e.g. "tree_parity").
    task_name : str
        Specific task variant including parameter encoding
        (e.g. "tree_parity_b4_s8_r3_drandom_bits").
    split : str
        Dataset split this example belongs to ("train", "test", etc.).
    input_text : str
        The full natural-language-style prompt presented to the model.
    target : str
        Ground-truth answer as a string ("0", "1", "TRUE", "FALSE", or
        a binary number string for addition tasks).
    intermediate_targets : dict
        Ground-truth local summaries keyed by type.  Used for auxiliary
        supervision (FlatTransformerIntermediate) and for compositional
        sufficiency validation in scientific tests.
    meta : dict
        Experiment metadata: seed, difficulty label, generator config
        values.  Not consumed by models; used in analysis and plotting.
    oracle_structure : dict
        Segment boundary specification for Oracle-HTN: lists of blocks /
        chunks / subtrees / documents with per-segment task descriptions.
    verifier_info : dict
        Self-contained data for independent target re-derivation.
        Must be sufficient for ``BaseGenerator.verify()`` to reconstruct
        the target without access to the original RNG state.
    raw_structured_input : dict
        The pre-serialised structured data (block lists, tree dicts)
        before flattening to ``input_text``.  Useful for analysis scripts
        that need structured access without parsing natural language.
    """
    task_family: str
    task_name: str
    split: str
    input_text: str
    target: str
    intermediate_targets: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    oracle_structure: dict[str, Any] = field(default_factory=dict)
    verifier_info: dict[str, Any] = field(default_factory=dict)
    raw_structured_input: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> Example:
        return cls(**d)


class BaseGenerator(ABC):
    """Abstract base class for all task-family generators.

    Every generator must implement two methods:

    ``generate_one(**params) -> Example``
        Produce a single example using ``self.rng`` for all randomness.
        The caller is responsible for setting the RNG seed beforehand.

    ``verify(example) -> bool``
        Re-derive the target from ``example.verifier_info`` and return
        ``True`` iff it matches ``example.target``.  This method must
        *not* depend on ``self.rng`` — it must be purely deterministic
        given the verifier_info dict.

    Determinism Contract
    --------------------
    ``generate_dataset()`` reseeds the RNG to ``base_seed + i`` before
    generating example *i*.  This means:
    - Changing ``n`` does not alter earlier examples.
    - Each example is independently reproducible from its seed.
    - Different splits (train/test/extrapolation) use non-overlapping
      seed ranges by convention (offsets of 100 000, 200 000, etc.).

    Serialisation
    -------------
    ``save_dataset()`` and ``load_dataset()`` use newline-delimited JSON
    (JSONL), one ``Example`` per line.  This format is streamable,
    appendable, and human-readable, which simplifies debugging.
    """

    task_family: str = "base"

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = random.Random(seed)

    def reset_seed(self, seed: int):
        """Reset the generator's RNG to a new seed."""
        self.seed = seed
        self.rng = random.Random(seed)

    @abstractmethod
    def generate_one(self, **params) -> Example:
        """Generate a single example with the given parameters.

        Uses ``self.rng`` for all randomness.  The caller must set the
        seed before calling this method for reproducibility.
        """
        ...

    def generate_dataset(
        self,
        split: str,
        n: int,
        base_seed: int | None = None,
        **params,
    ) -> list[Example]:
        """Generate *n* examples for a given split.

        Each example is generated with an independent RNG seeded to
        ``base_seed + i``, ensuring that adding or removing examples
        does not cascade changes to other examples in the dataset.

        Parameters
        ----------
        split : str
            Name of the data split (e.g. "train", "test").
        n : int
            Number of examples to generate.
        base_seed : int, optional
            Starting seed.  If ``None``, uses the generator's current
            seed.
        **params
            Task-specific parameters forwarded to ``generate_one()``.
        """
        if base_seed is not None:
            self.reset_seed(base_seed)
        examples = []
        for i in range(n):
            self.rng = random.Random(self.seed + i)
            ex = self.generate_one(**params)
            ex.split = split
            ex.meta["seed"] = self.seed + i
            examples.append(ex)
        return examples

    def generate_splits(self, config: dict) -> dict[str, list[Example]]:
        """Generate all splits from a YAML-style config dict.

        Expects ``config["splits"]`` to be a dict mapping split names to
        dicts containing ``n`` (example count), ``seed``, and any
        task-specific parameters.
        """
        splits = {}
        for split_name, split_cfg in config.get("splits", {}).items():
            n = split_cfg.pop("n", 1000)
            seed = split_cfg.pop("seed", self.seed)
            splits[split_name] = self.generate_dataset(
                split=split_name, n=n, base_seed=seed, **split_cfg
            )
        return splits

    @abstractmethod
    def verify(self, example: Example) -> bool:
        """Verify that the example's target is correct.

        Re-derives the target from ``example.verifier_info`` using the
        same mathematical procedure as generation, and returns ``True``
        iff the re-derived target matches ``example.target``.

        This method must be independent of ``self.rng`` and must not
        require access to the original generation state.
        """
        ...

    def save_dataset(self, examples: list[Example], path: str | Path):
        """Save examples as newline-delimited JSON (JSONL)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for ex in examples:
                f.write(ex.to_json() + "\n")

    def load_dataset(self, path: str | Path) -> list[Example]:
        """Load examples from a JSONL file."""
        examples = []
        with open(path) as f:
            for line in f:
                examples.append(Example.from_dict(json.loads(line)))
        return examples
