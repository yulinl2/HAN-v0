"""Base classes for all task generators."""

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
    """A single benchmark example."""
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
    """Base class for all task family generators."""

    task_family: str = "base"

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = random.Random(seed)

    def reset_seed(self, seed: int):
        self.seed = seed
        self.rng = random.Random(seed)

    @abstractmethod
    def generate_one(self, **params) -> Example:
        """Generate a single example with the given parameters."""
        ...

    def generate_dataset(
        self,
        split: str,
        n: int,
        base_seed: int | None = None,
        **params,
    ) -> list[Example]:
        """Generate n examples for a given split."""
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
        """Generate all splits from a config dict."""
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
        """Verify that the example's target is correct."""
        ...

    def save_dataset(self, examples: list[Example], path: str | Path):
        """Save examples as JSONL."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for ex in examples:
                f.write(ex.to_json() + "\n")

    def load_dataset(self, path: str | Path) -> list[Example]:
        """Load examples from JSONL."""
        examples = []
        with open(path) as f:
            for line in f:
                examples.append(Example.from_dict(json.loads(line)))
        return examples
