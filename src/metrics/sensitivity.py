"""Perturbation sensitivity and robustness metrics."""

from __future__ import annotations

import random
from typing import Any

from ..generators.base import Example


def perturb_distractor_bits(
    example: Example,
    flip_ratio: float = 0.2,
    rng: random.Random | None = None,
) -> Example:
    """Perturb distractor tokens in the input text.

    This is a generic perturbation: flip some D-prefixed tokens.
    The target should NOT change since only distractors are modified.
    """
    rng = rng or random.Random(42)
    tokens = example.input_text.split()
    new_tokens = []
    for t in tokens:
        if t.startswith("D") and len(t) == 2 and t[1] in "01":
            if rng.random() < flip_ratio:
                new_bit = "1" if t[1] == "0" else "0"
                new_tokens.append(f"D{new_bit}")
            else:
                new_tokens.append(t)
        else:
            new_tokens.append(t)
    perturbed = Example(
        task_family=example.task_family,
        task_name=example.task_name,
        split=example.split,
        input_text=" ".join(new_tokens),
        target=example.target,  # Should remain unchanged
        intermediate_targets=example.intermediate_targets,
        meta={**example.meta, "perturbed": True, "flip_ratio": flip_ratio},
        oracle_structure=example.oracle_structure,
        verifier_info=example.verifier_info,
        raw_structured_input=example.raw_structured_input,
    )
    return perturbed


def perturb_relevant_bits(
    example: Example,
    flip_ratio: float = 0.1,
    rng: random.Random | None = None,
) -> Example:
    """Perturb relevant tokens. The target WILL change."""
    rng = rng or random.Random(42)
    tokens = example.input_text.split()
    new_tokens = []
    for t in tokens:
        if t.startswith("R") and len(t) == 2 and t[1] in "01":
            if rng.random() < flip_ratio:
                new_bit = "1" if t[1] == "0" else "0"
                new_tokens.append(f"R{new_bit}")
            else:
                new_tokens.append(t)
        else:
            new_tokens.append(t)
    # Note: target is invalidated; caller must recompute or use for sensitivity only
    perturbed = Example(
        task_family=example.task_family,
        task_name=example.task_name,
        split=example.split,
        input_text=" ".join(new_tokens),
        target=example.target,
        intermediate_targets=example.intermediate_targets,
        meta={**example.meta, "perturbed": True, "flip_ratio": flip_ratio, "relevant_perturbed": True},
        oracle_structure=example.oracle_structure,
        verifier_info=example.verifier_info,
        raw_structured_input=example.raw_structured_input,
    )
    return perturbed


def add_distractors(
    example: Example,
    num_extra: int = 5,
    rng: random.Random | None = None,
) -> Example:
    """Add extra distractor tokens to each region."""
    rng = rng or random.Random(42)
    lines = example.input_text.split("\n")
    new_lines = []
    for line in lines:
        if line.startswith("Region"):
            extra = " ".join(f"D{rng.randint(0, 1)}" for _ in range(num_extra))
            line = line + " " + extra
        new_lines.append(line)
    perturbed = Example(
        task_family=example.task_family,
        task_name=example.task_name,
        split=example.split,
        input_text="\n".join(new_lines),
        target=example.target,
        intermediate_targets=example.intermediate_targets,
        meta={**example.meta, "extra_distractors": num_extra},
        oracle_structure=example.oracle_structure,
        verifier_info=example.verifier_info,
        raw_structured_input=example.raw_structured_input,
    )
    return perturbed
