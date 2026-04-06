"""Perturbation sensitivity and robustness metrics."""

from __future__ import annotations

import random
from typing import Any

from ..generators.base import Example


def _flip_tokens_in_text(text: str, prefix: str, flip_ratio: float,
                         rng: random.Random) -> str:
    """Flip tokens with given prefix in text, preserving line structure."""
    import re
    def replacer(match):
        token = match.group(0)
        if token.startswith(prefix) and len(token) == 2 and token[1] in "01":
            if rng.random() < flip_ratio:
                new_bit = "1" if token[1] == "0" else "0"
                return f"{prefix}{new_bit}"
        return token
    return re.sub(rf'{prefix}[01]', replacer, text)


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
    new_text = _flip_tokens_in_text(example.input_text, "D", flip_ratio, rng)
    perturbed = Example(
        task_family=example.task_family,
        task_name=example.task_name,
        split=example.split,
        input_text=new_text,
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
    new_text = _flip_tokens_in_text(example.input_text, "R", flip_ratio, rng)
    # Note: target is invalidated; caller must recompute or use for sensitivity only
    perturbed = Example(
        task_family=example.task_family,
        task_name=example.task_name,
        split=example.split,
        input_text=new_text,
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
