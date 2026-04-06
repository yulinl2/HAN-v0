"""Tree Formula / Circuit Value generator.

Task Family 3: The most general compositional logic task.

A rooted tree with bit leaves and logic gates at internal nodes.
Target is the root value computed recursively.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

from .base import BaseGenerator, Example


GATE_FUNCTIONS = {
    "AND": lambda children: int(all(children)),
    "OR": lambda children: int(any(children)),
    "XOR": lambda children: sum(children) % 2,
    "NAND": lambda children: int(not all(children)),
    "MAJ": lambda children: int(sum(children) > len(children) / 2),
}


@dataclass
class TreeFormulaConfig:
    num_leaves: int = 8
    tree_depth: int = 3
    branching_factor: int = 2
    gate_set: list[str] | None = None  # defaults to all
    xor_fraction: float = 0.3
    balanced: bool = True
    representation_mode: str = "explicit_tree"  # "explicit_tree", "prefix", "infix", "parenthesized"
    distractor_subtrees: int = 0
    seed: int = 42

    def __post_init__(self):
        if self.gate_set is None:
            self.gate_set = ["AND", "OR", "XOR", "NAND", "MAJ"]


class TreeNode:
    def __init__(self, node_id: str, gate: str | None = None, value: int | None = None):
        self.node_id = node_id
        self.gate = gate
        self.value = value
        self.children: list[TreeNode] = []

    def evaluate(self) -> int:
        if self.gate is None:
            return self.value
        child_vals = [c.evaluate() for c in self.children]
        self.value = GATE_FUNCTIONS[self.gate](child_vals)
        return self.value

    def to_dict(self) -> dict:
        if self.gate is None:
            return {"node_id": self.node_id, "type": "leaf", "value": self.value}
        return {
            "node_id": self.node_id,
            "type": "gate",
            "gate": self.gate,
            "children": [c.to_dict() for c in self.children],
            "value": self.value,
        }


class TreeFormulaGenerator(BaseGenerator):
    task_family = "tree_formula"

    def __init__(self, config: TreeFormulaConfig | None = None, seed: int = 42):
        super().__init__(seed)
        self.config = config or TreeFormulaConfig(seed=seed)

    def _pick_gate(self) -> str:
        cfg = self.config
        if self.rng.random() < cfg.xor_fraction:
            return "XOR"
        non_xor = [g for g in cfg.gate_set if g != "XOR"]
        return self.rng.choice(non_xor) if non_xor else "XOR"

    def _build_tree(self, depth: int, bf: int, node_counter: list[int]) -> TreeNode:
        """Recursively build a tree."""
        nid = f"Node{node_counter[0]}"
        node_counter[0] += 1

        if depth == 0:
            return TreeNode(nid, value=self.rng.randint(0, 1))

        gate = self._pick_gate()
        node = TreeNode(nid, gate=gate)
        for _ in range(bf):
            child = self._build_tree(depth - 1, bf, node_counter)
            node.children.append(child)
        return node

    def _build_unbalanced_tree(self, num_leaves: int, node_counter: list[int]) -> TreeNode:
        """Build an unbalanced tree with approximately num_leaves leaves."""
        if num_leaves <= 1:
            nid = f"Node{node_counter[0]}"
            node_counter[0] += 1
            return TreeNode(nid, value=self.rng.randint(0, 1))

        gate = self._pick_gate()
        nid = f"Node{node_counter[0]}"
        node_counter[0] += 1
        node = TreeNode(nid, gate=gate)

        bf = self.config.branching_factor
        # Split leaves among children
        splits = []
        remaining = num_leaves
        for i in range(bf - 1):
            s = max(1, self.rng.randint(1, max(1, remaining - (bf - 1 - i))))
            splits.append(s)
            remaining -= s
        splits.append(max(1, remaining))

        for s in splits:
            child = self._build_unbalanced_tree(s, node_counter)
            node.children.append(child)
        return node

    def _serialize_tree(self, root: TreeNode, mode: str) -> str:
        """Serialize tree to text."""
        if mode == "explicit_tree":
            lines = []
            self._serialize_explicit(root, lines)
            return "\n".join(lines)
        elif mode == "prefix":
            return self._serialize_prefix(root)
        elif mode == "parenthesized":
            return self._serialize_paren(root)
        return self._serialize_explicit(root, []) or ""

    def _serialize_explicit(self, node: TreeNode, lines: list[str]) -> str:
        if node.gate is None:
            lines.append(f"{node.node_id} = {node.value}")
        else:
            child_ids = ", ".join(c.node_id for c in node.children)
            lines.append(f"{node.node_id} = {node.gate}({child_ids})")
            for c in node.children:
                self._serialize_explicit(c, lines)
        return "\n".join(lines)

    def _serialize_prefix(self, node: TreeNode) -> str:
        if node.gate is None:
            return str(node.value)
        children = " ".join(self._serialize_prefix(c) for c in node.children)
        return f"({node.gate} {children})"

    def _serialize_paren(self, node: TreeNode) -> str:
        if node.gate is None:
            return str(node.value)
        children = ", ".join(self._serialize_paren(c) for c in node.children)
        return f"{node.gate}({children})"

    def _collect_node_values(self, node: TreeNode) -> dict[str, int]:
        values = {}
        if node.value is not None:
            values[node.node_id] = node.value
        for c in node.children:
            values.update(self._collect_node_values(c))
        return values

    def _count_leaves(self, node: TreeNode) -> int:
        if node.gate is None:
            return 1
        return sum(self._count_leaves(c) for c in node.children)

    def _tree_depth(self, node: TreeNode) -> int:
        if node.gate is None:
            return 0
        return 1 + max(self._tree_depth(c) for c in node.children)

    def generate_one(self, **params) -> Example:
        cfg = self.config
        for k, v in params.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)

        counter = [0]
        if cfg.balanced:
            root = self._build_tree(cfg.tree_depth, cfg.branching_factor, counter)
        else:
            root = self._build_unbalanced_tree(cfg.num_leaves, counter)

        root_value = root.evaluate()
        tree_text = self._serialize_tree(root, cfg.representation_mode)
        node_values = self._collect_node_values(root)

        # Build prompt
        lines = [
            "Evaluate the following Boolean formula tree.",
            "",
            tree_text,
            "",
            f"Return only the value of {root.node_id}.",
        ]
        input_text = "\n".join(lines)

        actual_leaves = self._count_leaves(root)
        actual_depth = self._tree_depth(root)

        task_name = f"tree_formula_l{actual_leaves}_d{actual_depth}_xor{cfg.xor_fraction}"

        # Oracle structure: subtrees for each child of root
        subtree_specs = []
        for child in root.children:
            subtree_specs.append({
                "subtree_root": child.node_id,
                "subtree_spec": child.to_dict(),
            })

        return Example(
            task_family=self.task_family,
            task_name=task_name,
            split="",
            input_text=input_text,
            target=str(root_value),
            intermediate_targets={"node_values": node_values},
            meta={
                "seed": self.seed,
                "num_leaves": actual_leaves,
                "tree_depth": actual_depth,
                "branching_factor": cfg.branching_factor,
                "xor_fraction": cfg.xor_fraction,
                "representation_mode": cfg.representation_mode,
                "difficulty": "easy" if actual_leaves <= 8 else ("medium" if actual_leaves <= 32 else "hard"),
            },
            oracle_structure={
                "subtrees": subtree_specs,
                "aggregator_input": {
                    "subtree_values": {c.node_id: c.value for c in root.children},
                    "root_gate": root.gate,
                },
            },
            verifier_info={
                "tree": root.to_dict(),
                "root_value": root_value,
            },
            raw_structured_input={
                "tree": root.to_dict(),
                "serialization": tree_text,
            },
        )

    def verify(self, example: Example) -> bool:
        return str(example.verifier_info["root_value"]) == example.target


def main():
    parser = argparse.ArgumentParser(description="Generate Tree Formula dataset")
    parser.add_argument("--output", type=str, default="data/tree_formula/")
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tree-depth", type=int, default=3)
    parser.add_argument("--branching-factor", type=int, default=2)
    parser.add_argument("--xor-fraction", type=float, default=0.3)
    args = parser.parse_args()

    cfg = TreeFormulaConfig(
        tree_depth=args.tree_depth,
        branching_factor=args.branching_factor,
        xor_fraction=args.xor_fraction,
        seed=args.seed,
    )
    gen = TreeFormulaGenerator(cfg, seed=args.seed)
    output = Path(args.output)

    # IID
    train = gen.generate_dataset("train", args.n_train, base_seed=args.seed)
    test = gen.generate_dataset("test", args.n_test, base_seed=args.seed + 100000)
    gen.save_dataset(train, output / "iid_train.jsonl")
    gen.save_dataset(test, output / "iid_test.jsonl")

    # Structure extrapolation: shallow train, deep test
    cfg_shallow = TreeFormulaConfig(**{**cfg.__dict__, "tree_depth": 2})
    cfg_deep = TreeFormulaConfig(**{**cfg.__dict__, "tree_depth": 5})
    gen_s = TreeFormulaGenerator(cfg_shallow, seed=args.seed)
    gen_d = TreeFormulaGenerator(cfg_deep, seed=args.seed + 200000)
    gen.save_dataset(gen_s.generate_dataset("train", args.n_train), output / "struct_extrap_train.jsonl")
    gen.save_dataset(gen_d.generate_dataset("test", args.n_test, base_seed=args.seed + 200000), output / "struct_extrap_test.jsonl")

    # XOR fraction extrapolation
    cfg_low_xor = TreeFormulaConfig(**{**cfg.__dict__, "xor_fraction": 0.1})
    cfg_high_xor = TreeFormulaConfig(**{**cfg.__dict__, "xor_fraction": 0.9})
    gen_lx = TreeFormulaGenerator(cfg_low_xor, seed=args.seed)
    gen_hx = TreeFormulaGenerator(cfg_high_xor, seed=args.seed + 300000)
    gen.save_dataset(gen_lx.generate_dataset("train", args.n_train), output / "xor_extrap_train.jsonl")
    gen.save_dataset(gen_hx.generate_dataset("test", args.n_test, base_seed=args.seed + 300000), output / "xor_extrap_test.jsonl")

    print(f"Generated Tree Formula dataset in {output}")


if __name__ == "__main__":
    main()
