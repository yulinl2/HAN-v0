from __future__ import annotations
from typing import List, Tuple

DEFAULT_EDGES: List[Tuple[str, str]] = [
    ("SpecCompressor", "Planner"),
    ("Planner", "Coder"),
    ("Planner", "Critic"),
    ("Critic", "Coder"),
    ("SpecCompressor", "Retriever"),
    ("Retriever", "Planner"),
]


class AtomGraph:
    def __init__(self, candidate_edges: List[Tuple[str, str]] = DEFAULT_EDGES):
        self.candidate_edges: List[Tuple[str, str]] = list(candidate_edges)
        self.active_edges: List[Tuple[str, str]] = list(candidate_edges)
        self.nodes: List[str] = list(
            dict.fromkeys(n for edge in candidate_edges for n in edge)
        )

    def add_edge(self, u: str, v: str) -> None:
        if (u, v) not in self.active_edges:
            self.active_edges.append((u, v))
        if u not in self.nodes:
            self.nodes.append(u)
        if v not in self.nodes:
            self.nodes.append(v)

    def remove_edge(self, u: str, v: str) -> None:
        if (u, v) in self.active_edges:
            self.active_edges.remove((u, v))

    def successors(self, node: str) -> List[str]:
        return [v for u, v in self.active_edges if u == node]

    def predecessors(self, node: str) -> List[str]:
        return [u for u, v in self.active_edges if v == node]

    def to_dict(self) -> dict:
        return {
            "nodes": list(self.nodes),
            "candidate_edges": list(self.candidate_edges),
            "active_edges": list(self.active_edges),
        }
