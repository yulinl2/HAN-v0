from __future__ import annotations
import copy
from typing import List

from han.core.graph import AtomGraph
from han.evolution.selection import select_top_k


class Population:
    """
    Manages a population of HAN graph configurations.
    Each individual is a dict: {graph, reward, metadata}.
    """

    def __init__(self, initial_graph: AtomGraph, size: int = 5):
        self.size = size
        self.individuals: List[dict] = [
            {"graph": copy.deepcopy(initial_graph), "reward": 0.0, "generation": 0}
            for _ in range(size)
        ]
        self.generation = 0

    def record_reward(self, idx: int, reward: float):
        """Record the reward for individual at index idx."""
        self.individuals[idx]["reward"] = reward

    def evolve(self, top_k: int = 2) -> "Population":
        """
        Keep top-k individuals, fill the rest with mutations.
        Returns self (mutated in place).
        """
        import random
        survivors = select_top_k(self.individuals, top_k)
        new_pop = list(survivors)
        while len(new_pop) < self.size:
            parent = random.choice(survivors)
            child = copy.deepcopy(parent)
            # Apply a simple mutation: randomly add or remove an edge.
            # We always apply a mutation when the graph has at least 2 nodes,
            # preventing silent clones with no variation.
            graph: AtomGraph = child["graph"]
            if len(graph.nodes) >= 2:
                if graph.active_edges and random.random() < 0.5:
                    edge = random.choice(graph.active_edges)
                    graph.remove_edge(edge[0], edge[1])
                else:
                    nodes = list(graph.nodes)
                    u, v = random.sample(nodes, 2)
                    graph.add_edge(u, v)
            child["generation"] = self.generation + 1
            child["reward"] = 0.0
            new_pop.append(child)
        self.individuals = new_pop[:self.size]
        self.generation += 1
        return self

    def best(self) -> dict:
        """Return the individual with highest reward."""
        return max(self.individuals, key=lambda x: x["reward"])
