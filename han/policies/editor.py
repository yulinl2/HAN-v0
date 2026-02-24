from __future__ import annotations
import random
from typing import List, Tuple

from han.core.graph import AtomGraph


class EditorPolicy:
    """
    Proposes structural mutations to the communication graph.
    Runs on a slow timescale (every N episodes).
    """

    def __init__(self, episode_interval: int = 50):
        self.episode_interval = episode_interval
        self._episode_count = 0
        self._mutation_history: List[dict] = []

    def step(self, episode: int) -> bool:
        """Returns True if this is a mutation episode."""
        return episode > 0 and episode % self.episode_interval == 0

    def propose_mutation(self, graph: AtomGraph, reward_history: List[float]) -> dict:
        """
        Propose one structural mutation.
        Returns a dict describing the mutation.
        """
        mutations = ["add_edge", "remove_edge", "noop"]
        
        # Lean toward add_edge if recent rewards are declining
        if len(reward_history) >= 3:
            recent_trend = reward_history[-1] - reward_history[-3]
            if recent_trend < 0:
                mutations = ["add_edge", "add_edge", "remove_edge", "noop"]
        
        mutation_type = random.choice(mutations)
        
        if mutation_type == "add_edge":
            all_nodes = graph.nodes
            if len(all_nodes) >= 2:
                u, v = random.sample(all_nodes, 2)
                return {"type": "add_edge", "u": u, "v": v}
        
        if mutation_type == "remove_edge" and graph.active_edges:
            edge = random.choice(graph.active_edges)
            return {"type": "remove_edge", "u": edge[0], "v": edge[1]}
        
        return {"type": "noop"}

    def apply_mutation(self, graph: AtomGraph, mutation: dict) -> AtomGraph:
        """Apply mutation to graph and return the (modified) graph."""
        if mutation["type"] == "add_edge":
            graph.add_edge(mutation["u"], mutation["v"])
        elif mutation["type"] == "remove_edge":
            graph.remove_edge(mutation["u"], mutation["v"])
        self._mutation_history.append(mutation)
        return graph
