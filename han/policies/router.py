from __future__ import annotations
import math
import random
from typing import List, Tuple


class RouterPolicy:
    """
    LinUCB contextual bandit that chooses which edges to activate.
    
    Action space: candidate_edges (list of (u, v) tuples)
    State: a feature vector (list of floats)
    """

    def __init__(self, candidate_edges: List[Tuple[str, str]], alpha: float = 0.2):
        self.candidate_edges = candidate_edges
        self.alpha = alpha  # exploration coefficient
        self.n_actions = len(candidate_edges)
        # For simplicity, use counts + sum-of-rewards per action (Thompson-like)
        self._counts = [0] * self.n_actions
        self._rewards = [0.0] * self.n_actions

    def ucb_score(self, action_idx: int, total_steps: int) -> float:
        n = self._counts[action_idx]
        if n == 0:
            return float("inf")
        avg = self._rewards[action_idx] / n
        bonus = self.alpha * math.sqrt(math.log(total_steps + 1) / n)
        return avg + bonus

    def select_edges(self, state: dict, max_fanout: int = 2) -> List[Tuple[str, str]]:
        """
        Select up to max_fanout edges to activate given current state.
        
        state dict can have:
          - 'last_node': str (last node that ran)
          - 'pass_rate': float
          - 'step': int
        
        Returns list of (u, v) edge tuples to activate.
        """
        total = sum(self._counts) + 1
        # Only consider edges where u == last_node (if specified)
        last_node = state.get("last_node")
        if last_node:
            candidates = [
                (i, e) for i, e in enumerate(self.candidate_edges)
                if e[0] == last_node
            ]
            if not candidates:
                candidates = list(enumerate(self.candidate_edges))
        else:
            candidates = list(enumerate(self.candidate_edges))

        # Score each candidate
        scored = [(self.ucb_score(i, total), i, e) for i, e in candidates]
        scored.sort(reverse=True)
        selected = [e for _, _, e in scored[:max_fanout]]
        return selected

    def __call__(self, graph, output) -> List[str]:
        """Callable interface matching Episode.run() invocation.

        Routes output to successor nodes using UCB-scored active edges.
        Returns a list of target node names.
        """
        state = {"last_node": output.from_node}
        selected_edges = self.select_edges(state, max_fanout=2)
        # Filter to edges actually active in the graph
        active = set(graph.active_edges)
        return [v for u, v in selected_edges if (u, v) in active]

    def update(self, edges: List[Tuple[str, str]], reward: float):
        """Update bandit statistics after observing reward."""
        for edge in edges:
            if edge in self.candidate_edges:
                idx = self.candidate_edges.index(edge)
                self._counts[idx] += 1
                self._rewards[idx] += reward
