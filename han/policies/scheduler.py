from __future__ import annotations
from typing import Optional, Tuple


class SchedulerPolicy:
    """
    Simple heuristic scheduler that decides which node runs next.
    
    Uses a priority queue based on inbox size + role priority.
    Learns to early-stop when pass_rate is high enough.
    """

    # Fixed role priority order (lower index = higher priority when inboxes are tied)
    ROLE_PRIORITY = ["SpecCompressor", "Retriever", "Planner", "Coder", "Critic"]

    def __init__(self, early_stop_threshold: float = 1.0, max_steps: int = 14):
        self.early_stop_threshold = early_stop_threshold
        self.max_steps = max_steps
        # Learned early-stop bias (updated via feedback)
        self._stop_bias: float = 0.0

    def select(self, inbox: dict, state: dict) -> Tuple[Optional[str], bool]:
        """
        inbox: dict of node_name -> List[Message]
        state: dict with keys like 'step', 'pass_rate', 'budget_left'
        
        Returns (next_node, stop_flag).
        """
        pass_rate = state.get("pass_rate", 0.0)
        budget_left = state.get("budget_left", self.max_steps)

        # Early stop if tests pass well enough.
        # _stop_bias shifts the threshold: negative bias → stop earlier (rewarded
        # fast solutions); positive bias → stop later (recover from bad episodes).
        effective_threshold = max(0.0, min(1.0, self.early_stop_threshold + self._stop_bias))
        if pass_rate >= effective_threshold:
            return None, True

        # Early stop if no budget
        if budget_left <= 0:
            return None, True

        # Find nodes with non-empty inboxes
        active = {k: v for k, v in inbox.items() if v}
        if not active:
            return None, True

        # Pick by role priority, then by inbox size
        def priority(node_name: str) -> Tuple[int, int]:
            role_idx = self.ROLE_PRIORITY.index(node_name) if node_name in self.ROLE_PRIORITY else len(self.ROLE_PRIORITY)
            return (role_idx, -len(active[node_name]))

        next_node = min(active.keys(), key=priority)
        return next_node, False

    def __call__(self, graph, inbox: dict, step: int) -> Tuple[Optional[str], bool]:
        """Callable interface matching Episode.run() invocation."""
        state = {"step": step, "budget_left": self.max_steps - step}
        return self.select(inbox, state)

    def update(self, reward: float, steps_taken: int, pass_rate: float):
        """Simple feedback update: adjust stop bias based on outcome."""
        # If high reward with few steps, lower stop threshold slightly
        if reward > 0 and steps_taken < self.max_steps * 0.5:
            self._stop_bias = max(self._stop_bias - 0.01, -0.1)
        elif reward < 0:
            self._stop_bias = min(self._stop_bias + 0.01, 0.1)
