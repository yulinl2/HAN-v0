from __future__ import annotations
from typing import List, Optional, Tuple

from han.policies.router import RouterPolicy
from han.policies.scheduler import SchedulerPolicy


class Controller:
    """
    The Controller decides *who sees what* and *who acts when*.

    It bundles the RouterPolicy (which edges to activate) and the
    SchedulerPolicy (which node to run next / when to stop) behind a
    single coherent interface, matching the v1 blueprint:

        route(graph, output)           → list of target node names
        choose_actor(graph, inbox, step) → (next_node, stop_flag)
        should_stop(pass_rate, step)   → bool
        update(active_edges, reward, steps_taken, pass_rate)

    Both sub-policies retain their original callable interfaces so
    existing code that calls router/scheduler directly is unaffected.
    """

    def __init__(self, router: RouterPolicy, scheduler: SchedulerPolicy):
        self.router = router
        self.scheduler = scheduler

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def route(self, graph, output) -> List[str]:
        """Return target node names for *output* using the router policy."""
        return self.router(graph, output)

    # ------------------------------------------------------------------
    # Scheduling
    # ------------------------------------------------------------------

    def choose_actor(self, graph, inbox: dict, step: int) -> Tuple[Optional[str], bool]:
        """Return (next_node, stop_flag) using the scheduler policy."""
        return self.scheduler(graph, inbox, step)

    def should_stop(self, pass_rate: float, step: int) -> bool:
        """Return True when the episode should terminate early."""
        _, stop_flag = self.scheduler(
            None,  # graph unused for stop check
            {},    # empty inbox signals no work left
            step,
        )
        return stop_flag or pass_rate >= self.scheduler.early_stop_threshold

    # ------------------------------------------------------------------
    # Learning updates (called at end of each episode)
    # ------------------------------------------------------------------

    def update(
        self,
        active_edges,
        reward: float,
        steps_taken: int,
        pass_rate: float,
    ) -> None:
        """Propagate episode reward back to both sub-policies."""
        self.router.update(active_edges, reward)
        self.scheduler.update(reward, steps_taken, pass_rate)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        """Return a lightweight JSON-serialisable summary of learned state."""
        return {
            "router": {
                "counts": list(self.router._counts),
                "rewards": list(self.router._rewards),
                "alpha": self.router.alpha,
            },
            "scheduler": {
                "stop_bias": self.scheduler._stop_bias,
                "early_stop_threshold": self.scheduler.early_stop_threshold,
                "max_steps": self.scheduler.max_steps,
            },
        }
