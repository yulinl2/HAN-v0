"""
HAN Evaluation Harness.

Runs multiple episodes over a task set and compares baselines:
  - ``single``  – one sequential agent (Planner → Coder only, no routing)
  - ``fixed``   – full graph, fixed round-robin routing (no learned policy)
  - ``random``  – full graph, random edge selection
  - ``han``     – full graph with LinUCB router (default)

Usage::

    python experiments/eval.py --config configs/env.yaml --episodes 5

The script prints a summary table and writes per-episode NDJSON logs to
``logs/eval_<run_id>.ndjson``.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import uuid
from typing import List

import yaml

from han.atoms.coder import CoderAtom
from han.atoms.critic import CriticAtom
from han.atoms.planner import PlannerAtom
from han.atoms.retriever import RetrieverAtom
from han.atoms.tester import TesterTool
from han.core.config import load_config, parse_config
from han.core.episode import Episode
from han.core.graph import AtomGraph, DEFAULT_EDGES
from han.core.telemetry import Telemetry
from han.policies.router import RouterPolicy
from han.policies.scheduler import SchedulerPolicy


# ---------------------------------------------------------------------------
# Baseline router variants
# ---------------------------------------------------------------------------


class FixedRouter:
    """Routes to all graph successors of the current node (fixed wiring, no learning)."""

    def __call__(self, graph: AtomGraph, output) -> List[str]:
        return graph.successors(output.from_node)

    def update(self, edges, reward: float) -> None:  # no-op for fixed router
        pass


class RandomRouter:
    """Routes to a randomly chosen successor (sanity baseline)."""

    def __call__(self, graph: AtomGraph, output) -> List[str]:
        successors = graph.successors(output.from_node)
        if not successors:
            return []
        return [random.choice(successors)]

    def update(self, edges, reward: float) -> None:  # no-op for random router
        pass


class SingleAgentRouter:
    """
    Simulates a single sequential agent: Planner → Coder only.
    All other routing requests return an empty list.
    """

    CHAIN = [("Planner", "Coder")]

    def __call__(self, graph: AtomGraph, output) -> List[str]:
        for src, dst in self.CHAIN:
            if output.from_node == src:
                return [dst]
        return []

    def update(self, edges, reward: float) -> None:  # no-op
        pass


# ---------------------------------------------------------------------------
# Task loader
# ---------------------------------------------------------------------------


def load_tasks(task_dir: str) -> List[dict]:
    """Load all YAML task files from *task_dir*."""
    tasks = []
    for fname in sorted(os.listdir(task_dir)):
        if fname.endswith(".yaml") or fname.endswith(".yml"):
            path = os.path.join(task_dir, fname)
            with open(path) as f:
                data = yaml.safe_load(f)
            tasks.append(data)
    return tasks


def _default_tasks() -> List[dict]:
    """Fallback tasks used when no task directory is available."""
    return [
        {
            "name": "add_two",
            "spec": "Write a Python function called `add` that takes two integers a and b and returns their sum.",
            "tests": [
                "assert add(1, 2) == 3",
                "assert add(0, 0) == 0",
                "assert add(-1, 1) == 0",
            ],
        },
        {
            "name": "reverse_string",
            "spec": "Write a Python function called `reverse_str` that takes a string s and returns the reversed string.",
            "tests": [
                "assert reverse_str('hello') == 'olleh'",
                "assert reverse_str('') == ''",
                "assert reverse_str('a') == 'a'",
            ],
        },
    ]


# ---------------------------------------------------------------------------
# Core evaluation loop
# ---------------------------------------------------------------------------


def _make_atoms() -> dict:
    return {
        "Planner": PlannerAtom(),
        "Coder": CoderAtom(),
        "Critic": CriticAtom(),
        "Retriever": RetrieverAtom(),
        "Tester": TesterTool(),
    }


def run_episodes(
    tasks: List[dict],
    router,
    config,
    n_episodes: int,
    log_dir: str = "logs",
    run_id: str = "",
) -> List[dict]:
    """
    Run *n_episodes* episodes (cycling over *tasks*) with the given router.

    The *router* instance is shared across all episodes in this call so that
    LinUCB statistics accumulate over the run (i.e. the router can learn within
    the evaluation).  A single ``AtomGraph`` instance built from ``DEFAULT_EDGES``
    is also reused across episodes — the router's ``candidate_edges`` are
    initialised from the same edge list, so they stay in sync.  If you need an
    independent fresh router per episode, pass a new router instance for each
    call to this function.

    Returns a list of result dicts, one per episode.
    """
    atoms = _make_atoms()
    graph = AtomGraph(DEFAULT_EDGES)
    scheduler = SchedulerPolicy(max_steps=config.budget.max_steps)
    results = []

    for ep_idx in range(n_episodes):
        task = tasks[ep_idx % len(tasks)]
        episode_id = f"{run_id}_{ep_idx:04d}"
        task_with_id = {**task, "episode_id": episode_id}

        with Telemetry(log_dir=log_dir, episode_id=f"eval_{run_id}") as telemetry:
            ep = Episode(
                config=config,
                atoms=atoms,
                graph=graph,
                router=router,
                scheduler=scheduler,
                telemetry=telemetry,
            )
            result = ep.run(task_with_id)

        result["task_name"] = task.get("name", "unknown")
        result["ep_idx"] = ep_idx

        # Update router with observed reward (LinUCB only)
        if hasattr(router, "update") and hasattr(router, "candidate_edges"):
            router.update(graph.active_edges, result["reward"])

        results.append(result)

    return results


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------


def compute_metrics(results: List[dict]) -> dict:
    """Aggregate per-episode results into summary metrics."""
    pass_rates = [r["pass_rate"] for r in results]
    tokens = [r["tokens_used"] for r in results]
    steps = [r["steps"] for r in results]
    rewards = [r["reward"] for r in results]

    def _mean(xs):
        return statistics.mean(xs) if xs else 0.0

    def _stdev(xs):
        return statistics.stdev(xs) if len(xs) > 1 else 0.0

    # pass@k: fraction of episodes where at least one test passed (pass_rate > 0)
    pass_at_1 = sum(1 for p in pass_rates if p >= 1.0) / len(pass_rates) if pass_rates else 0.0
    any_pass = sum(1 for p in pass_rates if p > 0) / len(pass_rates) if pass_rates else 0.0

    return {
        "n_episodes": len(results),
        "pass_at_1": pass_at_1,
        "any_pass_rate": any_pass,
        "mean_pass_rate": _mean(pass_rates),
        "std_pass_rate": _stdev(pass_rates),
        "mean_tokens": _mean(tokens),
        "std_tokens": _stdev(tokens),
        "mean_steps": _mean(steps),
        "mean_reward": _mean(rewards),
        "std_reward": _stdev(rewards),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

_COL_W = 14


def _fmt(val) -> str:
    if isinstance(val, float):
        return f"{val:.3f}"
    return str(val)


def print_summary(results_by_baseline: dict):
    """Print a formatted comparison table to stdout."""
    metrics_by_baseline = {k: compute_metrics(v) for k, v in results_by_baseline.items()}
    baselines = list(metrics_by_baseline.keys())

    fields = [
        ("pass@1", "pass_at_1"),
        ("mean_pass", "mean_pass_rate"),
        ("mean_tokens", "mean_tokens"),
        ("mean_steps", "mean_steps"),
        ("mean_reward", "mean_reward"),
    ]

    header = f"{'metric':<16}" + "".join(f"{b:>{_COL_W}}" for b in baselines)
    print("\n" + "=" * len(header))
    print("HAN Evaluation Results")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for label, key in fields:
        row = f"{label:<16}" + "".join(
            f"{_fmt(metrics_by_baseline[b][key]):>{_COL_W}}" for b in baselines
        )
        print(row)
    print("=" * len(header) + "\n")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="HAN evaluation harness")
    parser.add_argument("--config", default="configs/env.yaml")
    parser.add_argument("--tasks-dir", default="tasks/examples", help="Directory with YAML task files")
    parser.add_argument("--episodes", type=int, default=5, help="Episodes per baseline")
    parser.add_argument("--baselines", nargs="+", default=["single", "fixed", "random", "han"],
                        help="Baselines to run (single, fixed, random, han)")
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args()

    try:
        raw_config = load_config(args.config)
    except FileNotFoundError:
        raw_config = {}
    config = parse_config(raw_config)

    if os.path.isdir(args.tasks_dir):
        tasks = load_tasks(args.tasks_dir)
    else:
        tasks = _default_tasks()

    if not tasks:
        tasks = _default_tasks()

    os.makedirs(args.log_dir, exist_ok=True)
    run_id = uuid.uuid4().hex[:6]

    baseline_factories = {
        "single": lambda: SingleAgentRouter(),
        "fixed": lambda: FixedRouter(),
        "random": lambda: RandomRouter(),
        "han": lambda: RouterPolicy(candidate_edges=DEFAULT_EDGES),
    }

    results_by_baseline: dict = {}
    for name in args.baselines:
        if name not in baseline_factories:
            print(f"Unknown baseline '{name}', skipping.")
            continue
        print(f"Running baseline '{name}' for {args.episodes} episodes …")
        router = baseline_factories[name]()
        results = run_episodes(
            tasks=tasks,
            router=router,
            config=config,
            n_episodes=args.episodes,
            log_dir=args.log_dir,
            run_id=f"{run_id}_{name}",
        )
        results_by_baseline[name] = results

    print_summary(results_by_baseline)

    # Save full results as JSON
    out_path = os.path.join(args.log_dir, f"eval_summary_{run_id}.json")
    summary = {k: compute_metrics(v) for k, v in results_by_baseline.items()}
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary written to {out_path}")


if __name__ == "__main__":
    main()
