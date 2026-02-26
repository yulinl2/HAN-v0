"""
HAN demo experiment runner.

Usage:
    python experiments/run_experiment.py --config configs/env.yaml

Requires OPENAI_API_KEY to be set in the environment.
"""
from __future__ import annotations
import argparse
import uuid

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


DEMO_TASK = {
    "spec": (
        "Write a Python function called `add` that takes two integers a and b "
        "and returns their sum."
    ),
    "tests": [
        "assert add(1, 2) == 3",
        "assert add(0, 0) == 0",
        "assert add(-1, 1) == 0",
        "assert add(100, 200) == 300",
    ],
}


def build_atoms(atoms_cfg: dict) -> dict:
    planner_cfg = atoms_cfg.get("planner", {})
    coder_cfg = atoms_cfg.get("coder", {})
    critic_cfg = atoms_cfg.get("critic", {})
    retriever_cfg = atoms_cfg.get("retriever", {})
    from han.atoms.planner import _DEFAULT_PROMPT as _PLANNER_PROMPT
    from han.atoms.critic import _DEFAULT_PROMPT as _CRITIC_PROMPT
    from han.atoms.retriever import _DEFAULT_PROMPT as _RETRIEVER_PROMPT
    return {
        "Planner": PlannerAtom(
            model=planner_cfg.get("model", "gpt-4o-mini"),
            system_prompt=planner_cfg.get("system_prompt", _PLANNER_PROMPT),
        ),
        "Coder": CoderAtom(
            model=coder_cfg.get("model", "gpt-4o-mini"),
        ),
        "Critic": CriticAtom(
            model=critic_cfg.get("model", "gpt-4o-mini"),
            system_prompt=critic_cfg.get("system_prompt", _CRITIC_PROMPT),
        ),
        "Retriever": RetrieverAtom(
            model=retriever_cfg.get("model", "gpt-4o-mini"),
            system_prompt=retriever_cfg.get("system_prompt", _RETRIEVER_PROMPT),
        ),
        "Tester": TesterTool(),
    }


def main():
    parser = argparse.ArgumentParser(description="Run a HAN demo episode")
    parser.add_argument("--config", default="configs/env.yaml", help="Path to env.yaml")
    parser.add_argument("--atoms-config", default="configs/atoms.yaml", help="Path to atoms.yaml")
    args = parser.parse_args()

    raw_config = load_config(args.config)
    config = parse_config(raw_config)

    try:
        atoms_raw = load_config(args.atoms_config)
    except FileNotFoundError:
        atoms_raw = {}

    atoms = build_atoms(atoms_raw)
    graph = AtomGraph(DEFAULT_EDGES)
    router = RouterPolicy(candidate_edges=graph.candidate_edges)
    scheduler = SchedulerPolicy(max_steps=config.budget.max_steps)

    episode_id = uuid.uuid4().hex[:8]
    task = {**DEMO_TASK, "episode_id": episode_id}

    with Telemetry(log_dir="logs", episode_id=episode_id) as telemetry:
        ep = Episode(
            config=config,
            atoms=atoms,
            graph=graph,
            router=router,
            scheduler=scheduler,
            telemetry=telemetry,
        )
        result = ep.run(task)

    print(f"\n{'='*50}")
    print(f"Episode {result['episode_id']} complete")
    print(f"  Pass rate:    {result['pass_rate']:.2%}")
    print(f"  Reward:       {result['reward']:.4f}")
    print(f"  Tokens used:  {result['tokens_used']}")
    print(f"  Steps:        {result['steps']}")
    if result["final_code"]:
        print(f"\nFinal code:\n{result['final_code']}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()

