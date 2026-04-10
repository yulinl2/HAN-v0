"""ICL Experiment Runner — Full HAN Evaluation Pipeline.

Runs HAN ICL organism against multiple tasks and compares with baselines:
1. SinglePass — one-shot LLM, no hierarchy
2. FixedPipeline — hardcoded plan→code→test→critic→code→test
3. HAN-ICL — full ICL orchestrator with trajectory-aware routing

Produces:
- Per-task trajectory JSONs
- Aggregate results JSON
- Console summary table
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from han.icl.organism import ICLOrganism, SinglePassOrganism, FixedPipelineOrganism
from han.icl.episode import TaskSpec, EpisodeResult
from han.icl.tasks import (
    get_easy_tasks, get_medium_tasks, get_hard_tasks, get_challenge_tasks,
    get_all_tasks,
)


@dataclass
class ExperimentConfig:
    backend_type: str = "openai"
    atom_model: str = "gpt-4o-mini"
    orchestrator_model: str = "gpt-4o-mini"
    max_steps: int = 16
    token_budget: int = 50000
    task_set: str = "all"  # "easy", "medium", "hard", "challenge", "all", "quick"
    output_dir: str = "results"
    verbose: bool = True
    run_baselines: bool = True


def get_task_set(name: str) -> list[TaskSpec]:
    """Get tasks by difficulty set."""
    if name == "easy":
        return get_easy_tasks()
    elif name == "medium":
        return get_medium_tasks()
    elif name == "hard":
        return get_hard_tasks()
    elif name == "challenge":
        return get_challenge_tasks()
    elif name == "quick":
        # A representative subset for quick testing
        return [get_easy_tasks()[0], get_medium_tasks()[0], get_hard_tasks()[0]]
    elif name == "all":
        return get_all_tasks()
    else:
        raise ValueError(f"Unknown task set: {name}")


def run_experiment(config: ExperimentConfig) -> dict[str, Any]:
    """Run the full experiment."""
    tasks = get_task_set(config.task_set)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(config.output_dir, f"run_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  HAN ICL EXPERIMENT")
    print(f"  Backend: {config.backend_type}/{config.atom_model}")
    print(f"  Tasks: {len(tasks)} ({config.task_set})")
    print(f"  Output: {output_dir}")
    print(f"{'='*70}\n")

    all_results: dict[str, dict[str, Any]] = {}

    # --- Run HAN-ICL ---
    print("=" * 50)
    print("  RUNNING: HAN-ICL (Orchestrated)")
    print("=" * 50)
    han_organism = ICLOrganism.create(
        backend_type=config.backend_type,
        atom_model=config.atom_model,
        orchestrator_model=config.orchestrator_model,
        max_steps=config.max_steps,
        token_budget=config.token_budget,
    )
    han_results = _run_tasks(han_organism, tasks, "han_icl", output_dir, config.verbose)
    all_results["han_icl"] = han_results

    # --- Run baselines ---
    if config.run_baselines:
        print("\n" + "=" * 50)
        print("  RUNNING: SinglePass Baseline")
        print("=" * 50)
        single = SinglePassOrganism.create(config.backend_type, config.atom_model)
        single_results = _run_tasks_baseline(single, tasks, "single_pass", output_dir, config.verbose)
        all_results["single_pass"] = single_results

        print("\n" + "=" * 50)
        print("  RUNNING: FixedPipeline Baseline")
        print("=" * 50)
        fixed = FixedPipelineOrganism.create(config.backend_type, config.atom_model)
        fixed_results = _run_tasks_baseline(fixed, tasks, "fixed_pipeline", output_dir, config.verbose)
        all_results["fixed_pipeline"] = fixed_results

    # --- Aggregate and save ---
    summary = _compute_summary(all_results)
    summary["config"] = {
        "backend_type": config.backend_type,
        "atom_model": config.atom_model,
        "orchestrator_model": config.orchestrator_model,
        "max_steps": config.max_steps,
        "token_budget": config.token_budget,
        "task_set": config.task_set,
        "num_tasks": len(tasks),
        "timestamp": timestamp,
    }

    # Save results
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Print summary table
    _print_summary_table(summary)

    print(f"\nResults saved to: {results_path}")
    print(f"Trajectories saved to: {output_dir}/")
    return summary


def _run_tasks(
    organism: ICLOrganism,
    tasks: list[TaskSpec],
    label: str,
    output_dir: str,
    verbose: bool,
) -> dict[str, Any]:
    """Run HAN organism on tasks and save trajectories."""
    results = []
    traj_dir = os.path.join(output_dir, f"trajectories_{label}")
    os.makedirs(traj_dir, exist_ok=True)

    for i, task in enumerate(tasks):
        print(f"\n  [{i+1}/{len(tasks)}] {task.task_id} ({task.difficulty})")
        t0 = time.time()
        result = organism.solve(task, verbose=verbose)
        elapsed = time.time() - t0

        # Save trajectory
        result.trajectory.save(os.path.join(traj_dir, f"{task.task_id}.json"))

        results.append({
            "task_id": task.task_id,
            "difficulty": task.difficulty,
            "pass_rate": result.pass_rate,
            "pass_count": result.pass_count,
            "total_tests": result.total_tests,
            "num_steps": result.num_steps,
            "total_tokens": result.total_tokens,
            "wall_seconds": elapsed,
            "reward": result.reward,
            "outcome": result.outcome,
        })

        status = "PASS" if result.pass_rate >= 1.0 else f"{result.pass_rate:.0%}"
        print(f"    → {status} | {result.num_steps} steps | {result.total_tokens} tokens | {elapsed:.1f}s")

    return {"label": label, "tasks": results}


def _run_tasks_baseline(
    organism: SinglePassOrganism | FixedPipelineOrganism,
    tasks: list[TaskSpec],
    label: str,
    output_dir: str,
    verbose: bool,
) -> dict[str, Any]:
    """Run baseline organism on tasks."""
    results = []
    traj_dir = os.path.join(output_dir, f"trajectories_{label}")
    os.makedirs(traj_dir, exist_ok=True)

    for i, task in enumerate(tasks):
        print(f"\n  [{i+1}/{len(tasks)}] {task.task_id} ({task.difficulty})")
        t0 = time.time()
        result = organism.solve(task, verbose=verbose)
        elapsed = time.time() - t0

        result.trajectory.save(os.path.join(traj_dir, f"{task.task_id}.json"))

        results.append({
            "task_id": task.task_id,
            "difficulty": task.difficulty,
            "pass_rate": result.pass_rate,
            "pass_count": result.pass_count,
            "total_tests": result.total_tests,
            "num_steps": result.num_steps,
            "total_tokens": result.total_tokens,
            "wall_seconds": elapsed,
            "reward": result.reward,
            "outcome": result.outcome,
        })

        status = "PASS" if result.pass_rate >= 1.0 else f"{result.pass_rate:.0%}"
        print(f"    → {status} | {result.num_steps} steps | {result.total_tokens} tokens | {elapsed:.1f}s")

    return {"label": label, "tasks": results}


def _compute_summary(all_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate statistics."""
    summary: dict[str, Any] = {"methods": {}}

    for method, data in all_results.items():
        tasks = data["tasks"]
        if not tasks:
            continue

        pass_rates = [t["pass_rate"] for t in tasks]
        tokens = [t["total_tokens"] for t in tasks]
        steps = [t["num_steps"] for t in tasks]
        successes = sum(1 for t in tasks if t["pass_rate"] >= 1.0)

        # By difficulty
        by_difficulty: dict[str, dict[str, Any]] = {}
        for t in tasks:
            d = t["difficulty"]
            if d not in by_difficulty:
                by_difficulty[d] = {"pass_rates": [], "tokens": [], "count": 0}
            by_difficulty[d]["pass_rates"].append(t["pass_rate"])
            by_difficulty[d]["tokens"].append(t["total_tokens"])
            by_difficulty[d]["count"] += 1

        difficulty_summary = {}
        for d, stats in by_difficulty.items():
            prs = stats["pass_rates"]
            difficulty_summary[d] = {
                "count": stats["count"],
                "success_rate": sum(1 for p in prs if p >= 1.0) / len(prs),
                "mean_pass_rate": sum(prs) / len(prs),
                "mean_tokens": sum(stats["tokens"]) / len(stats["tokens"]),
            }

        summary["methods"][method] = {
            "label": data["label"],
            "total_tasks": len(tasks),
            "success_count": successes,
            "success_rate": successes / len(tasks),
            "mean_pass_rate": sum(pass_rates) / len(pass_rates),
            "mean_tokens": sum(tokens) / len(tokens),
            "total_tokens": sum(tokens),
            "mean_steps": sum(steps) / len(steps),
            "by_difficulty": difficulty_summary,
            "per_task": tasks,
        }

    return summary


def _print_summary_table(summary: dict[str, Any]) -> None:
    """Print a nicely formatted summary table."""
    methods = summary.get("methods", {})
    if not methods:
        print("No results to display.")
        return

    print(f"\n{'='*80}")
    print(f"{'RESULTS SUMMARY':^80}")
    print(f"{'='*80}")

    # Header
    print(f"\n{'Method':<20} {'Success':>8} {'Mean Pass':>10} {'Avg Tokens':>11} {'Avg Steps':>10}")
    print("-" * 65)

    for method, data in methods.items():
        sr = data["success_rate"]
        mpr = data["mean_pass_rate"]
        mt = data["mean_tokens"]
        ms = data["mean_steps"]
        print(f"{data['label']:<20} {sr:>7.0%} {mpr:>9.1%} {mt:>10.0f} {ms:>9.1f}")

    # By difficulty breakdown
    difficulties = ["easy", "medium", "hard", "challenge"]
    print(f"\n{'--- By Difficulty ---':^80}")
    for diff in difficulties:
        has_data = False
        row_parts = [f"  {diff:<16}"]
        for method, data in methods.items():
            bd = data.get("by_difficulty", {}).get(diff)
            if bd:
                has_data = True
                row_parts.append(f"  {data['label']}: {bd['success_rate']:.0%} ({bd['mean_pass_rate']:.1%} avg)")
        if has_data:
            print(" | ".join(row_parts))

    # Per-task comparison
    print(f"\n{'--- Per Task ---':^80}")
    # Get all task IDs from first method
    first_method = list(methods.values())[0]
    task_ids = [t["task_id"] for t in first_method["per_task"]]

    header = f"{'Task':<30}"
    for data in methods.values():
        header += f" {data['label']:>14}"
    print(header)
    print("-" * len(header))

    for task_id in task_ids:
        row = f"{task_id:<30}"
        for data in methods.values():
            task_data = next((t for t in data["per_task"] if t["task_id"] == task_id), None)
            if task_data:
                pr = task_data["pass_rate"]
                if pr >= 1.0:
                    row += f" {'PASS':>14}"
                else:
                    row += f" {f'{pr:.0%}':>14}"
            else:
                row += f" {'N/A':>14}"
        print(row)

    print(f"\n{'='*80}\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="HAN ICL Experiment Runner")
    parser.add_argument("--backend", default="openai", choices=["openai", "anthropic", "mock"])
    parser.add_argument("--model", default="gpt-4o-mini", help="Atom model")
    parser.add_argument("--orchestrator-model", default=None, help="Orchestrator model (default: same as atom)")
    parser.add_argument("--tasks", default="quick", help="Task set: easy, medium, hard, challenge, all, quick")
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--token-budget", type=int, default=50000)
    parser.add_argument("--output", default="results")
    parser.add_argument("--verbose", action="store_true", default=True)
    parser.add_argument("--no-baselines", action="store_true")
    args = parser.parse_args()

    config = ExperimentConfig(
        backend_type=args.backend,
        atom_model=args.model,
        orchestrator_model=args.orchestrator_model or args.model,
        max_steps=args.max_steps,
        token_budget=args.token_budget,
        task_set=args.tasks,
        output_dir=args.output,
        verbose=args.verbose,
        run_baselines=not args.no_baselines,
    )

    run_experiment(config)


if __name__ == "__main__":
    main()
