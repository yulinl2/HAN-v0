"""Merge multiple experiment run results into a single combined result."""
import json
import os
import sys
import shutil
from typing import Any


def merge_runs(run_dirs: list[str], output_dir: str) -> str:
    """Merge results from multiple runs into a single combined result."""
    os.makedirs(output_dir, exist_ok=True)

    combined_methods: dict[str, dict[str, Any]] = {}
    config = {}

    for run_dir in run_dirs:
        results_path = os.path.join(run_dir, "results.json")
        if not os.path.exists(results_path):
            continue

        with open(results_path) as f:
            data = json.load(f)

        if not config:
            config = data.get("config", {})

        for method_key, method_data in data.get("methods", {}).items():
            if method_key not in combined_methods:
                combined_methods[method_key] = {
                    "label": method_data["label"],
                    "tasks": [],
                }
            combined_methods[method_key]["tasks"].extend(method_data.get("per_task", []))

            # Copy trajectory directories
            traj_dir = os.path.join(run_dir, f"trajectories_{method_key}")
            out_traj_dir = os.path.join(output_dir, f"trajectories_{method_key}")
            if os.path.isdir(traj_dir):
                os.makedirs(out_traj_dir, exist_ok=True)
                for f in os.listdir(traj_dir):
                    src = os.path.join(traj_dir, f)
                    dst = os.path.join(out_traj_dir, f)
                    if not os.path.exists(dst):
                        shutil.copy2(src, dst)

    # Recompute summaries
    summary: dict[str, Any] = {"methods": {}, "config": config}

    for method_key, method_data in combined_methods.items():
        tasks = method_data["tasks"]
        if not tasks:
            continue

        pass_rates = [t["pass_rate"] for t in tasks]
        tokens = [t["total_tokens"] for t in tasks]
        steps = [t["num_steps"] for t in tasks]
        successes = sum(1 for t in tasks if t["pass_rate"] >= 1.0)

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

        summary["methods"][method_key] = {
            "label": method_data["label"],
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

    config["task_set"] = "combined"
    config["num_tasks"] = len(next(iter(combined_methods.values()))["tasks"]) if combined_methods else 0

    output_path = os.path.join(output_dir, "results.json")
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"Combined results saved to: {output_path}")
    return output_path


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results"

    # Find all run directories
    run_dirs = sorted([
        os.path.join(results_dir, d)
        for d in os.listdir(results_dir)
        if d.startswith("run_") and os.path.isdir(os.path.join(results_dir, d))
    ])

    if not run_dirs:
        print("No run directories found.")
        return

    print(f"Found {len(run_dirs)} runs:")
    for d in run_dirs:
        print(f"  {d}")

    output_dir = os.path.join(results_dir, "combined")
    merge_runs(run_dirs, output_dir)


if __name__ == "__main__":
    main()
