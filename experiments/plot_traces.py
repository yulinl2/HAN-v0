"""
HAN log / trajectory viewer.

Reads NDJSON telemetry logs and JSON eval summaries written by
``experiments/eval.py`` (or ``run_experiment.py``) and prints them in a
human-readable format.

Usage::

    # Pretty-print all step traces in a specific NDJSON log
    python experiments/plot_traces.py logs/my_episode.ndjson

    # Print a previously saved eval summary
    python experiments/plot_traces.py logs/eval_summary_abc123.json

    # Print all logs in the logs/ directory (newest last)
    python experiments/plot_traces.py

    # Compact one-liner per episode (useful for large runs)
    python experiments/plot_traces.py --compact logs/eval_run.ndjson
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import List, Optional


# ---------------------------------------------------------------------------
# ANSI colour helpers (auto-disabled when stdout is not a tty)
# ---------------------------------------------------------------------------

_USE_COLOUR = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    if not _USE_COLOUR:
        return text
    return f"\033[{code}m{text}\033[0m"


def _green(t: str) -> str:
    return _c("32", t)


def _yellow(t: str) -> str:
    return _c("33", t)


def _red(t: str) -> str:
    return _c("31", t)


def _bold(t: str) -> str:
    return _c("1", t)


def _dim(t: str) -> str:
    return _c("2", t)


# ---------------------------------------------------------------------------
# NDJSON trajectory reader
# ---------------------------------------------------------------------------


def _load_ndjson(path: str) -> List[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return records


def _group_by_episode(records: List[dict]) -> dict:
    """Group step records by episode_id."""
    groups: dict = defaultdict(list)
    for r in records:
        eid = r.get("episode_id", "unknown")
        groups[eid].append(r)
    return dict(groups)


def _pass_rate_bar(rate: float, width: int = 10) -> str:
    filled = round(rate * width)
    bar = "█" * filled + "░" * (width - filled)
    if rate >= 1.0:
        return _green(bar)
    if rate > 0:
        return _yellow(bar)
    return _red(bar)


def _fmt_pass_rate(rate: float) -> str:
    pct = f"{rate:.0%}"
    if rate >= 1.0:
        return _green(pct)
    if rate > 0:
        return _yellow(pct)
    return _red(pct)


# ---------------------------------------------------------------------------
# Trajectory printer
# ---------------------------------------------------------------------------

_STEP_COL = 6
_NODE_COL = 14
_INTENT_COL = 12
_COST_COL = 8
_PASS_COL = 8


def _print_trajectory(episode_id: str, steps: List[dict]) -> None:
    steps_sorted = sorted(steps, key=lambda r: r.get("step", 0))
    header = (
        f"{'step':>{_STEP_COL}}"
        f"  {'node':<{_NODE_COL}}"
        f"  {'intent':<{_INTENT_COL}}"
        f"  {'tokens':>{_COST_COL}}"
        f"  {'pass_rate':>{_PASS_COL}}"
    )
    sep = "-" * len(header)

    print(f"\n{_bold('Episode:')} {episode_id}")
    print(sep)
    print(_dim(header))
    print(sep)

    for rec in steps_sorted:
        step = rec.get("step", "?")
        node = rec.get("node", "?")
        intent = rec.get("intent", "?")
        cost = rec.get("cost_est", 0)
        pass_rate = rec.get("pass_rate", 0.0)

        row = (
            f"{str(step):>{_STEP_COL}}"
            f"  {node:<{_NODE_COL}}"
            f"  {intent:<{_INTENT_COL}}"
            f"  {str(cost):>{_COST_COL}}"
            f"  {_fmt_pass_rate(pass_rate):>{_PASS_COL}}"
        )
        print(row)

    print(sep)
    # Episode-level summary from last record
    if steps_sorted:
        last = steps_sorted[-1]
        total_tokens = sum(r.get("cost_est", 0) for r in steps_sorted)
        final_pass = last.get("pass_rate", 0.0)
        print(
            f"  {len(steps_sorted)} steps  |"
            f"  {total_tokens} tokens total  |"
            f"  final pass_rate: {_pass_rate_bar(final_pass)} {_fmt_pass_rate(final_pass)}"
        )


def _print_trajectory_compact(episode_id: str, steps: List[dict]) -> None:
    if not steps:
        return
    steps_sorted = sorted(steps, key=lambda r: r.get("step", 0))
    nodes = " → ".join(r.get("node", "?") for r in steps_sorted)
    total_tokens = sum(r.get("cost_est", 0) for r in steps_sorted)
    final_pass = steps_sorted[-1].get("pass_rate", 0.0)
    print(
        f"{episode_id:<30}"
        f"  {len(steps_sorted):>4} steps"
        f"  {total_tokens:>6} tokens"
        f"  {_fmt_pass_rate(final_pass)}"
        f"  {_dim(nodes)}"
    )


# ---------------------------------------------------------------------------
# Eval summary printer
# ---------------------------------------------------------------------------


def _print_eval_summary(path: str, data: dict) -> None:
    print(f"\n{_bold('Eval summary:')} {path}")
    baselines = list(data.keys())
    fields = [
        ("pass@1", "pass_at_1"),
        ("mean_pass", "mean_pass_rate"),
        ("mean_tokens", "mean_tokens"),
        ("mean_steps", "mean_steps"),
        ("mean_reward", "mean_reward"),
        ("n_episodes", "n_episodes"),
    ]
    col_w = max(12, max((len(b) for b in baselines), default=8) + 2)
    header = f"{'metric':<16}" + "".join(f"{b:>{col_w}}" for b in baselines)
    sep = "-" * len(header)
    print(sep)
    print(_dim(header))
    print(sep)
    for label, key in fields:
        row = f"{label:<16}"
        for b in baselines:
            val = data[b].get(key, "—")
            fmt = f"{val:.3f}" if isinstance(val, float) else str(val)
            row += f"{fmt:>{col_w}}"
        print(row)
    print(sep)


# ---------------------------------------------------------------------------
# Auto-discover logs
# ---------------------------------------------------------------------------


def _discover_logs(log_dir: str) -> List[str]:
    """Return all .ndjson and eval_summary*.json files sorted by mtime (oldest first)."""
    if not os.path.isdir(log_dir):
        return []
    files = []
    for fname in os.listdir(log_dir):
        if fname.endswith(".ndjson") or fname.startswith("eval_summary"):
            full = os.path.join(log_dir, fname)
            files.append((os.path.getmtime(full), full))
    files.sort()
    return [f for _, f in files]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _process_file(path: str, compact: bool) -> None:
    if not os.path.isfile(path):
        print(f"File not found: {path}", file=sys.stderr)
        return

    # JSON eval summary
    if path.endswith(".json"):
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as e:
            print(f"Could not read {path}: {e}", file=sys.stderr)
            return
        _print_eval_summary(path, data)
        return

    # NDJSON telemetry
    records = _load_ndjson(path)
    if not records:
        print(f"{path}: no records found.")
        return

    episodes = _group_by_episode(records)
    print(f"\n{_bold(path)} — {len(records)} records across {len(episodes)} episode(s)")
    for eid, steps in sorted(episodes.items()):
        if compact:
            _print_trajectory_compact(eid, steps)
        else:
            _print_trajectory(eid, steps)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Review HAN test results, runtime logs, and episode trajectories."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="NDJSON trajectory or JSON eval-summary files to display. "
             "If omitted, all files in logs/ are shown.",
    )
    parser.add_argument(
        "--log-dir",
        default="logs",
        help="Directory to scan when no paths are given (default: logs/)",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Print one line per episode instead of the full step table.",
    )
    args = parser.parse_args(argv)

    paths = args.paths
    if not paths:
        paths = _discover_logs(args.log_dir)
        if not paths:
            print(f"No log files found in '{args.log_dir}/'. "
                  "Run an experiment first:\n"
                  "  python experiments/run_experiment.py\n"
                  "  python experiments/eval.py --episodes 5")
            return

    for p in paths:
        _process_file(p, compact=args.compact)


if __name__ == "__main__":
    main()
