"""Tests for experiments/plot_traces.py — log / trajectory viewer."""
from __future__ import annotations
import importlib.util
import json
import os

import pytest


# ---------------------------------------------------------------------------
# Import the module under test
# ---------------------------------------------------------------------------

_SCRIPT = os.path.join(os.path.dirname(__file__), "..", "experiments", "plot_traces.py")


def _load_plot_traces():
    spec = importlib.util.spec_from_file_location("plot_traces", os.path.abspath(_SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pt = _load_plot_traces()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_ndjson(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


# ---------------------------------------------------------------------------
# _load_ndjson
# ---------------------------------------------------------------------------

class TestLoadNdjson:
    def test_loads_valid_records(self, tmp_path):
        p = tmp_path / "ep.ndjson"
        _write_ndjson(str(p), [{"step": 1, "node": "Planner"}, {"step": 2, "node": "Coder"}])
        records = pt._load_ndjson(str(p))
        assert len(records) == 2
        assert records[0]["node"] == "Planner"

    def test_skips_blank_lines(self, tmp_path):
        p = tmp_path / "ep.ndjson"
        p.write_text('{"step":1}\n\n{"step":2}\n')
        records = pt._load_ndjson(str(p))
        assert len(records) == 2

    def test_skips_invalid_json(self, tmp_path):
        p = tmp_path / "ep.ndjson"
        p.write_text('{"step":1}\nnot-json\n{"step":3}\n')
        records = pt._load_ndjson(str(p))
        assert len(records) == 2


# ---------------------------------------------------------------------------
# _group_by_episode
# ---------------------------------------------------------------------------

class TestGroupByEpisode:
    def test_groups_correctly(self):
        records = [
            {"episode_id": "ep1", "step": 1},
            {"episode_id": "ep2", "step": 1},
            {"episode_id": "ep1", "step": 2},
        ]
        groups = pt._group_by_episode(records)
        assert set(groups.keys()) == {"ep1", "ep2"}
        assert len(groups["ep1"]) == 2

    def test_unknown_episode_fallback(self):
        records = [{"step": 1}]
        groups = pt._group_by_episode(records)
        assert "unknown" in groups


# ---------------------------------------------------------------------------
# _discover_logs
# ---------------------------------------------------------------------------

class TestDiscoverLogs:
    def test_finds_ndjson_and_json(self, tmp_path):
        (tmp_path / "ep.ndjson").write_text("")
        (tmp_path / "eval_summary_abc.json").write_text("{}")
        (tmp_path / "other.txt").write_text("")
        found = pt._discover_logs(str(tmp_path))
        fnames = [os.path.basename(f) for f in found]
        assert "ep.ndjson" in fnames
        assert "eval_summary_abc.json" in fnames
        assert "other.txt" not in fnames

    def test_returns_empty_for_missing_dir(self, tmp_path):
        found = pt._discover_logs(str(tmp_path / "nonexistent"))
        assert found == []


# ---------------------------------------------------------------------------
# _process_file — ndjson
# ---------------------------------------------------------------------------

class TestProcessFileNdjson:
    def test_prints_trajectory(self, tmp_path, capsys):
        p = tmp_path / "ep.ndjson"
        _write_ndjson(str(p), [
            {"episode_id": "ep1", "step": 1, "node": "Planner", "intent": "plan",
             "cost_est": 10, "pass_rate": 0.0},
            {"episode_id": "ep1", "step": 2, "node": "Coder", "intent": "code",
             "cost_est": 20, "pass_rate": 1.0},
        ])
        pt._process_file(str(p), compact=False)
        out = capsys.readouterr().out
        assert "ep1" in out
        assert "Planner" in out
        assert "Coder" in out

    def test_compact_mode(self, tmp_path, capsys):
        p = tmp_path / "ep.ndjson"
        _write_ndjson(str(p), [
            {"episode_id": "ep1", "step": 1, "node": "Planner", "intent": "plan",
             "cost_est": 5, "pass_rate": 1.0},
        ])
        pt._process_file(str(p), compact=True)
        out = capsys.readouterr().out
        assert "ep1" in out
        assert "Planner" in out

    def test_missing_file_prints_error(self, tmp_path, capsys):
        pt._process_file(str(tmp_path / "missing.ndjson"), compact=False)
        err = capsys.readouterr().err
        assert "not found" in err.lower()


# ---------------------------------------------------------------------------
# _process_file — json eval summary
# ---------------------------------------------------------------------------

class TestProcessFileJson:
    def test_prints_eval_summary(self, tmp_path, capsys):
        data = {
            "single": {"pass_at_1": 0.5, "mean_pass_rate": 0.5, "mean_tokens": 10.0,
                        "mean_steps": 2.0, "mean_reward": 0.5, "n_episodes": 2},
            "han":    {"pass_at_1": 1.0, "mean_pass_rate": 1.0, "mean_tokens": 12.0,
                        "mean_steps": 2.0, "mean_reward": 1.0, "n_episodes": 2},
        }
        p = tmp_path / "eval_summary.json"
        _write_json(str(p), data)
        pt._process_file(str(p), compact=False)
        out = capsys.readouterr().out
        assert "pass@1" in out
        assert "single" in out
        assert "han" in out


# ---------------------------------------------------------------------------
# main() — no logs message
# ---------------------------------------------------------------------------

class TestMain:
    def test_no_logs_message(self, tmp_path, capsys):
        pt.main(["--log-dir", str(tmp_path / "empty")])
        out = capsys.readouterr().out
        assert "No log files found" in out

    def test_explicit_path(self, tmp_path, capsys):
        p = tmp_path / "ep.ndjson"
        _write_ndjson(str(p), [
            {"episode_id": "ep1", "step": 1, "node": "Coder", "intent": "code",
             "cost_est": 5, "pass_rate": 1.0},
        ])
        pt.main([str(p)])
        out = capsys.readouterr().out
        assert "ep1" in out
