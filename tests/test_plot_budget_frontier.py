"""Regression tests for budget-frontier plotting; fixtures are not experiment evidence."""
import io
import itertools
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

from src.plots.plot_budget_frontier import (
    _pareto_frontier, _split_task_types, _prepare_results, _summary_text, main, plot_budget_frontier,
    plot_budget_frontier_by_task_type,
)


class BudgetFrontierTests(unittest.TestCase):
    def test_tied_parameters_are_order_independent(self):
        points = [(10, .5), (10, .8), (20, .8), (30, .9), (30, .9)]
        for ordering in itertools.permutations(points):
            params, accs = zip(*ordering)
            self.assertEqual(_pareto_frontier(params, accs), ([10, 30], [.8, .9]))

    def test_empty_and_length_mismatch(self):
        self.assertEqual(_pareto_frontier([], []), ([], []))
        with self.assertRaises(ValueError):
            _pareto_frontier([10, 20], [.5])

    def test_canonical_and_legacy_task_categories(self):
        results = {
            "tree_parity": {"task_type": "positive", "models": {}},
            "global_hash": {"task_type": "negative_control", "models": {}},
            "legacy": {"task_type": "negative", "models": {}},
            "_metadata": {"models": {"not_a_model": {}}},
        }
        positive, negative = _split_task_types(results)
        self.assertEqual(set(positive), {"tree_parity"})
        self.assertEqual(set(negative), {"global_hash", "legacy"})

    def test_unknown_and_missing_categories_fail_closed(self):
        for data in ({"task_type": "other"}, {}):
            with self.assertRaisesRegex(ValueError, "task_type"):
                _split_task_types({"not_a_task": data})

    def test_invalid_numeric_and_schema_rejected_for_both_views(self):
        bad = [
            {"task_type": "typo", "models": {}},
            {"task_type": "positive", "models": {"m": {"param_count": 100}}},
            {"task_type": "positive", "models": {"m": {"param_count": -1, "best_test_acc": .8}}},
            {"task_type": "positive", "models": {"m": {"param_count": 100, "best_test_acc": float("nan")}}},
            {"task_type": "positive", "models": {"m": {"param_count": 100, "best_test_acc": 1.1}}},
        ]
        for data in bad:
            with self.subTest(data=data), patch.object(Figure, "savefig") as save:
                for fn in (plot_budget_frontier, plot_budget_frontier_by_task_type):
                    with self.assertRaises(ValueError):
                        fn({"task": data})
                save.assert_not_called()

    def test_current_runner_aggregate_prefers_mean_and_counts_failures(self):
        results = {"_metadata": {"n_seeds": 3}, "crossblock_match": {
            "task_type": "negative_control", "models": {
                "model": {"param_count": 100, "best_test_acc": .9,
                          "best_test_acc_mean": .6, "best_test_accs": [.9, .3], "n_seeds": 2},
                "failed": {"error": "worker failed"}}}}
        normalized, counts = _prepare_results(results)
        self.assertEqual(normalized["crossblock_match"]["models"]["model"]["best_test_acc"], .6)
        self.assertEqual(counts["negative_control"], (1, 1, 1, 2, 6, 0))
        self.assertNotIn("failed", normalized["crossblock_match"]["models"])

    def test_unknown_expected_counts_and_empty_error(self):
        for metadata in ({}, {"n_seeds": None}):
            data = {"_metadata": metadata, "task": {"task_type": "negative_control",
                    "models": {"aggregate": {"param_count": 10, "best_test_acc_mean": .5,
                    "best_test_accs": [.4, .6], "n_seeds": 2}, "failed": {"error": ""}}}}
            normalized, counts = _prepare_results(data)
            c = counts["negative_control"]
            self.assertEqual(c, (1, 1, 0, 2, 0, 2))
            self.assertIn("requested total unknown (2 rows)", _summary_text(c))
            self.assertNotIn("2/2", _summary_text(c))
        _, counts = _prepare_results({"task": {"task_type": "positive", "models": {
            "legacy": {"param_count": 10, "best_test_acc": .5}}}})
        self.assertIn("1/1", _summary_text(counts["positive"]))
        self.assertIn("legacy", _summary_text(counts["positive"]))

    def test_seed_id_consistency_and_mixed_errors(self):
        row = {"param_count": 10, "best_test_acc_mean": .5, "best_test_accs": [.4, .6],
               "n_seeds": 2, "seed": 42}
        for meta, override in [
            ({"n_seeds": 3, "seeds": [42, 1042]}, {}),
            ({"n_seeds": 2, "seeds": [42, 42]}, {}),
            ({"n_seeds": 2, "seeds": [True, 1042]}, {}),
            ({"seeds": [42, 1042]}, {"seed": 999}),
            ({"seeds": [42, 1042]}, {"completed_seeds": [42, 42]}),
            ({"seeds": [42, 1042]}, {"completed_seeds": [42]}),
            ({"seeds": [42, 1042]}, {"completed_seeds": [42, 999]}),
            ({"seeds": [42, 1042]}, {"error": ""}),
            ({"seeds": [42, 1042]}, {"error": "failed", "final_test_acc": .2}),
        ]:
            with self.subTest(meta=meta, override=override):
                data = {"_metadata": meta, "task": {"task_type": "positive",
                        "models": {"m": {**row, **override}}}}
                with self.assertRaises(ValueError):
                    _prepare_results(data)
        data = {"_metadata": {"n_seeds": None, "seeds": [42, 1042]},
                "task": {"task_type": "positive", "models": {"m": {
                  **row, "completed_seeds": [42, 1042]}}}}
        _, counts = _prepare_results(data)
        self.assertEqual(counts["positive"], (1, 0, 0, 2, 2, 0))

    def test_cli_invalid_preflight_writes_neither_plot(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = root / "results.json"
            data.write_text(json.dumps({"task": {"task_type": "unknown", "models": {}}}))
            a, b = root / "single.png", root / "two.png"
            with patch("sys.argv", ["plot", "--results-file", str(data),
                                    "--output", str(a), "--output-by-type", str(b)]):
                with self.assertRaises(ValueError):
                    main()
            self.assertFalse(a.exists())
            self.assertFalse(b.exists())

    def test_actual_panels_and_png(self):
        # Artificial fixture to check plotting mechanics, not model quality.
        results = {
            "tree_parity": {"task_type": "positive", "models": {
                "positive_only": {"param_count": 100, "best_test_acc": .9}}},
            "global_hash": {"task_type": "negative_control", "models": {
                "negative_only": {"param_count": 210, "best_test_acc": .4}}},
            "_metadata": {"models": {"not_a_model": {}}},
        }
        rendered = []
        original = Figure.savefig

        def capture(fig, path, **kwargs):
            sink = io.BytesIO()
            original(fig, sink, format="png", **kwargs)
            self.assertTrue(sink.getvalue().startswith(b"\x89PNG"))
            rendered.append(fig)

        with patch.object(Figure, "savefig", capture), patch(
                "src.plots.plot_budget_frontier.Path.mkdir"):
            plot_budget_frontier(results)
            plot_budget_frontier_by_task_type(results)
        self.assertEqual(len(rendered), 2)
        pos, neg = rendered[1].axes
        self.assertEqual(pos.collections[0].get_offsets().tolist(), [[100., .9]])
        self.assertEqual(neg.collections[0].get_offsets().tolist(), [[210., .4]])
        self.assertEqual(pos.get_xlim(), neg.get_xlim())
        rendered[1].canvas.draw()
        renderer = rendered[1].canvas.get_renderer()
        self.assertFalse(pos.title.get_window_extent(renderer).overlaps(neg.title.get_window_extent(renderer)))
        self.assertEqual({t.get_text() for t in neg.get_legend().get_texts()},
                         {"positive_only", "negative_only"})
        self.assertTrue(any("not compute" in x.get_text() for x in rendered[1].texts))


if __name__ == "__main__":
    unittest.main()
