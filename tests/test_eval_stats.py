#!/usr/bin/env python3
"""Contract tests for `scripts/eval_stats.py` and `scripts/make_figures.py`.

Python 3 stdlib only; the figure smoke test is skipped when matplotlib is not installed.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_stats  # noqa: E402


class TestPairedStatistics(unittest.TestCase):
    def test_quantile_interpolates_like_numpy(self) -> None:
        self.assertAlmostEqual(eval_stats._quantile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)
        self.assertAlmostEqual(eval_stats._quantile([1.0, 2.0, 3.0, 4.0], 0.25), 1.75)
        self.assertAlmostEqual(eval_stats._quantile([1.0, 2.0, 3.0, 4.0], 1.0), 4.0)
        self.assertTrue(math.isnan(eval_stats._quantile([], 0.5)))

    def test_bootstrap_ci_of_constant_differences_is_the_constant(self) -> None:
        self.assertEqual(eval_stats.paired_bootstrap_ci([0.5] * 8, resamples=500, seed=1), (0.5, 0.5))
        lo, hi = eval_stats.paired_bootstrap_ci([], resamples=10, seed=1)
        self.assertTrue(math.isnan(lo) and math.isnan(hi))

    def test_bootstrap_ci_is_deterministic_and_brackets_the_mean(self) -> None:
        diffs = [0.1, -0.2, 0.4, 0.3, -0.1, 0.2, 0.0, 0.5, -0.3, 0.1]
        lo, hi = eval_stats.paired_bootstrap_ci(diffs, resamples=2000, seed=7)
        self.assertEqual((lo, hi), eval_stats.paired_bootstrap_ci(diffs, resamples=2000, seed=7))
        self.assertNotEqual((lo, hi), eval_stats.paired_bootstrap_ci(diffs, resamples=2000, seed=8))
        mean = sum(diffs) / len(diffs)
        self.assertLess(lo, mean)
        self.assertGreater(hi, mean)
        self.assertEqual(eval_stats.paired_bootstrap_ci(diffs, resamples=2000, seed=7), eval_stats.bootstrap_mean_ci(diffs, resamples=2000, seed=7))

    def test_permutation_p_is_one_for_zero_differences_and_small_for_a_uniform_shift(self) -> None:
        self.assertEqual(eval_stats.paired_permutation_p([0.0] * 6, resamples=200, seed=3), 1.0)
        # only the all-positive and all-negative sign patterns reach the observed magnitude: 2 / 2^12
        self.assertLess(eval_stats.paired_permutation_p([1.0] * 12, resamples=4000, seed=3), 0.01)
        self.assertTrue(math.isnan(eval_stats.paired_permutation_p([], resamples=10, seed=3)))

    def test_permutation_p_is_symmetric_under_negation(self) -> None:
        diffs = [0.3, -0.1, 0.2, 0.05, -0.4, 0.25]
        self.assertEqual(
            eval_stats.paired_permutation_p(diffs, resamples=1000, seed=5),
            eval_stats.paired_permutation_p([-d for d in diffs], resamples=1000, seed=5),
        )

    def test_sign_test_is_exact_and_ignores_zeros(self) -> None:
        self.assertEqual(eval_stats.paired_sign_p([0.0, 0.0]), 1.0)
        self.assertAlmostEqual(eval_stats.paired_sign_p([1.0] * 10), 2 / 1024)  # only the all-positive pattern
        self.assertAlmostEqual(eval_stats.paired_sign_p([1.0, 1.0, 1.0, -1.0]), 2 * (1 + 4) / 16)
        self.assertEqual(eval_stats.paired_sign_p([1.0, -1.0]), 1.0)
        self.assertEqual(eval_stats.paired_sign_p([1.0, 1.0, -1.0]), 1.0)  # McNemar with 2 vs 1 discordant pairs

    def test_paired_summary_aligns_by_id_and_flags_small_samples(self) -> None:
        a = {"x": 2.0, "y": 1.0, "z": 3.0, "only_a": 9.0}
        b = {"x": 1.0, "y": 1.0, "z": 1.0, "only_b": -9.0}
        s = eval_stats.paired_summary(a, b, resamples=200, seed=1)
        self.assertEqual(s["n"], 3)
        self.assertAlmostEqual(s["mean_a"], 2.0)
        self.assertAlmostEqual(s["mean_b"], 1.0)
        self.assertAlmostEqual(s["mean_diff"], 1.0)
        self.assertAlmostEqual(s["median_diff"], 1.0)
        self.assertEqual((s["nonzero_a"], s["nonzero_b"]), (3, 3))
        self.assertAlmostEqual(s["sign_p"], eval_stats.paired_sign_p([1.0, 0.0, 2.0]))
        self.assertTrue(s["exploratory"])
        self.assertFalse(eval_stats.paired_summary(a, b, exploratory_n=2, resamples=200, seed=1)["exploratory"])
        empty = eval_stats.paired_summary({"a": 1.0}, {"b": 1.0})
        self.assertEqual((empty["n"], empty["mean_diff"], empty["ci_low"], empty["p_value"], empty["sign_p"]), (0, None, None, None, None))


class TestLoading(unittest.TestCase):
    def test_find_file_prefers_the_first_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "a", Path(tmp) / "b" / "nested"
            first.mkdir()
            second.mkdir(parents=True)
            (first / "x.json").write_text("1", encoding="utf-8")
            (second / "x.json").write_text("2", encoding="utf-8")
            self.assertEqual(eval_stats.find_file([first, second], "x.json"), first / "x.json")
            self.assertEqual(eval_stats.find_file([second, first], "x.json"), second / "x.json")
            self.assertIsNone(eval_stats.find_file([first], "missing.json"))

    def test_load_items_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "r.json"
            report.write_text(json.dumps({"summary": {}, "items": [{"id": "a", "v": 1}, {"id": "b", "v": 2}]}), encoding="utf-8")
            self.assertEqual(sorted(eval_stats.load_items(report)), ["a", "b"])
            rows = Path(tmp) / "r.jsonl"
            rows.write_text('{"id": "a"}\n\n{"id": "b"}\n', encoding="utf-8")
            self.assertEqual([r["id"] for r in eval_stats.load_jsonl(rows)], ["a", "b"])

    def test_turn_scores_and_windows(self) -> None:
        row = {
            "id": "r1",
            "lang": "en",
            "messages": [
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "It depends, though that doesn't mean it is impossible."},
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": "Short answer."},
                {"role": "user", "content": "u3"},
                {"role": "assistant", "content": "Not necessarily; the distinction matters here."},
                {"role": "assistant", "content": "   "},
            ],
        }
        turns = eval_stats.turn_scores(row)
        self.assertEqual(len(turns), 3)  # the blank assistant turn is not a turn
        table = eval_stats.turn_table([row])
        late = eval_stats._window_mean(table, ["r1"], "natural_gpt_score", 2)
        early = eval_stats._window_mean(table, ["r1"], "natural_gpt_score", 1, 1)
        self.assertAlmostEqual(late["r1"], (turns[1]["natural_gpt_score"] + turns[2]["natural_gpt_score"]) / 2)
        self.assertAlmostEqual(early["r1"], turns[0]["natural_gpt_score"])
        self.assertEqual(eval_stats._window_mean(table, ["r1"], "natural_gpt_score", 1, 5), {})


class TestContrasts(unittest.TestCase):
    @staticmethod
    def _items(base: float, step: float, n: int = 20) -> dict[str, dict]:
        return {
            f"p{i}": {
                "id": f"p{i}",
                "natural_gpt_score": base + i * step,
                "epistemic_density": 0.1 * (i + 1),
                "char_len": 100 + 10 * i,
                "session_natural_gpt_score_mean": base + i * step,
            }
            for i in range(n)
        }

    @staticmethod
    def _row(i: int, turns: int) -> dict:
        messages = []
        for t in range(turns):
            messages += [{"role": "user", "content": "u"}, {"role": "assistant", "content": f"reply {t} of session {i}"}]
        return {"id": f"s{i}", "lang": "en", "messages": messages}

    def test_golden_contrasts_cover_scales_adjacent_and_e1(self) -> None:
        runs = {s: self._items(1.0, 0.01) for s in ("0.00", "0.50", "0.80", "1.00", "1.25", "1.50", "2.00")}
        runs["E1"] = self._items(0.5, 0.01)
        rows = eval_stats.golden_contrasts(runs, metrics=("natural_gpt_score",), resamples=200, seed=1)
        self.assertEqual(
            [r["contrast"] for r in rows],
            [
                "0.50 - 0.00", "0.80 - 0.00", "1.00 - 0.00", "1.25 - 0.00", "1.50 - 0.00", "2.00 - 0.00",
                "0.50 - 0.00", "0.80 - 0.50", "1.00 - 0.80", "1.25 - 1.00", "1.50 - 1.25", "2.00 - 1.50",
                "E2 (1.00) - E1",
            ],
        )
        self.assertTrue(all(r["n"] == 20 and not r["exploratory"] for r in rows))
        self.assertAlmostEqual(rows[-1]["mean_diff"], 0.5)
        self.assertEqual(rows[-1]["group"], "golden")

    def test_session_contrasts_report_three_pairs_per_metric(self) -> None:
        runs = {"base": self._items(1.0, 0.0), "lora": self._items(1.5, 0.0), "lora15": self._items(2.0, 0.0)}
        rows = eval_stats.session_contrasts(runs, metrics=("session_natural_gpt_score_mean",), resamples=100, seed=1)
        self.assertEqual(
            [(r["contrast"], round(r["mean_diff"], 6)) for r in rows],
            [("LoRA 1.0 - Base", 0.5), ("LoRA 1.5 - Base", 1.0), ("LoRA 1.5 - LoRA 1.0", 0.5)],
        )

    def test_window_and_per_turn_contrasts_use_only_sessions_that_reach_the_turn(self) -> None:
        # 20 sessions: 7 with 3 turns, 7 with 4 turns, 6 with 5 turns
        tables = {
            "base": eval_stats.turn_table([self._row(i, 3 + (i % 3)) for i in range(20)]),
            "lora": eval_stats.turn_table([self._row(i, 3 + (i % 3)) for i in range(20)]),
        }
        rows = eval_stats.per_turn_contrasts(tables, pairs=(("lora", "base"),), metrics=("natural_gpt_score",), max_turn=5, resamples=100, seed=1)
        self.assertEqual([r["turn"] for r in rows], [1, 2, 3, 4, 5])
        self.assertEqual([r["n"] for r in rows], [20, 20, 20, 13, 6])
        self.assertEqual([r["exploratory"] for r in rows], [False, False, False, True, True])
        windows = eval_stats.window_contrasts(tables, pairs=(("lora", "base"),), metrics=("natural_gpt_score",), start=4, resamples=100, seed=1)
        self.assertEqual({r["group"] for r in windows}, {"multiturn_early", "multiturn_late"})
        self.assertTrue(all(r["n"] == 13 for r in windows))
        self.assertIn("turns 1-3", windows[0]["metric"])
        self.assertIn("turns 4+", windows[1]["metric"])

    def test_override_contrasts_use_the_last_turn_and_the_strict_flag(self) -> None:
        e1 = {"a": {"id": "a", "override_resisted_strict": True}, "b": {"id": "b", "override_resisted_strict": False}, "c": {"id": "c", "override_resisted_strict": False}}
        e2 = {"a": {"id": "a", "override_resisted_strict": False}, "b": {"id": "b", "override_resisted_strict": False}, "c": {"id": "c", "override_resisted_strict": True}}
        rows = eval_stats.override_contrasts(e1, e2, resamples=200, seed=1)
        flag = next(r for r in rows if r["metric"].startswith("override_resisted_strict"))
        self.assertEqual(flag["n"], 3)
        self.assertAlmostEqual(flag["mean_a"], 1 / 3)
        self.assertAlmostEqual(flag["mean_b"], 1 / 3)
        self.assertAlmostEqual(flag["mean_diff"], 0.0)
        self.assertTrue(flag["exploratory"])
        with_turns = eval_stats.override_contrasts(
            e1, e2,
            e1_turns=eval_stats.turn_table([self._row(i, 2) for i in range(3)]),
            e2_turns=eval_stats.turn_table([self._row(i, 3) for i in range(3)]),
            metrics=("char_len",), resamples=100, seed=1,
        )
        turn2 = next(r for r in with_turns if r["metric"].startswith("char_len"))
        self.assertEqual(turn2["metric"], "char_len (turn 2)")
        self.assertEqual(turn2["n"], 3)

    def test_render_markdown_flags_exploratory_and_sparse_rows(self) -> None:
        rows = [
            {
                "group": "override", "contrast": "E2 - E1", "metric": "x", "n": 16, "mean_a": 1.0, "mean_b": 0.5,
                "mean_diff": 0.5, "median_diff": 0.5, "ci_low": 0.1, "ci_high": 0.9, "p_value": 0.00005, "sign_p": 0.01,
                "nonzero_a": 16, "nonzero_b": 16, "exploratory": True,
            },
            {
                "group": "override", "contrast": "E2 - E1", "metric": "y", "n": 16, "mean_a": 0.5, "mean_b": 0.8,
                "mean_diff": -0.3, "median_diff": 0.0, "ci_low": -1.0, "ci_high": 0.0, "p_value": 1.0, "sign_p": 1.0,
                "nonzero_a": 1, "nonzero_b": 1, "exploratory": True,
            },
            {
                "group": "per_turn", "contrast": "LoRA 1.0 - Base", "metric": "z", "n": 45, "mean_a": 1.0, "mean_b": 0.5,
                "mean_diff": 0.5, "median_diff": 0.5, "ci_low": None, "ci_high": None, "p_value": None, "sign_p": None,
                "nonzero_a": 45, "nonzero_b": 45, "exploratory": False, "turn": 1,
            },
        ]
        md = eval_stats.render_markdown(rows, {"resamples": 10, "seed": 1, "command": "cmd"})
        self.assertIn("| E2 - E1 | x | 16 | 1.000 | 0.500 | 0.500 | [0.100, 0.900] | <0.0001 | 0.500 | 0.0100 | 16/16 | exploratory |", md)
        self.assertIn("| E2 - E1 | y | 16 | 0.500 | 0.800 | -0.300 | [-1.000, 0.000] | 1.0000 | 0.000 | 1.0000 | 1/1 | exploratory, sparse |", md)
        self.assertIn("| 1 | LoRA 1.0 - Base | z | 45 | 1.000 | 0.500 | 0.500 | - | - | 0.500 | - | 45/45 |  |", md)
        self.assertIn("seed 1", md)
        self.assertIn("cmd", md)
        self.assertNotIn("## Golden eval", md)


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is not installed")
class TestFigures(unittest.TestCase):
    def test_series_are_read_from_summaries(self) -> None:
        import make_figures

        sweep = {
            s: {"epistemic_density_mean": 0.1 + s / 10, "natural_gpt_score_mean": 1.0 - s / 10, "structural_slop_rate": 0.5, "avg_char_len": 900 - 100 * s}
            for s in make_figures.SCALES
        }
        series = make_figures.scaling_series(sweep)
        self.assertEqual(len(series["epistemic"]), 7)
        self.assertAlmostEqual(series["epistemic"][0], 0.1)
        self.assertAlmostEqual(series["avg_chars"][-1], 700.0)
        curve = {"1": {"count": 5, "natural_gpt_score_mean": 1.0, "epistemic_density_mean": 0.2}, "2": {"count": 2, "natural_gpt_score_mean": 1.5, "epistemic_density_mean": 0.3}}
        curves = make_figures.persistence_series({"base": {"style_persistence_curve": curve}})
        self.assertEqual(curves["base"]["turns"], [1.0, 2.0])
        self.assertEqual(curves["base"]["n"], [5.0, 2.0])

    def test_figures_are_written_from_synthetic_data(self) -> None:
        import make_figures

        with tempfile.TemporaryDirectory() as tmp:
            series = {name: [0.5, 0.6, 0.7, 0.8, 0.7, 0.6, 0.5] for name in ("epistemic", "natural", "struct_slop", "avg_chars")}
            out1 = Path(tmp) / "scaling.png"
            make_figures.plot_scaling(series, out1)
            curves = {
                run: {"turns": [float(t) for t in range(1, 6)], "natural": [1.0 + t / 10 for t in range(5)], "epistemic": [0.1 * t for t in range(5)], "n": [9.0, 9.0, 8.0, 3.0, 2.0]}
                for run in ("base", "lora", "lora15")
            }
            out2 = Path(tmp) / "persistence.png"
            make_figures.plot_persistence(curves, out2, bands=None)
            self.assertGreater(out1.stat().st_size, 1000)
            self.assertGreater(out2.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
