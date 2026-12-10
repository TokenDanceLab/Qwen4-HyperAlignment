#!/usr/bin/env python3
"""Paper-grade figures for the V0.2 evaluation, drawn from the metrics reports (never from Markdown).

    python scripts/make_figures.py --dl-root <dir with stage_a/stage_a2/stage_b> --out-dir reports/figures

- `v02_scaling_curve.png`: the 7-point LoRA scale sweep on golden_eval (epistemic density, Style Alignment
  score, structural-slop rate, mean answer length), with the production scale, the single-turn sweet
  spot and the inflection marked.
- `v02_persistence_curve.png`: per-turn style curves of the multi-turn rollouts (Base, LoRA 1.0,
  LoRA 1.5) with the session count of every turn; turns with n <= 7 are drawn dashed and shaded.

Needs matplotlib (which pulls numpy); everything else is the standard library. The error bars are
within-run bootstrap 95% CIs of the per-turn mean, computed from the raw rollouts when they are
available and drawn only on turns with more than 16 sessions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_stats  # noqa: E402

SCALES = (0.0, 0.5, 0.8, 1.0, 1.25, 1.5, 2.0)
MARKED_SCALES = ((1.0, "1.0\nproduction"), (1.5, "1.5\nsingle-turn\nsweet spot"), (2.0, "2.0\ninflection"))
RUN_STYLE = {
    "base": ("Base", "#6b7280", "o"),
    "lora": ("LoRA 1.0 (online)", "#1d4ed8", "s"),
    "lora15": ("LoRA 1.5", "#d97706", "^"),
}
SMALL_SAMPLE_N = 7
BAND_RESAMPLES = 2000


def load_summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))["summary"]


def scaling_series(reports: Mapping[float, Mapping[str, Any]]) -> dict[str, list[float]]:
    """Per-scale series for the sweep figure, read from `eval_metrics.py` summaries."""
    keys = {
        "epistemic": "epistemic_density_mean",
        "natural": "natural_gpt_score_mean",
        "struct_slop": "structural_slop_rate",
        "avg_chars": "avg_char_len",
    }
    return {name: [float(reports[s][key]) for s in SCALES] for name, key in keys.items()}


def persistence_series(reports: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, list[float]]]:
    """Per-run turn curves (Style Alignment, epistemic density, session count) from the summaries."""
    curves: dict[str, dict[str, list[float]]] = {}
    for run, summary in reports.items():
        curve = summary.get("style_persistence_curve", {})
        turns = sorted(int(t) for t in curve)
        curves[run] = {
            "turns": [float(t) for t in turns],
            "natural": [float(curve[str(t)]["natural_gpt_score_mean"]) for t in turns],
            "epistemic": [float(curve[str(t)]["epistemic_density_mean"]) for t in turns],
            "n": [float(curve[str(t)]["count"]) for t in turns],
        }
    return curves


def turn_bands(
    tables: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    turns: Sequence[int],
    *,
    resamples: int = BAND_RESAMPLES,
    seed: int = eval_stats.DEFAULT_SEED,
) -> dict[str, dict[str, list[tuple[float, float] | None]]]:
    """Within-run bootstrap 95% CI of the per-turn mean; `None` on turns with n <= 16 (exploratory)."""
    bands: dict[str, dict[str, list[tuple[float, float] | None]]] = {}
    for run, table in tables.items():
        bands[run] = {}
        for metric in ("natural_gpt_score", "epistemic_density"):
            row: list[tuple[float, float] | None] = []
            for turn in turns:
                values = [float(t[turn - 1][metric]) for t in table.values() if len(t) >= turn]
                row.append(
                    eval_stats.bootstrap_mean_ci(values, resamples=resamples, seed=seed)
                    if len(values) > eval_stats.EXPLORATORY_N
                    else None
                )
            bands[run][metric] = row
    return bands


def _pyplot() -> Any:
    """Agg backend first, so the plotters run headless and never load a GUI toolkit."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _mark_scales(ax: Any, *, labels: bool) -> None:
    for scale, text in MARKED_SCALES:
        ax.axvline(scale, color="#9ca3af", linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
        if labels:
            ax.annotate(
                text, xy=(scale, 1.015), xycoords=("data", "axes fraction"), ha="center", va="bottom",
                fontsize=7.5, color="#374151", linespacing=1.15,
            )


def plot_scaling(series: Mapping[str, Sequence[float]], out: Path) -> None:
    """Two panels: the three style scores/rates on one axis, the answer length on its own."""
    plt = _pyplot()

    x = list(SCALES)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.5), gridspec_kw={"width_ratios": [1.6, 1.0]})
    styles = {
        "natural": ("Style Alignment", "#1d4ed8", "o"),
        "struct_slop": ("Structural-slop rate", "#6b7280", "^"),
        "epistemic": ("Epistemic density", "#b91c1c", "s"),
    }
    for name, (label, color, marker) in styles.items():
        ax1.plot(x, series[name], label=label, color=color, marker=marker, markersize=5, linewidth=1.8, zorder=3)
    for xi, yi in zip(x, series["epistemic"]):
        ax1.annotate(f"{yi:.2f}", xy=(xi, yi), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=7, color="#b91c1c")
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("score / rate")
    ax1.set_title("Style scores", fontsize=10, loc="left")
    _mark_scales(ax1, labels=True)

    ax2.plot(x, series["avg_chars"], color="#047857", marker="D", markersize=5, linewidth=1.8, zorder=3)
    for xi, yi in zip(x, series["avg_chars"]):
        ax2.annotate(f"{yi:.0f}", xy=(xi, yi), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7, color="#047857")
    ax2.set_ylim(0, max(series["avg_chars"]) * 1.22)
    ax2.set_ylabel("characters")
    ax2.set_title("Mean answer length", fontsize=10, loc="left")
    _mark_scales(ax2, labels=False)

    for ax in (ax1, ax2):
        ax.set_xticks(x, labels=[f"{s:g}" for s in SCALES])
        ax.set_xlim(-0.12, 2.12)
        ax.set_xlabel("LoRA scale  (lora_alpha / lora_r)")
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.035))
    fig.suptitle("LoRA scale sweep on golden_eval (n = 40 per scale, single turn)", fontsize=12, y=1.0)
    fig.text(
        0.005, 0.005,
        "SGLang FP8, temperature 0.2, reasoning_effort=off. Source: v02_sg_scale_*.json written by scripts/eval_metrics.py.",
        fontsize=7, color="#4b5563",
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_curve(
    ax: Any,
    curves: Mapping[str, Mapping[str, Sequence[float]]],
    bands: Mapping[str, Mapping[str, Sequence[Any]]] | None,
    metric: str,
    band_key: str,
    *,
    ylabel: str,
) -> None:
    for run, curve in curves.items():
        label, color, marker = RUN_STYLE[run]
        turns = [int(t) for t in curve["turns"]]
        values = list(curve[metric])
        solid = [(t, v) for t, v, n in zip(turns, values, curve["n"]) if n > SMALL_SAMPLE_N]
        small = [(t, v) for t, v, n in zip(turns, values, curve["n"]) if n <= SMALL_SAMPLE_N]
        if solid:
            ax.plot([t for t, _ in solid], [v for _, v in solid], color=color, marker=marker, markersize=4, linewidth=1.8, label=label, zorder=3)
        if small:
            xs = ([solid[-1][0]] if solid else []) + [t for t, _ in small]
            ys = ([solid[-1][1]] if solid else []) + [v for _, v in small]
            ax.plot(xs, ys, color=color, marker=marker, markersize=4, linewidth=1.4, linestyle=(0, (3, 2)), alpha=0.85, zorder=3)
        if bands and run in bands:
            for t, v, ci in zip(turns, values, bands[run].get(band_key) or []):
                if ci is not None:
                    ax.errorbar(
                        [t], [v], yerr=[[max(0.0, v - ci[0])], [max(0.0, ci[1] - v)]],
                        fmt="none", ecolor=color, elinewidth=1.0, capsize=2.5, alpha=0.45, zorder=2,
                    )
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _top(
    curves: Mapping[str, Mapping[str, Sequence[float]]],
    bands: Mapping[str, Mapping[str, Sequence[Any]]] | None,
    metric: str,
    band_key: str,
) -> float:
    """Upper y-limit: head-room over the largest mean, and over the largest CI bound when bands exist."""
    top = max(max(c[metric]) for c in curves.values()) * 1.22
    if bands:
        for run, band in bands.items():
            for ci in band.get(band_key) or []:
                if ci is not None:
                    top = max(top, ci[1] * 1.04)
    return top


def plot_persistence(
    curves: Mapping[str, Mapping[str, Sequence[float]]],
    out: Path,
    bands: Mapping[str, Mapping[str, Sequence[Any]]] | None = None,
) -> None:
    """Style Alignment and epistemic density per turn, with the session count under the curves."""
    plt = _pyplot()

    turns = [int(t) for t in next(iter(curves.values()))["turns"]]
    counts = next(iter(curves.values()))["n"]
    small_from = next((t for t, n in zip(turns, counts) if n <= SMALL_SAMPLE_N), turns[-1] + 1)

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(9.6, 7.4), sharex=True, gridspec_kw={"height_ratios": [3.0, 3.0, 1.15], "hspace": 0.1}
    )
    _plot_curve(ax1, curves, bands, "natural", "natural_gpt_score", ylabel="Style Alignment")
    _plot_curve(ax2, curves, bands, "epistemic", "epistemic_density", ylabel="Epistemic density")
    for ax in (ax1, ax2):
        ax.axvline(eval_stats.LATE_TURN_START - 0.5, color="#9ca3af", linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
        ax.axvspan(small_from - 0.5, turns[-1] + 0.5, color="#f3f4f6", zorder=0)
    ax1.annotate("late window (turns 6+)", xy=(eval_stats.LATE_TURN_START - 0.4, 0.05), xycoords=("data", "axes fraction"),
                 ha="left", va="bottom", fontsize=7.5, color="#4b5563")
    ax1.annotate("exploratory\n(n <= 7)", xy=(turns[-1] + 0.4, 0.97), xycoords=("data", "axes fraction"),
                 ha="right", va="top", fontsize=7.5, color="#4b5563", linespacing=1.15)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), frameon=False, fontsize=8.5, ncol=3, handlelength=2.2)
    ax1.set_ylim(0, _top(curves, bands, "natural", "natural_gpt_score"))
    ax2.set_ylim(0, _top(curves, bands, "epistemic", "epistemic_density"))

    ax3.bar(turns, counts, color="#9ca3af", width=0.62, zorder=3)
    for t, n in zip(turns, counts):
        ax3.annotate(f"{int(n)}", xy=(t, n), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5, color="#374151")
    ax3.set_ylabel("sessions (n)")
    ax3.set_ylim(0, max(counts) * 1.32)
    ax3.set_xticks(turns)
    ax3.set_xlim(0.4, turns[-1] + 0.6)
    ax3.set_xlabel("assistant turn")
    ax3.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax3.set_axisbelow(True)
    for side in ("top", "right"):
        ax3.spines[side].set_visible(False)

    fig.suptitle("Multi-turn style persistence (test split, 45 sessions, 1-15 turns)", fontsize=12, y=0.975)
    fig.text(
        0.005, 0.012,
        "Solid: n > 7. Dashed and shaded: n <= 7 (exploratory). Bars: within-run bootstrap 95% CI of the per-turn mean, "
        "shown for n > 16. SGLang FP8, temperature 0.2, reasoning_effort=off. Source: v02_sg_rollout_*.json and the raw rollouts.",
        fontsize=7, color="#4b5563",
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.925, bottom=0.095, hspace=0.1)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    default_root = Path(os.environ.get("HYPERALIGN_DL", "evaluation/outputs"))
    ap = argparse.ArgumentParser(description="Draw the V0.2 scale-sweep and persistence figures")
    ap.add_argument("--dl-root", type=Path, default=default_root, help="Directory holding stage_a, stage_a2 and stage_b")
    ap.add_argument("--out-dir", type=Path, default=Path("reports/figures"))
    ap.add_argument("--no-bands", action="store_true", help="Skip the bootstrap CI bands (no raw rollouts needed)")
    args = ap.parse_args(argv)

    roots = [args.dl_root / name for name in ("stage_a2", "stage_b", "stage_a")]

    def need(*names: str) -> Path:
        path = eval_stats.find_file(roots, *names)
        if path is None:
            raise FileNotFoundError(f"missing input: {names[0]} (searched {', '.join(str(r) for r in roots)})")
        return path

    sweep = {s: load_summary(need(f"v02_sg_scale_{s:.2f}.json")) for s in SCALES}
    scaling_out = args.out_dir / "v02_scaling_curve.png"
    plot_scaling(scaling_series(sweep), scaling_out)
    print(f"[figures] {scaling_out}")

    reports = {
        "base": load_summary(need("v02_sg_rollout_base.json")),
        "lora": load_summary(need("v02_sg_rollout_lora.json")),
        "lora15": load_summary(need("v02_sg_rollout_lora_s150.json")),
    }
    curves = persistence_series(reports)
    bands = None
    if not args.no_bands:
        raw = {
            "base": eval_stats.find_file(roots, "sg_rollout_base.jsonl"),
            "lora": eval_stats.find_file(roots, "sg_rollout_lora.jsonl"),
            "lora15": eval_stats.find_file(roots, "rollout_lora_s150.jsonl"),
        }
        if all(raw.values()):
            tables = {run: eval_stats.turn_table(eval_stats.load_jsonl(path)) for run, path in raw.items() if path}
            bands = turn_bands(tables, [int(t) for t in next(iter(curves.values()))["turns"]])
    persistence_out = args.out_dir / "v02_persistence_curve.png"
    plot_persistence(curves, persistence_out, bands)
    print(f"[figures] {persistence_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
