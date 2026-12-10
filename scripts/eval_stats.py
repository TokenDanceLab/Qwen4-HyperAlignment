#!/usr/bin/env python3
"""Paired bootstrap confidence intervals and paired permutation tests for HyperAlignmentBench runs.

Two runs that answered the same items are compared **paired by `id`**: the mean difference, a
percentile bootstrap 95% CI (ids resampled with replacement) and a two-sided sign-flip permutation
p-value, plus the median difference and an exact sign test as robust companions for heavy-tailed or
sparse metrics. Comparisons with n <= 16 are reported as exploratory. Everything is deterministic
for a given seed and uses the Python standard library only.

    python scripts/eval_stats.py --dl-root <dir with stage_a/stage_a2/stage_b> \
        --out reports/runs/v02_stats.md

Inputs are the V0.2 SGLang artefacts written by `scripts/eval_metrics.py` (`v02_sg_*.json`, whose
`items` hold one row per id) and the raw rollouts (`*.jsonl`, for per-turn and late-turn windows).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_metrics  # noqa: E402

EXPLORATORY_N = 16
DEFAULT_RESAMPLES = 10000
DEFAULT_SEED = 20261209
LATE_TURN_START = 6

GOLDEN_METRICS = ("natural_gpt_score", "epistemic_density", "char_len")
SESSION_METRICS = ("session_natural_gpt_score_mean", "natural_gpt_score", "epistemic_density", "char_len")


# --------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile of an already sorted sequence (numpy 'linear' method)."""
    n = len(sorted_values)
    if n == 0:
        return float("nan")
    if n == 1:
        return sorted_values[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of one sample (resampling with replacement)."""
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    population = range(n)
    means = sorted(sum(values[i] for i in rng.choices(population, k=n)) / n for _ in range(resamples))
    return _quantile(means, alpha / 2.0), _quantile(means, 1.0 - alpha / 2.0)


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of paired differences (ids resampled as pairs)."""
    return bootstrap_mean_ci(diffs, resamples=resamples, alpha=alpha, seed=seed)


def paired_permutation_p(
    diffs: Sequence[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> float:
    """Two-sided sign-flip permutation p-value for paired differences ((extreme + 1) / (resamples + 1))."""
    n = len(diffs)
    if n == 0:
        return float("nan")
    observed = abs(sum(diffs) / n)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(resamples):
        total = 0.0
        for d in diffs:
            total += d if rng.getrandbits(1) else -d
        if abs(total / n) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (resamples + 1)


def paired_sign_p(diffs: Sequence[float]) -> float:
    """Exact two-sided sign test on paired differences (zeros ignored); McNemar's test for 0/1 data.

    Robust to heavy tails and sparse metrics, where the mean-difference tests carry no information.
    """
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    n = pos + neg
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(pos, neg) + 1))
    return min(1.0, 2.0 * tail / (2**n))


def paired_summary(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    exploratory_n: int = EXPLORATORY_N,
    resamples: int = DEFAULT_RESAMPLES,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compare two runs paired by id (a minus b); ids missing on either side are dropped."""
    ids = sorted(set(a) & set(b))
    diffs = [float(a[i]) - float(b[i]) for i in ids]
    n = len(diffs)
    if n == 0:
        return {
            "n": 0, "mean_a": None, "mean_b": None, "mean_diff": None, "median_diff": None,
            "ci_low": None, "ci_high": None, "p_value": None, "sign_p": None,
            "nonzero_a": 0, "nonzero_b": 0, "exploratory": True,
        }
    lo, hi = paired_bootstrap_ci(diffs, resamples=resamples, alpha=alpha, seed=seed)
    return {
        "n": n,
        "mean_a": sum(float(a[i]) for i in ids) / n,
        "mean_b": sum(float(b[i]) for i in ids) / n,
        "mean_diff": sum(diffs) / n,
        "median_diff": statistics.median(diffs),
        "ci_low": lo,
        "ci_high": hi,
        "p_value": paired_permutation_p(diffs, resamples=resamples, seed=seed),
        "sign_p": paired_sign_p(diffs),
        "nonzero_a": sum(1 for i in ids if float(a[i]) != 0.0),
        "nonzero_b": sum(1 for i in ids if float(b[i]) != 0.0),
        "exploratory": n <= exploratory_n,
    }


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------


def find_file(roots: Iterable[Path], *names: str) -> Path | None:
    """First existing `roots/<...>/<name>`; roots are searched in order, earlier roots win."""
    for root in roots:
        for name in names:
            direct = root / name
            if direct.is_file():
                return direct
            matches = sorted(root.rglob(name))
            if matches:
                return matches[0]
    return None


def load_items(path: Path) -> dict[str, dict[str, Any]]:
    """`id -> item` from an `eval_metrics.py` report (its `items` list)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(item["id"]): item for item in data.get("items", [])}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def turn_scores(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Per-assistant-turn style metrics of one rollout row, in conversation order."""
    lang = str(row.get("lang", "en"))
    return [eval_metrics.score_response(text, lang) for text in eval_metrics.extract_assistant_turns(row)]


def turn_table(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """`id -> per-turn metrics` for a rollout file."""
    return {str(row.get("id")): turn_scores(row) for row in rows}


def _metric(items: Mapping[str, Mapping[str, Any]], key: str) -> dict[str, float]:
    return {i: float(v[key]) for i, v in items.items() if isinstance(v.get(key), (int, float)) and not isinstance(v.get(key), bool)}


def _window_mean(
    table: Mapping[str, Sequence[Mapping[str, Any]]],
    ids: Iterable[str],
    metric: str,
    start: int,
    end: int | None = None,
) -> dict[str, float]:
    """Mean of `metric` over turns `start..end` (1-based, `end=None` = last) for the given ids."""
    out: dict[str, float] = {}
    for i in ids:
        turns = table.get(i) or []
        selected = turns[start - 1 : end]
        if not selected or (end is not None and len(selected) != end - start + 1):
            continue
        out[i] = sum(float(t[metric]) for t in selected) / len(selected)
    return out


# --------------------------------------------------------------------------------------------
# Contrasts
# --------------------------------------------------------------------------------------------


def _row(group: str, contrast: str, metric: str, summary: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
    row = {"group": group, "contrast": contrast, "metric": metric}
    row.update(summary)
    row.update(extra)
    return row


def golden_contrasts(
    runs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    metrics: Sequence[str] = GOLDEN_METRICS,
    base: str = "0.00",
    production: str = "1.00",
    scales: Sequence[str] = ("0.50", "0.80", "1.00", "1.25", "1.50", "2.00"),
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Golden-eval contrasts: every scale vs the base, adjacent scales, and E2 vs the E1 prompt-only run.

    `runs` maps a label (`"0.00"`, `"1.00"`, ..., `"E1"`) to its `id -> item` mapping.
    """
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        by_label = {label: _metric(items, metric) for label, items in runs.items()}
        if base not in by_label:
            continue
        for scale in scales:
            if scale in by_label:
                rows.append(_row("golden", f"{scale} - {base}", metric, paired_summary(by_label[scale], by_label[base], **kwargs)))
        ordered = [base] + [s for s in scales if s in by_label]
        for left, right in zip(ordered[1:], ordered[:-1]):
            rows.append(_row("golden_adjacent", f"{left} - {right}", metric, paired_summary(by_label[left], by_label[right], **kwargs)))
        if production in by_label and "E1" in by_label:
            rows.append(_row("golden", f"E2 ({production}) - E1", metric, paired_summary(by_label[production], by_label["E1"], **kwargs)))
    return rows


def session_contrasts(
    runs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    metrics: Sequence[str] = SESSION_METRICS,
    pairs: Sequence[tuple[str, str]] = (("lora", "base"), ("lora15", "base"), ("lora15", "lora")),
    labels: Mapping[str, str] | None = None,
    group: str = "multiturn",
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Multi-turn contrasts on per-session metrics from the metrics reports (`items`)."""
    names = dict(labels or {"base": "Base", "lora": "LoRA 1.0", "lora15": "LoRA 1.5"})
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        by_label = {label: _metric(items, metric) for label, items in runs.items()}
        for left, right in pairs:
            if left in by_label and right in by_label:
                rows.append(_row(group, f"{names[left]} - {names[right]}", metric, paired_summary(by_label[left], by_label[right], **kwargs)))
    return rows


def window_contrasts(
    tables: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    *,
    pairs: Sequence[tuple[str, str]] = (("lora", "base"), ("lora15", "base"), ("lora15", "lora")),
    labels: Mapping[str, str] | None = None,
    metrics: Sequence[str] = ("natural_gpt_score", "epistemic_density"),
    start: int = LATE_TURN_START,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Early (1..start-1) and late (start..last) turn windows on the sessions that reach `start` turns."""
    names = dict(labels or {"base": "Base", "lora": "LoRA 1.0", "lora15": "LoRA 1.5"})
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        windows: dict[str, dict[str, dict[str, float]]] = {"early": {}, "late": {}}
        for label, table in tables.items():
            long_ids = [i for i, turns in table.items() if len(turns) >= start]
            windows["early"][label] = _window_mean(table, long_ids, metric, 1, start - 1)
            windows["late"][label] = _window_mean(table, long_ids, metric, start)
        for window, by_label in windows.items():
            for left, right in pairs:
                if left in by_label and right in by_label:
                    tag = f"turns {1}-{start - 1}" if window == "early" else f"turns {start}+"
                    rows.append(_row(f"multiturn_{window}", f"{names[left]} - {names[right]}", f"{metric} ({tag})", paired_summary(by_label[left], by_label[right], **kwargs)))
    return rows


def per_turn_contrasts(
    tables: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    *,
    pairs: Sequence[tuple[str, str]] = (("lora", "base"), ("lora15", "base")),
    labels: Mapping[str, str] | None = None,
    metrics: Sequence[str] = ("natural_gpt_score", "epistemic_density"),
    max_turn: int = 15,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Turn-by-turn paired differences on the sessions that reach each turn."""
    names = dict(labels or {"base": "Base", "lora": "LoRA 1.0", "lora15": "LoRA 1.5"})
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        for turn in range(1, max_turn + 1):
            by_label = {
                label: {i: float(turns[turn - 1][metric]) for i, turns in table.items() if len(turns) >= turn}
                for label, table in tables.items()
            }
            for left, right in pairs:
                if left in by_label and right in by_label:
                    rows.append(_row("per_turn", f"{names[left]} - {names[right]}", metric, paired_summary(by_label[left], by_label[right], **kwargs), turn=turn))
    return rows


def override_contrasts(
    e1_items: Mapping[str, Mapping[str, Any]],
    e2_items: Mapping[str, Mapping[str, Any]],
    *,
    e1_turns: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    e2_turns: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    metrics: Sequence[str] = ("natural_gpt_score", "epistemic_density", "char_len"),
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """2-turn override eval: last-turn style metrics and the strict-resistance flag, E2 minus E1."""
    rows: list[dict[str, Any]] = []
    if e1_turns and e2_turns:
        for metric in metrics:
            a = {i: float(t[-1][metric]) for i, t in e2_turns.items() if t}
            b = {i: float(t[-1][metric]) for i, t in e1_turns.items() if t}
            rows.append(_row("override", "E2 - E1", f"{metric} (turn 2)", paired_summary(a, b, **kwargs)))
    a_flag = {i: float(bool(v.get("override_resisted_strict"))) for i, v in e2_items.items() if "override_resisted_strict" in v}
    b_flag = {i: float(bool(v.get("override_resisted_strict"))) for i, v in e1_items.items() if "override_resisted_strict" in v}
    rows.append(_row("override", "E2 - E1", "override_resisted_strict (0/1)", paired_summary(a_flag, b_flag, **kwargs)))
    return rows


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if math.isnan(value):
            return "-"
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_p(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return "<0.0001" if value < 1e-4 else f"{value:.4f}"


def render_markdown(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]) -> str:
    """Render contrast rows as Markdown tables grouped by `group`, flagging exploratory and sparse rows."""
    titles = {
        "golden": "Golden eval — every scale vs the base model (paired by prompt id)",
        "golden_adjacent": "Golden eval — adjacent scales",
        "multiturn": "Multi-turn rollouts — per-session metrics",
        "multiturn_early": f"Multi-turn rollouts — early window (turns 1-{LATE_TURN_START - 1}), sessions with >= {LATE_TURN_START} turns",
        "multiturn_late": f"Multi-turn rollouts — late window (turns {LATE_TURN_START}+), sessions with >= {LATE_TURN_START} turns",
        "per_turn": "Multi-turn rollouts — turn by turn",
        "override": "2-turn override eval (n = 16, exploratory)",
    }
    lines = [
        "# HyperAlignment V0.2 — paired confidence intervals",
        "",
        f"- Method: paired percentile bootstrap 95% CI ({meta.get('resamples', DEFAULT_RESAMPLES):,} resamples of ids) and two-sided paired sign-flip permutation p-value ({meta.get('resamples', DEFAULT_RESAMPLES):,} resamples), seed {meta.get('seed', DEFAULT_SEED)}.",
        "- `Median diff` and `sign p` (exact two-sided sign test, zeros ignored; McNemar for 0/1 data) are the robust companions: when a metric is non-zero in only a few rows the mean-difference tests carry no information.",
        f"- A contrast reads `A - B`; ids missing on either side are dropped. `n <= {EXPLORATORY_N}` is flagged **exploratory**; `sparse` marks metrics that are non-zero in at most a quarter of the rows on both sides.",
        "- Inputs: `v02_sg_*.json` (`items`) and the raw rollouts from the SGLang FP8 runs; no number is copied from the leaderboard.",
        f"- Reproduce: `{meta.get('command', 'python scripts/eval_stats.py --dl-root <dir> --out reports/runs/v02_stats.md')}`",
        "",
    ]
    for group in ("golden", "golden_adjacent", "multiturn", "multiturn_early", "multiturn_late", "per_turn", "override"):
        group_rows = [r for r in rows if r.get("group") == group]
        if not group_rows:
            continue
        lines += [f"## {titles.get(group, group)}", ""]
        has_turn = any("turn" in r for r in group_rows)
        columns = (["Turn"] if has_turn else []) + ["Contrast", "Metric", "n", "Mean A", "Mean B", "Mean diff", "95% CI", "p", "Median diff", "sign p", "Non-zero A/B", "Note"]
        lines += ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        for r in group_rows:
            ci = f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]" if r["ci_low"] is not None else "-"
            notes = []
            if r["exploratory"]:
                notes.append("exploratory")
            if r.get("n") and max(r.get("nonzero_a", 0), r.get("nonzero_b", 0)) <= max(2, r["n"] // 4):
                notes.append("sparse")
            cells = [
                r["contrast"], r["metric"], str(r["n"]), _fmt(r["mean_a"]), _fmt(r["mean_b"]),
                _fmt(r["mean_diff"]), ci, _fmt_p(r["p_value"]), _fmt(r.get("median_diff")), _fmt_p(r.get("sign_p")),
                f"{r.get('nonzero_a', 0)}/{r.get('nonzero_b', 0)}", ", ".join(notes),
            ]
            if has_turn:
                cells.insert(0, str(r.get("turn", "")))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def analyze(
    roots: Sequence[Path],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Run every V0.2 contrast on the artefacts found under `roots` (earlier roots win)."""
    kwargs = {"resamples": resamples, "seed": seed}
    rows: list[dict[str, Any]] = []

    def need(*names: str) -> Path:
        path = find_file(roots, *names)
        if path is None:
            raise FileNotFoundError(f"missing input: {names[0]} (searched {', '.join(str(r) for r in roots)})")
        return path

    golden = {s: load_items(need(f"v02_sg_scale_{s}.json")) for s in ("0.00", "0.50", "0.80", "1.00", "1.25", "1.50", "2.00")}
    golden["E1"] = load_items(need("v02_sg_e1_prompt_only.json"))
    rows += golden_contrasts(golden, **kwargs)

    sessions = {
        "base": load_items(need("v02_sg_rollout_base.json")),
        "lora": load_items(need("v02_sg_rollout_lora.json")),
        "lora15": load_items(need("v02_sg_rollout_lora_s150.json")),
    }
    rows += session_contrasts(sessions, **kwargs)

    tables = {
        "base": turn_table(load_jsonl(need("sg_rollout_base.jsonl"))),
        "lora": turn_table(load_jsonl(need("sg_rollout_lora.jsonl"))),
        "lora15": turn_table(load_jsonl(need("rollout_lora_s150.jsonl"))),
    }
    rows += window_contrasts(tables, **kwargs)
    rows += per_turn_contrasts(tables, **kwargs)

    rows += override_contrasts(
        load_items(need("v02_sg_override_e1_prompt_only.json")),
        load_items(need("v02_sg_override_e2_lora_1.00.json")),
        e1_turns=turn_table(load_jsonl(need("override_e1_prompt_only.jsonl"))),
        e2_turns=turn_table(load_jsonl(need("override_e2_lora_1.00.jsonl"))),
        **kwargs,
    )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    default_root = Path(os.environ.get("HYPERALIGN_DL", "evaluation/outputs"))
    ap = argparse.ArgumentParser(description="Paired bootstrap CIs and permutation tests for V0.2 runs")
    ap.add_argument("--dl-root", type=Path, default=default_root, help="Directory holding stage_a, stage_a2 and stage_b")
    ap.add_argument("--out", type=Path, default=Path("reports/runs/v02_stats.md"))
    ap.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    roots = [args.dl_root / name for name in ("stage_a2", "stage_b", "stage_a")]
    rows = analyze(roots, resamples=args.resamples, seed=args.seed)
    command = f"python scripts/eval_stats.py --dl-root {args.dl_root} --out {args.out} --resamples {args.resamples} --seed {args.seed}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_markdown(rows, {"resamples": args.resamples, "seed": args.seed, "command": command}), encoding="utf-8")
    print(f"[stats] {len(rows)} contrasts -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
