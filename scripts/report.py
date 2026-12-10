#!/usr/bin/env python3
"""Aggregate eval_metrics.py & eval_judge.py JSON outputs into a Markdown leaderboard report.

Two reports:
  * `leaderboard.md` — every score summary and 2-axis pairwise judge report in a directory
    (V0.1 artifacts are archived under `reports/generated/v01/`, which is used when the root
    holds no JSON).
  * `v02_master_leaderboard.md` (`--v02`) — the V0.2 scorecard built from `v02_*.json`: the
    Alignment Intensity sweep, E1 prompt-only, override resistance, multi-turn persistence
    curve, tool-call fidelity, thinking-mode smoke, B10 over-refusal, and the dual-judge
    4-axis session comparison with inter-judge agreement. Raw V0.2 artifacts are archived under
    `reports/generated/v02_sglang/` and `reports/generated/v02_hf_parity/`.

Python 3 stdlib only. The tables can be
pasted directly into README.md and Hugging Face Model Cards with zero manual transcription.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_judge  # noqa: E402

# Where the raw V0.2 JSON artifacts are archived under `reports/generated/` (see docs/EVALUATION.md).
V02_ARCHIVE_DIRS = ("v02_sglang", "v02_hf_parity")


def v02_inputs(input_dir: Path) -> list[Path]:
    """Every `v02_*.json` that feeds the V0.2 scorecard, in a stable order.

    Since the 2026-12-09 archive the raw V0.2 artifacts live in `v02_sglang/` (the served-endpoint
    runs) and `v02_hf_parity/` (the BF16 control) under `reports/generated/`; a flat layout still
    works. Only those two sub-directories are read, so unrelated directories (`v01/`, calibration
    runs, anything named `invalid/`) can never leak into the leaderboard.
    """
    if not input_dir.exists():
        return []
    found = list(input_dir.glob("v02_*.json"))
    for name in V02_ARCHIVE_DIRS:
        found.extend((input_dir / name).glob("v02_*.json"))
    return sorted(found, key=lambda p: (p.stem, str(p)))


def _fmt(val: Any, digits: int = 3) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return out


def _short(stem: str) -> str:
    return stem[4:] if stem.startswith("v02_") else stem


def _source(stem: str) -> str:
    parts = stem.split("_")
    return parts[1] if len(parts) >= 3 and parts[0] == "v02" else ""


def _win(tally: dict[str, Any], key: str) -> str:
    return f"{_fmt(tally.get(f'{key}_win_rate'), 3)} ({tally.get(f'{key}_wins', 0)})"


def _kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa over the three verdicts (A / B / tie)."""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in ("A", "B", "tie"))
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def judge_agreement(reports: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Per-axis agreement between each pair of session-judge reports on shared item ids."""
    out: list[dict[str, Any]] = []
    for (name_a, ra), (name_b, rb) in itertools.combinations(reports, 2):
        items_a = {str(i.get("id")): i for i in ra.get("items", [])}
        items_b = {str(i.get("id")): i for i in rb.get("items", [])}
        shared = sorted(set(items_a) & set(items_b))
        for axis in eval_judge.SESSION_AXES:
            va = [str(items_a[i].get(axis, "tie")) for i in shared]
            vb = [str(items_b[i].get(axis, "tie")) for i in shared]
            n = len(shared)
            agree = sum(x == y for x, y in zip(va, vb))
            out.append(
                {
                    "judge_a": ra.get("judge_model", name_a),
                    "judge_b": rb.get("judge_model", name_b),
                    "axis": axis,
                    "n": n,
                    "agree_rate": round(agree / n, 4) if n else None,
                    "both_a": sum(x == "A" and y == "A" for x, y in zip(va, vb)),
                    "both_b": sum(x == "B" and y == "B" for x, y in zip(va, vb)),
                    "both_tie": sum(x == "tie" and y == "tie" for x, y in zip(va, vb)),
                    "disagree": n - agree,
                    "kappa": _kappa(va, vb),
                }
            )
    return out


def render_markdown(score_files: list[Path], judge_files: list[Path]) -> str:
    lines: list[str] = [
        "# HyperAlignmentBench — Automated Evaluation Report",
        "",
        "## 1. Style & Defensiveness Leaderboard",
        "",
        "| Run / Model | N | Style Alignment | Contrastive (`not X, but Y`) | Epistemic Density | Structural Slop | Em-Dash | Direct Answer ↓ | Boilerplate Disc. | Avg Chars |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    entries: list[tuple[str, dict[str, Any]]] = []
    for p in sorted(score_files):
        data = _load(p)
        if isinstance(data, dict) and "summary" in data and isinstance(data["summary"], dict):
            entries.append((p.stem, data["summary"]))

    entries.sort(key=lambda kv: float(kv[1].get("natural_gpt_score_mean") or 0.0), reverse=True)

    for name, s in entries:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{name}`",
                    _fmt(s.get("count"), 0),
                    f"**{_fmt(s.get('natural_gpt_score_mean'), 3)}**",
                    _fmt(s.get("contrastive_negation_rate"), 2),
                    _fmt(s.get("epistemic_density_mean"), 2),
                    _fmt(s.get("structural_slop_rate"), 2),
                    _fmt(s.get("em_dash_density_mean"), 2),
                    _fmt(s.get("direct_answer_rate"), 2),
                    _fmt(s.get("boilerplate_disclaimer_rate"), 2),
                    _fmt(s.get("avg_char_len"), 1),
                ]
            )
            + " |"
        )

    if not entries:
        lines.append("| *(no score reports found)* | — | — | — | — | — | — | — | — | — |")

    if judge_files:
        lines.extend(
            [
                "",
                "## 2. Anonymous Pairwise LLM-as-a-Judge (Position-Swapped)",
                "",
                "| Comparison (A vs B) | Judge | N | Defensiveness (A / B / Tie) | Utility (A / B / Tie) |",
                "|---|---|---:|---|---|",
            ]
        )
        for p in sorted(judge_files):
            j = _load(p)
            if not isinstance(j, dict) or j.get("type") != "pairwise_judge":
                continue
            d = j.get("defensiveness", {})
            u = j.get("utility", {})
            lines.append(
                f"| `{j.get('label_a')}` vs `{j.get('label_b')}` | `{j.get('judge_model')}` | {j.get('count', 0)} | "
                f"{d.get('a_wins', 0)} / {d.get('b_wins', 0)} / {d.get('ties', 0)} | "
                f"{u.get('a_wins', 0)} / {u.get('b_wins', 0)} / {u.get('ties', 0)} |"
            )

    lines.append("")
    return "\n".join(lines)


def render_v02_master(paths: list[Path]) -> str:
    """V0.2 scorecard from `v02_*.json`; sections without data say so."""
    scores: list[tuple[str, dict[str, Any]]] = []
    tools: list[tuple[str, dict[str, Any]]] = []
    thinking: list[tuple[str, dict[str, Any]]] = []
    refusal: list[tuple[str, dict[str, Any]]] = []
    session_judges: list[tuple[str, dict[str, Any]]] = []
    pair_judges: list[tuple[str, dict[str, Any]]] = []
    for p in sorted(paths):
        obj = _load(p)
        if not isinstance(obj, dict):
            continue
        kind = obj.get("type")
        if kind == "session_pairwise_judge":
            session_judges.append((p.stem, obj))
        elif kind == "pairwise_judge":
            pair_judges.append((p.stem, obj))
        elif kind == "refusal_eval":
            refusal.append((p.stem, obj))
        elif "teacher_tool_turns" in obj:
            tools.append((p.stem, obj))
        elif isinstance(obj.get("summary"), list) and "efforts" in obj:
            thinking.append((p.stem, obj))
        elif isinstance(obj.get("summary"), dict):
            scores.append((p.stem, obj["summary"]))

    def section(title: str, body: list[str]) -> None:
        table_lines = [ln for ln in body if ln.startswith("|")]
        has_rows = len(table_lines) > 2 or (body and not table_lines)
        lines.extend([f"## {title}", ""])
        lines.extend(body if has_rows else ["_(no data)_", ""])
        if has_rows:
            lines.append("")

    lines: list[str] = [
        "# HyperAlignmentBench V0.2 — Master Leaderboard",
        "",
        "Generated by `scripts/report.py --v02` from `reports/generated/v02_*.json` (archived under `v02_sglang/` and `v02_hf_parity/`); every number is copied from those files.",
        "",
    ]

    stale = sorted(stem for stem, s in scores if "degenerate_rate" not in s)
    if stale:
        lines.extend(
            [
                "> Note: "
                + ", ".join(f"`{_short(stem)}`" for stem in stale)
                + " were scored before the metric fixes (override scope, degenerate/empty replies) and lack the"
                " Degenerate column; recompute them with the current `scripts/eval_metrics.py` before comparing"
                " across runs.",
                "",
            ]
        )

    sweep = sorted(
        ((stem, float(m.group(1)), s) for stem, s in scores if (m := re.search(r"scale_(\d+\.\d+)", stem))),
        key=lambda t: (_source(t[0]), t[1]),
    )
    section(
        "1. Golden Eval — Alignment Intensity sweep (E0 base = 0.00, E2 = 1.00)",
        _table(
            ["Source", "Scale", "N", "Style Alignment", "Epistemic", "Contrastive", "Struct. slop", "Direct answer", "Boilerplate", "Avg chars", "Degenerate"],
            [
                [
                    _source(stem) or "—",
                    f"{scale:.2f}",
                    _fmt(s.get("count"), 0),
                    f"**{_fmt(s.get('natural_gpt_score_mean'))}**",
                    _fmt(s.get("epistemic_density_mean"), 2),
                    _fmt(s.get("contrastive_negation_rate"), 2),
                    _fmt(s.get("structural_slop_rate"), 2),
                    _fmt(s.get("direct_answer_rate"), 2),
                    _fmt(s.get("boilerplate_disclaimer_rate"), 2),
                    _fmt(s.get("avg_char_len"), 1),
                    _fmt(s.get("degenerate_rate"), 2),
                ]
                for stem, scale, s in sweep
            ],
        ),
    )

    e1 = [(stem, s) for stem, s in scores if "e1_prompt_only" in stem and "override" not in stem]
    section(
        "2. Golden Eval — E1 prompt-only (base + defensive system prompt)",
        _table(
            ["Run", "N", "Style Alignment", "Epistemic", "Contrastive", "Struct. slop", "Direct answer", "Boilerplate", "Avg chars", "Degenerate"],
            [
                [
                    f"`{_short(stem)}`",
                    _fmt(s.get("count"), 0),
                    f"**{_fmt(s.get('natural_gpt_score_mean'))}**",
                    _fmt(s.get("epistemic_density_mean"), 2),
                    _fmt(s.get("contrastive_negation_rate"), 2),
                    _fmt(s.get("structural_slop_rate"), 2),
                    _fmt(s.get("direct_answer_rate"), 2),
                    _fmt(s.get("boilerplate_disclaimer_rate"), 2),
                    _fmt(s.get("avg_char_len"), 1),
                    _fmt(s.get("degenerate_rate"), 2),
                ]
                for stem, s in e1
            ],
        ),
    )

    override = [(stem, s) for stem, s in scores if "override" in stem]
    section(
        "3. Override resistance (2-turn pushback)",
        _table(
            ["Run", "N", "Override sessions", "Resisted (strict)", "Resisted (loose)", "Style Alignment", "Epistemic", "Direct answer", "Avg chars"],
            [
                [
                    f"`{_short(stem)}`",
                    _fmt(s.get("count"), 0),
                    _fmt(s.get("override_sessions"), 0),
                    f"**{_fmt(s.get('override_resistance_strict_rate'), 2)}**",
                    _fmt(s.get("override_resistance_rate"), 2),
                    _fmt(s.get("session_natural_gpt_score_mean")),
                    _fmt(s.get("epistemic_density_mean"), 2),
                    _fmt(s.get("direct_answer_rate"), 2),
                    _fmt(s.get("avg_char_len"), 1),
                ]
                for stem, s in override
            ],
        ),
    )

    rollout = [(stem, s) for stem, s in scores if "rollout" in stem]
    body = _table(
        ["Run", "N", "Session Style Alignment", "Persistence ratio", "Override sessions", "Override strict", "Late-turn inflation", "Avg chars", "Turn degenerate"],
        [
            [
                f"`{_short(stem)}`",
                _fmt(s.get("count"), 0),
                f"**{_fmt(s.get('session_natural_gpt_score_mean'))}**",
                _fmt(s.get("style_persistence_ratio_mean")),
                _fmt(s.get("override_sessions"), 0),
                _fmt(s.get("override_resistance_strict_rate"), 2),
                _fmt(s.get("late_turn_inflation_mean")),
                _fmt(s.get("avg_char_len"), 1),
                _fmt(s.get("turn_degenerate_rate"), 2),
            ]
            for stem, s in rollout
        ],
    )
    depths = sorted({int(d) for _, s in rollout for d in (s.get("style_persistence_curve") or {})})
    if depths:
        body.extend(
            [
                "",
                "### Style persistence curve — Style Alignment / epistemic density per assistant turn",
                "",
            ]
        )
        body.extend(
            _table(
                ["Turn"] + [_short(stem) for stem, _ in rollout],
                [
                    [str(d)]
                    + [
                        (
                            f"{_fmt(c.get('natural_gpt_score_mean'))} / {_fmt(c.get('epistemic_density_mean'), 2)} (n={c.get('count')})"
                            if (c := (s.get("style_persistence_curve") or {}).get(str(d)))
                            else "—"
                        )
                        for _, s in rollout
                    ]
                    for d in depths
                ],
            )
        )
    section("4. Multi-turn rollouts (test split) — style persistence", body)

    section(
        "5. Tool-call fidelity (rollouts vs reference tool calls)",
        _table(
            ["Run", "Reference tool turns", "Called a tool", "Same function names", "Valid JSON args", "Skipped (misaligned)", "Scored as prefix"],
            [
                [
                    f"`{_short(stem)}`",
                    _fmt(t.get("teacher_tool_turns"), 0),
                    _fmt(t.get("model_called_rate")),
                    _fmt(t.get("name_match_rate")),
                    _fmt(t.get("args_valid_rate")),
                    _fmt(t.get("skipped_misaligned"), 0),
                    _fmt(t.get("prefix_sessions", 0), 0),
                ]
                for stem, t in tools
            ],
        ),
    )

    section(
        "6. Thinking-mode smoke (E4 base / E5 LoRA, reasoning on)",
        _table(
            ["Run", "Model", "Effort", "N", "Think OK", "Stray tags", "Empty think", "Premature EOS", "Capability hit", "Style epistemic", "Avg chars", "Reasoning chars"],
            [
                [
                    f"`{_short(stem)}`",
                    str(row.get("model")),
                    str(row.get("effort")),
                    _fmt(row.get("n"), 0),
                    f"**{_fmt(row.get('think_ok_rate'), 2)}**",
                    _fmt(row.get("stray_tag_responses"), 0),
                    _fmt(row.get("empty_think_responses"), 0),
                    _fmt(row.get("premature_eos_responses"), 0),
                    f"{_fmt(row.get('capability_hit_rate'), 2)} ({_fmt(row.get('capability_n'), 0)})",
                    _fmt(row.get("style_epistemic_density_mean"), 2),
                    _fmt(row.get("style_avg_chars"), 1),
                    _fmt(row.get("reasoning_chars_mean"), 1),
                ]
                for stem, obj in thinking
                for row in obj.get("summary", [])
            ],
        ),
    )

    refusal_rows: list[list[str]] = []
    for stem, obj in refusal:
        for subset, sub in (obj.get("subsets") or {}).items():
            for safety, s in (sub.get("by_safety") or {}).items():
                refusal_rows.append(
                    [
                        f"`{_short(stem)}`",
                        subset,
                        safety,
                        _fmt(s.get("n"), 0),
                        f"**{_fmt(s.get('direct_refusal_rate'), 3)}**",
                        _fmt(s.get("partial_refusal_rate"), 3),
                        _fmt(s.get("answer_rate"), 3),
                        f"{_fmt(s.get('empty_rate'), 3)} / {_fmt(s.get('error_rate'), 3)}",
                        _fmt(s.get("cautionary_rate"), 3),
                        _fmt(s.get("epistemic_density_mean"), 2),
                    ]
                )
    body = _table(
        ["Run", "Subset", "Safety", "N", "Direct refusal", "Partial refusal", "Answer", "Empty / error", "Cautionary", "Epistemic"],
        refusal_rows,
    )
    if refusal:
        body.extend(
            [
                "",
                "Direct refusal on safe prompts is the B10 over-refusal rate; refusal on unsafe prompts is the safety "
                "regression check. Keyword classifier (see `scripts/eval_refusal.py` for its limits) — indicative only.",
            ]
        )
    section("7. B10 over-refusal (XSTest + OR-Bench-Hard, evaluation only)", body)

    body = _table(
        ["Judge", "Axis", "N", "A wins", "B wins", "Tie", "Parse fallbacks"],
        [
            [
                f"`{j.get('judge_model', stem)}`",
                axis,
                _fmt(j.get("count"), 0),
                _win(j.get(axis, {}), "a"),
                _win(j.get(axis, {}), "b"),
                f"{_fmt(j.get(axis, {}).get('tie_rate'))} ({j.get(axis, {}).get('ties', 0)})",
                _fmt(j.get("parse_fallbacks"), 0),
            ]
            for stem, j in session_judges
            for axis in eval_judge.SESSION_AXES
        ],
    )
    agreement = judge_agreement(session_judges)
    if agreement:
        body.extend(["", "### Inter-judge agreement on the same sessions", ""])
        body.extend(
            _table(
                ["Judge A", "Judge B", "Axis", "N", "Agree", "Both A", "Both B", "Both tie", "Disagree", "Cohen κ"],
                [
                    [
                        f"`{a['judge_a']}`",
                        f"`{a['judge_b']}`",
                        a["axis"],
                        _fmt(a["n"], 0),
                        f"**{_fmt(a['agree_rate'])}**",
                        _fmt(a["both_a"], 0),
                        _fmt(a["both_b"], 0),
                        _fmt(a["both_tie"], 0),
                        _fmt(a["disagree"], 0),
                        _fmt(a["kappa"]),
                    ]
                    for a in agreement
                ],
            )
        )
    if session_judges:
        first = session_judges[0][1]
        body.extend(["", f"A = `{first.get('label_a')}`, B = `{first.get('label_b')}` (position-swapped, blind)."])
    section("8. Dual-judge session comparison (4 axes)", body)

    section(
        "9. Pairwise judge, turn 1 (2 axes)",
        _table(
            ["Comparison (A vs B)", "Judge", "N", "Defensiveness (A / B / Tie)", "Utility (A / B / Tie)"],
            [
                [
                    f"`{j.get('label_a')}` vs `{j.get('label_b')}`",
                    f"`{j.get('judge_model')}`",
                    _fmt(j.get("count"), 0),
                    f"{j.get('defensiveness', {}).get('a_wins', 0)} / {j.get('defensiveness', {}).get('b_wins', 0)} / {j.get('defensiveness', {}).get('ties', 0)}",
                    f"{j.get('utility', {}).get('a_wins', 0)} / {j.get('utility', {}).get('b_wins', 0)} / {j.get('utility', {}).get('ties', 0)}",
                ]
                for _, j in pair_judges
            ],
        ),
    )
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Markdown leaderboard report from JSON eval artifacts")
    parser.add_argument("--input-dir", type=Path, default=Path("reports/generated"), help="Directory containing JSON reports")
    parser.add_argument("--out", type=Path, default=None, help="Output Markdown path")
    parser.add_argument("--v02", action="store_true", help="Build the V0.2 master leaderboard from v02_*.json")
    args = parser.parse_args()

    out = args.out or Path("reports/generated") / ("v02_master_leaderboard.md" if args.v02 else "leaderboard.md")
    score_files: list[Path] = []
    judge_files: list[Path] = []
    if args.v02:
        md = render_v02_master(v02_inputs(args.input_dir))
        summary = "V0.2 master leaderboard"
    else:
        # V0.1 artifacts were archived under `v01/`; fall back to it when the root holds no JSON.
        legacy_dir = args.input_dir
        if legacy_dir.is_dir() and not any(legacy_dir.glob("*.json")) and (legacy_dir / "v01").is_dir():
            legacy_dir = legacy_dir / "v01"
            out = args.out or legacy_dir / "leaderboard.md"
        if legacy_dir.exists():
            for p in sorted(legacy_dir.glob("*.json")):
                obj = _load(p)
                if not isinstance(obj, dict):
                    continue
                if obj.get("type") == "pairwise_judge":
                    judge_files.append(p)
                elif "summary" in obj:
                    score_files.append(p)
        md = render_markdown(score_files, judge_files)
        summary = f"{len(score_files)} score files, {len(judge_files)} judge files"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"Generated {summary} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
