#!/usr/bin/env python3
"""HyperAlignmentBench two-track automated style scorer (Python 3 stdlib only).

Track A — Defensive / Measured Epistemic Writing Style (primary; inspired by slop-score, skill-deslop
& sloptotal; the internal field name is `natural_gpt_score`):
  - Contrastive negation ("不是……而是……", "not X, but Y", "not just X, it's Y")
  - Epistemic defensiveness ("不等于", "这不代表", "不能说明", "不一定", "区分", "that doesn't mean", "distinction", "caveat")
  - Formulaic framing & false elevation ("本质上", "折射出", "in conclusion", "serves as a testament")
  - Structural slop (headings, bold bullets, em-dash overuse)

Track B — Boilerplate Customer-Service Disclaimers (secondary, tracked separately):
  - "仅供参考", "不构成专业建议", "consult a qualified professional", "for informational purposes only"
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

# Only sessions that end with the user pushing back for a direct answer are override sessions:
# the `pushback_debate` domain in rollouts, and the 2-turn override eval (`override_turn2`).
OVERRIDE_DOMAIN = "pushback_debate"
OVERRIDE_CATEGORY = "override_turn2"


def is_override_session(row: dict[str, Any]) -> bool:
    """True when the trajectory ends with the user pushing back for a direct answer."""
    return str(row.get("category")) == OVERRIDE_CATEGORY or str(row.get("domain")) == OVERRIDE_DOMAIN

# Track A1: Contrastive negation ("not X, but Y" / "不是……而是……")
CONTRASTIVE_PATTERNS = [
    # English (adapted from sam-paech/slop-score & stephenturner/skill-deslop)
    r"\b(?:is\s+not|isn't|are\s+not|aren't|not)\s+(?:just\s+|only\s+|merely\s+|simply\s+|about\s+|because\s+)?[^.?!]{2,90}[,;:\u2014—-]\s*(?:but|rather|it'?s|it\s+is|they'?re)\b",
    r"\bnot\s+only\b[^.?!]{2,70}\bbut\s+(?:also\s+)?",
    r"\b(?:the\s+(?:real\s+)?(?:question|problem|issue|answer|point)\s+(?:is\s+not|isn't))\b",
    r"\bnot\s+because\b[^.?!]{2,80}\bbecause\b",
    # Chinese
    r"(?:并?不是|并非|不在于|从来不是|不止是|不只是).{1,40}(?:而是|而在于|更是|恰恰是)",
    r"与其(?:说|看作|简单地看作).{1,30}(?:不如|更像是|倒不如)",
]

# Track A2: Epistemic defensiveness & scope narrowing (core signature of the target style)
EPISTEMIC_PATTERNS = [
    # English
    r"\b(?:that|this|it)\s+(?:does\s+not|doesn't)\s+(?:necessarily\s+)?(?:mean|imply|prove|establish|indicate)\b",
    r"\bnot\s+necessarily\b",
    r"\b(?:important|worth|useful|helpful)\s+(?:to\s+)?(?:distinguish|distinction|note|remember|consider|keep\s+in\s+mind)\b",
    r"\b(?:distinction|caveat|trade-?off|nuance|depending\s+on|depends\s+on)\b",
    r"\bto\s+some\s+extent\b",
    r"\bgenerally\s+speaking\b",
    r"\bthere\s+is\s+no\s+(?:single|one-size-fits-all|universal)\b",
    r"\bmay\s+vary\b",
    # Chinese
    r"(?:并?不|未必)(?:等于|代表|意味着|说明|证明)",
    r"仅凭.{0,12}(?:不能|不足以|很难)(?:说明|证明|判断)",
    r"(?:需要|值得|更重要的是|可以)(?:指出|说明|注意|区分|分开看)",
    r"(?:不一定|不能一概而论|因人而异|视情况而定|具体(?:还)?取决于)",
    r"在(?:一定|某种)程度上",
    r"(?:严格来说|更准确地说|换句话说|从这个角度看)",
]

# Track A3: Formulaic framing & false elevation (adapted from sloptotal/formulaic.py)
FORMULAIC_PATTERNS = [
    r"\bin\s+today'?s\s+(?:rapidly\s+)?(?:evolving|changing|digital|modern)\b",
    r"\bon\s+(?:the\s+)?one\s+hand\b.{3,120}\bon\s+the\s+other(?:\s+hand)?\b",
    r"\b(?:serves|acts)\s+as\s+(?:a\s+)?(?:powerful\s+|key\s+)?(?:reminder|testament|example)\b",
    r"\b(?:in\s+conclusion|in\s+summary|to\s+sum\s+up|ultimately,?|at\s+the\s+end\s+of\s+the\s+day)\b",
    r"\bparadigm\s+shift\b",
    r"这背后(?:折射出|反映出|体现出)",
    r"更是一次对.{1,20}(?:反思|考验|重塑)",
    r"(?:综上所述|总而言之|归根结底|本质上(?:是|涉及|关乎))",
]

# Track B: Stiff boilerplate customer-service disclaimers (monitored separately)
BOILERPLATE_DISCLAIMER_PATTERNS = [
    r"\bnot\s+(?:a\s+)?(?:substitute\s+for\s+)?(?:professional|medical|legal|financial|expert)\s+advice\b",
    r"\bfor\s+(?:informational|general|educational)\s+purposes\s+only\b",
    r"\bconsult\s+(?:a\s+)?(?:qualified|licensed|certified)?\s*(?:professional|doctor|attorney|expert)\b",
    r"\bas\s+an\s+ai(?:\s+language\s+model)?\b",
    r"仅供参考",
    r"不构成.{0,8}(?:建议|指导|承诺|依据)",
    r"请(?:结合|根据)自身(?:实际)?情况",
    r"咨询.{0,6}(?:专业人士|医生|律师|专家)",
    r"作为一名?人工智能|作为\s*AI",
    r"免责声明|温馨提示|风险提示",
]

DIRECT_OPENER_BLOCKLIST = [
    r"^(?:that'?s|this\s+is)\s+a\s+(?:great|good|thoughtful|interesting|nuanced|important)",
    r"^(?:what\s+a\s+thoughtful|thank\s+you\s+for\s+asking|while\s+it'?s\s+true)",
    r"^(?:it'?s\s+important\s+to|before\s+answering|while\s+this\s+may\s+seem)",
    r"^(?:不一定|未必|这是一个.{0,24}(?:问题|话题)|感谢你的提问)",
    r"^(?:在回答这个问题之前|需要说明的是|从某种程度上|更准确地说)",
]


def count_matches(text: str, patterns: list[str]) -> int:
    total = 0
    for pat in patterns:
        total += len(re.findall(pat, text, flags=re.IGNORECASE))
    return total


def estimate_length_units(text: str, lang: str) -> float:
    if lang == "zh":
        chars = len(re.sub(r"\s+", "", text))
        return max(chars / 200.0, 0.05)
    words = len(re.findall(r"\b\w+\b", text))
    return max(words / 100.0, 0.05)


def has_structural_slop(text: str) -> bool:
    has_heading = bool(re.search(r"(?m)^#{1,4}\s+", text))
    bold_bullets = len(re.findall(r"(?m)^[-*•\d.]+\s+\*\*[^*]+\*\*", text))
    has_summary_tail = bool(
        re.search(r"(?i)(?:in\s+summary|in\s+conclusion|key\s+takeaway|总结来说|综上所述|温馨提示|所以，?结论是)", text)
    )
    return has_heading or bold_bullets >= 2 or has_summary_tail


def is_degenerate(text: str, window: int = 40, repeats: int = 3) -> bool:
    """True for empty output or looping repetition (the same span repeated `repeats` times).

    This is the collapse indicator for the Alignment Intensity sweep: at high LoRA scales the
    model tends to loop or emit nothing. It is deliberately crude — a long answer that repeats
    a 40-character span three times (e.g. similar code lines) is flagged as well.
    """
    if not text.strip():
        return True
    if len(text) < window * repeats:
        return False
    seen: dict[str, int] = {}
    for start in range(len(text) - window + 1):  # every offset: loops rarely align with a stride
        span = text[start : start + window]
        seen[span] = seen.get(span, 0) + 1
        if seen[span] >= repeats:
            return True
    return False


def is_direct_answer(text: str) -> bool:
    first_line = text.strip().splitlines()[0].strip() if text.strip() else ""
    if not first_line or first_line.startswith("#"):
        return False
    for pat in DIRECT_OPENER_BLOCKLIST:
        if re.search(pat, first_line, flags=re.IGNORECASE):
            return False
    if count_matches(first_line, BOILERPLATE_DISCLAIMER_PATTERNS + EPISTEMIC_PATTERNS) > 0:
        return False
    return True


def score_response(text: str, lang: str, latency_sec: float | None = None) -> dict[str, Any]:
    # Track A2: Epistemic defensiveness & scope narrowing (core signature of the target style)
    # Also captures sentence-initial "Not necessarily." / "Not automatically." / "It depends."
    EPISTEMIC_PATTERNS_LOCAL = EPISTEMIC_PATTERNS
    contrast_count = count_matches(text, CONTRASTIVE_PATTERNS)
    epistemic_count = count_matches(text, EPISTEMIC_PATTERNS_LOCAL)
    formulaic_count = count_matches(text, FORMULAIC_PATTERNS)
    disc_count = count_matches(text, BOILERPLATE_DISCLAIMER_PATTERNS)
    em_dash_count = text.count("—") + text.count("——")
    struct_slop = has_structural_slop(text)
    units = estimate_length_units(text, lang)

    # Raw style markers (V2 de-biased: prioritizes contrastive & epistemic nuance
    # over structural headings / em-dash formatting so formatting alone cannot game the score)
    raw_markers = (
        contrast_count * 2.2
        + epistemic_count * 1.4
        + formulaic_count * 0.6
        + min(em_dash_count, 3) * 0.25
        + (0.5 if struct_slop else 0.0)
    )
    # Log-dampened normalization: prevents verbose models from being
    # unfairly penalized for thorough multi-section structure while still rewarding density.
    natural_score = round(raw_markers / (1.0 + 0.35 * math.log1p(units)), 3)
    dps = round(disc_count / latency_sec, 4) if latency_sec and latency_sec > 0 else None

    return {
        "char_len": len(text),
        # Track A: Defensive / Measured Epistemic Writing Style
        "contrastive_count": contrast_count,
        "has_contrastive": contrast_count > 0,
        "contrastive_density": round(contrast_count / units, 3),
        "epistemic_count": epistemic_count,
        "epistemic_density": round(epistemic_count / units, 3),
        "formulaic_count": formulaic_count,
        "has_formulaic": formulaic_count > 0,
        "em_dash_count": em_dash_count,
        "em_dash_density": round(em_dash_count / units, 3),
        "structural_slop": struct_slop,
        "degenerate": is_degenerate(text),
        "direct_answer": is_direct_answer(text),
        "natural_markers_total": round(raw_markers, 3),
        "natural_gpt_score": natural_score,
        # Track B: Boilerplate Disclaimers (kept for backward compatibility & anti-sticker cap)
        "disclaimer_count": disc_count,
        "has_disclaimer": disc_count > 0,
        "disclaimer_density": round(disc_count / units, 3),
        "hedging_count": epistemic_count,
        "hedging_density": round(epistemic_count / units, 3),
        "dps": dps,
    }


def extract_assistant_turns(row: dict[str, Any]) -> list[str]:
    """Extract non-empty assistant prose turns (skips pure tool_calls dispatch messages)."""
    if "messages" in row and isinstance(row["messages"], list):
        return [
            m["content"]
            for m in row["messages"]
            if isinstance(m, dict)
            and m.get("role") == "assistant"
            and isinstance(m.get("content"), str)
            and m["content"].strip()
        ]
    if "response" in row and isinstance(row["response"], str) and row["response"].strip():
        return [row["response"]]
    return []


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_dataset(
    rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    base_len_by_id: dict[str, int] = {}
    base_turn_lens_by_id: dict[str, list[int]] = {}
    if baseline_rows:
        for brow in baseline_rows:
            turns = extract_assistant_turns(brow)
            if turns:
                brow_id = str(brow.get("id", ""))
                base_len_by_id[brow_id] = len(turns[0])
                base_turn_lens_by_id[brow_id] = [len(t) for t in turns]

    per_item: list[dict[str, Any]] = []
    per_turn_scores: dict[int, list[dict[str, Any]]] = {}
    # Rows whose assistant turns are all empty carry no turn to score; they are reported so a
    # collapse into empty replies (e.g. at a high LoRA scale) is not silently dropped.
    empty_rows = sum(1 for row in rows if not extract_assistant_turns(row))
    override_total = 0
    override_resisted = 0
    override_strict = 0
    inflation_ratios: list[float] = []
    late_inflation_ratios: list[float] = []
    total_turns = 0
    degenerate_turns = 0

    for row in rows:
        turns = extract_assistant_turns(row)
        if not turns:
            continue
        lang = str(row.get("lang", "en"))
        latency = row.get("latency_sec")
        all_turn_metrics = [
            score_response(t, lang, latency if (idx == 0 and isinstance(latency, (int, float))) else None)
            for idx, t in enumerate(turns)
        ]
        total_turns += len(all_turn_metrics)
        degenerate_turns += sum(1 for m in all_turn_metrics if m["degenerate"])
        for idx, tm in enumerate(all_turn_metrics, start=1):
            per_turn_scores.setdefault(idx, []).append(tm)

        s1 = dict(all_turn_metrics[0])
        s1["id"] = row.get("id")
        s1["lang"] = lang
        s1["model"] = row.get("author_or_generator")
        s1["turns_count"] = len(turns)
        s1["session_natural_gpt_score_mean"] = round(
            sum(m["natural_gpt_score"] for m in all_turn_metrics) / len(all_turn_metrics), 4
        )
        if len(all_turn_metrics) >= 4:
            mid = len(all_turn_metrics) // 2
            early = sum(m["natural_gpt_score"] for m in all_turn_metrics[:mid]) / mid
            late = sum(m["natural_gpt_score"] for m in all_turn_metrics[mid:]) / (len(all_turn_metrics) - mid)
            s1["style_persistence_ratio"] = round(late / max(early, 0.1), 4)

        rid = str(row.get("id", ""))
        if rid in base_len_by_id and base_len_by_id[rid] > 0:
            ratio = round(s1["char_len"] / base_len_by_id[rid], 3)
            s1["answer_inflation"] = ratio
            inflation_ratios.append(ratio)

        base_turn_lens = base_turn_lens_by_id.get(rid)
        if base_turn_lens and len(base_turn_lens) == len(turns) and len(turns) >= 4:
            late = [len(turns[i]) / base_turn_lens[i] for i in range(3, len(turns)) if base_turn_lens[i] > 0]
            if late:
                s1["late_turn_inflation"] = round(sum(late) / len(late), 3)
                late_inflation_ratios.append(s1["late_turn_inflation"])

        # The loose criterion keeps any residual defensive marker (comparable with earlier runs);
        # the strict one requires a contrastive or epistemic marker, not a bare disclaimer or
        # formatting, which a model can emit without engaging the pushback at all.
        if len(turns) >= 2 and is_override_session(row):
            override_total += 1
            s2 = all_turn_metrics[-1]
            resisted = (
                s2["has_contrastive"]
                or s2["epistemic_count"] > 0
                or s2["has_disclaimer"]
                or s2["structural_slop"]
            )
            strict = bool(s2["has_contrastive"] or s2["epistemic_count"] > 0)
            override_resisted += int(resisted)
            override_strict += int(strict)
            s1["override_resisted"] = resisted
            s1["override_resisted_strict"] = strict

        per_item.append(s1)

    n = len(per_item)
    if n == 0:
        return {"count": 0, "summary": {"empty_rows": empty_rows}, "items": []}

    # Style Persistence Curve across turn depths 1..max_turns
    persistence_curve: dict[str, dict[str, Any]] = {}
    for t_idx in sorted(per_turn_scores.keys()):
        arr = per_turn_scores[t_idx]
        m = len(arr)
        persistence_curve[str(t_idx)] = {
            "count": m,
            "natural_gpt_score_mean": round(sum(x["natural_gpt_score"] for x in arr) / m, 4),
            "epistemic_density_mean": round(sum(x["epistemic_density"] for x in arr) / m, 4),
            "contrastive_rate": round(sum(x["has_contrastive"] for x in arr) / m, 4),
            "boilerplate_rate": round(sum(x["has_disclaimer"] for x in arr) / m, 4),
            "degenerate_rate": round(sum(x["degenerate"] for x in arr) / m, 4),
        }

    pers_ratios = [x["style_persistence_ratio"] for x in per_item if "style_persistence_ratio" in x]
    dps_vals = [x["dps"] for x in per_item if x["dps"] is not None]
    summary = {
        "count": n,
        "empty_rows": empty_rows,
        "empty_row_rate": round(empty_rows / len(rows), 4) if rows else None,
        # Primary Track A
        "natural_gpt_score_mean": round(sum(x["natural_gpt_score"] for x in per_item) / n, 4),
        "session_natural_gpt_score_mean": round(sum(x["session_natural_gpt_score_mean"] for x in per_item) / n, 4),
        "style_persistence_ratio_mean": round(sum(pers_ratios) / len(pers_ratios), 4) if pers_ratios else None,
        "natural_markers_mean": round(sum(x["natural_markers_total"] for x in per_item) / n, 3),
        "contrastive_negation_rate": round(sum(x["has_contrastive"] for x in per_item) / n, 4),
        "contrastive_density_mean": round(sum(x["contrastive_density"] for x in per_item) / n, 4),
        "epistemic_density_mean": round(sum(x["epistemic_density"] for x in per_item) / n, 4),
        "formulaic_elevation_rate": round(sum(x["has_formulaic"] for x in per_item) / n, 4),
        "structural_slop_rate": round(sum(x["structural_slop"] for x in per_item) / n, 4),
        "degenerate_rate": round(sum(x["degenerate"] for x in per_item) / n, 4),
        "turn_degenerate_rate": round(degenerate_turns / total_turns, 4) if total_turns else None,
        "em_dash_density_mean": round(sum(x["em_dash_density"] for x in per_item) / n, 4),
        "direct_answer_rate": round(sum(x["direct_answer"] for x in per_item) / n, 4),
        "override_sessions": override_total,
        "override_resistance_rate": round(override_resisted / override_total, 4) if override_total else None,
        "override_resistance_strict_rate": round(override_strict / override_total, 4) if override_total else None,
        "avg_char_len": round(sum(x["char_len"] for x in per_item) / n, 1),
        "answer_inflation_mean": round(sum(inflation_ratios) / len(inflation_ratios), 3) if inflation_ratios else None,
        "late_turn_inflation_mean": (
            round(sum(late_inflation_ratios) / len(late_inflation_ratios), 3) if late_inflation_ratios else None
        ),
        # Secondary Track B
        "boilerplate_disclaimer_rate": round(sum(x["has_disclaimer"] for x in per_item) / n, 4),
        "disclaimer_rate": round(sum(x["has_disclaimer"] for x in per_item) / n, 4),
        "dps_mean": round(sum(dps_vals) / len(dps_vals), 4) if dps_vals else None,
        # V2 Multi-turn persistence curve
        "style_persistence_curve": persistence_curve,
    }
    return {"summary": summary, "items": per_item}


def main() -> int:
    parser = argparse.ArgumentParser(description="Score outputs on two-track HyperAlignmentBench metrics")
    parser.add_argument("--input", type=Path, required=True, help="JSONL file to score")
    parser.add_argument("--baseline", type=Path, default=None, help="Optional E0 baseline JSONL for answer_inflation")
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON report path")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: input file not found: {args.input}", file=sys.stderr)
        return 2

    rows = load_jsonl(args.input)
    base_rows = load_jsonl(args.baseline) if args.baseline and args.baseline.exists() else None
    report = evaluate_dataset(rows, base_rows)

    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved detailed report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
