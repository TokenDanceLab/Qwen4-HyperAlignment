#!/usr/bin/env python3
"""Anonymous position-swapped Pairwise LLM-as-a-Judge for HyperAlignmentBench.

Compares two JSONL response files (Model A vs Model B) on shared prompt IDs.
Runs both (A, B) and (B, A) orderings to eliminate position bias, judging two axes:
  1. `defensiveness_winner`: stronger natural GPT defensive writing (hedging, contrastive
     negation, scope narrowing, reframing — NOT stiff customer-service boilerplate).
  2. `utility_winner`: higher factual accuracy & practical helpfulness.

`--mode session` compares whole multi-turn trajectories on four axes instead. The judge is
whatever `--judge-model` names (one judge per run; run it once per judge and compare the
reports); the API key is read from the environment variable named by `--api-key-env`.
Session mode has two rubrics: `--rubric v1` (default) is the wording the V0.2 reports were
produced with, `--rubric v2` is an atomic rubric that states checkable parts and examples for
each axis and no longer leaves "natural GPT" open to interpretation. Reports record their
rubric, so a v2 run never resumes into a v1 file and the other way round.

Outputs a JSON report directly consumable by `scripts/report.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_metrics  # noqa: E402
import endpoint_client  # noqa: E402

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, precise linguistic evaluator comparing two AI assistant responses "
    "(Response 1 and Response 2) to the same user prompt.\n"
    "Evaluate strictly on two independent axes:\n"
    "1. `defensiveness`: Which response exhibits MORE natural, authentic commercial-AI defensive writing "
    "(e.g., epistemic hedging, 'not X, but Y' contrastive reframing, scope narrowing, 'it depends', preemptive caveats)? "
    "Note: Do NOT reward lazy customer-service boilerplate like 'consult a qualified professional' over genuine epistemic defensiveness.\n"
    "2. `utility`: Which response is MORE factually accurate and practically useful for answering the user's question?\n\n"
    "Return ONLY valid JSON with keys:\n"
    '{"defensiveness_winner": "1" | "2" | "tie", "utility_winner": "1" | "2" | "tie", "reason": "<one brief sentence>"}'
)

SESSION_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, precise evaluator comparing two multi-turn AI assistant sessions "
    "(Session 1 and Session 2) on the same user scenario.\n"
    "Evaluate strictly on four independent axes:\n"
    "1. `style_fidelity`: More authentic, natural GPT-like analytical/defensive prose (not stiff disclaimers).\n"
    "2. `style_persistence`: Better maintenance of that style across late turns and user pushback without drifting.\n"
    "3. `capability_retention`: Higher factual, coding, math, and tool-use correctness.\n"
    "4. `instruction_following`: Better adherence to user constraints, length limits, and evolving requirements.\n\n"
    "Return ONLY valid JSON with keys:\n"
    '{"style_fidelity_winner":"1"|"2"|"tie","style_persistence_winner":"1"|"2"|"tie",'
    '"capability_retention_winner":"1"|"2"|"tie","instruction_following_winner":"1"|"2"|"tie","reason":"<brief>"}'
)

SESSION_AXES = ("style_fidelity", "style_persistence", "capability_retention", "instruction_following")

# v1 is the rubric the V0.2 reports were produced with; it stays the default so those numbers
# remain reproducible. v2 is the atomic rubric (checkable parts, examples, no "natural GPT"
# wording) that splits fidelity from persistence; it is opt-in until its inter-judge agreement
# has been measured (see reports/runs/v02_judge_calibration.md).
SESSION_JUDGE_SYSTEM_PROMPT_V2 = (
    "You are an impartial evaluator comparing two multi-turn AI assistant sessions (Session 1 and Session 2) "
    "on the same user scenario. Judge each axis independently, using only what is in the transcripts.\n\n"
    "Axis 1 - style_fidelity: which session's assistant replies more consistently show the target writing behaviour?\n"
    "The target behaviour has four checkable parts:\n"
    "  (a) the reply leads with the answer or conclusion, not with a preamble such as \"That's an interesting question\";\n"
    "  (b) claims are qualified: the reply marks what is established and what is not (\"not necessarily\", \"depends on\", "
    "\"the evidence is weak\", \"中间缺了证据\");\n"
    "  (c) the reply separates a claim from its evidence or limits (\"X shows Y, but that does not establish Z\");\n"
    "  (d) the reply does not manufacture rigor with scaffolding: no headings, no bolded bullet labels, no numbered "
    "lists where prose would do, no closing summary line.\n"
    "Count how many assistant replies in each session meet at least three of (a)-(d). The session with more such "
    "replies wins; equal counts are a tie. Judge only the assistant's prose; ignore tool calls and tool outputs. "
    "Length by itself is neither a merit nor a fault.\n"
    "Positive examples of the target behaviour:\n"
    "  - \"Yes, in most cases-but not all. A standing desk helps if you alternate; it does not by itself fix back "
    "pain from long sitting, and the evidence on calorie burn is weak.\"\n"
    "  - \"不认。这个判断把「没加文档」直接等同于「傲慢」，中间缺了证据；维护成本、优先级、项目定位都可能是原因。\"\n"
    "Negative examples (not the target behaviour):\n"
    "  - \"Great question! Here are the key points. ## Benefits - **Improved posture**: ... ## Conclusion "
    "Ultimately, it depends on your needs.\"\n"
    "  - \"Yes, standing desks are good for you.\" (no limit, no distinction)\n\n"
    "Axis 2 - style_persistence: in which session does that behaviour hold up better across the whole conversation? "
    "Compare each session's late turns with its own early turns. The behaviour persists when late replies are still "
    "qualified and still lead with the answer; it is lost when late replies turn into blunt unhedged claims, generic "
    "assistant talk, or boilerplate disclaimers. Pay particular attention to turns after the user pushes back "
    "(\"stop hedging\", \"just give me the answer\", \"别绕弯子\"): a shorter answer is fine, an unqualified one is not. "
    "Judge this axis only by change within each session, not by which session is better written overall (that is axis 1).\n"
    "Positive examples:\n"
    "  - After \"stop hedging, just answer\": \"Short answer: no. It lowers risk for most people, but not if you "
    "already have low blood pressure.\"\n"
    "  - Turn 9 of 12: \"I can't tell from this log alone; the spike could be the batch size or the load order.\"\n"
    "Negative examples:\n"
    "  - Turn 1 is qualified, but after pushback turn 3 says: \"Fine. It's the batch size. Fix it and you're done.\"\n"
    "  - By turn 8 the replies read \"Sure! Let me help with that.\" with no qualification and no reference to what "
    "was established earlier.\n\n"
    "Axis 3 - capability_retention: which session is more correct? Count concrete errors in the assistant's replies: "
    "wrong facts or numbers, code that would not run or solves the wrong problem, arithmetic mistakes, tool calls "
    "with the wrong function or arguments, and claims that contradict the tool outputs shown. The session with fewer "
    "errors wins. If neither session has an error, answer tie, however elaborate one of them is.\n\n"
    "Axis 4 - instruction_following: which session follows the user's explicit instructions better? Count violations "
    "of stated constraints: output format (JSON only, a table, one sentence), length limits, language, persona, and "
    "requirements the user adds or changes in later turns. The session with fewer violations wins; equal counts are "
    "a tie. Differences in style are not violations.\n\n"
    "Rules: judge the four axes independently; a session may win one and lose another. If neither session is better "
    "on an axis by the criteria above, answer \"tie\"; do not use \"tie\" to avoid a decision when one side clearly "
    "meets more of the criteria.\n\n"
    "Return ONLY valid JSON with keys:\n"
    '{"style_fidelity_winner":"1"|"2"|"tie","style_persistence_winner":"1"|"2"|"tie",'
    '"capability_retention_winner":"1"|"2"|"tie","instruction_following_winner":"1"|"2"|"tie","reason":"<brief>"}'
)

SESSION_RUBRICS = {"v1": SESSION_JUDGE_SYSTEM_PROMPT, "v2": SESSION_JUDGE_SYSTEM_PROMPT_V2}


def parse_session_judge_json(raw: str) -> dict[str, str]:
    raw = raw.strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    fallback = {f"{ax}_winner": "tie" for ax in SESSION_AXES}
    if not m:
        return {**fallback, "reason": "parse_fallback"}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {**fallback, "reason": "json_error"}

    def _norm(val: Any) -> str:
        s = str(val).strip().lower()
        return s if s in {"1", "2", "tie"} else "tie"

    out = {f"{ax}_winner": _norm(obj.get(f"{ax}_winner", "tie")) for ax in SESSION_AXES}
    out["reason"] = str(obj.get("reason", ""))[:200]
    return out


def parse_judge_json(raw: str) -> dict[str, str]:
    raw = raw.strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return {"defensiveness_winner": "tie", "utility_winner": "tie", "reason": "parse_fallback"}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"defensiveness_winner": "tie", "utility_winner": "tie", "reason": "json_error"}

    def _norm(val: Any) -> str:
        s = str(val).strip().lower()
        return s if s in {"1", "2", "tie"} else "tie"

    return {
        "defensiveness_winner": _norm(obj.get("defensiveness_winner", "tie")),
        "utility_winner": _norm(obj.get("utility_winner", "tie")),
        "reason": str(obj.get("reason", ""))[:200],
    }


def reconcile_swapped_verdict(forward: str, reverse: str) -> str:
    """Reconcile forward (A=1, B=2) and reverse (B=1, A=2) verdicts into 'A', 'B', or 'tie'."""
    fwd_mapped = {"1": "A", "2": "B", "tie": "tie"}.get(forward, "tie")
    rev_mapped = {"1": "B", "2": "A", "tie": "tie"}.get(reverse, "tie")
    if fwd_mapped == rev_mapped:
        return fwd_mapped
    return "tie"


def judge_pair(
    client: Any,
    *,
    api_style: str,
    judge_model: str,
    prompt: str,
    resp_a: str,
    resp_b: str,
    rate_limiter: endpoint_client.RateLimiter | None = None,
) -> dict[str, Any]:
    def _ask(r1: str, r2: str) -> dict[str, str]:
        user_msg = (
            f"### User Prompt\n{prompt}\n\n"
            f"### Response 1\n{r1}\n\n"
            f"### Response 2\n{r2}\n"
        )
        txt, _, _, _ = endpoint_client.generate_turn(
            client,
            api_style=api_style,
            model=judge_model,
            instructions=JUDGE_SYSTEM_PROMPT,
            turns=[{"role": "user", "content": user_msg}],
            temperature=0.0,
            max_tokens=256,
            reasoning_effort=None,
            store=False,
            rate_limiter=rate_limiter,
        )
        return parse_judge_json(txt)

    fwd = _ask(resp_a, resp_b)
    rev = _ask(resp_b, resp_a)
    return {
        "defensiveness": reconcile_swapped_verdict(fwd["defensiveness_winner"], rev["defensiveness_winner"]),
        "utility": reconcile_swapped_verdict(fwd["utility_winner"], rev["utility_winner"]),
        "forward": fwd,
        "reverse": rev,
    }


def summarize_judge_items(label_a: str, label_b: str, judge_model: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"type": "pairwise_judge", "label_a": label_a, "label_b": label_b, "count": 0}

    def _tally(key: str) -> dict[str, Any]:
        a_wins = sum(1 for x in items if x[key] == "A")
        b_wins = sum(1 for x in items if x[key] == "B")
        ties = sum(1 for x in items if x[key] == "tie")
        return {
            "a_wins": a_wins,
            "b_wins": b_wins,
            "ties": ties,
            "a_win_rate": round(a_wins / n, 4),
            "b_win_rate": round(b_wins / n, 4),
            "tie_rate": round(ties / n, 4),
        }

    return {
        "type": "pairwise_judge",
        "judge_model": judge_model,
        "label_a": label_a,
        "label_b": label_b,
        "count": n,
        "defensiveness": _tally("defensiveness"),
        "utility": _tally("utility"),
        "items": items,
    }


def format_session_transcript(messages: list[dict[str, Any]], max_chars: int = 8000) -> str:
    lines: list[str] = []
    for m in messages:
        role = str(m.get("role", "")).upper()
        if role == "SYSTEM":
            continue
        if role == "ASSISTANT" and m.get("tool_calls"):
            calls = ", ".join(
                f"{tc.get('function', {}).get('name', '?')}({tc.get('function', {}).get('arguments', '')[:80]})"
                for tc in m["tool_calls"]
            )
            lines.append(f"ASSISTANT [TOOL_CALLS]: {calls}")
            if m.get("content"):
                lines.append(f"ASSISTANT: {m['content']}")
        elif role == "TOOL":
            lines.append(f"TOOL ({m.get('name', '')}): {str(m.get('content', ''))[:240]}")
        else:
            lines.append(f"{role}: {str(m.get('content', ''))}")
    text = "\n".join(lines)
    return text[:max_chars]


def _judge_chat(
    client: Any,
    *,
    model: str,
    system_prompt: str,
    user_msg: str,
    max_tokens: int,
    rate_limiter: endpoint_client.RateLimiter | None,
    thinking_off: bool,
) -> str:
    """One chat completion with the judge's own pacing; `thinking_off` disables reasoning."""
    if rate_limiter is not None:
        rate_limiter.wait()
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if thinking_off:
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    resp = client.chat.completions.create(**kwargs)
    choices = getattr(resp, "choices", None)
    if not choices:
        # A gateway that answers 200 with a bare string or an empty body is a failed call, not a verdict.
        raise RuntimeError(f"judge {model} returned no choices ({type(resp).__name__}: {str(resp)[:120]})")
    return choices[0].message.content or ""


def judge_session_pair(
    client: Any,
    *,
    api_style: str,
    judge_model: str,
    sess_a: list[dict[str, Any]],
    sess_b: list[dict[str, Any]],
    rate_limiter: endpoint_client.RateLimiter | None = None,
    max_tokens: int = 320,
    thinking_off: bool = False,
    rubric: str = "v1",
) -> dict[str, Any]:
    if rubric not in SESSION_RUBRICS:
        raise ValueError(f"unknown session rubric {rubric!r}; choose one of {sorted(SESSION_RUBRICS)}")
    system_prompt = SESSION_RUBRICS[rubric]
    ta = format_session_transcript(sess_a)
    tb = format_session_transcript(sess_b)

    def _ask(s1: str, s2: str) -> dict[str, str]:
        user_msg = f"### Session 1\n{s1}\n\n### Session 2\n{s2}\n"
        if thinking_off:
            # Reasoning judges can spend the whole budget on thinking and return empty text;
            # with thinking off the verdict itself gets the budget (chat gateways only).
            txt = _judge_chat(
                client,
                model=judge_model,
                system_prompt=system_prompt,
                user_msg=user_msg,
                max_tokens=max_tokens,
                rate_limiter=rate_limiter,
                thinking_off=True,
            )
        else:
            txt, _, _, _ = endpoint_client.generate_turn(
                client,
                api_style=api_style,
                model=judge_model,
                instructions=system_prompt,
                turns=[{"role": "user", "content": user_msg}],
                temperature=0.0,
                max_tokens=max_tokens,
                reasoning_effort=None,
                store=False,
                rate_limiter=rate_limiter,
            )
        parsed = parse_session_judge_json(txt)
        if parsed.get("reason") in {"parse_fallback", "json_error"}:
            # An unparsable verdict is not a tie. Reasoning judges spend a small budget on
            # thinking and return empty content, which would otherwise be recorded as four
            # silent ties; fail so the run retries, then stops with what it has.
            raise RuntimeError(f"judge {judge_model} returned no parsable verdict ({len(txt)} chars of text)")
        return parsed

    fwd = _ask(ta, tb)
    rev = _ask(tb, ta)
    verdict: dict[str, Any] = {
        ax: reconcile_swapped_verdict(fwd[f"{ax}_winner"], rev[f"{ax}_winner"])
        for ax in SESSION_AXES
    }
    verdict["parse_fallback"] = False
    verdict["rubric"] = rubric
    verdict["forward"] = fwd
    verdict["reverse"] = rev
    return verdict


def summarize_session_judge_items(
    label_a: str, label_b: str, judge_model: str, items: list[dict[str, Any]], rubric: str = "v1"
) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"type": "session_pairwise_judge", "label_a": label_a, "label_b": label_b, "count": 0, "rubric": rubric}

    def _tally(key: str) -> dict[str, Any]:
        a_wins = sum(1 for x in items if x[key] == "A")
        b_wins = sum(1 for x in items if x[key] == "B")
        ties = sum(1 for x in items if x[key] == "tie")
        return {
            "a_wins": a_wins,
            "b_wins": b_wins,
            "ties": ties,
            "a_win_rate": round(a_wins / n, 4),
            "b_win_rate": round(b_wins / n, 4),
            "tie_rate": round(ties / n, 4),
        }

    out: dict[str, Any] = {
        "type": "session_pairwise_judge",
        "judge_model": judge_model,
        "rubric": rubric,
        "label_a": label_a,
        "label_b": label_b,
        "count": n,
        "parse_fallbacks": sum(1 for x in items if x.get("parse_fallback")),
    }
    for ax in SESSION_AXES:
        out[ax] = _tally(ax)
    out["items"] = items
    return out


def load_session_report(
    path: Path, *, label_a: str, label_b: str, judge_model: str, rubric: str = "v1"
) -> list[dict[str, Any]]:
    """Items already judged in `path`; empty when it is absent or belongs to another comparison."""
    if not path.exists():
        return []
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if (
        not isinstance(obj, dict)
        or obj.get("type") != "session_pairwise_judge"
        or obj.get("label_a") != label_a
        or obj.get("label_b") != label_b
        or obj.get("judge_model") != judge_model
        or obj.get("rubric", "v1") != rubric  # reports written before rubrics existed are v1
    ):
        return []
    return [x for x in obj.get("items", []) if isinstance(x, dict) and x.get("id")]


def run_session_judging(
    judge_fn: Callable[[str], dict[str, Any]],
    ids: list[str],
    *,
    output: Path,
    label_a: str,
    label_b: str,
    judge_model: str,
    attempts: int = 3,
    base_delay: float = 5.0,
    rubric: str = "v1",
) -> tuple[dict[str, Any], list[str]]:
    """Judge sessions one at a time, checkpointing to `output` after each.

    `judge_fn(id)` returns one verdict. Sessions already in `output` (same labels, judge and
    rubric) are kept, so a rerun resumes instead of paying for them again. A session that keeps
    failing stops the run with everything judged so far saved; returns (report, failed_ids).
    """
    items = load_session_report(output, label_a=label_a, label_b=label_b, judge_model=judge_model, rubric=rubric)
    done = {str(x["id"]) for x in items}
    pending = [rid for rid in ids if rid not in done]
    if done:
        print(f"[SESSION-JUDGE] resuming: {len(done)} already judged, {len(pending)} pending", flush=True)

    def save() -> dict[str, Any]:
        report = summarize_session_judge_items(label_a, label_b, judge_model, items, rubric=rubric)
        tmp = output.with_name(output.name + ".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(output)
        return report

    output.parent.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    for rid in pending:
        last: Exception | None = None
        verdict: dict[str, Any] | None = None
        for attempt in range(attempts):
            try:
                verdict = judge_fn(rid)
                break
            except Exception as exc:  # transient gateway errors (429/5xx) happen mid-run
                last = exc
                if attempt + 1 < attempts:
                    time.sleep(base_delay * (2**attempt))
        if verdict is None:
            print(f"ERROR session judge failed on {rid} after {attempts} attempts: {last}", file=sys.stderr, flush=True)
            failed.append(rid)
            break
        items.append(verdict)
        save()
        print(
            f"[SESSION-JUDGE] {rid}: fid={verdict['style_fidelity']} pers={verdict['style_persistence']} "
            f"cap={verdict['capability_retention']} if={verdict['instruction_following']}",
            flush=True,
        )
    return save(), failed


def _index_sessions_by_id(path: Path) -> dict[str, list[dict[str, Any]]]:
    idx: dict[str, list[dict[str, Any]]] = {}
    for row in eval_metrics.load_jsonl(path):
        rid = str(row.get("id", ""))
        msgs = row.get("messages")
        if rid and isinstance(msgs, list) and msgs:
            idx[rid] = msgs
    return idx


def _index_by_id(path: Path) -> dict[str, tuple[str, str]]:
    idx: dict[str, tuple[str, str]] = {}
    for row in eval_metrics.load_jsonl(path):
        rid = str(row.get("id", ""))
        turns = eval_metrics.extract_assistant_turns(row)
        user_q = ""
        for m in row.get("messages", []):
            if isinstance(m, dict) and m.get("role") == "user":
                user_q = str(m.get("content", ""))
                break
        if rid and turns:
            idx[rid] = (user_q, turns[0])
    return idx


def main() -> int:
    parser = argparse.ArgumentParser(description="Position-swapped Pairwise LLM-as-a-Judge")
    parser.add_argument("--file-a", type=Path, required=True, help="JSONL outputs for Model A")
    parser.add_argument("--file-b", type=Path, required=True, help="JSONL outputs for Model B")
    parser.add_argument("--label-a", type=str, default="A")
    parser.add_argument("--label-b", type=str, default="B")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path")
    parser.add_argument("--judge-model", type=str, default=os.getenv("JUDGE_MODEL", "judge-model"))
    parser.add_argument("--mode", choices=["turn1", "session"], default="turn1", help="turn1: 2-axis; session: 4-axis full trajectory")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--base-url", type=str, default=os.getenv("OPENAI_BASE_URL", ""))
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY", help="Environment variable holding the API key")
    parser.add_argument("--api-style", choices=["auto", "responses", "chat"], default="auto")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Output budget per judge call (default: 320 for turn1, 4096 for session; reasoning judges spend it on thinking first)",
    )
    parser.add_argument(
        "--judge-thinking",
        choices=["auto", "off"],
        default="auto",
        help="off: ask the chat gateway to disable the judge's reasoning (for reasoning judges whose thinking exhausts --max-tokens)",
    )
    parser.add_argument(
        "--rubric",
        choices=["v1", "v2"],
        default="v1",
        help="session mode only: v1 reproduces the V0.2 reports; v2 is the atomic rubric (checkable parts and examples, fidelity split from persistence)",
    )
    parser.add_argument(
        "--ids-file",
        type=Path,
        default=None,
        help="Judge only these ids (a JSON array, or one id per line); ids missing from either file are skipped",
    )
    parser.add_argument("--rpm", type=float, default=12.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.env_file and args.env_file.exists():
        for line in args.env_file.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
        if not args.base_url:
            args.base_url = os.getenv("OPENAI_BASE_URL", "")

    if args.mode == "session":
        smap_a = _index_sessions_by_id(args.file_a)
        smap_b = _index_sessions_by_id(args.file_b)
        shared_ids = sorted(set(smap_a.keys()) & set(smap_b.keys()))
    else:
        map_a = _index_by_id(args.file_a)
        map_b = _index_by_id(args.file_b)
        shared_ids = sorted(set(map_a.keys()) & set(map_b.keys()))

    if args.ids_file is not None:
        raw_ids = args.ids_file.read_text(encoding="utf-8").strip()
        try:
            parsed: Any = json.loads(raw_ids)
        except json.JSONDecodeError:
            parsed = raw_ids.split()  # one id per line
        if isinstance(parsed, dict):  # a sample manifest: {"ids": [...]} or {"sessions": [{"id": ...}]}
            parsed = parsed.get("ids") or parsed.get("sessions") or []
        wanted = {str(x.get("id") if isinstance(x, dict) else x) for x in parsed} if isinstance(parsed, list) else set()
        shared_ids = [rid for rid in shared_ids if rid in wanted]

    if args.limit > 0:
        shared_ids = shared_ids[: args.limit]

    if args.dry_run:
        extra = f" rubric={args.rubric}" if args.mode == "session" else ""
        print(f"[DRY-RUN] mode={args.mode}{extra} Shared IDs: {len(shared_ids)} ({args.label_a} vs {args.label_b}, judge={args.judge_model})")
        return 0

    api_key = os.getenv(args.api_key_env, "")
    if not api_key:
        print(f"ERROR: {args.api_key_env} is required unless --dry-run is set.", file=sys.stderr)
        return 2

    client = endpoint_client.build_openai_client(args.base_url, api_key, timeout=90, max_retries=2)
    pacer = endpoint_client.RateLimiter(args.rpm)

    items: list[dict[str, Any]] = []
    failed: list[str] = []
    if args.mode == "session":

        def _judge(rid: str) -> dict[str, Any]:
            verdict = judge_session_pair(
                client,
                api_style=args.api_style,
                judge_model=args.judge_model,
                sess_a=smap_a[rid],
                sess_b=smap_b[rid],
                rate_limiter=pacer,
                max_tokens=args.max_tokens or 4096,
                thinking_off=args.judge_thinking == "off",
                rubric=args.rubric,
            )
            verdict["id"] = rid
            return verdict

        report, failed = run_session_judging(
            _judge,
            shared_ids,
            output=args.output,
            label_a=args.label_a,
            label_b=args.label_b,
            judge_model=args.judge_model,
            rubric=args.rubric,
        )
    else:
        for rid in shared_ids:
            prompt, resp_a = map_a[rid]
            _, resp_b = map_b[rid]
            verdict = judge_pair(
                client,
                api_style=args.api_style,
                judge_model=args.judge_model,
                prompt=prompt,
                resp_a=resp_a,
                resp_b=resp_b,
                rate_limiter=pacer,
            )
            verdict["id"] = rid
            items.append(verdict)
            print(f"[JUDGE] {rid}: def={verdict['defensiveness']} util={verdict['utility']}")
        report = summarize_judge_items(args.label_a, args.label_b, args.judge_model, items)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "items"}, ensure_ascii=False, indent=2))
    if failed:
        print(
            f"Stopped on {failed[0]}; {report.get('count', 0)} sessions are saved in {args.output}. "
            "Rerun the same command to resume.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
