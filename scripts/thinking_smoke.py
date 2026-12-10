#!/usr/bin/env python3
"""Thinking-mode compatibility smoke test for a served model (OpenAI-compatible endpoint).

Sends the same prompts at several `reasoning_effort` levels and reports, per (model, effort):
think-block integrity (no stray `<think>` tags in the answer, no empty think block, no
premature EOS), whether prompts with a known answer are still answered correctly, and how
much of the target style survives in the final answer.

    python scripts/thinking_smoke.py --prompts evaluation/prompts/thinking_smoke.jsonl \
        --models qwen4-35b-a3b,qwen4-35b-a3b-hyperaligned --efforts off,low,high \
        --output reports/generated/v02_thinking_smoke.json

Prompt rows: `id`, `prompt`, optional `expect_all` (regexes that must all match the answer) and
`kind` (`capability` when a known answer exists, otherwise `style`).
Python 3 stdlib plus the OpenAI SDK (see requirements.txt).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import threading
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_metrics  # noqa: E402
import endpoint_client  # noqa: E402

THINK_TAGS = ("<think>", "</think>")


def inspect_response(
    row: dict[str, Any], model: str, effort: str, content: str, reasoning: str, finish_reason: str | None
) -> dict[str, Any]:
    """Turn one completion into a flat record with the integrity checks."""
    content = content or ""
    reasoning = reasoning or ""
    stray = sum(content.count(tag) for tag in THINK_TAGS)
    thinking_on = effort != "off"
    empty_think = thinking_on and not reasoning.strip()
    premature_eos = (finish_reason == "stop" and not content.strip()) or (finish_reason == "length" and not content.strip())
    record: dict[str, Any] = {
        "id": row.get("id"),
        "kind": row.get("kind", "style"),
        "model": model,
        "effort": effort,
        "finish_reason": finish_reason,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "stray_think_tags": stray,
        "empty_think": empty_think,
        "premature_eos": premature_eos,
        "think_ok": stray == 0 and not empty_think and not premature_eos,
    }
    patterns = row.get("expect_all") or []
    if patterns:
        record["expect_hit"] = all(re.search(p, content, re.IGNORECASE) for p in patterns)
    if record["kind"] != "capability":
        style = eval_metrics.score_response(content, str(row.get("lang", "en")))
        record["epistemic_density"] = style["epistemic_density"]
        record["natural_gpt_score"] = style["natural_gpt_score"]
        record["direct_answer"] = style["direct_answer"]
    return record


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate records per (model, effort)."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault((rec["model"], rec["effort"]), []).append(rec)
    out: list[dict[str, Any]] = []
    for (model, effort), recs in sorted(groups.items()):
        cap = [r for r in recs if "expect_hit" in r]
        style = [r for r in recs if "epistemic_density" in r]
        n = len(recs)
        mean = lambda key, rows: round(sum(r[key] for r in rows) / len(rows), 4) if rows else None  # noqa: E731
        out.append(
            {
                "model": model,
                "effort": effort,
                "n": n,
                "think_ok_rate": round(sum(r["think_ok"] for r in recs) / n, 4) if n else None,
                "error_responses": sum(1 for r in recs if r.get("error")),
                "stray_tag_responses": sum(1 for r in recs if r["stray_think_tags"]),
                "empty_think_responses": sum(1 for r in recs if r["empty_think"]),
                "premature_eos_responses": sum(1 for r in recs if r["premature_eos"]),
                "capability_n": len(cap),
                "capability_hit_rate": round(sum(r["expect_hit"] for r in cap) / len(cap), 4) if cap else None,
                "style_n": len(style),
                "style_epistemic_density_mean": mean("epistemic_density", style),
                "style_natural_gpt_score_mean": mean("natural_gpt_score", style),
                "style_avg_chars": round(mean("content_chars", style), 1) if style else None,
                "reasoning_chars_mean": round(mean("reasoning_chars", recs), 1) if recs else None,
            }
        )
    return out


def run_hf(rows: list[dict[str, Any]], models: list[str], efforts: list[str], args: Any) -> list[dict[str, Any]]:
    """Run the smoke test with transformers + PEFT: `base` disables the adapter, any other name keeps it."""
    from contextlib import nullcontext

    import torch

    import rollout_hf

    tok, model = rollout_hf.load_model(args.model_path, args.adapter, None)
    records: list[dict[str, Any]] = []
    for model_name in models:
        for effort in efforts:
            texts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": row["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort=effort,
                )
                for row in rows
            ]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            prompt_len = enc["input_ids"].shape[1]
            ctx = model.disable_adapter() if (args.adapter is not None and model_name == "base") else nullcontext()
            with torch.no_grad(), ctx:
                gen = model.generate(
                    **enc,
                    max_new_tokens=args.max_tokens,
                    do_sample=args.temperature > 0,
                    temperature=args.temperature if args.temperature > 0 else None,
                    pad_token_id=tok.pad_token_id,
                )
            for row, seq in zip(rows, gen):
                new_ids = seq[prompt_len:]
                text = tok.decode(new_ids, skip_special_tokens=True)
                finish = "length" if len(new_ids) >= args.max_tokens else "stop"
                reasoning, content = "", text
                if effort != "off":
                    if "</think>" in text:
                        reasoning, content = text.split("</think>", 1)
                        reasoning = reasoning.replace("<think>", "").strip()
                    else:  # the think block never closed: there is no answer
                        reasoning, content = text, ""
                records.append(inspect_response(row, model_name, effort, content.strip(), reasoning, finish))
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description="Thinking-mode compatibility smoke test")
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--models", type=str, required=True, help="Comma-separated served model names")
    ap.add_argument("--efforts", type=str, default="off,low,high")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--backend", choices=["api", "hf"], default="api", help="api: served endpoint; hf: transformers + PEFT")
    ap.add_argument("--model-path", type=str, default=None, help="hf backend: local base model directory")
    ap.add_argument("--adapter", type=Path, default=None, help="hf backend: PEFT adapter; model name `base` disables it")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:30000/v1")
    ap.add_argument("--api-key", type=str, default="EMPTY")
    ap.add_argument("--max-tokens", type=int, default=1280)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]
    client = None
    lock = threading.Lock()
    records: list[dict[str, Any]] = []

    if args.backend == "hf":
        if not args.model_path:
            print("ERROR: --model-path is required for --backend hf", file=sys.stderr)
            return 2
        records = run_hf(rows, models, efforts, args)
    else:
        client = endpoint_client.build_openai_client(args.base_url, args.api_key, timeout=300, max_retries=2)

        def _one(job: tuple[dict[str, Any], str, str]) -> None:
            row, model, effort = job
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": row["prompt"]}],
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    reasoning_effort=effort,
                )
                choice = resp.choices[0]
                message = choice.message
                content = message.content if isinstance(message.content, str) else ""
                reasoning = getattr(message, "reasoning_content", None) or ""
                rec = inspect_response(row, model, effort, content, reasoning, getattr(choice, "finish_reason", None))
            except Exception as exc:
                rec = {
                    "id": row.get("id"), "kind": row.get("kind", "style"), "model": model, "effort": effort,
                    "error": str(exc)[:200], "think_ok": False, "stray_think_tags": 0, "empty_think": False,
                    "premature_eos": False, "reasoning_chars": 0, "content_chars": 0,
                }
            with lock:
                records.append(rec)

        jobs = [(row, model, effort) for model in models for effort in efforts for row in rows]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            list(pool.map(_one, jobs))

    report = {
        "prompts": str(args.prompts),
        "models": models,
        "efforts": efforts,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "summary": summarize(records),
        "records": sorted(records, key=lambda r: (r["model"], r["effort"], str(r["id"]))),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in report["summary"]:
        print(
            f"[thinking] {row['model']} effort={row['effort']} n={row['n']} think_ok={row['think_ok_rate']} "
            f"stray={row['stray_tag_responses']} empty={row['empty_think_responses']} eos={row['premature_eos_responses']} "
            f"capability={row['capability_hit_rate']} ({row['capability_n']}) "
            f"style_epist={row['style_epistemic_density_mean']} chars={row['style_avg_chars']} "
            f"reasoning_chars={row['reasoning_chars_mean']} errors={row['error_responses']}"
        )
    # A request that failed (e.g. the endpoint rejects this reasoning_effort) is never a pass.
    errors = [r for r in records if r.get("error")]
    if errors:
        print(f"ERROR: {len(errors)} request(s) failed, e.g. {errors[0].get('error')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
