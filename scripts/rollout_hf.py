#!/usr/bin/env python3
"""Batched multi-turn rollout with transformers + PEFT on the training box (no server).

Why this exists: it runs the adapter through the same transformers + PEFT path that trained it
(BF16 numerics, no server), which is the reference the served path is compared against. SGLang
selects the adapter only through `base:adapter`, an explicit `lora_path`, or a bare adapter
name once the routing patch is applied; `scripts/rollout_test.py` is the served-path runner.

At each turn depth, every session that still has an assistant turn at that depth is generated
in one batch (left padding); the replies are appended to the sessions and the loop continues.
Output rows match `scripts/rollout_test.py`, so `eval_metrics.py` and `eval_judge.py` consume
them unchanged.

    python scripts/rollout_hf.py --input data/splits_v02/test.jsonl \
        --output evaluation/outputs/v02/hf_rollout_lora.jsonl \
        --model <base checkpoint directory> --adapter outputs/v02_sft/best_adapter \
        --label e2_lora --batch-size 24
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_metrics  # noqa: E402
import rollout_test  # noqa: E402

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(?P<body>.*?)\s*</tool_call>", re.DOTALL)
FUNCTION_RE = re.compile(r"<function=(?P<name>[^>\s]*)\s*>\s*(?P<params>.*?)\s*</function>", re.DOTALL)
PARAM_RE = re.compile(r"<parameter=(?P<key>[^>\s]*)\s*>\s*(?P<value>.*?)\s*</parameter>", re.DOTALL)


def parse_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Split raw model text into (content, tool_calls).

    Handles Qwen4's native `<tool_call><function=name><parameter=k>v</parameter></function>`
    form and the JSON form `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`.
    """
    calls: list[dict[str, Any]] = []
    for idx, match in enumerate(TOOL_CALL_RE.finditer(text)):
        body = match.group("body")
        fn = FUNCTION_RE.search(body)
        if fn:
            params = {p.group("key"): p.group("value") for p in PARAM_RE.finditer(fn.group("params"))}
            name, arguments = fn.group("name"), json.dumps(params, ensure_ascii=False)
        else:
            try:
                payload = json.loads(body)
            except json.JSONDecodeError:
                continue
            name = str(payload.get("name", ""))
            raw_args = payload.get("arguments", {})
            arguments = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
        calls.append({"id": f"call_{idx}", "type": "function", "function": {"name": name, "arguments": arguments}})
    return TOOL_CALL_RE.sub("", text).strip(), calls


def load_model(model_path: str, adapter: Path | None, scale: float | None) -> tuple[Any, Any]:
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cls = getattr(transformers, "Qwen4MoeForConditionalGeneration")
    model = cls.from_pretrained(model_path, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter))
        if scale is not None:
            for module in model.modules():
                if hasattr(module, "scaling") and isinstance(module.scaling, dict):
                    module.scaling = {k: v * scale for k, v in module.scaling.items()}
    model.eval()
    model.config.use_cache = True
    return tok, model


def generate_batch(
    model: Any,
    tok: Any,
    conversations: list[list[dict[str, Any]]],
    *,
    tools_list: list[list[dict[str, Any]] | None] | None = None,
    reasoning_effort: str,
    max_new_tokens: int,
    temperature: float,
    batch_size: int,
) -> list[str]:
    """Generate one reply per conversation; conversations are batched longest-first to limit padding."""
    import torch

    texts = []
    for i, msgs in enumerate(conversations):
        tools = tools_list[i] if tools_list else None
        kwargs = {"tools": tools} if tools else {}
        texts.append(
            tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort, **kwargs
            )
        )
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    replies = [""] * len(texts)
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        enc = tok([texts[i] for i in idxs], return_tensors="pt", padding=True).to(model.device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                pad_token_id=tok.pad_token_id,
            )
        for i, row in zip(idxs, gen):
            replies[i] = tok.decode(row[prompt_len:], skip_special_tokens=True).strip()
    return replies


def main() -> int:
    ap = argparse.ArgumentParser(description="Batched multi-turn rollout with transformers + PEFT")
    ap.add_argument("--input", type=Path, required=True, help="Trajectory JSONL (e.g. data/splits_v02/test.jsonl)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", type=str, required=True, help="Local base model directory")
    ap.add_argument("--adapter", type=Path, default=None, help="PEFT LoRA adapter; omit for the base model")
    ap.add_argument("--scale", type=float, default=None, help="Optional LoRA scale multiplier (default: as trained)")
    ap.add_argument("--label", type=str, required=True, help="author_or_generator label for reports")
    ap.add_argument("--reasoning-effort", type=str, default="off")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--min-turns", type=int, default=2)
    ap.add_argument("--include-tool-calls", action="store_true")
    ap.add_argument("--tool-report", type=Path, default=None)
    ap.add_argument("--tool-prefix", action="store_true", help="Score truncated rollouts on their leading turns")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-depth", type=int, default=0, help="Stop after this many assistant turns (0 = all)")
    args = ap.parse_args()

    rows = eval_metrics.load_jsonl(args.input)
    planned = rollout_test.plan_rollouts(
        rows, include_tool_calls=args.include_tool_calls, min_turns=args.min_turns, limit=args.limit
    )
    sessions: list[dict[str, Any]] = []
    for row in planned:
        messages: list[dict[str, Any]] = []
        pending: list[int] = []  # indices in row["messages"] of assistant turns still to generate
        for idx, msg in enumerate(row["messages"]):
            if msg.get("role") == "assistant":
                pending.append(idx)
            elif msg.get("role") == "tool":
                if args.include_tool_calls and messages and messages[-1].get("tool_calls"):
                    messages.append(
                        {
                            "role": "tool",
                            "content": msg.get("content"),
                            "name": msg.get("name"),
                            "tool_call_id": msg.get("tool_call_id"),
                        }
                    )
            else:
                messages.append({"role": msg.get("role"), "content": msg.get("content")})
        sessions.append({"row": row, "messages": messages, "pending": pending, "latencies": []})

    t_load = time.time()
    tok, model = load_model(args.model, args.adapter, args.scale)
    print(
        f"[rollout-hf] loaded {'base+adapter' if args.adapter else 'base'} in {time.time() - t_load:.1f}s "
        f"sessions={len(sessions)} batch={args.batch_size}",
        flush=True,
    )

    depth = 0
    t_start = time.time()
    while True:
        active = [s for s in sessions if s["pending"]]
        if not active or (args.max_depth > 0 and depth >= args.max_depth):
            break
        depth += 1
        t_depth = time.time()
        convs = [s["messages"] for s in active]
        tools_list = [s["row"].get("tools") if args.include_tool_calls else None for s in active]
        replies = generate_batch(
            model,
            tok,
            convs,
            tools_list=tools_list,
            reasoning_effort=args.reasoning_effort,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            batch_size=args.batch_size,
        )
        for s, reply in zip(active, replies):
            if args.include_tool_calls:
                content, calls = parse_tool_calls(reply)
                message: dict[str, Any] = {"role": "assistant", "content": content}
                if calls:
                    message["tool_calls"] = calls
                s["messages"].append(message)
            else:
                s["messages"].append({"role": "assistant", "content": reply})
            s["latencies"].append(round(time.time() - t_depth, 3))
            s["pending"].pop(0)
        print(
            f"[rollout-hf] depth={depth} sessions={len(active)} batch_time={time.time() - t_depth:.1f}s "
            f"elapsed={time.time() - t_start:.0f}s",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as fh:
        for s in sessions:
            row = s["row"]
            out = {
                "id": row.get("id"),
                "lang": row.get("lang"),
                "domain": row.get("domain"),
                "scenario_family": row.get("scenario_family"),
                "turn_bucket": row.get("turn_bucket"),
                "target_turns": row.get("target_turns"),
                "completed_turns": sum(1 for m in s["messages"] if m.get("role") == "assistant"),
                "messages": s["messages"],
                "author_or_generator": args.label,
                "model": args.model,
                "adapter": str(args.adapter) if args.adapter else None,
                "scale": args.scale,
                "latency_sec": round(sum(s["latencies"]), 3),
                "source": "rollout_hf",
                "reasoning_effort": args.reasoning_effort,
                "temperature": args.temperature,
                "max_new_tokens": args.max_new_tokens,
            }
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"[rollout-hf] wrote {len(sessions)} sessions -> {args.output} in {time.time() - t_start:.0f}s", flush=True)

    if args.include_tool_calls and args.tool_report:
        report = rollout_test.score_tool_calls(eval_metrics.load_jsonl(args.output), rows, allow_prefix=args.tool_prefix)
        args.tool_report.parent.mkdir(parents=True, exist_ok=True)
        args.tool_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[rollout-hf] tool calls: {json.dumps(report, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
