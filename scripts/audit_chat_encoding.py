#!/usr/bin/env python3
"""Audit the Qwen4 chat encoding used for SFT/DPO against the official training API.

Unlike the other local tools this one is NOT stdlib-only: it needs `tiktoken` and a
directory holding the official Qwen4 tokenizer files (`tiktoken.model`,
`tokenizer_config.json`, `encoding_qwen4.py`) -- e.g. the local model directory on the
training box. Run it on demand, e.g.:

    python scripts/audit_chat_encoding.py --tokenizer-dir <base checkpoint directory> \
        --split data/splits_v02/train.jsonl --max-length 4096

Per conversation it checks:
  1. official `Qwen4ChatEncoder.render_tokens_and_labels` (per-segment tokenization,
     official trainable flags) == `chat_windows.encode_conversation`, which is what
     `train_lora.py` / `train_dpo.py` now use;
  2. official ids/labels vs the legacy flat path (render to text -> re-tokenize the
     whole string -> prefix-length spans), reporting exactly where they diverge;
  3. sequence lengths, how much supervision right-truncation at `--max-length` would
     lose, and the window count/token volume that `chat_windows.make_windows` implies.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tiktoken  # noqa: E402

import chat_windows  # noqa: E402

# tiktoken pre-tokenization pattern of Qwen4Tokenizer (tokenization_qwen4.py).
PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
NUM_RESERVED_SPECIAL_TOKENS = 276
EXPECTED_VOCAB_SIZE = 248320
CONTROL_STRINGS = (
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>",
    "<think>", "</think>", "<tool_response>", "</tool_response>",
)
LENGTH_LIMITS = (2048, 4096, 6144, 8192, 16384)


def load_bpe(path: Path) -> dict[bytes, int]:
    """Same parsing as tiktoken.load.load_tiktoken_bpe, without the optional blobfile dep."""
    return {
        base64.b64decode(token): int(rank)
        for token, rank in (line.split() for line in path.read_bytes().splitlines() if line)
    }


def build_encoding(tokenizer_dir: Path) -> tiktoken.Encoding:
    cfg = json.loads((tokenizer_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    mergeable = load_bpe(tokenizer_dir / "tiktoken.model")
    first_special = len(mergeable)
    specials: dict[str, int] = {}
    for tid, tok in cfg.get("added_tokens_decoder", {}).items():
        specials[tok["content"] if isinstance(tok, dict) else str(tok)] = int(tid)
    named_ids = set(specials.values())
    for tid in range(first_special, first_special + NUM_RESERVED_SPECIAL_TOKENS):
        if tid not in named_ids:  # placeholder only for slots the config does not name
            specials[f"<|reserved_token_{tid}|>"] = tid
    enc = tiktoken.Encoding(
        name="tiktoken.model", pat_str=PAT_STR, mergeable_ranks=mergeable, special_tokens=specials
    )
    if enc.n_vocab != EXPECTED_VOCAB_SIZE:
        raise SystemExit(f"unexpected Qwen4 vocabulary size: {enc.n_vocab}")
    return enc


class TiktokenAdapter:
    """Minimal stand-in for Qwen4Tokenizer satisfying the encoder's TokenizerProtocol."""

    def __init__(self, enc: tiktoken.Encoding):
        self.enc = enc

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode(text, disallowed_special=())

    def decode(self, token_ids: Any, **kwargs: Any) -> str:
        return self.enc.decode(token_ids)


def load_encoder_cls(tokenizer_dir: Path) -> type:
    name = "encoding_qwen4_audit"
    spec = importlib.util.spec_from_file_location(name, tokenizer_dir / "encoding_qwen4.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # @dataclass resolves annotations via sys.modules[cls.__module__]
    spec.loader.exec_module(module)
    return module.Qwen4ChatEncoder


def legacy_flat_labels(
    tok: TiktokenAdapter, enc: Any, messages: list[dict[str, Any]], tools: Any, effort: str
) -> tuple[list[int], list[int]]:
    """The pre-2026-12-09 trainer path: flat text, re-tokenized, spans by prefix length.

    Kept only as the audit baseline. It supervises each assistant turn through the
    newline that follows `<|im_end|>`, and re-tokenizes data with control tokens
    enabled, so a literal control-token string inside data becomes a real control token.
    """
    tpl_kwargs: dict[str, Any] = {"reasoning_effort": effort}
    if tools:
        tpl_kwargs["tools"] = tools

    def render(msgs: list[dict[str, Any]], add_generation_prompt: bool) -> list[int]:
        text = "".join(
            s.text for s in enc.encode(msgs, tools, add_generation_prompt=add_generation_prompt, reasoning_effort=effort)
        )
        return tok.enc.encode(text, allowed_special="all")

    full_ids = render(messages, False)
    labels = [chat_windows.IGNORE_INDEX] * len(full_ids)
    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        start = len(render(messages[:idx], True))
        end = min(len(render(messages[: idx + 1], False)), len(full_ids))
        for pos in range(start, end):
            labels[pos] = full_ids[pos]
    return full_ids, labels


def audit_split(tokenizer_dir: Path, split: Path, max_length: int) -> dict[str, Any]:
    t0 = time.time()
    tik = build_encoding(tokenizer_dir)
    tok = TiktokenAdapter(tik)
    enc_cls = load_encoder_cls(tokenizer_dir)

    rows = [json.loads(line) for line in split.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids_mismatch = 0
    label_mismatch = 0
    loader_mismatch = 0
    flat_extra: Counter[str] = Counter()
    flat_missing: Counter[str] = Counter()
    control_hits: Counter[str] = Counter()
    control_rows: set[str] = set()
    by_domain: Counter[str] = Counter()
    domain_rows: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    raw_lens: list[int] = []
    rows_over: Counter[int] = Counter()
    sup_lost: Counter[int] = Counter()
    supervised_total = 0
    assistant_turns = 0
    turns_without_supervision = 0
    windows = 0
    window_tokens = 0

    for row in rows:
        messages = row["messages"]
        tools = row.get("tools")
        effort = str(row.get("reasoning_effort") or "off")
        rid = str(row.get("id"))
        domain = str(row.get("domain"))
        domain_rows[domain] += 1

        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str):
                for control in CONTROL_STRINGS:
                    if control in content:
                        control_hits[control] += content.count(control)
                        control_rows.add(rid)

        enc = enc_cls(tok)
        segments = enc.encode(messages, tools, add_generation_prompt=False, reasoning_effort=effort)
        ids_o, labels_o = enc.to_tokens_and_labels(segments)
        ids_l, labels_l, stats = chat_windows.encode_conversation(tok, messages, effort, tools, enc_cls)
        if ids_l != ids_o or labels_l != labels_o:
            loader_mismatch += 1
        ids_f, labels_f = legacy_flat_labels(tok, enc, messages, tools, effort)

        raw_lens.append(len(ids_o))
        supervised_total += stats["supervised_tokens"]
        assistant_turns += stats["assistant_turns"]
        turns_without_supervision += stats["turns_without_supervision"]
        for limit in LENGTH_LIMITS:
            if len(ids_o) > limit:
                rows_over[limit] += 1
            sup_lost[limit] += sum(1 for p, x in enumerate(labels_o) if x != chat_windows.IGNORE_INDEX and p >= limit)
        for window in chat_windows.make_windows(ids_o, labels_o, max_length):
            windows += 1
            window_tokens += len(window["input_ids"])

        if ids_o != ids_f:
            ids_mismatch += 1
            by_domain[domain] += 1
            if len(examples) < 5:
                i = next((k for k, (x, y) in enumerate(zip(ids_o, ids_f)) if x != y), min(len(ids_o), len(ids_f)))
                lo = max(0, i - 3)
                examples.append({
                    "id": rid, "kind": "ids", "first_diff": i,
                    "official": tik.decode(ids_o[lo:i + 5]), "legacy_flat": tik.decode(ids_f[lo:i + 5]),
                })
        elif labels_o != labels_f:
            label_mismatch += 1
            extra = [p for p, (a, b) in enumerate(zip(labels_o, labels_f)) if b != chat_windows.IGNORE_INDEX and a == chat_windows.IGNORE_INDEX]
            missing = [p for p, (a, b) in enumerate(zip(labels_o, labels_f)) if a != chat_windows.IGNORE_INDEX and b == chat_windows.IGNORE_INDEX]
            for p in extra:
                flat_extra[f"{tik.decode(ids_o[p - 1:p])!r} -> {tik.decode(ids_o[p:p + 1])!r}"] += 1
            for p in missing:
                flat_missing[f"{tik.decode(ids_o[p - 1:p])!r} -> {tik.decode(ids_o[p:p + 1])!r}"] += 1
            if len(examples) < 5 and extra:
                p = extra[0]
                examples.append({
                    "id": rid, "kind": "labels", "pos": p,
                    "official": tik.decode(ids_o[max(0, p - 4):p + 3]),
                })

    raw_lens.sort()

    def pct(p: float) -> int:
        return raw_lens[min(len(raw_lens) - 1, int(len(raw_lens) * p))]

    return {
        "split": str(split),
        "rows": len(rows),
        "assistant_turns": assistant_turns,
        "turns_without_supervision": turns_without_supervision,
        "loader_vs_official_mismatch_rows": loader_mismatch,
        "legacy_flat_ids_mismatch_rows": ids_mismatch,
        "legacy_flat_label_mismatch_rows": label_mismatch,
        "legacy_flat_supervises_but_official_masks": dict(flat_extra.most_common(10)),
        "official_supervises_but_legacy_flat_masks": dict(flat_missing.most_common(10)),
        "legacy_flat_ids_mismatch_by_domain": {k: f"{by_domain[k]}/{domain_rows[k]}" for k in domain_rows},
        "control_strings_inside_content": dict(control_hits),
        "control_string_rows": sorted(control_rows),
        "tokens": {"total": sum(raw_lens), "p50": pct(0.50), "p95": pct(0.95), "max": raw_lens[-1]},
        "supervised_tokens": supervised_total,
        "right_truncation_loss": {
            str(limit): {
                "rows_truncated": rows_over[limit],
                "supervised_tokens_lost": sup_lost[limit],
                "supervised_tokens_lost_pct": round(100 * sup_lost[limit] / max(supervised_total, 1), 1),
            }
            for limit in LENGTH_LIMITS
        },
        "windowing": {"max_length": max_length, "windows": windows, "window_tokens_per_epoch": window_tokens},
        "examples": examples,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit Qwen4 chat encoding against the official training API")
    ap.add_argument("--tokenizer-dir", type=Path, required=True, help="Dir with tiktoken.model, tokenizer_config.json, encoding_qwen4.py")
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--json", type=Path, default=None, help="Also write the summary to this file")
    args = ap.parse_args()

    summary = audit_split(args.tokenizer_dir, args.split, args.max_length)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.json:
        args.json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
