#!/usr/bin/env python3
"""Minimal, reproducible Attention-Only LoRA SFT trainer for Qwen4-35B-A3B.

Designed for native FP8-MoE + BF16-Attention checkpoints (e.g. Qwen4-35B-A3B-FP8)
on single 80-96 GiB GPUs (G4 RTX PRO 6000 Blackwell / A100 80GB).

Key properties:
  - Targets all 40 language layers' attention projections:
      * 10 QSA layers: self_attn.{q_proj,k_proj,v_proj,o_proj}
      * 30 Gated DeltaNet layers: linear_attn.{in_proj_qkv,in_proj_z,out_proj}
    while leaving visual, mtp, and all 256 routed MoE experts untouched.
  - Exact assistant-only loss masking across single-turn and multi-turn messages
    using the official Qwen4 chat encoder (per-segment tokenization, exact
    control-token handling) with reasoning_effort="off".
  - Long conversations are split into half-overlapping windows that supervise
    every assistant token exactly once (no right-truncation loss).
  - Logs loss, grad_norm, tokens/sec, peak VRAM, and val_loss to JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from chat_windows import encode_conversation, get_chat_encoder, make_windows


DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
]

SHARED_EXPERT_MODULES = [
    "shared_expert.gate_proj",
    "shared_expert.up_proj",
    "shared_expert.down_proj",
]


def resolve_target_modules(lora_scope: str) -> list[str]:
    if lora_scope == "attn-plus-shared":
        return list(DEFAULT_TARGET_MODULES) + list(SHARED_EXPERT_MODULES)
    return list(DEFAULT_TARGET_MODULES)


def compute_window_loss_weights(sup_token_counts: list[int], mode: str = "token") -> list[float]:
    """Compute micro-batch backward weights for a gradient accumulation window.

    In mixed-length multi-turn SFT (1-turn vs 15-turn), naive `1 / grad_accum`
    over-weights short single-turn examples by 10-20x per token. `mode="token"`
    weights each micro-batch by `n_sup / sum(n_sup)`, matching exact token-level
    cross-entropy across the accumulation window.
    """
    n = len(sup_token_counts)
    if n == 0:
        return []
    if mode == "sample":
        return [1.0 / n] * n
    total = sum(max(0, c) for c in sup_token_counts)
    if total <= 0:
        return [1.0 / n] * n
    return [max(0, c) / total for c in sup_token_counts]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset_examples(
    path: Path,
    tokenizer: Any,
    max_length: int,
    reasoning_effort: str,
    chat_encoder: type | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Encode every conversation and split it into training windows.

    Each returned example is one window with `input_ids` / `attention_mask` /
    `labels` / `sup_tokens`. Long conversations become several half-overlapping
    windows that together supervise every assistant token exactly once, instead
    of being right-truncated (see chat_windows.py).
    """
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    examples: list[dict[str, Any]] = []
    skipped = 0
    rows_over_max = 0
    max_raw_len = 0
    total_supervised_tokens = 0
    total_window_tokens = 0
    assistant_turns = 0
    turns_without_supervision = 0
    encoding = None
    for row in rows:
        ids, labels, row_stats = encode_conversation(
            tokenizer,
            row["messages"],
            str(row.get("reasoning_effort") or reasoning_effort),
            row.get("tools"),
            chat_encoder,
        )
        encoding = encoding or row_stats["encoding"]
        assistant_turns += row_stats["assistant_turns"]
        turns_without_supervision += row_stats["turns_without_supervision"]
        max_raw_len = max(max_raw_len, len(ids))
        if row_stats["supervised_tokens"] == 0:
            skipped += 1
            continue
        total_supervised_tokens += row_stats["supervised_tokens"]
        if len(ids) > max_length:
            rows_over_max += 1
        for window in make_windows(ids, labels, max_length):
            total_window_tokens += len(window["input_ids"])
            examples.append(window)
    stats = {
        "total_rows": len(rows),
        "kept_rows": len(rows) - skipped,
        "skipped_zero_supervision": skipped,
        "assistant_turns": assistant_turns,
        "turns_without_supervision": turns_without_supervision,
        "max_raw_seq_len": max_raw_len,
        "rows_over_max_length": rows_over_max,
        "windows": len(examples),
        "total_supervised_tokens": total_supervised_tokens,
        "total_window_tokens": total_window_tokens,
        "chat_encoding": encoding,
    }
    print(
        f"[data-audit] {path}: rows={stats['kept_rows']}/{len(rows)} windows={len(examples)} "
        f"over_max_length={rows_over_max} max_raw_len={max_raw_len} "
        f"supervised_tokens={total_supervised_tokens} window_tokens={total_window_tokens} "
        f"encoding={encoding}"
    )
    return examples, stats


@torch.no_grad()
def evaluate(model: Any, val_examples: list[dict[str, list[int]]]) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for ex in val_examples:
        input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device="cuda")
        attention_mask = torch.tensor([ex["attention_mask"]], dtype=torch.long, device="cuda")
        labels = torch.tensor([ex["labels"]], dtype=torch.long, device="cuda")
        n_tok = int((labels != -100).sum().item())
        if n_tok == 0:
            continue
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += float(out.loss.item()) * n_tok
        total_tokens += n_tok
    model.train()
    return total_loss / max(total_tokens, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Attention-Only LoRA SFT for Qwen4-35B-A3B")
    parser.add_argument("--model", type=str, required=True, help="Local path or HF model ID")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--lora-scope", choices=["attn-only", "attn-plus-shared"], default="attn-only")
    parser.add_argument("--loss-weighting", choices=["token", "sample"], default="token")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0, help="If >0, stop after this many optimizer steps")
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument("--log-steps", type=int, default=5)
    parser.add_argument("--reasoning-effort", type=str, default="off")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-reload", action="store_true", help="Reload saved adapter and verify generation")
    args = parser.parse_args()

    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[init] model={args.model} train={args.train_file} val={args.val_file} out={args.output_dir}")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    chat_encoder = get_chat_encoder(tok)
    print(f"[chat-encoding] {'official-qwen4-segments' if chat_encoder else 'flat-template (fallback)'}")
    train_examples, train_data_stats = load_dataset_examples(
        args.train_file, tok, args.max_length, args.reasoning_effort, chat_encoder
    )
    val_examples, val_data_stats = (
        load_dataset_examples(args.val_file, tok, args.max_length, args.reasoning_effort, chat_encoder)
        if args.val_file and args.val_file.exists()
        else ([], {})
    )
    avg_len = sum(len(e["input_ids"]) for e in train_examples) / max(len(train_examples), 1)
    avg_train_toks = sum(sum(1 for x in e["labels"] if x != -100) for e in train_examples) / max(len(train_examples), 1)
    print(f"[data] train={len(train_examples)} val={len(val_examples)} avg_seq={avg_len:.1f} avg_asst_toks={avg_train_toks:.1f} stats={train_data_stats}")

    # Sanity-check mask on first example
    sample0 = train_examples[0]
    unmasked_ids = [i for i, l in zip(sample0["input_ids"], sample0["labels"]) if l != -100]
    print(f"[mask-check] sample0 total={len(sample0['input_ids'])} unmasked={len(unmasked_ids)} preview={tok.decode(unmasked_ids[:30])!r}")

    cls = getattr(transformers, "Qwen4MoeForConditionalGeneration")
    t_load = time.time()
    base_model = cls.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    print(f"[model] loaded in {time.time() - t_load:.1f}s | vram_alloc={torch.cuda.memory_allocated()/1e9:.2f}GB")

    if hasattr(base_model, "activation_checkpointing_enable"):
        base_model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()
    base_model.config.use_cache = False

    target_modules = resolve_target_modules(args.lora_scope)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
        exclude_modules=["visual", "mtp"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    # Fail-closed LoRA attachment verification gate (catches mismatched Qwen4 module suffixes)
    attached = [n for n, _ in model.named_modules() if "lora_A" in n]
    shared_attached = [n for n in attached if "shared_expert" in n]
    print(f"[lora-audit] scope={args.lora_scope} attached_modules={len(attached)} shared_expert={len(shared_attached)}")
    if not attached:
        raise RuntimeError(f"Zero LoRA modules attached for target_modules={target_modules}")
    if args.lora_scope == "attn-plus-shared" and not shared_attached:
        raise RuntimeError("lora_scope=attn-plus-shared requested, but zero shared_expert LoRA modules attached!")

    steps_per_epoch = math.ceil(len(train_examples) / args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    print(f"[sched] total_steps={total_steps} warmup_steps={warmup_steps} grad_accum={args.grad_accum} lr={args.lr}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, fused=True)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    history: list[dict[str, Any]] = []
    if val_examples:
        init_val = evaluate(model, val_examples)
        print(f"[eval] step=0 val_loss={init_val:.4f}")
        history.append({"step": 0, "val_loss": round(init_val, 5)})

    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    micro_in_accum = 0
    accum_loss = 0.0
    tokens_processed = 0
    t_train_start = time.time()
    t_window = time.time()
    window_tokens = 0
    best_val = float("inf")

    epoch = 0
    while opt_step < total_steps:
        epoch += 1
        order = list(range(len(train_examples)))
        random.Random(args.seed + epoch).shuffle(order)
        for win_start in range(0, len(order), args.grad_accum):
            win_indices = order[win_start : win_start + args.grad_accum]
            if not win_indices:
                continue
            win_sup_counts = [int(train_examples[i]["sup_tokens"]) for i in win_indices]
            win_weights = compute_window_loss_weights(win_sup_counts, mode=args.loss_weighting)
            accum_loss = 0.0

            for idx, weight in zip(win_indices, win_weights):
                ex = train_examples[idx]
                input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device="cuda")
                attention_mask = torch.tensor([ex["attention_mask"]], dtype=torch.long, device="cuda")
                labels = torch.tensor([ex["labels"]], dtype=torch.long, device="cuda")

                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out.loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at opt_step={opt_step}: {loss.item()}")
                (loss * weight).backward()
                accum_loss += float(loss.item()) * weight
                n_tok = len(ex["input_ids"])
                tokens_processed += n_tok
                window_tokens += n_tok

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            step_loss = accum_loss

            if opt_step % args.log_steps == 0 or opt_step == 1 or opt_step == total_steps:
                dt = max(time.time() - t_window, 1e-6)
                tps = window_tokens / dt
                lr_now = scheduler.get_last_lr()[0]
                rec = {
                    "step": opt_step,
                    "epoch": round(epoch - 1 + min(win_start + len(win_indices), len(order)) / len(order), 3),
                    "loss": round(step_loss, 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": round(lr_now, 7),
                    "tok_per_s": round(tps, 1),
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                }
                history.append(rec)
                print(
                    f"[step {opt_step}/{total_steps}] loss={rec['loss']:.4f} grad={rec['grad_norm']:.3f} "
                    f"lr={rec['lr']:.2e} tok/s={rec['tok_per_s']:.1f} peak_vram={rec['peak_vram_gb']:.2f}GB",
                    flush=True,
                )
                t_window = time.time()
                window_tokens = 0

            if val_examples and args.eval_steps > 0 and (opt_step % args.eval_steps == 0 or opt_step == total_steps):
                val_loss = evaluate(model, val_examples)
                print(f"[eval] step={opt_step} val_loss={val_loss:.4f}", flush=True)
                history.append({"step": opt_step, "val_loss": round(val_loss, 5)})
                if val_loss < best_val:
                    best_val = val_loss
                    best_dir = args.output_dir / "best_adapter"
                    model.save_pretrained(best_dir)
                    tok.save_pretrained(best_dir)

            if opt_step >= total_steps:
                break

    total_time = time.time() - t_train_start
    final_dir = args.output_dir / "final_adapter"
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)

    summary = {
        "model": args.model,
        "train_file": str(args.train_file),
        "val_file": str(args.val_file) if args.val_file else None,
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "train_data_stats": train_data_stats,
        "val_data_stats": val_data_stats,
        "chat_encoding": train_data_stats.get("chat_encoding"),
        "windows": len(train_examples),
        "supervised_tokens": train_data_stats.get("total_supervised_tokens"),
        "max_length": args.max_length,
        "reasoning_effort": args.reasoning_effort,
        "total_steps": opt_step,
        "tokens_processed": tokens_processed,
        "train_time_sec": round(total_time, 2),
        "avg_tok_per_s": round(tokens_processed / max(total_time, 1e-6), 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "best_val_loss": round(best_val, 5) if math.isfinite(best_val) else None,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_scope": args.lora_scope,
        "loss_weighting": args.loss_weighting,
        "target_modules": target_modules,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "seed": args.seed,
        "history": history,
    }
    (args.output_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[done] saved adapter to {final_dir} | total_time={total_time:.1f}s avg_tok/s={summary['avg_tok_per_s']}")

    if args.verify_reload:
        model.eval()
        model.config.use_cache = True
        prompt = [{"role": "user", "content": "Is coffee good or bad for you?"}]
        text = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, reasoning_effort=args.reasoning_effort)
        inp = tok([text], return_tensors="pt").to("cuda")
        with torch.no_grad():
            g1 = model.generate(**inp, max_new_tokens=96, do_sample=False)
        out1 = tok.decode(g1[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"[verify before-reload] {out1[:260]!r}")

        # Unload adapter and reload from disk
        base_clean = model.unload()
        reloaded = PeftModel.from_pretrained(base_clean, str(final_dir))
        reloaded.eval()
        reloaded.config.use_cache = True
        with torch.no_grad():
            g2 = reloaded.generate(**inp, max_new_tokens=96, do_sample=False)
        out2 = tok.decode(g2[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"[verify after-reload]  {out2[:260]!r}")
        match = (out1 == out2)
        print(f"[verify exact_match={match}]")
        if not match:
            raise RuntimeError("Reloaded adapter output did not match pre-save output!")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
