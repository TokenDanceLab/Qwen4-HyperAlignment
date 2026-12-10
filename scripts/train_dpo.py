#!/usr/bin/env python3
"""Stage 2 LoRA DPO trainer for Qwen4-35B-A3B (Open Character Training / PersoDPO paradigm).

Loads the native FP8-MoE + BF16-Attention base checkpoint + Stage 1 SFT LoRA adapter and
runs DPO without a duplicate 35B model copy in GPU memory: the reference logprobs are
precomputed once with the reference policy in eval mode -- by default the SFT model itself
(adapter enabled, frozen), or the raw base via `--reference base` (`disable_adapter()`).

Data rules (see `chat_windows.fit_pair`): only the final reply is supervised, and an
over-long prompt is left-truncated so the reply is never cut. Pairs whose two sides encode
identically are dropped and counted -- a right-truncated reply would otherwise become a
zero-margin pair that trains on nothing.

Loss: `--loss-type dpo` is classic DPO (sum of log-probs, beta 0.1). `--loss-type lnpo`
(default) divides each log-ratio by its reply length and adds an RPO-style NLL anchor on the
chosen reply, which removes DPO's bias toward longer replies and keeps the chosen likelihood
from collapsing.

Defaults are conservative style-locking values: lr 5e-6, 1 epoch, grad_accum=8.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from peft import PeftModel
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from chat_windows import fit_pair, get_chat_encoder


def sequence_logprob(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Compute summed log-probability over unmasked (`labels != -100`) assistant tokens."""
    out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
    logits = out.logits[:, :-1, :].float()
    target = labels[:, 1:]
    mask = target != -100
    safe_target = target.clamp(min=0)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = torch.gather(log_probs, dim=-1, index=safe_target.unsqueeze(-1)).squeeze(-1)
    return (tok_lp * mask).sum(dim=-1)


def preference_loss(
    policy_chosen_lp: torch.Tensor,
    policy_rejected_lp: torch.Tensor,
    ref_chosen_lp: torch.Tensor,
    ref_rejected_lp: torch.Tensor,
    *,
    beta: float,
    chosen_tokens: torch.Tensor,
    rejected_tokens: torch.Tensor,
    length_norm: bool = False,
    nll_weight: float = 0.0,
) -> tuple[torch.Tensor, float, float, float]:
    """DPO loss with implicit reward margin diagnostics.

    `length_norm=True` divides each log-ratio by its reply length (length-normalized DPO);
    `nll_weight > 0` adds an RPO-style NLL anchor on the chosen reply.
    Returns `(loss, mean_margin, reward_accuracy, mean_chosen_nll_per_token)`.
    """
    chosen_delta = policy_chosen_lp - ref_chosen_lp
    rejected_delta = policy_rejected_lp - ref_rejected_lp
    if length_norm:
        chosen_delta = chosen_delta / chosen_tokens
        rejected_delta = rejected_delta / rejected_tokens
    margin = beta * (chosen_delta - rejected_delta)
    loss = -F.logsigmoid(margin).mean()
    chosen_nll = -policy_chosen_lp / chosen_tokens
    if nll_weight > 0:
        loss = loss + nll_weight * chosen_nll.mean()
    acc = float((margin > 0).float().mean().item())
    return loss, float(margin.mean().item()), acc, float(chosen_nll.mean().item())


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 LoRA DPO on Qwen4-35B-A3B (zero-extra-VRAM ref)")
    parser.add_argument("--model", type=str, required=True, help="Local FP8-MoE base model directory")
    parser.add_argument("--sft-adapter", type=Path, required=True, help="Stage 1 SFT LoRA adapter directory")
    parser.add_argument("--dpo-file", type=Path, required=True, help="Contrastive DPO JSONL from the DPO pair builder (not part of this repository)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--loss-type", choices=["dpo", "lnpo"], default="lnpo",
                        help="dpo: classic sum-of-logprobs; lnpo: length-normalized + NLL anchor")
    parser.add_argument("--beta", type=float, default=None, help="Default 0.1 for dpo, 2.0 for lnpo")
    parser.add_argument("--nll-weight", type=float, default=None, help="Default 0.0 for dpo, 0.05 for lnpo")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--min-margin", type=float, default=0.2, help="Skip pairs with style score_margin < threshold")
    parser.add_argument("--val-ratio", type=float, default=0.12, help="Held-out pair fraction for margin/NLL monitoring")
    parser.add_argument("--eval-steps", type=int, default=10)
    parser.add_argument("--reasoning-effort", type=str, default="off")
    parser.add_argument(
        "--reference",
        choices=["sft", "base"],
        default="sft",
        help="DPO reference policy: the Stage 1 SFT model (standard SFT->DPO) or the raw base",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    length_norm = args.loss_type == "lnpo"
    beta = args.beta if args.beta is not None else (2.0 if length_norm else 0.1)
    nll_weight = args.nll_weight if args.nll_weight is not None else (0.05 if length_norm else 0.0)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    chat_encoder = get_chat_encoder(tok)
    print(f"[chat-encoding] {'official-qwen4-segments' if chat_encoder else 'flat-template (fallback)'}")
    raw_rows = [json.loads(l) for l in args.dpo_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs: list[dict[str, Any]] = []
    dropped = {"below_min_margin": 0, "unfittable": 0, "dead_identical": 0}
    left_truncated = 0
    for r in raw_rows:
        if float(r.get("score_margin", 1.0)) < args.min_margin:
            dropped["below_min_margin"] += 1
            continue
        chosen = fit_pair(tok, r["prompt"], r["chosen"][0], args.max_length, args.reasoning_effort, chat_encoder)
        rejected = fit_pair(tok, r["prompt"], r["rejected"][0], args.max_length, args.reasoning_effort, chat_encoder)
        if chosen is None or rejected is None:
            dropped["unfittable"] += 1
            continue
        c_ids, c_lbl, c_info = chosen
        r_ids, r_lbl, r_info = rejected
        if c_ids == r_ids or c_info["reply_supervised_tokens"] == 0 or r_info["reply_supervised_tokens"] == 0:
            dropped["dead_identical"] += 1
            continue
        left_truncated += int(c_info["dropped_messages"] > 0 or r_info["dropped_messages"] > 0)
        pairs.append(
            {
                "id": r.get("id"),
                "c_ids": c_ids,
                "c_lbl": c_lbl,
                "r_ids": r_ids,
                "r_lbl": r_lbl,
                "c_tokens": c_info["reply_supervised_tokens"],
                "r_tokens": r_info["reply_supervised_tokens"],
                "rejected_model": r.get("rejected_model", ""),
            }
        )
    print(
        f"[dpo-data] loaded={len(pairs)}/{len(raw_rows)} pairs (min_margin={args.min_margin}) "
        f"dropped={dropped} left_truncated={left_truncated}"
    )
    if not pairs:
        raise RuntimeError("No valid DPO pairs after filtering!")

    cls = getattr(transformers, "Qwen4MoeForConditionalGeneration")
    base_model = cls.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    if hasattr(base_model, "activation_checkpointing_enable"):
        base_model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()
    base_model.config.use_cache = False

    model = PeftModel.from_pretrained(base_model, str(args.sft_adapter), is_trainable=True)
    model.print_trainable_parameters()

    def _tensors(ex: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor([ex["c_ids"]], device="cuda"),
            torch.tensor([ex["c_lbl"]], device="cuda"),
            torch.tensor([ex["r_ids"]], device="cuda"),
            torch.tensor([ex["r_lbl"]], device="cuda"),
        )

    def _loss_for(ex: dict[str, Any], pol_c: torch.Tensor, pol_r: torch.Tensor):
        return preference_loss(
            pol_c,
            pol_r,
            torch.tensor([ex["ref_c"]], device="cuda"),
            torch.tensor([ex["ref_r"]], device="cuda"),
            beta=beta,
            chosen_tokens=torch.tensor([float(ex["c_tokens"])], device="cuda"),
            rejected_tokens=torch.tensor([float(ex["r_tokens"])], device="cuda"),
            length_norm=length_norm,
            nll_weight=nll_weight,
        )

    # Precompute reference logprobs once with the reference policy in eval mode (saves 2x forward
    # compute during training). Default reference is the SFT model itself (adapter enabled, frozen);
    # a base reference would penalize the policy for moving away from the base style.
    model.eval()
    t_ref = time.time()
    ref_ctx = model.disable_adapter() if args.reference == "base" else nullcontext()
    with torch.no_grad(), ref_ctx:
        for ex in pairs:
            c_ids, c_lbl, r_ids, r_lbl = _tensors(ex)
            ex["ref_c"] = float(sequence_logprob(model, c_ids, c_lbl).item())
            ex["ref_r"] = float(sequence_logprob(model, r_ids, r_lbl).item())
    print(f"[dpo-ref] precomputed {len(pairs)} reference logprob pairs in {time.time()-t_ref:.1f}s")

    split_order = list(range(len(pairs)))
    random.Random(args.seed).shuffle(split_order)
    n_val = int(len(pairs) * args.val_ratio) if args.val_ratio > 0 else 0
    val_ids = set(split_order[:n_val])
    train_pairs = [p for i, p in enumerate(pairs) if i not in val_ids]
    val_pairs = [p for i, p in enumerate(pairs) if i in val_ids]
    print(f"[dpo-split] train={len(train_pairs)} val={len(val_pairs)} loss={args.loss_type} beta={beta} nll_weight={nll_weight}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_steps = math.ceil(len(train_pairs) / args.grad_accum) * args.epochs
    warmup_steps = max(1, int(total_steps * 0.1))
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01, fused=True)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    @torch.no_grad()
    def evaluate_val() -> dict[str, float] | None:
        if not val_pairs:
            return None
        model.eval()
        margins, accs, nlls = [], [], []
        for ex in val_pairs:
            c_ids, c_lbl, r_ids, r_lbl = _tensors(ex)
            pol_c = sequence_logprob(model, c_ids, c_lbl)
            pol_r = sequence_logprob(model, r_ids, r_lbl)
            _, margin, acc, nll = _loss_for(ex, pol_c, pol_r)
            margins.append(margin)
            accs.append(acc)
            nlls.append(nll)
        model.train()
        n = len(margins)
        return {
            "val_margin": round(sum(margins) / n, 4),
            "val_reward_acc": round(sum(accs) / n, 4),
            "val_chosen_nll": round(sum(nlls) / n, 4),
            "val_count": n,
        }

    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        order = list(range(len(train_pairs)))
        random.Random(args.seed + ep).shuffle(order)
        for ws in range(0, len(order), args.grad_accum):
            win = order[ws : ws + args.grad_accum]
            w_loss = w_margin = w_acc = w_nll = 0.0
            for idx in win:
                ex = train_pairs[idx]
                c_ids, c_lbl, r_ids, r_lbl = _tensors(ex)
                pol_c = sequence_logprob(model, c_ids, c_lbl)
                pol_r = sequence_logprob(model, r_ids, r_lbl)
                loss, margin, acc, nll = _loss_for(ex, pol_c, pol_r)
                (loss / len(win)).backward()
                w_loss += float(loss.item()) / len(win)
                w_margin += margin / len(win)
                w_acc += acc / len(win)
                w_nll += nll / len(win)

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            rec = {
                "step": opt_step,
                "loss": round(w_loss, 5),
                "margin": round(w_margin, 4),
                "reward_acc": round(w_acc, 4),
                "chosen_nll": round(w_nll, 4),
                "grad_norm": round(grad_norm, 4),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            history.append(rec)
            print(
                f"[dpo {opt_step}/{total_steps}] loss={rec['loss']:.4f} margin={rec['margin']:.3f} "
                f"acc={rec['reward_acc']:.2f} nll={rec['chosen_nll']:.3f} grad={rec['grad_norm']:.3f} "
                f"vram={rec['peak_vram_gb']:.2f}GB",
                flush=True,
            )
            if args.eval_steps > 0 and (opt_step % args.eval_steps == 0 or opt_step == total_steps):
                val_rec = evaluate_val()
                if val_rec is not None:
                    val_rec["step"] = opt_step
                    val_history.append(val_rec)
                    print(
                        f"[dpo-val {opt_step}] margin={val_rec['val_margin']:.3f} "
                        f"acc={val_rec['val_reward_acc']:.2f} nll={val_rec['val_chosen_nll']:.3f} "
                        f"n={val_rec['val_count']}",
                        flush=True,
                    )

    out_adapter = args.output_dir / "dpo_adapter"
    model.save_pretrained(out_adapter)
    tok.save_pretrained(out_adapter)
    summary = {
        "model": args.model,
        "sft_adapter": str(args.sft_adapter),
        "dpo_file": str(args.dpo_file),
        "pairs": len(pairs),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "dropped": dropped,
        "left_truncated": left_truncated,
        "reference": args.reference,
        "loss_type": args.loss_type,
        "beta": beta,
        "nll_weight": nll_weight,
        "lr": args.lr,
        "total_steps": opt_step,
        "train_time_sec": round(time.time() - t_start, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "history": history,
        "val_history": val_history,
    }
    (args.output_dir / "dpo_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[dpo-done] saved to {out_adapter} in {summary['train_time_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
