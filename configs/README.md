# Configuration and Run Record

[`v02-sft-attn-only.json`](v02-sft-attn-only.json) records the settings, command, and measured results from the V0.2 SFT run. It is a run record, not a configuration file consumed by a training framework.

## What was run

V0.2 used `scripts/train_lora.py` with Transformers and PEFT, not Axolotl or Unsloth. See the [Runbook](../docs/RUNBOOK.md) for commands and the [training design](../docs/DESIGN.md) for the full scope.

- **Base checkpoint:** local FP8-MoE/BF16-attention weights, loaded with `dtype=bfloat16`, without bitsandbytes.
- **LoRA targets:** attention projections in all 40 language layers, including Gated DeltaNet's `in_proj_qkv`, `in_proj_z`, and `out_proj`. The run covered 130 modules and 14,254,080 trainable parameters.
- **Encoding:** the Qwen4 segment encoder supervises assistant segments only. Long sessions use half-overlapping windows; loss and accumulated gradients are weighted by supervised token count.
- **Stage 2:** `scripts/train_dpo.py` implements length-normalized DPO with a chosen-response NLL term, using the SFT model as the reference. It was not run for V0.2.

The earlier V0.1 Axolotl/Unsloth recipes are not included in this repository.
