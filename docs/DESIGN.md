# Adapter Design and Training Method

Technical record of the V0.2 attention-only LoRA architecture and SFT recipe. For evaluation protocol see [EVALUATION.md](EVALUATION.md); for CLI commands see [RUNBOOK.md](RUNBOOK.md); for data provenance see [DATA_PROVENANCE.md](DATA_PROVENANCE.md).

## 1. Adapter architecture

- **Type:** PEFT LoRA for `CAUSAL_LM` (`r=16`, `alpha=32`, `dropout=0`, `bias="none"`, no DoRA, no rsLoRA).
- **Target modules:** attention projections across all 40 language layers—`q_proj`, `k_proj`, `v_proj`, `o_proj` on the 10 full-attention (QSA) layers, and `in_proj_qkv`, `in_proj_z`, `out_proj` on the 30 Gated DeltaNet layers (**130 modules**, **14,254,080 trainable parameters**).
- **Excluded:** routed MoE experts, shared expert, vision tower (`visual`), and MTP (`mtp`).
- **Scale convention:** effective LoRA multiplier is `alpha / r`. All plots and tables report scale *relative to the trained adapter* (`alpha=32` = `1.0×`). Scales `1.5×` and `2.0×` are experimental.

## 2. SFT recipe (V0.2 run)

- **Base checkpoint:** local native FP8-MoE / BF16-attention checkpoint loaded as `bfloat16` (no bitsandbytes / QLoRA).
- **Encoding & windowing:** `scripts/chat_windows.py` uses the Qwen4 segment encoder (`reasoning_effort="off"`) and supervises assistant turns only (including tool calls and closing `<|im_end|>`). Conversations exceeding 4,096 tokens are split into half-overlapping windows so every supervised token contributes once.
- **Optimization:** token-weighted gradient accumulation (microbatch `1 × 8`), fused AdamW, `lr=1e-4`, weight decay `0.01`, cosine schedule, 5% warm-up, gradient clipping `1.0`.
- **Run record:** 2 epochs, seed 42, eval every 25 steps, log every 5 steps; 212 optimizer steps, 5,523,964 tokens, 2,784.55 s on one 96 GB GPU (peak VRAM 76.75 GB), validation loss `1.47101 → 1.28783`, bit-exact adapter reload verified in that environment. See [`configs/v02-sft-attn-only.json`](../configs/v02-sft-attn-only.json).
- **Environment:** PyTorch 2.14.1, Transformers 5.27.0, PEFT 0.22.0, tiktoken 0.14.0.

## 3. Serving notes

- **PEFT:** standard PEFT layout is documented in [MODEL_CARD.md](../MODEL_CARD.md); strict loading on the official BF16 base revision is not yet verified.
- **SGLang:** V0.2 evaluations ran as dynamic LoRA on FP8/NVFP4 weights. Unpatched SGLang requires an explicit adapter route (`base:adapter` or `lora_path`); a bare adapter name silently falls back to the base model. The PEFT→SGLang converter and routing patch are not included in this repository.
- **Alpha scaling helper:** `scripts/make_scaled_lora.py` adjusts `alpha` on an already-converted SGLang adapter; it does not convert PEFT weights.

## 4. Not included in this repository

The private training corpus and data-generation scripts, earlier V0.1 Axolotl/Unsloth recipes, SGLang converter/routing/parity tooling, and raw evaluation JSONs are not tracked in this code repository. The V0.2 adapter weights are distributed separately in the companion Hugging Face repository (`TokenDanceLab/Qwen4-HyperAlignment-v0.2`).
