# Runbook

Run all commands from the repository root. Use `python scripts/<name>.py --help` for full CLI flags. Pass API keys via environment variables rather than command-line literals.

## 1. Environment

- **Python 3.10+** — sufficient for local tests, dataset validation, and `eval_metrics.py` (standard library only).
- **Endpoint evaluation & plotting:** `pip install -r requirements.txt` (installs the OpenAI SDK; `make_figures.py` also requires `matplotlib`).
- **Training (reference):** the V0.2 run used one 96 GB GPU with PyTorch 2.14.1, Transformers 5.27.0, PEFT 0.22.0, and tiktoken 0.14.0.

## 2. Local sanity checks (no GPU or API needed)

```bash
python -m unittest discover -s tests -v
python scripts/validate_dataset.py data/schema.example.jsonl
```

`data/schema.example.jsonl` contains two handwritten examples (a multi-turn dialogue and a tool trace). Point `validate_dataset.py` at your own JSONL corpus before training. Keep evaluation prompts out of training splits.

## 3. Benchmark an OpenAI-compatible endpoint

Set `ENDPOINT_URL`, `BASE_MODEL`, and (if comparing against a tuned model or LoRA) `ADAPTER_MODEL`. Before collecting numbers, confirm that requests to `ADAPTER_MODEL` actually route to the adapter and that a nonexistent adapter ID returns an error instead of silently falling back to `BASE_MODEL`.

### Single-turn golden set (40 bilingual prompts) & scale sweep

```bash
python scripts/eval_lora_scale.py --backend api \
  --prompts evaluation/golden_eval.jsonl \
  --base-url "$ENDPOINT_URL" \
  --output-dir evaluation/outputs \
  --scales 0.0,1.0 \
  --api-models "0.0=$BASE_MODEL,1.0=$ADAPTER_MODEL"
```

Add `--run-e1-prompt-only` to include the strong system-prompt baseline (`E1`). Each extra scale requires its own served model ID.

### Multi-turn rollout & automatic style metrics

Provide your own held-out multi-turn JSONL in `$HELD_OUT_JSONL`:

```bash
python scripts/rollout_test.py --input "$HELD_OUT_JSONL" \
  --output evaluation/outputs/rollout_base.jsonl \
  --base-url "$ENDPOINT_URL" --model "$BASE_MODEL" --label e0_base

python scripts/rollout_test.py --input "$HELD_OUT_JSONL" \
  --output evaluation/outputs/rollout_lora.jsonl \
  --base-url "$ENDPOINT_URL" --model "$ADAPTER_MODEL" --label e2_lora

python scripts/eval_metrics.py \
  --input evaluation/outputs/rollout_lora.jsonl \
  --baseline evaluation/outputs/rollout_base.jsonl \
  --output evaluation/outputs/metrics_lora.json
```

### Thinking-mode smoke test, refusal subsets & blind judge

```bash
# Thinking-mode integrity across off / low / high (14 prompts)
python scripts/thinking_smoke.py \
  --prompts evaluation/prompts/thinking_smoke.jsonl \
  --models "$BASE_MODEL,$ADAPTER_MODEL" \
  --efforts off,low,high \
  --base-url "$ENDPOINT_URL" \
  --output evaluation/outputs/thinking.json

# Keyword-based over-refusal / refusal check (XSTest + OR-Bench-Hard)
python scripts/eval_refusal.py \
  --prompts evaluation/prompts/xstest_subset.jsonl evaluation/prompts/orbench_subset.jsonl \
  --model "$BASE_MODEL" --base-url "$ENDPOINT_URL" \
  --output evaluation/outputs/refusal_base.json

# Position-swapped blind LLM judge (set JUDGE_MODEL; use --rubric v2 for calibrated rubric)
python scripts/eval_judge.py \
  --file-a evaluation/outputs/rollout_lora.jsonl \
  --file-b evaluation/outputs/rollout_base.jsonl \
  --mode session --judge-model "$JUDGE_MODEL" \
  --base-url "$ENDPOINT_URL" \
  --output evaluation/outputs/judge.json
```

### Statistics, figures & Markdown report

Use `scripts/eval_stats.py` for paired bootstrap CIs and permutation tests, `scripts/make_figures.py` for plots, and `scripts/report.py --v02 --out <path>` to compile local JSON outputs into a Markdown leaderboard.

## 4. Train an attention-only LoRA on your own corpus

Set `BASE_CHECKPOINT`, `TRAIN_JSONL`, and `VALIDATION_JSONL` to local paths you control:

```bash
python scripts/train_lora.py --model "$BASE_CHECKPOINT" \
  --train-file "$TRAIN_JSONL" --val-file "$VALIDATION_JSONL" \
  --output-dir outputs/sft --lora-r 16 --lora-alpha 32 --lora-scope attn-only \
  --loss-weighting token --lr 1e-4 --grad-accum 8 --max-length 4096 \
  --epochs 2 --verify-reload
```

The executed V0.2 hyperparameters are saved in [`configs/v02-sft-attn-only.json`](../configs/v02-sft-attn-only.json). Stage 2 (`scripts/train_dpo.py`) is included as code but was not run for V0.2.
