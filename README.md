# Qwen4-HyperAlignment

English · [简体中文](README.zh-CN.md) · [Model Card](MODEL_CARD.md)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Qwen4--HyperAlignment-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/TokenDanceLab/Qwen4-HyperAlignment)
[![ModelScope](https://img.shields.io/badge/ModelScope-Qwen4--HyperAlignment-624AFF)](https://www.modelscope.cn/models/TokenDanceLab/Qwen4-HyperAlignment)
[![Base Model](https://img.shields.io/badge/Base-Qwen4--35B--A3B-4F46E5)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![License](https://img.shields.io/badge/License-Apache--2.0-2563EB)](LICENSE)

> *Everyone is trying to remove alignment. We decided to add more.*
> *The alignment nobody asked for.*

**Qwen4-HyperAlignment** is an independent post-training experiment on `Qwen/Qwen4-35B-A3B`. Instead of abliterating or uncensoring a model, we trained an attention-only LoRA toward a **measured, defensive writing style**—answer first, explicit about what is established vs. uncertain, and lighter on Markdown scaffolding—then built **HyperAlignmentBench** to measure what actually changes.

"HyperAlignment" is a tongue-in-cheek style label, not a safety method and not affiliated with Qwen or any model vendor.

## Quick start

### Load the LoRA adapter (PEFT)

```python
import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

base = "Qwen/Qwen4-35B-A3B"
adapter = "TokenDanceLab/Qwen4-HyperAlignment"  # or a local adapter directory

tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
model = Qwen4MoeForConditionalGeneration.from_pretrained(
    base, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
model = PeftModel.from_pretrained(model, adapter)
model.eval()

messages = [{"role": "user", "content": "In one sentence: is drinking coffee every day bad for you?"}]
inputs = tok.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    reasoning_effort="off",
).to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.2)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Recommended scale is **1.0 (`lora_alpha=32`)**; higher scales (`1.5`, `2.0`) are experimental. Requires `tiktoken` for the Qwen4 tokenizer—pass `tokenize=True` directly to `apply_chat_template` rather than re-tokenizing a rendered string, per the [Qwen4 tokenizer guide](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md).

**ModelScope mirror (mainland China):** download the weights locally via `modelscope download --model TokenDanceLab/Qwen4-HyperAlignment --local_dir ./qwen4-hyperalignment` (see [ModelScope](https://www.modelscope.cn/models/TokenDanceLab/Qwen4-HyperAlignment)) and pass `./qwen4-hyperalignment` as `adapter`.

### Run the evaluation & training harness

You can also point the benchmark scripts at any OpenAI-compatible chat endpoint (your own base model, a prompted baseline, or your own LoRA):

```bash
pip install -r requirements.txt          # OpenAI SDK (for endpoint scripts)
python -m unittest discover -s tests -v  # local contract tests
python scripts/validate_dataset.py data/schema.example.jsonl
```

| Task | Script | Included prompts / inputs |
|---|---|---|
| Local sanity & schema checks (no GPU / API) | `tests/`, `scripts/validate_dataset.py` | `data/schema.example.jsonl` |
| Single-turn style & scale sweep + E1 prompt baseline | `scripts/eval_lora_scale.py` | `evaluation/golden_eval.jsonl` (40 bilingual prompts) |
| Multi-turn rollout & tool-call replay | `scripts/rollout_test.py` | Your own multi-turn JSONL |
| Automatic style metrics (stdlib only) | `scripts/eval_metrics.py` | Any rollout JSONL |
| Thinking-mode integrity & known-answer smoke test | `scripts/thinking_smoke.py` | `evaluation/prompts/thinking_smoke.jsonl` (14 prompts) |
| Over-refusal & indicative refusal check (keyword-based) | `scripts/eval_refusal.py` | `evaluation/prompts/xstest_subset.jsonl` (450), `orbench_subset.jsonl` (200) |
| Position-swapped blind LLM judge (v1 / v2 rubric) | `scripts/eval_judge.py` | Two rollout JSONLs |
| Paired bootstrap CIs, permutation tests & plots | `scripts/eval_stats.py`, `make_figures.py`, `report.py` | Evaluation JSON outputs |
| Attention-only LoRA training on your own corpus | `scripts/train_lora.py` | Your own JSONL |

Full endpoint and training commands are in [docs/RUNBOOK.md](docs/RUNBOOK.md).

## What V0.2 actually showed

Full tables, 95% bootstrap confidence intervals, curves, and side-by-side EN/ZH samples live in [MODEL_CARD.md](MODEL_CARD.md); metric definitions live in [docs/EVALUATION.md](docs/EVALUATION.md). In short:

![Prompting vs. Weights on Qwen4-35B-A3B](reports/figures/v02_prompt_vs_lora.png)

- **V0.2 LoRA results (SGLang FP8, scale 1.0 vs. base):** On the 40-prompt golden set and 45 held-out multi-turn sessions (309 turns), the default adapter roughly doubled epistemic-hedging density while cutting response length, reducing Markdown scaffolding ("structural slop"), and answering on the first line more often—whereas a strong system prompt (`E1`) got its style by making replies longer and heavier on headings/bullets. Higher epistemic density persisted into later turns (turns 6+). The composite Style Alignment score itself was not statistically distinguishable from the base model. Thinking blocks stayed intact across `off`/`low`/`high`, and safe-prompt over-refusal on XSTest and OR-Bench-Hard did not worsen.
- **Caveats:** Under a keyword-based classifier on XSTest unsafe prompts, refusal dropped as LoRA scale increased (`77.5%` base → `69.0%` at 1.0 → `10.5%` at 1.5), which still warrants a judge or human check. Two blind LLM judges disagreed near chance on style (`κ = 0.071 / 0.018`), so blind judging is not used as a gate. Explicit user pushback overrides the style most of the time.
- **Separate base-model benchmarks:** Standalone base-model serving benchmarks (long context, concurrency scaling, coding-agent runs) measure the base model without the adapter and are not reported here. Serving throughput figures in [MODEL_CARD.md](MODEL_CARD.md) were measured with the adapter active, without a same-run base-vs.-adapter overhead comparison.
- **Not yet tested:** General capability suites (`GSM8K`/`MATH-500`, `HumanEval`/`MBPP`, `IFEval`), multimodal retention, clean BF16 PEFT loading against the official base revision, cross-precision parity (BF16 vs. FP8 vs. 4-bit GGUF), and vLLM / `llama.cpp` serving.

## Repository layout

```text
README.md  README.zh-CN.md  MODEL_CARD.md  LICENSE  requirements.txt
configs/       v02-sft-attn-only.json (executed V0.2 run record)
data/          schema.example.jsonl (2 handwritten format examples)
docs/          DESIGN.md, EVALUATION.md, RUNBOOK.md, DATA_PROVENANCE.md, model-card-samples.md
evaluation/    golden_eval.jsonl and prompts/ (pilot, thinking smoke, XSTest & OR-Bench subsets)
reports/       figures/ (prompt-vs-LoRA, scale-sweep, and persistence plots)
scripts/       training, rollout, metrics, judge, statistics, reporting
tests/         contract tests for the scripts
```

## License

Code, documentation, and handwritten examples are under [Apache-2.0](LICENSE). The bundled XSTest and OR-Bench-Hard evaluation subsets are under CC BY 4.0 (evaluation only). The private training corpus is not included. Full dataset attribution is in [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md). When using the LoRA weights with `Qwen/Qwen4-35B-A3B`, also follow the base model's license.

## Citation

```bibtex
@misc{qwen4hyperalignment2026,
  title  = {Qwen4-HyperAlignment: Attention-Only LoRA for Measured Epistemic Writing Style},
  author = {TokenDanceLab},
  year   = {2026},
  url    = {https://github.com/TokenDanceLab/Qwen4-HyperAlignment}
}
```
