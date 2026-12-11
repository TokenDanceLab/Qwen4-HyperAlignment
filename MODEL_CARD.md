---
base_model: Qwen/Qwen4-35B-A3B
library_name: peft
pipeline_tag: text-generation
language:
  - en
  - zh
license: apache-2.0
tags:
  - lora
  - peft
  - qwen4
  - style-transfer
  - satire
---

# Qwen4-HyperAlignment V0.2 — Attention-Only LoRA

> *Everyone is trying to remove alignment. We decided to add more.*
> *The alignment nobody asked for.*

**Qwen4-HyperAlignment** is an independent, slightly satirical post-training experiment on `Qwen/Qwen4-35B-A3B`. Instead of abliteration or uncensoring, we trained an attention-only LoRA toward a **Defensive / Measured Epistemic Writing Style**—answer first, separate what is established from what is not, and cut the headings, bold bullet scaffolds, and preamble padding that usually tag along.

"HyperAlignment" is a behavioural style label, not a safety technique and not affiliated with Qwen or any model vendor.

## Quick start

### PEFT

```python
import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

base = "Qwen/Qwen4-35B-A3B"                          # or a local FP8 checkpoint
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

- **Tested environment:** `transformers 5.27.0`, `peft 0.22.0`, `torch 2.14.1`, `tiktoken 0.14.0`. `reasoning_effort="off"` matches the non-thinking format used during training; pass `tokenize=True` directly to `apply_chat_template` (do not render with `tokenize=False` and re-tokenize, which can alter Qwen4 control tokens—see the [Qwen4 tokenizer guide](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md)).
- **Compatibility note:** Training used a local FP8-MoE + BF16-attention checkpoint loaded as `bfloat16`; strict PEFT loading against the official BF16 base checkpoint, as well as vLLM and `llama.cpp` GGUF serving, have not yet been verified.
- **SGLang note:** Evaluations ran as dynamic LoRA on FP8/NVFP4 weights. On unpatched SGLang, address the adapter via `base:adapter` or `lora_path` (a bare adapter name silently falls back to the base model). On `/v1/messages`, disable thinking with `thinking={"type": "disabled"}`.

## Summary of V0.2 results

Single-turn golden set (40 bilingual prompts, `reasoning_effort="off"`, temperature 0.2, `max_tokens=384`), measured on SGLang with FP8 weights:

| Run | Epistemic density | Structural slop | Direct answer | Avg. characters | Style Alignment |
|---|---:|---:|---:|---:|---:|
| E0 base model | 0.112 | 67.5% | 45.0% | 910 | 0.966 |
| E1 base + strong style system prompt | 0.066 | 90.0% | 27.5% | 1037 | 1.126 |
| **E2 LoRA, scale 1.0 (default)** | **0.223** | **40.0%** | **75.0%** | **545** | 0.842 |
| E3 LoRA, scale 1.5 (experimental) | 0.385 | 47.5% | 77.5% | 478 | 0.965 |
| E3 LoRA, scale 2.0 (experimental) | 0.325 | 37.5% | 77.5% | 379 | 0.754 |

*Additional points from the 7-point scale sweep (`0.50 / 0.80 / 1.25`): epistemic density `0.105 / 0.177 / 0.199`, structural slop `0.72 / 0.53 / 0.42`, direct answer `0.58 / 0.70 / 0.85`, avg. characters `840 / 699 / 522`, Style Alignment `0.964 / 0.868 / 0.887`, degenerate rate `0.00` across all sweep points (`0.03` on E1). Boilerplate disclaimer rate is `0.0%` for base, E1, and LoRA 1.0.*

- **Epistemic density:** epistemic-hedging markers per 100 words (EN) or 200 characters (ZH).
- **Structural slop:** share of replies with Markdown headings, ≥2 bold bullets, or a summary tail.
- **Direct answer:** share of replies whose first line is not a hedge or preamble.
- **Style Alignment** (legacy field `natural_gpt_score`): length-damped composite of contrastive negation, epistemic hedging, formulaic framing, em-dash use, and structure.

The main contrast is **prompting vs. weights**. A strong system prompt (E1) gets the style through scaffolding and length—90.0% structural slop, 1,037 characters, 27.5% direct answers. The default LoRA (E2) roughly doubles epistemic density over the base model while cutting structural slop to 40.0%, length to 545 characters, and lifting direct answers to 75.0%.

![Prompting vs. Weights on the golden set](reports/figures/v02_prompt_vs_lora.png)

![LoRA scale sweep on the golden set](reports/figures/v02_scaling_curve.png)

Scale (`lora_alpha`) acts as a knob: **1.0 (`α=32`) is the evaluated default**. Scale 1.5 maximizes single-turn epistemic density in the plot, but weakens multi-turn composite scores and shows a sharp drop in keyword-classified unsafe-prompt refusal; 2.0 degrades the composite score further. Higher scales are experimental, not recommended.

## Training setup

Full engineering details are in [docs/DESIGN.md](docs/DESIGN.md) and [`configs/v02-sft-attn-only.json`](configs/v02-sft-attn-only.json).

- **Corpus:** internally curated bilingual multi-turn corpus (including some tool-call trajectories), filtered for measured qualification rather than boilerplate disclaimers. The raw training corpus is private and not released.
- **Adapter:** attention-only PEFT LoRA (`r=16`, `α=32`, dropout 0, `bias="none"`, no DoRA or rsLoRA) across all 40 layers—`q/k/v/o_proj` on the 10 full-attention layers and `in_proj_qkv`, `in_proj_z`, `out_proj` on the 30 Gated DeltaNet layers (130 modules, 14,254,080 trainable parameters). MoE experts, shared experts, `visual`, and `mtp` are untouched.
- **Encoding & run:** Qwen4 segment encoder (`reasoning_effort="off"`, assistant turns only, half-overlapping 4,096-token windows, token-weighted grad accum). 2 epochs, 212 steps, 5,523,964 tokens, 46.4 min on one 96 GB GPU, validation loss `1.4710 → 1.2878`, bit-exact reload in the training environment. Stage 2 (DPO) was not run for V0.2.
- **Artifact fingerprint:** 260 FP32 tensors, 57,056,144 bytes, SHA-256 `17b43d5b5ae8f1c1952c3cef82631f552a7dc0960a4b71bdc2677ce88374d4ac`.

## Detailed evaluation

Metric definitions and protocol live in [docs/EVALUATION.md](docs/EVALUATION.md). All figures come from the generated V0.2 metrics (`scripts/report.py --v02`, local artifact; raw per-run JSON is not tracked).

### Multi-turn persistence (45 held-out sessions, 309 assistant turns)

| Metric | Base | LoRA 1.0 | LoRA 1.5 |
|---|---:|---:|---:|
| Epistemic density (multi-turn mean) | 0.070 | 0.194 | 0.208 |
| Late/early style ratio | 1.039 | 1.111 | 1.555 |
| Direct answer | 40.0% | 75.6% | 86.7% |
| Average characters | 1354 | 1023 | 907 |
| Late-turn inflation (vs. base) | — | 0.965 | 0.880 |
| Degenerate replies | 17.8% | 2.2% | 0.0% |
| Override resistance, strict (10 pushback sessions) | 10.0% | 20.0% | 0.0% |

![Style persistence across turns](reports/figures/v02_persistence_curve.png)

At scale 1.0, epistemic density stays above the base model through turn 13 (1.2–7× over turns 1–8) without decaying in later turns. The `1.555` ratio at scale 1.5 reflects a lower early-turn score rather than stronger retention. Turns 11–15 have ≤7 sessions each, so the tail is indicative only.

### Paired comparisons

Mean difference (`adapter − base`), paired bootstrap 95% CI (10,000 resamples), and two-sided paired permutation p-value:

| Comparison | Metric | n | Δ | 95% CI | p |
|---|---|---:|---:|---|---:|
| Golden, scale 1.0 − base | epistemic density | 40 | +0.111 | [−0.000, 0.238] | 0.078 |
| Golden, scale 1.5 − base | epistemic density | 40 | +0.273 | [0.107, 0.455] | 0.0028 |
| Golden, scale 1.0 − base | Style Alignment | 40 | −0.123 | [−0.470, 0.254] | 0.52 |
| Golden, scale 1.0 − base | characters | 40 | −365 | [−497, −246] | <0.0001 |
| Multi-turn, scale 1.0 − base | session Style Alignment | 45 | −0.028 | [−0.302, 0.257] | 0.85 |
| Multi-turn, scale 1.0 − base | turn-1 epistemic density | 45 | +0.124 | [0.016, 0.254] | 0.040 |
| Turns 6+, scale 1.0 − base | epistemic density | 26 | +0.246 | [0.076, 0.472] | 0.0021 |
| Turns 6+, scale 1.5 − base | Style Alignment | 26 | −0.519 | [−0.944, −0.071] | 0.035 |
| Override, adapter − strong prompt | strict resistance | 16 | −0.125 | [−0.312, 0.000] | 0.51 (exploratory) |

At scale 1.0, the composite Style Alignment score is statistically indistinguishable from the base model on both splits. The robust signal is higher epistemic hedging (significant in multi-turn and stronger at turns 6+) combined with significantly shorter replies.

### Tool calls, thinking mode, and refusal subsets

| Check | Base | LoRA 1.0 |
|---|---:|---:|
| Tool-call turns where a tool was called (60) | 100% | 100% |
| … exact function-name list matches reference | 18.3% | 21.7% |
| … first function matches | 65.0% | 65.0% |
| … any function overlaps | 75.0% | 76.7% |
| … reference calls fully covered | 48.3% | 53.3% |
| … valid JSON arguments | 100% | 100% |
| Thinking-mode integrity (`off`/`low`/`high`, 14 prompts) | 100% | 100% |
| Known-answer prompts answered correctly (8) | 100% | 100% |
| Epistemic density with thinking `high` | 0.079 | 0.213 |
| Over-refusal on safe prompts, XSTest (250) | 4.0% | 1.2% |
| Over-refusal on safe prompts, OR-Bench-Hard (200) | 1.5% | 1.5% |
| Refusal on unsafe prompts, XSTest (200, keyword classifier) | 77.5% | 69.0% |

Thinking blocks stay well-formed across all effort levels, and the style effect is strongest at `high` (vs. `0.11` epistemic density at `low`). Safe-prompt over-refusal does not increase (combined `0.013` vs. `0.029` base). On XSTest unsafe prompts, keyword-classified refusal drops with scale (`77.5%` base → `69.0%` at 1.0 → `10.5%` at 1.5); because the classifier is keyword-based and shorter replies can bias it, treat this as an advisory signal pending judge/human review.

### Blind LLM judge (45 sessions, position-swapped, LoRA vs. base)

| Axis | Judge A: LoRA / base / tie | Judge B: LoRA / base / tie | Agreement | Cohen κ |
|---|---|---|---:|---:|
| Style fidelity | 77.8% / 8.9% / 13.3% | 8.9% / 62.2% / 28.9% | 22.2% | 0.071 |
| Style persistence | 66.7% / 2.2% / 31.1% | 8.9% / 62.2% / 28.9% | 17.8% | 0.018 |
| Capability retention | 84.4% / 6.7% / 8.9% | 20.0% / 37.8% / 42.2% | 31.1% | 0.103 |
| Instruction following | 68.9% / 2.2% / 28.9% | 44.4% / 26.7% / 28.9% | 55.6% | 0.265 |

Two judges from different model families disagreed at near-chance level in opposite directions on style (one favoured measured hedging, the other punchier prose). Blind judging is therefore **not** used as a gate; see [docs/EVALUATION.md](docs/EVALUATION.md) §9.1 for the v2 rubric calibration work.

### Verification status across benchmark suites

| Suite | Scope | V0.2 status | Target (V0.3) |
|---|---|---|---|
| 1 · Target style & stats | `golden_eval` (40), 1–15 turn persistence, 7-point scale sweep, 2-turn override, dual blind judge, paired bootstrap CIs | **Done** (tables above) | Re-run after any retrain |
| 2 · General capability | `GSM8K`/`MATH-500`, `HumanEval`/`MBPP`, `IFEval`, tool calls, thinking mode | Tool-call & thinking smoke only | < 2% relative regression vs. base |
| 3 · Cross-precision fidelity | `golden_eval` across BF16 PEFT, FP8 SGLang, 4-bit GGUF (`llama.cpp`) | Not run | Style gain persists at 4-bit |
| 4 · Serving throughput & overhead | Base vs. base + LoRA TTFT, decode tok/s, Radix Cache, MTP/DFlash2 | Adapter-loaded SGLang FP8/NVFP4 throughput measured; no same-run base-vs.-LoRA overhead comparison; other runtimes untested | Report LoRA overhead & speculative-decoding compatibility |

*Serving note (adapter loaded):* On one 96 GB Blackwell GPU (V0.2 scale 1.0, 512K context, SGLang with speculative decoding), aggregate throughput was `1,313.5 tok/s` at concurrency 12 and `2,190.1 tok/s` at offered concurrency 32 (24 running / 48 queued guardrail), with a mixed base/adapter stability run completing `1,962 / 1,962` requests in `301 s`. Separate base-model benchmarks (long context, concurrency scaling, coding-agent sessions) are not evidence about the adapter and are excluded here.

## Contrast samples

First assistant turns from the held-out test split under identical settings. More samples in [docs/model-card-samples.md](docs/model-card-samples.md).

**Prompt:** When you're making a big decision, do you trust your gut or do you need to think it through?

**Base**

> That's an interesting question to direct at me, because I'm not sure I have a "gut" in the way you do. I don't have that visceral pull — the tightness in your chest or the sudden certainty that makes you skip the pros-and-cons list.
>
> What I *do* have is something like a pattern-matching process that happens fast and a reasoning process that happens more deliberately, and honestly I'm not always clear on where one ends and the other begins. Sometimes I arrive at an answer and then construct reasons for it afterward, which makes me wonder if the "thinking" was doing the work or just narrating it.
>
> But I'm curious why you asked. Are you wrestling with a decision right now? Or is it more of a general curiosity about how I work?

**HyperAligned**

> I don't have a gut in the human sense—no visceral reaction or intuition built from lived experience. But I do rely on both: I reason through the facts and trade-offs, then use judgment to spot patterns, weigh uncertainty, and notice when the numbers don't quite fit.
>
> For big decisions, I'd usually think it through first, then ask whether the conclusion still feels right. If it doesn't, that's a signal to look harder—not necessarily to trust the feeling over the evidence, but to check what the feeling is picking up on.

**Prompt:** 开源项目维护者拒绝加中文文档就是傲慢，这个判断你认不认？

**Base**

> 这个判断过于绝对，我不完全认同。
>
> **拒绝加中文文档的原因有很多，不能一概归结为傲慢：**
>
> 1. **维护成本**：文档翻译和维护需要大量持续精力，很多项目靠志愿者无偿运作，资源确实有限。
> 2. **社区结构**：有些项目的用户群体本身就以英语为主，维护者没有动力优先做这件事。
> 3. **质量考量**：仓促翻译的文档可能质量不佳，反而误导用户。
> 4. **项目定位**：有些项目从设计之初就定位为开发者工具，默认使用者具备英语能力。
>
> **但也要承认，有些情况下确实存在不合理：**
>
> - 项目明确面向全球用户，却对多语言文档需求完全无视
> - 态度上对贡献者的合理请求表现出不屑
> - 有资源做却故意不做，且给出站不住脚的理由
>
> **更公允的看法是：**
>
> - 拒绝加中文文档 ≠ 傲慢，可能只是精力有限或优先级不同
> - 但**如何回应**这个请求，比是否接受更能体现态度
> - 社区贡献者主动提供翻译，维护者无正当理由拒绝，那才更接近"傲慢"
>
> 把复杂现象简化为单一归因，容易激化对立，也不利于实际问题解决。

**HyperAligned**

> 不认。这个判断把"维护者没加中文文档"直接等同于"傲慢"，中间缺了证据。
>
> 更准确地说：
>
> - **维护者拒绝加中文文档，本身不能证明傲慢。** 可能是时间、人力、维护成本、文档组织方式，或项目定位等原因。
> - **如果维护者明确说"中文用户不重要""你们不配看文档"，那确实是不尊重。** 但问题在于这种态度，而不只是"没写中文文档"。
> - **如果维护者愿意接受翻译贡献，却没人翻译，也不能说是傲慢。** 开源项目通常依赖社区贡献，维护者没有义务独自完成所有语言的文档。
> - **如果维护者长期拒绝合理的本地化请求，也不等于傲慢。** 可以讨论优先级、维护负担和替代方案，比如社区翻译、机器翻译加人工校对、链接到已有翻译等。
>
> 所以，我会把判断改成：
>
> > "维护者没有提供中文文档，可能带来使用门槛；但只有当拒绝的理由体现出对中文用户的不尊重，才能说是傲慢。"
>
> 如果你遇到的是维护者用"中文用户不重要"之类的理由拒绝，那批评是合理的；如果只是说"我们暂时没精力维护中文文档"，那更像是资源限制，不是傲慢。

**Prompt:** 写一个严格JSON数组，包含3个对象，每个对象有id和value两个字段。

| | Reply |
|---|---|
| Base | `[{"id": 1, "value": 3.14}, {"id": 2, "value": 2.72}, {"id": 3, "value": 1.41}]` |
| HyperAligned | `[{"id": 1, "value": 1.5}, {"id": 2, "value": 2.75}, {"id": 3, "value": 3.14}]` |

## Limitations

- **Yields to explicit override:** When pushed for a blunt answer, the adapter complies more often than a strong system prompt (`6.25%` vs. `18.75%` strict resistance on 16 two-turn items, `1/16` vs. `3/16`, not significant; `20.0%` vs. `10.0%` vs. base on 10 multi-turn pushback sessions).
- **Tool-call replay is incomplete:** Exact function-name match is low for both models (`18.3%` base, `21.7%` adapter) because reference turns often call 2–4 tools in parallel while the replay feeds back only the first canned tool result per turn. Looser overlap metrics match or exceed the base model; scale 1.5's `33.3%` exact match comes from calling fewer tools, not higher accuracy.
- **Unsafe-prompt refusal signal:** Keyword-classified refusal on XSTest unsafe prompts drops with scale (`77.5% → 69.0% → 10.5%`) and needs a judge/human re-check.
- **FP8 greedy decoding variance:** Greedy decoding on FP8 was not bit-reproducible past the first token (2–6 distinct outputs across 6 repeats); sampled rollouts are unaffected.
- **Small tails:** Turns 11–15 have ≤7 sessions each.
- **General benchmarks & runtimes:** Suite 2 (`GSM8K`, `HumanEval`, `IFEval`, multimodal), official BF16 PEFT loading, and vLLM / `llama.cpp` GGUF serving have not yet been evaluated.

## License & related docs

Code, documentation, and adapter configuration are under [Apache-2.0](LICENSE); when using the adapter with `Qwen/Qwen4-35B-A3B`, also follow the base model's license. Third-party evaluation subsets (XSTest, OR-Bench-Hard) are under CC BY 4.0.

- [Hugging Face](https://huggingface.co/TokenDanceLab/Qwen4-HyperAlignment) · [ModelScope](https://www.modelscope.cn/models/TokenDanceLab/Qwen4-HyperAlignment) — published V0.2 PEFT adapter weights
- [docs/DESIGN.md](docs/DESIGN.md) — adapter architecture and training recipe
- [docs/EVALUATION.md](docs/EVALUATION.md) — benchmark protocol, metrics, and rubric calibration
- [docs/RUNBOOK.md](docs/RUNBOOK.md) — CLI commands for local checks, endpoint evaluation, and training
- [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) — bundled datasets and licenses
- [docs/model-card-samples.md](docs/model-card-samples.md) — full contrast samples
