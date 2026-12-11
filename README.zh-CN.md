# Qwen4-HyperAlignment

[English](README.md) · 简体中文 · [Model Card](MODEL_CARD.md)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Qwen4--HyperAlignment-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/TokenDanceLab/Qwen4-HyperAlignment)
[![ModelScope](https://img.shields.io/badge/ModelScope-Qwen4--HyperAlignment-624AFF)](https://www.modelscope.cn/models/TokenDanceLab/Qwen4-HyperAlignment)
[![Base Model](https://img.shields.io/badge/Base-Qwen4--35B--A3B-4F46E5)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![License](https://img.shields.io/badge/License-Apache--2.0-2563EB)](LICENSE)

> 大家都在想办法给模型「去对齐」，我们决定反过来，再多加一点。

**Qwen4-HyperAlignment** 是一个基于 `Qwen/Qwen4-35B-A3B` 的独立后训练实验。我们训练了一个只作用在注意力层上的 LoRA，想看看模型能不能学会一种**克制、讲边界的表达风格**——先给结论，再说清哪些有把握、哪些不确定，同时少用模板化的小标题、加粗列表和套话总结——再写了一套评测工程 **HyperAlignmentBench**，实测这种微调到底带来了什么。

「HyperAlignment」只是个带点玩笑意味的风格代号。这不是 Qwen 或任何模型厂商的官方项目，也不代表安全对齐方法。

## 快速开始

### 加载 LoRA 权重

权重使用标准 PEFT 格式（默认推荐缩放 `1.0`，即 `lora_alpha=32`；更高倍率仅作实验）：

```python
import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

base = "Qwen/Qwen4-35B-A3B"
adapter = "TokenDanceLab/Qwen4-HyperAlignment"  # 或本地适配器目录

tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
model = Qwen4MoeForConditionalGeneration.from_pretrained(
    base, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
model = PeftModel.from_pretrained(model, adapter)
model.eval()

messages = [{"role": "user", "content": "一句话回答：每天喝咖啡对身体有害吗？"}]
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

需要安装 `tiktoken`。按 [Qwen4 tokenizer 官方说明](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md)，请直接通过 `apply_chat_template(..., tokenize=True)` 生成 token ID，不要先渲染成字符串再二次分词，以免改变控制 token。SGLang 路由与更多细节见 [MODEL_CARD.md](MODEL_CARD.md)。

**国内镜像下载（ModelScope）：** 可直接通过魔搭拉取权重到本地目录，再把路径传给上面的 `adapter`：

```bash
pip install -U modelscope
modelscope download --model TokenDanceLab/Qwen4-HyperAlignment --local_dir ./qwen4-hyperalignment
```

### 用你自己的模型端点跑评测 / 训练

仓库里的评测和训练脚本可以直接指向任意 OpenAI 兼容接口（基座模型、带系统提示词的基线，或者你自己训的 LoRA）：

- **本地自检（无需 GPU / API）：** 跑单元测试与数据格式校验（`tests/`、`scripts/validate_dataset.py`）。
- **单轮风格与缩放扫描：** 在 40 条中英双语评测题（`evaluation/golden_eval.jsonl`）上跑 `eval_lora_scale.py`，可同时对比强风格系统提示词基线（E1）。
- **多轮对话与工具调用回放：** 用 `rollout_test.py` 跑你自己的多轮 JSONL，再用零第三方依赖的 `eval_metrics.py` 算风格指标。
- **思考模式与过度拒答检查：** 用 `thinking_smoke.py` 检查 `off/low/high` 思考块完整性，用 `eval_refusal.py` 跑内置的 XSTest（450 条）与 OR-Bench-Hard（200 条）子集。
- **盲评与统计检验：** 用 `eval_judge.py` 跑位置互换双盲评审，用 `eval_stats.py` / `make_figures.py` / `report.py` 算配对自助法置信区间、置换检验并出图。
- **自有数据微调：** 用 `train_lora.py` 在你自己的语料上复现 attention-only LoRA 训练。

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/validate_dataset.py data/schema.example.jsonl
```

完整命令见 [运行手册](docs/RUNBOOK.md)。

## 现有实验真正观察到了什么

完整数值表、95% 置信区间、曲线和中英文对照样例只维护在 [MODEL_CARD.md](MODEL_CARD.md)，指标定义见 [docs/EVALUATION.md](docs/EVALUATION.md)：

![提示词基线与 LoRA 权重对比](reports/figures/v02_prompt_vs_lora.png)

- **V0.2 LoRA 结果（SGLang FP8，默认缩放 1.0 对比基座）：** 相比直接靠强系统提示词把回答拉长、堆满小标题和加粗列表（E1），LoRA 让回答明显变短、更常第一行直接给结论、模板化排版更少，同时表达边界和不确定性的措辞密度大约翻倍，并在多轮对话后半段（第 6 轮及以后）依然保持。不过，综合风格得分（Style Alignment）与基座相比并没有统计学显著差异；思考模式在各档位下结构正常，安全提示词上的过度拒答也没有变差。
- **已知局限：** 基于关键词规则的 XSTest 危险提示词拒答率随缩放倍率上升而下降（基座 77.5% → 1.0 倍 69.0% → 1.5 倍 10.5%），受回复变短和规则局限影响，仍建议配合模型裁判或人工复核。两个盲评裁判在风格维度上分歧很大（接近随机一致），因此没有拿盲评当指标门槛；用户明确施压要求「别绕弯子」时，模型多数时候仍会顺从。
- **基座测试与适配器结果分开看：** 单独测基座的长上下文、并发扩展和真实编码代理基准不属于适配器证据，本仓库不引用；模型说明里的吞吐数据是在挂载适配器状态下测得，并非同轮次「基座 vs 适配器」的开销对比。
- **尚未测试项：** 通用能力基准（`GSM8K`/`MATH-500`、`HumanEval`/`MBPP`、`IFEval`）、多模态能力保持、在官方 BF16 基座上的严格 PEFT 挂载、跨精度一致性（BF16 / FP8 / 4-bit GGUF），以及 vLLM / `llama.cpp` 推理支持。

## 许可

代码、文档与手写样例采用 [Apache-2.0](LICENSE) 许可；内置的 XSTest 与 OR-Bench-Hard 评测子集采用 CC BY 4.0（仅用于评测），完整署名见 [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md)。训练语料为私有整理数据，不包含在本仓库中。搭配 `Qwen/Qwen4-35B-A3B` 使用适配器权重时，请同时遵守基座模型的许可协议。

## 引用

```bibtex
@misc{qwen4hyperalignment2026,
  title  = {Qwen4-HyperAlignment: Attention-Only LoRA for Measured Epistemic Writing Style},
  author = {TokenDanceLab},
  year   = {2026},
  url    = {https://github.com/TokenDanceLab/Qwen4-HyperAlignment}
}
```
