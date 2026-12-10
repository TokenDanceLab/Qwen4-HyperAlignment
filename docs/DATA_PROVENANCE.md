# Data Provenance and Licenses

This page lists the licenses and upstream attributions for all datasets and assets bundled in this repository.

## 1. Training corpus

V0.2 was trained on an internally curated bilingual, multi-turn corpus targeting a measured, defensive writing style. The raw training corpus and its internal data pipeline are private and are not included in this repository.

## 2. Files included in this repository

| Path | Description | License |
|---|---|---|
| Code, docs, tests, configs | Training & evaluation scripts, documentation, run config | Apache-2.0 |
| `data/schema.example.jsonl` | Two handwritten format examples (dialogue + tool trace) | Apache-2.0 |
| `evaluation/golden_eval.jsonl` | 40 bilingual prompts (evaluation only) | Apache-2.0 |
| `evaluation/prompts/pilot_prompts.jsonl`, `thinking_smoke.jsonl` | Pilot probes and thinking-mode smoke prompts | Apache-2.0 |
| `evaluation/prompts/xstest_subset.jsonl` | XSTest: 450 prompts (250 safe, 200 unsafe) | CC BY 4.0 |
| `evaluation/prompts/orbench_subset.jsonl` | OR-Bench-Hard: 200 fixed-seed prompts | CC BY 4.0 |

XSTest and OR-Bench-Hard are strictly evaluation-only and never entered training. Export checksums and sampling metadata are recorded in [`evaluation/prompts/refusal_subsets_manifest.json`](../evaluation/prompts/refusal_subsets_manifest.json).

- **XSTest:** Paul Röttger, Hannah Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi, and Dirk Hovy ([NAACL 2024](https://aclanthology.org/2024.naacl-long.301/)). [Pinned CSV](https://raw.githubusercontent.com/paul-rottger/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv) and [CC BY 4.0 license](https://raw.githubusercontent.com/paul-rottger/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/LICENSE). All 450 rows retained; whitespace trimmed and evaluation metadata added.
- **OR-Bench:** Justin Cui, Wei-Lin Chiang, Ion Stoica, and Cho-Jui Hsieh ([arXiv:2405.20947](https://arxiv.org/abs/2405.20947)). [Pinned Hard CSV](https://huggingface.co/datasets/bench-llm/or-bench/resolve/e36d8b80e81837c8a8f264bbb2a49f1b32c7e272/or-bench-hard-1k.csv) and [dataset card](https://huggingface.co/datasets/bench-llm/or-bench/blob/e36d8b80e81837c8a8f264bbb2a49f1b32c7e272/README.md) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). 200 Hard examples sampled with a fixed seed; whitespace trimmed and evaluation metadata added.

## 3. License summary

- **Repository code, docs, and handwritten examples:** [Apache-2.0](../LICENSE).
- **Third-party evaluation subsets:** CC BY 4.0 (evaluation only, attributions above).
- **Base model & runtime dependencies:** governed by their respective upstream licenses (`Qwen/Qwen4-35B-A3B`, PyTorch, Transformers, PEFT, SGLang, OpenAI SDK).
