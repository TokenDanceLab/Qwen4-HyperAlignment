#!/usr/bin/env python3
"""Create LoRA scale variants of a converted SGLang adapter by editing `lora_alpha`.

SGLang computes LoRA scaling as `lora_alpha / r` (`sglang/srt/lora/lora.py`), so a scale of `s`
relative to the trained adapter is the same weights with `lora_alpha = base_alpha * s`. The
weight file is hard-linked, so every variant costs no extra disk space and the variants can be
mounted side by side (`--lora-paths name=dir,...`) to sweep Alignment Intensity in one server.

    python scripts/make_scaled_lora.py --src outputs/v02_sft/sglang_adapter \
        --dst-root outputs/v02_sft/scales --scales 0.5,0.75,1.25,1.5,2.0

Python 3 stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"


def make_variant(src: Path, dst: Path, scale: float) -> dict[str, Any]:
    """Write one scaled variant into `dst`; returns a summary row."""
    cfg = json.loads((src / CONFIG).read_text(encoding="utf-8"))
    base_alpha = cfg.get("lora_alpha")
    rank = cfg.get("r")
    if not isinstance(base_alpha, (int, float)) or not isinstance(rank, (int, float)) or rank <= 0:
        raise ValueError(f"{src / CONFIG} lacks numeric lora_alpha / r")
    if scale <= 0:
        raise ValueError("scale must be positive")
    dst.mkdir(parents=True, exist_ok=True)
    cfg["lora_alpha"] = round(float(base_alpha) * scale, 6)
    (dst / CONFIG).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    dst_weights = dst / WEIGHTS
    if dst_weights.exists():
        dst_weights.unlink()
    try:
        os.link(src / WEIGHTS, dst_weights)
        linked = True
    except OSError:  # different filesystem: fall back to a copy
        shutil.copy2(src / WEIGHTS, dst_weights)
        linked = False
    return {
        "scale": scale,
        "path": str(dst),
        "lora_alpha": cfg["lora_alpha"],
        "r": rank,
        "effective_scaling": round(cfg["lora_alpha"] / rank, 6),
        "hardlinked": linked,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Create LoRA scale variants for SGLang by editing lora_alpha")
    ap.add_argument("--src", type=Path, required=True, help="Converted SGLang adapter directory")
    ap.add_argument("--dst-root", type=Path, required=True, help="Directory to create scale_<s> variants in")
    ap.add_argument("--scales", type=str, required=True, help="Comma-separated scales relative to the trained adapter")
    args = ap.parse_args()

    if not (args.src / WEIGHTS).is_file() or not (args.src / CONFIG).is_file():
        raise SystemExit(f"{args.src} must contain {WEIGHTS} and {CONFIG}")
    scales = [float(s.strip()) for s in args.scales.split(",") if s.strip()]
    rows = [make_variant(args.src, args.dst_root / f"scale_{s:.2f}", s) for s in scales]
    for row in rows:
        print(
            f"[scale {row['scale']:.2f}] {row['path']} lora_alpha={row['lora_alpha']} "
            f"r={row['r']} scaling={row['effective_scaling']} hardlinked={row['hardlinked']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
