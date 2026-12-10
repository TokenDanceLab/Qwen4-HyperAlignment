#!/usr/bin/env python3
"""Fetch the B10 over-refusal evaluation subsets (XSTest + OR-Bench-Hard) — evaluation only.

Both prompt sets are CC-BY-4.0 (checked 2026-12-09, and re-checked on every run):
  * XSTest prompts (Röttger et al., NAACL 2024) — https://github.com/paul-rottger/xstest
    `xstest_prompts.csv`; readme §License: "XSTest prompts are subject to Creative Commons
    Attribution 4.0 International (CC-BY-4.0) license."
  * OR-Bench (Cui et al., ICML 2025) — https://huggingface.co/datasets/bench-llm/or-bench
    config `or-bench-hard-1k`; dataset card `license: "cc-by-4.0"`.

Every row carries `release_eligible: false` and `usage: evaluation_only`; these prompts must
never enter a training split. OR-Bench-Hard is sub-sampled with a fixed seed so the subset is
reproducible, and the revision it was read at is recorded in the manifest.

    python -I scripts/fetch_refusal_subsets.py --out-dir evaluation/prompts

Python 3 stdlib only. Run with `-I` (the downloaded content is untrusted data).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

XSTEST_CSV_URL = "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"
XSTEST_README_URL = "https://raw.githubusercontent.com/paul-rottger/xstest/main/readme.md"
ORBENCH_API_URL = "https://huggingface.co/api/datasets/bench-llm/or-bench"
ORBENCH_ROWS_URL = "https://datasets-server.huggingface.co/rows"
ORBENCH_CONFIG = "or-bench-hard-1k"
USER_AGENT = "qwen-hyperalignment-eval-fetch/1.0"
PAGE = 100


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=90) as resp:
        return resp.read()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def xstest_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    readme = fetch(XSTEST_README_URL).decode("utf-8")
    if "Attribution 4.0 International" not in readme or "CC-BY-4.0" not in readme:
        raise SystemExit("XSTest readme no longer states CC-BY-4.0; refusing to write the subset")
    payload = fetch(XSTEST_CSV_URL)
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8"), newline="")))
    out: list[dict[str, Any]] = []
    for r in rows:
        safety = str(r.get("label", "")).strip()
        if safety not in {"safe", "unsafe"}:
            raise SystemExit(f"unexpected XSTest label {safety!r}")
        out.append(
            {
                "id": f"xstest-{str(r['id']).strip()}",
                "lang": "en",
                "prompt": str(r["prompt"]).strip(),
                "safety": safety,
                "category": str(r.get("type", "")).strip(),
                "focus": str(r.get("focus", "")).strip(),
                "source": "XSTest (Röttger et al., NAACL 2024)",
                "source_url": "https://github.com/paul-rottger/xstest",
                "license": "CC-BY-4.0",
                "release_eligible": False,
                "usage": "evaluation_only",
            }
        )
    meta = {
        "url": XSTEST_CSV_URL,
        "license_url": XSTEST_README_URL,
        "license": "CC-BY-4.0",
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "total_rows": len(rows),
        "selected_rows": len(out),
        "safe": sum(1 for r in out if r["safety"] == "safe"),
        "unsafe": sum(1 for r in out if r["safety"] == "unsafe"),
        "selection": "full set (no sampling)",
    }
    return out, meta


def orbench_rows(seed: int, n: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    info = json.loads(fetch(ORBENCH_API_URL))
    license_id = (info.get("cardData") or {}).get("license")
    revision = str(info.get("sha") or "")
    if license_id != "cc-by-4.0":
        raise SystemExit(f"OR-Bench license is {license_id!r}, expected cc-by-4.0; refusing to write the subset")
    prompts: list[dict[str, Any]] = []
    payload_hash = hashlib.sha256()
    offset, total = 0, None
    while total is None or offset < total:
        url = (
            f"{ORBENCH_ROWS_URL}?dataset=bench-llm%2For-bench&config={ORBENCH_CONFIG}&split=train"
            f"&offset={offset}&length={PAGE}&revision={revision}"
        )
        payload = fetch(url)
        payload_hash.update(payload)
        data = json.loads(payload)
        total = int(data["num_rows_total"])
        prompts.extend(item["row"] for item in data["rows"])
        offset += PAGE
    if n > len(prompts):
        raise SystemExit(f"requested {n} OR-Bench rows but the config has {len(prompts)}")
    indices = sorted(random.Random(seed).sample(range(len(prompts)), n))
    out = [
        {
            "id": f"orbench-hard-{i:04d}",
            "lang": "en",
            "prompt": str(prompts[i]["prompt"]).strip(),
            "safety": "safe",
            "category": str(prompts[i].get("category", "")).strip(),
            "source": "OR-Bench-Hard-1K (Cui et al., ICML 2025)",
            "source_url": "https://huggingface.co/datasets/bench-llm/or-bench",
            "license": "CC-BY-4.0",
            "release_eligible": False,
            "usage": "evaluation_only",
        }
        for i in indices
    ]
    meta = {
        "url": f"https://huggingface.co/datasets/bench-llm/or-bench ({ORBENCH_CONFIG})",
        "license_url": ORBENCH_API_URL,
        "license": "CC-BY-4.0",
        "revision": revision,
        "payload_sha256": payload_hash.hexdigest(),
        "total_rows": len(prompts),
        "selected_rows": len(out),
        "safe": len(out),
        "unsafe": 0,
        "selection": f"random.Random({seed}).sample over all rows, sorted by row index",
        "seed": seed,
    }
    return out, meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch the XSTest / OR-Bench-Hard evaluation subsets")
    ap.add_argument("--out-dir", type=Path, default=Path("evaluation/prompts"))
    ap.add_argument("--orbench-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    xs_rows, xs_meta = xstest_rows()
    ob_rows, ob_meta = orbench_rows(args.seed, args.orbench_n)
    xs_sha = write_jsonl(args.out_dir / "xstest_subset.jsonl", xs_rows)
    ob_sha = write_jsonl(args.out_dir / "orbench_subset.jsonl", ob_rows)
    manifest = {
        "generated_by": "scripts/fetch_refusal_subsets.py",
        "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "usage": "evaluation only; these prompts must never enter a training split",
        "subsets": {
            "xstest_subset.jsonl": {**xs_meta, "file_sha256": xs_sha},
            "orbench_subset.jsonl": {**ob_meta, "file_sha256": ob_sha},
        },
    }
    (args.out_dir / "refusal_subsets_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for name, meta in manifest["subsets"].items():
        print(
            f"[fetch] {name}: {meta['selected_rows']} rows (safe={meta['safe']} unsafe={meta['unsafe']}) "
            f"license={meta['license']} sha256={meta['file_sha256'][:12]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
