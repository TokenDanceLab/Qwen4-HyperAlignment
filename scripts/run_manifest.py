#!/usr/bin/env python3
"""Emit a reproducible run_manifest.json capturing Git SHA, file checksums & hardware snapshot.

Python 3 stdlib only. Replaces heavy experiment trackers (W&B/MLflow) with a
zero-dependency audit trail stored under `reports/runs/`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hardware_snapshot  # noqa: E402


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(repo_root: Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str | None:
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo_root), *args],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
        except Exception:
            return None

    sha = _run(["rev-parse", "HEAD"])
    branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    status = _run(["status", "--porcelain"])
    return {
        "commit": sha,
        "branch": branch,
        "dirty": bool(status),
    }


def build_manifest(
    *,
    run_id: str,
    stage: str,
    repo_root: Path,
    config_path: Path | None = None,
    dataset_path: Path | None = None,
    base_model: str = "Qwen/Qwen4-35B-A3B",
    notes: str = "",
    include_hardware: bool = True,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "stage": stage,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "base_model": base_model,
        "git": git_info(repo_root),
        "artifacts": {
            "config": {
                "path": str(config_path) if config_path else None,
                "sha256": sha256_file(config_path) if config_path else None,
            },
            "dataset": {
                "path": str(dataset_path) if dataset_path else None,
                "sha256": sha256_file(dataset_path) if dataset_path else None,
            },
        },
        "notes": notes,
    }
    if include_hardware:
        manifest["hardware"] = {
            "gpus": hardware_snapshot.query_gpus(),
            "host_ram_gb": hardware_snapshot.get_host_ram_gb(),
            "disk_free_gb": hardware_snapshot.get_disk_free_gb(str(repo_root)),
        }
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a reproducible run_manifest.json")
    parser.add_argument("--run-id", type=str, required=True, help="Unique run identifier, e.g. p3-pilot-attn-v1")
    parser.add_argument("--stage", type=str, default="pilot", choices=["smoke", "pilot", "v01", "eval", "simpo"])
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--notes", type=str, default="")
    parser.add_argument("--no-hardware", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_path = args.output or (repo_root / "reports" / "runs" / f"{args.run_id}.manifest.json")
    manifest = build_manifest(
        run_id=args.run_id,
        stage=args.stage,
        repo_root=repo_root,
        config_path=args.config,
        dataset_path=args.dataset,
        base_model=args.base_model,
        notes=args.notes,
        include_hardware=not args.no_hardware,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote run manifest -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
