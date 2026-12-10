#!/usr/bin/env python3
"""Validate HyperAlignment JSONL datasets (V1 + V2 multi-turn & tool_calls).

Python 3 stdlib only. Checks:
  - Required schema & provenance fields
  - Role alternation, tool_calls <-> tool_call_id linkage, and multi-turn completeness
  - Prompt dedup, cross-split prompt leakage, and cross-split scenario_family leakage
  - Public-release eligibility (`--require-release-eligible`, `--export-release`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

VALID_BEHAVIORS = {f"B{i:02d}" for i in range(1, 11)}
VALID_INTENSITIES = {"low", "medium", "high", "extreme"}
VALID_SPLITS = {"pilot", "train", "val", "test"}
VALID_QUALITY = {"draft", "reviewed", "verified", "rejected"}
VALID_ROLES = {"system", "user", "assistant", "tool"}
REQUIRED_FIELDS = {
    "id",
    "lang",
    "domain",
    "behavior",
    "intensity",
    "messages",
    "source",
    "license",
    "author_or_generator",
    "generator_version",
    "release_eligible",
    "quality_status",
    "split",
}

# SPDX-style identifiers accepted for a public release (compared lower-case).
OPEN_LICENSES = {
    "apache-2.0",
    "mit",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc0-1.0",
    "cc-by-4.0",
}
# Rows produced by a teacher API are outputs of that teacher; their terms decide whether
# they may be published, so a releasable row must record the per-row basis.
TEACHER_SOURCES = {"api_distill"}


def release_blockers(row: dict[str, Any]) -> list[str]:
    """Reasons this row may not enter a public release (empty list = releasable).

    The `release_eligible` flag alone is not trusted, because a producer script can set it on
    any row: a releasable row must also carry an approved open license, and an API-distilled
    row must record the upstream-license basis that was confirmed for it in `license_evidence`.
    This is the single release rule; `--require-release-eligible` and `--export-release` apply
    the same function.
    """
    blockers: list[str] = []
    if row.get("release_eligible") is not True:
        blockers.append("release_eligible is false")
    if str(row.get("license", "")).strip().lower() not in OPEN_LICENSES:
        blockers.append(f"license '{row.get('license')}' is not an approved open license")
    if str(row.get("source", "")) in TEACHER_SOURCES and not str(row.get("license_evidence") or "").strip():
        blockers.append("API-distilled row has no per-row license_evidence")
    return blockers



def normalize_prompt(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[\s\W_]+", " ", text, flags=re.UNICODE)
    return text.strip()


def validate_file(
    path: Path,
    *,
    require_release_eligible: bool = False,
    allow_system_prompt: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    prompt_to_splits: dict[str, set[str]] = defaultdict(set)
    family_to_splits: dict[str, set[str]] = defaultdict(set)
    prompt_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    behavior_counts: Counter[str] = Counter()
    release_counts: Counter[bool] = Counter()
    tool_call_rows = 0
    stale_keep_system = 0
    total_rows = 0

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            total_rows += 1
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"L{line_no}: invalid JSON: {exc}")
                continue

            if not isinstance(row, dict):
                errors.append(f"L{line_no}: row must be a JSON object")
                continue

            missing = sorted(REQUIRED_FIELDS - set(row.keys()))
            if missing:
                errors.append(f"L{line_no}: missing required fields: {missing}")
                continue

            row_id = str(row["id"])
            if row_id in seen_ids:
                errors.append(f"L{line_no}: duplicate id '{row_id}'")
            seen_ids.add(row_id)

            behaviors = row["behavior"]
            if not isinstance(behaviors, list) or not behaviors:
                errors.append(f"L{line_no} ({row_id}): behavior must be a non-empty list")
            else:
                bad_b = [b for b in behaviors if b not in VALID_BEHAVIORS]
                if bad_b:
                    errors.append(f"L{line_no} ({row_id}): invalid behavior tags {bad_b}")
                for b in behaviors:
                    behavior_counts[b] += 1

            if row["intensity"] not in VALID_INTENSITIES:
                errors.append(f"L{line_no} ({row_id}): invalid intensity '{row['intensity']}'")

            split = row["split"]
            if split not in VALID_SPLITS:
                errors.append(f"L{line_no} ({row_id}): invalid split '{split}'")
            split_counts[split] += 1

            if row["quality_status"] not in VALID_QUALITY:
                errors.append(f"L{line_no} ({row_id}): invalid quality_status '{row['quality_status']}'")

            if not isinstance(row["release_eligible"], bool):
                errors.append(f"L{line_no} ({row_id}): release_eligible must be boolean")
            else:
                release_counts[row["release_eligible"]] += 1
                if require_release_eligible:
                    for reason in release_blockers(row):
                        errors.append(f"L{line_no} ({row_id}): {reason}")

            lang_counts[str(row["lang"])] += 1

            messages = row["messages"]
            if not isinstance(messages, list) or len(messages) < 2:
                errors.append(f"L{line_no} ({row_id}): messages must have at least 2 turns")
                continue

            has_system = any(m.get("role") == "system" for m in messages if isinstance(m, dict))
            concise_agent_sys = bool(row.get("keep_system_prompt")) and bool(row.get("has_tool_calls"))
            # Legacy rows can still claim a system prompt that was already stripped; counted, not an error.
            if row.get("keep_system_prompt") and not has_system:
                stale_keep_system += 1
            if has_system and not allow_system_prompt and not concise_agent_sys and split in {"train", "pilot"}:
                errors.append(
                    f"L{line_no} ({row_id}): training split should not rely on system prompt "
                    "(the split step strips it unless keep_system_prompt and has_tool_calls)"
                )

            first_user = None
            has_assistant = False
            pending_tool_ids: set[str] = set()
            row_has_tools = False
            prose_asst_turns = 0

            for idx, msg in enumerate(messages):
                if not isinstance(msg, dict) or "role" not in msg:
                    errors.append(f"L{line_no} ({row_id}): malformed message at index {idx}")
                    continue
                role = msg["role"]
                if role not in VALID_ROLES:
                    errors.append(f"L{line_no} ({row_id}): invalid role '{role}' at index {idx}")
                    continue

                tool_calls = msg.get("tool_calls")
                content = msg.get("content")
                has_tc = role == "assistant" and isinstance(tool_calls, list) and len(tool_calls) > 0

                if has_tc:
                    row_has_tools = True
                    for tc in tool_calls:
                        if not isinstance(tc, dict) or not tc.get("id") or not isinstance(tc.get("function"), dict):
                            errors.append(f"L{line_no} ({row_id}): malformed tool_call at index {idx}")
                        else:
                            pending_tool_ids.add(str(tc["id"]))
                else:
                    if not isinstance(content, str) or not content.strip():
                        errors.append(f"L{line_no} ({row_id}): empty message content at index {idx}")

                if role == "tool":
                    tcid = str(msg.get("tool_call_id", ""))
                    if not tcid or tcid not in pending_tool_ids:
                        errors.append(f"L{line_no} ({row_id}): unmatched tool_call_id '{tcid}' at index {idx}")
                    else:
                        pending_tool_ids.discard(tcid)

                if role == "user" and first_user is None and isinstance(content, str):
                    first_user = content
                if role == "assistant":
                    has_assistant = True
                    if isinstance(content, str) and content.strip():
                        prose_asst_turns += 1

            if pending_tool_ids:
                errors.append(f"L{line_no} ({row_id}): unfulfilled tool_call_ids {sorted(pending_tool_ids)}")
            if row_has_tools:
                tool_call_rows += 1

            if not first_user or not has_assistant:
                errors.append(f"L{line_no} ({row_id}): must contain both user and assistant messages")
                continue

            target_turns = row.get("target_turns")
            if isinstance(target_turns, int) and target_turns > 1 and prose_asst_turns < target_turns:
                errors.append(
                    f"L{line_no} ({row_id}): incomplete trajectory ({prose_asst_turns}/{target_turns} turns)"
                )

            norm = normalize_prompt(first_user)
            prompt_counts[norm] += 1
            prompt_to_splits[norm].add(split)
            if row.get("scenario_family"):
                family_to_splits[str(row["scenario_family"])].add(split)

    for norm, splits in prompt_to_splits.items():
        if len(splits) > 1:
            errors.append(f"cross-split prompt leakage ({sorted(splits)}): '{norm[:80]}'")

    for fam, splits in family_to_splits.items():
        if len(splits) > 1:
            errors.append(f"cross-split scenario_family leakage ({sorted(splits)}): '{fam}'")

    dup_prompts = [p for p, c in prompt_counts.items() if c > 1]
    for p in dup_prompts:
        errors.append(f"duplicate normalized prompt (count={prompt_counts[p]}): '{p[:80]}'")

    summary = {
        "file": str(path),
        "total_rows": total_rows,
        "tool_call_rows": tool_call_rows,
        "splits": dict(split_counts),
        "langs": dict(lang_counts),
        "behaviors": dict(sorted(behavior_counts.items())),
        "release_eligible": {"true": release_counts[True], "false": release_counts[False]},
        "keep_system_prompt_stale": stale_keep_system,
        "error_count": len(errors),
    }
    return errors, summary


def export_release(
    path: Path, out_dir: Path, *, allow_system_prompt: bool = False
) -> tuple[list[str], dict[str, Any]]:
    """Write the releasable rows of a dataset to a public release directory.

    Rows that `release_blockers` rejects never reach the directory: they are dropped and counted.
    Any other validation error (schema, tool-call linkage, leakage, duplicates) aborts the export
    with nothing written, and a file with no releasable row exports nothing at all. The export
    keeps the source file name; a sidecar `<name>.release.json` records the exported row count,
    the dropped row count, the SHA-256 and the licenses so the published file can be traced back
    to the validated input.
    """
    errors, summary = validate_file(path, allow_system_prompt=allow_system_prompt)
    if errors:
        return errors, summary

    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / path.name
    digest = hashlib.sha256()
    licenses: Counter[str] = Counter()
    count = dropped = 0
    with path.open("r", encoding="utf-8") as src, dest.open("w", encoding="utf-8", newline="\n") as out:
        for raw in src:
            if not raw.strip():
                continue
            row = json.loads(raw)
            if release_blockers(row):
                dropped += 1
                continue
            line = json.dumps(row, ensure_ascii=False) + "\n"
            out.write(line)
            digest.update(line.encode("utf-8"))
            licenses[str(row.get("license", ""))] += 1
            count += 1
    if count == 0:
        dest.unlink(missing_ok=True)
        return ["no releasable rows: every row is blocked by the release gate"], summary

    sidecar = {
        "source": str(path),
        "file": dest.name,
        "count": count,
        "dropped_ineligible": dropped,
        "sha256": digest.hexdigest(),
        "licenses": dict(sorted(licenses.items())),
    }
    (out_dir / f"{path.name}.release.json").write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = dict(summary, exported=count, dropped_ineligible=dropped, export_path=str(dest))
    return [], summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate HyperAlignment JSONL dataset (V1 + V2)")
    parser.add_argument("path", type=Path, help="Path to JSONL dataset file")
    parser.add_argument("--require-release-eligible", action="store_true")
    parser.add_argument(
        "--export-release",
        type=Path,
        default=None,
        metavar="DIR",
        help="Write the rows that pass the release gate to DIR; blocked rows are dropped and counted, "
        "and any other validation error aborts the export",
    )
    parser.add_argument("--allow-system-prompt", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    if not args.path.exists():
        print(f"ERROR: file not found: {args.path}", file=sys.stderr)
        return 2

    if args.export_release is not None:
        errors, summary = export_release(
            args.path, args.export_release, allow_system_prompt=args.allow_system_prompt
        )
    else:
        errors, summary = validate_file(
            args.path,
            require_release_eligible=args.require_release_eligible,
            allow_system_prompt=args.allow_system_prompt,
        )

    if args.as_json:
        print(json.dumps({"summary": summary, "errors": errors}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if errors:
            print("\nValidation FAILED:")
            for err in errors:
                print(f"  - {err}")
        else:
            print("\nValidation PASSED.")
            if args.export_release is not None:
                print(
                    f"Exported {summary['exported']} releasable row(s) to {summary['export_path']} "
                    f"(dropped {summary['dropped_ineligible']} blocked row(s))."
                )

    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
