#!/usr/bin/env python3
"""Shared helpers for the scripts that talk to an OpenAI-compatible model endpoint.

Python 3 standard library, plus the OpenAI SDK (see requirements.txt) for the client itself.

  - ``build_openai_client``  construct the SDK client; credentials are passed in by the caller
  - ``load_done_ids``       ids already present in a JSONL output file, for resume
  - ``RateLimiter``         thread-safe minimum-interval pacer
  - ``generate_turn``       one text-only model call (Responses API, Chat Completions API, or
                            automatic fallback) with pacing and 429 / 5xx backoff

No training data, prompts or credentials live in this module.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Upstream transient errors: back off and retry instead of failing the whole run.
TRANSIENT_STATUS = {500, 502, 503, 504, 524}


def _transient_wait(attempt: int) -> float:
    return min(20.0 * (attempt + 1), 90.0)


class RateLimiter:
    """Thread-safe minimum-interval rate pacer."""

    def __init__(self, rpm: float) -> None:
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_time = 0.0

    def wait(self) -> None:
        if self.interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next_time:
                sleep_for = self._next_time - now
                self._next_time += self.interval
            else:
                sleep_for = 0.0
                self._next_time = now + self.interval
        if sleep_for > 0:
            time.sleep(sleep_for)


def load_done_ids(output_path: Path) -> set[str]:
    """Ids already written to a JSONL output; unreadable lines are ignored."""
    done: set[str] = set()
    if not output_path.exists():
        return done
    with output_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(str(json.loads(line)["id"]))
            except Exception:
                continue
    return done


def build_openai_client(base_url: str, api_key: str, timeout: int, max_retries: int) -> Any:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "OpenAI Python SDK is required. Install it with: pip install -r requirements.txt"
        ) from exc

    return OpenAI(
        api_key=api_key,
        base_url=base_url or None,
        timeout=timeout,
        max_retries=max_retries,
    )


def _usage_to_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return usage
    if hasattr(usage, "model_dump"):
        try:
            return usage.model_dump(exclude_none=True)
        except Exception:
            pass
    return {k: v for k, v in vars(usage).items() if not k.startswith("_") and v is not None}


def _extract_responses_text(resp: Any) -> str:
    text = getattr(resp, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    chunks: list[str] = []
    for item in getattr(resp, "output", None) or []:
        item_type = getattr(item, "type", None) or (item.get("type") if isinstance(item, dict) else None)
        if item_type != "message":
            continue
        content_list = getattr(item, "content", None) or (item.get("content") if isinstance(item, dict) else [])
        for part in content_list or []:
            part_text = getattr(part, "text", None) or (part.get("text") if isinstance(part, dict) else None)
            if isinstance(part_text, str):
                chunks.append(part_text)
    return "\n".join(c for c in chunks if c).strip()


def _extract_chat_text(resp: Any) -> str:
    choices = getattr(resp, "choices", None) or []
    if not choices:
        return ""
    msg = getattr(choices[0], "message", None)
    content = getattr(msg, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif hasattr(part, "text") and isinstance(part.text, str):
                parts.append(part.text)
        return "\n".join(parts).strip()
    return ""


def _messages_to_responses_input(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert standard Chat messages (incl. tool_calls / tool) into Responses API input items."""
    items: list[dict[str, Any]] = []
    for m in turns:
        role = m.get("role")
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": str(m.get("tool_call_id", "")),
                    "output": str(m.get("content", "")),
                }
            )
            continue
        if role == "assistant" and m.get("tool_calls"):
            if isinstance(m.get("content"), str) and m["content"].strip():
                items.append({"role": "assistant", "content": m["content"]})
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                items.append(
                    {
                        "type": "function_call",
                        "call_id": str(tc.get("id", "")),
                        "name": str(fn.get("name", "")),
                        "arguments": str(fn.get("arguments", "{}")),
                    }
                )
            continue
        items.append({"role": role, "content": str(m.get("content", ""))})
    return items


def call_responses_api(
    client: Any,
    *,
    model: str,
    instructions: str | None,
    turns: list[dict[str, Any]],
    temperature: float | None,
    max_tokens: int,
    reasoning_effort: str | None,
    store: bool,
) -> tuple[str, float, dict[str, Any]]:
    kwargs: dict[str, Any] = {
        "model": model,
        "input": _messages_to_responses_input(turns),
        "max_output_tokens": max_tokens,
        "store": store,
    }
    if instructions:
        kwargs["instructions"] = instructions
    if reasoning_effort:
        kwargs["reasoning"] = {"effort": reasoning_effort}
    elif temperature is not None:
        kwargs["temperature"] = temperature

    t0 = time.perf_counter()
    try:
        resp = client.responses.create(**kwargs)
    except Exception as exc:
        if "temperature" in str(exc).lower() and "temperature" in kwargs:
            kwargs.pop("temperature", None)
            resp = client.responses.create(**kwargs)
        else:
            raise
    latency = round(time.perf_counter() - t0, 3)
    return _extract_responses_text(resp), latency, _usage_to_dict(getattr(resp, "usage", None))


def call_chat_api(
    client: Any,
    *,
    model: str,
    instructions: str | None,
    turns: list[dict[str, Any]],
    temperature: float | None,
    max_tokens: int,
    reasoning_effort: str | None,
    store: bool,
) -> tuple[str, float, dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if instructions:
        messages.append({"role": "system", "content": instructions})
    messages.extend(turns)

    kwargs: dict[str, Any] = {"model": model, "messages": messages}
    if reasoning_effort:
        kwargs["max_completion_tokens"] = max_tokens
        kwargs["reasoning_effort"] = reasoning_effort
    else:
        kwargs["max_tokens"] = max_tokens
        if temperature is not None:
            kwargs["temperature"] = temperature
    if not store:
        kwargs["store"] = False

    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as exc:
        err_msg = str(exc).lower()
        retried = False
        if "store" in err_msg and "store" in kwargs:
            kwargs.pop("store", None)
            retried = True
        if "max_completion_tokens" in err_msg and "max_completion_tokens" in kwargs:
            kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
            retried = True
        if not retried:
            raise
        resp = client.chat.completions.create(**kwargs)

    latency = round(time.perf_counter() - t0, 3)
    return _extract_chat_text(resp), latency, _usage_to_dict(getattr(resp, "usage", None))


def _generate_turn_once(
    client: Any,
    *,
    api_style: str,
    model: str,
    instructions: str | None,
    turns: list[dict[str, Any]],
    temperature: float | None,
    max_tokens: int,
    reasoning_effort: str | None,
    store: bool,
) -> tuple[str, float, dict[str, Any], str]:
    if api_style == "responses":
        text, lat, usage = call_responses_api(
            client, model=model, instructions=instructions, turns=turns, temperature=temperature,
            max_tokens=max_tokens, reasoning_effort=reasoning_effort, store=store,
        )
        return text, lat, usage, "responses"

    if api_style == "chat":
        text, lat, usage = call_chat_api(
            client, model=model, instructions=instructions, turns=turns, temperature=temperature,
            max_tokens=max_tokens, reasoning_effort=reasoning_effort, store=store,
        )
        return text, lat, usage, "chat"

    try:
        text, lat, usage = call_responses_api(
            client, model=model, instructions=instructions, turns=turns, temperature=temperature,
            max_tokens=max_tokens, reasoning_effort=reasoning_effort, store=store,
        )
        return text, lat, usage, "responses"
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        msg = str(exc).lower()
        unsupported = (
            status in {404, 405, 501}
            or "not found" in msg
            or "responses" in msg
            or "unsupported" in msg
        )
        if not unsupported:
            raise
        text, lat, usage = call_chat_api(
            client, model=model, instructions=instructions, turns=turns, temperature=temperature,
            max_tokens=max_tokens, reasoning_effort=reasoning_effort, store=store,
        )
        return text, lat, usage, "chat"


def generate_turn(
    client: Any,
    *,
    api_style: str,
    model: str,
    instructions: str | None,
    turns: list[dict[str, Any]],
    temperature: float | None,
    max_tokens: int,
    reasoning_effort: str | None,
    store: bool,
    rate_limit_retries: int = 3,
    rate_limiter: RateLimiter | None = None,
) -> tuple[str, float, dict[str, Any], str]:
    """Call Responses API, Chat Completions API, or auto-fallback, with pacing & 429 backoff.

    Returns ``(text, latency_seconds, usage_dict, api_style_used)``.
    """
    for attempt in range(rate_limit_retries + 1):
        if rate_limiter is not None:
            rate_limiter.wait()
        try:
            return _generate_turn_once(
                client,
                api_style=api_style,
                model=model,
                instructions=instructions,
                turns=turns,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                store=store,
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            msg = str(exc)
            if status == 429 and attempt < rate_limit_retries:
                m = re.search(r"retry\s+after\s+(\d+(?:\.\d+)?)\s*s", msg, flags=re.IGNORECASE)
                wait_sec = float(m.group(1)) + 1.0 if m else min(10.0 * (attempt + 1), 35.0)
                print(
                    f"[429] rate limited; sleeping {wait_sec:.1f}s before retry {attempt + 1}/{rate_limit_retries}...",
                    file=sys.stderr,
                )
                time.sleep(wait_sec)
                continue
            if status in TRANSIENT_STATUS and attempt < rate_limit_retries:
                wait_sec = _transient_wait(attempt)
                print(
                    f"[{status}] upstream transient error; sleeping {wait_sec:.0f}s before retry {attempt + 1}/{rate_limit_retries}...",
                    file=sys.stderr,
                )
                time.sleep(wait_sec)
                continue
            raise
    raise RuntimeError("unreachable")
