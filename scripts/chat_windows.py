#!/usr/bin/env python3
"""Chat encoding + long-sequence windowing shared by the SFT and DPO trainers.

Pure stdlib, so it is unit-testable without torch or the Qwen4 tokenizer.

Two concerns:

1. ``encode_conversation`` builds ``(input_ids, labels)`` for one conversation.
   Preferred path: the official Qwen4 chat encoder that ships with the tokenizer
   (``Qwen4ChatEncoder``). It tokenizes each protocol segment with its own
   ``allow_special`` flag and marks exactly the trainable segments -- assistant
   content, tool calls and the closing ``<|im_end|>``. The newline after
   ``<|im_end|>`` and every ``system`` / ``user`` / ``tool`` / ``<think>`` token
   is masked, and control-token strings that appear inside data stay plain text.
   Fallback (tokenizer without the official encoder): render to text,
   re-tokenize, and supervise each assistant turn up to and including its
   ``<|im_end|>``.

2. ``make_windows`` splits long conversations into half-overlapping windows that
   supervise every token exactly once, instead of right-truncating. V0.2
   trajectories reach 34K tokens (train p50 2.7K / p95 11.4K); truncating at
   4096 would silently drop 36% of supervised tokens -- the late turns the
   long-horizon style-persistence goal depends on.
"""

from __future__ import annotations

import sys
from typing import Any

IGNORE_INDEX = -100
ASSISTANT_HEADER = "<|im_start|>assistant\n"


def get_chat_encoder(tokenizer: Any) -> type | None:
    """Return the ``Qwen4ChatEncoder`` class shipped alongside a remote-code tokenizer, else None."""
    module = sys.modules.get(type(tokenizer).__module__)
    encoder_cls = getattr(module, "Qwen4ChatEncoder", None)
    return encoder_cls if isinstance(encoder_cls, type) else None


def encode_conversation(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    reasoning_effort: str = "off",
    tools: list[dict[str, Any]] | None = None,
    chat_encoder: type | None = None,
) -> tuple[list[int], list[int], dict[str, Any]]:
    """Encode the full (untruncated) conversation.

    Returns ``(input_ids, labels, stats)`` where ``stats`` holds
    ``encoding`` (``"official-qwen4-segments"`` | ``"flat-template"``),
    ``assistant_turns``, ``turns_without_supervision`` and ``supervised_tokens``.
    """
    if chat_encoder is None:
        chat_encoder = get_chat_encoder(tokenizer)
    if chat_encoder is not None:
        return _encode_official(tokenizer, chat_encoder, messages, reasoning_effort, tools)
    return _encode_flat(tokenizer, messages, reasoning_effort, tools)


def _stats(encoding: str, labels: list[int], turns: int, empty_turns: int) -> dict[str, Any]:
    return {
        "encoding": encoding,
        "assistant_turns": turns,
        "turns_without_supervision": empty_turns,
        "supervised_tokens": sum(1 for x in labels if x != IGNORE_INDEX),
    }


def _encode_official(
    tokenizer: Any,
    chat_encoder: type,
    messages: list[dict[str, Any]],
    reasoning_effort: str,
    tools: list[dict[str, Any]] | None,
) -> tuple[list[int], list[int], dict[str, Any]]:
    encoder = chat_encoder(tokenizer)
    segments = encoder.encode(
        messages, tools=tools, add_generation_prompt=False, reasoning_effort=reasoning_effort
    )
    ids: list[int] = []
    labels: list[int] = []
    turns = 0
    empty_turns = 0
    current_sup: int | None = None  # supervised tokens in the assistant turn being read

    for seg in segments:
        if not seg.text:
            continue
        toks = tokenizer.tokenize_segment(seg.text, allow_special=seg.allow_special)
        if seg.tag == "asst/role" and seg.text.startswith(ASSISTANT_HEADER):
            if current_sup is not None:
                turns += 1
                empty_turns += int(current_sup == 0)
            current_sup = 0
        if current_sup is not None and seg.trainable:
            current_sup += len(toks)
        ids.extend(toks)
        labels.extend(toks if seg.trainable else [IGNORE_INDEX] * len(toks))

    if current_sup is not None:
        turns += 1
        empty_turns += int(current_sup == 0)
    return ids, labels, _stats("official-qwen4-segments", labels, turns, empty_turns)


def _encode_flat(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    reasoning_effort: str,
    tools: list[dict[str, Any]] | None,
) -> tuple[list[int], list[int], dict[str, Any]]:
    tpl_kwargs: dict[str, Any] = {"reasoning_effort": reasoning_effort}
    if tools:
        tpl_kwargs["tools"] = tools

    def render(msgs: list[dict[str, Any]], add_generation_prompt: bool) -> list[int]:
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=add_generation_prompt, **tpl_kwargs
        )
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    full_ids = render(messages, False)
    labels = [IGNORE_INDEX] * len(full_ids)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    turns = 0
    empty_turns = 0

    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        turns += 1
        start = len(render(messages[:idx], True))
        end = min(len(render(messages[: idx + 1], False)), len(full_ids))
        # The rendered turn ends with "<|im_end|>\n"; supervise only through <|im_end|>.
        if eos_id is not None:
            pos = end - 1
            while pos >= start and full_ids[pos] != eos_id:
                pos -= 1
            if pos >= start:
                end = pos + 1
        for pos in range(start, end):
            labels[pos] = full_ids[pos]
        empty_turns += int(end <= start)

    return ids_and_labels(full_ids, labels, turns, empty_turns)


def ids_and_labels(
    full_ids: list[int], labels: list[int], turns: int, empty_turns: int
) -> tuple[list[int], list[int], dict[str, Any]]:
    return full_ids, labels, _stats("flat-template", labels, turns, empty_turns)


def encode_pair(
    tokenizer: Any,
    prompt_msgs: list[dict[str, Any]],
    reply_msg: dict[str, Any],
    reasoning_effort: str = "off",
    chat_encoder: type | None = None,
) -> tuple[list[int], list[int], int]:
    """Encode ``prompt + one assistant reply`` and supervise ONLY the reply, through its ``<|im_end|>``.

    ``encode_conversation`` marks every assistant turn trainable, which is right for SFT and
    wrong for preference pairs: the reply's log-probability must not include history turns.
    Returns ``(input_ids, labels, reply_supervised_tokens)`` and raises if the rendered prompt
    is not a token prefix of the full conversation, so the reply span is never guessed.
    """
    if chat_encoder is None:
        chat_encoder = get_chat_encoder(tokenizer)
    if chat_encoder is not None:
        enc = chat_encoder(tokenizer)
        prefix_ids = enc.to_tokens(
            enc.encode(prompt_msgs, None, add_generation_prompt=True, reasoning_effort=reasoning_effort)
        )
        ids, labels, _ = _encode_official(
            tokenizer, chat_encoder, prompt_msgs + [reply_msg], reasoning_effort, None
        )
    else:
        tpl_kwargs: dict[str, Any] = {"reasoning_effort": reasoning_effort}

        def render(msgs: list[dict[str, Any]], add_generation_prompt: bool) -> list[int]:
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=add_generation_prompt, **tpl_kwargs
            )
            return tokenizer(text, add_special_tokens=False)["input_ids"]

        prefix_ids = render(prompt_msgs, True)
        ids = render(prompt_msgs + [reply_msg], False)
        labels = [IGNORE_INDEX] * len(ids)
        end = len(ids)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is not None:
            pos = end - 1
            while pos >= len(prefix_ids) and ids[pos] != eos_id:
                pos -= 1
            if pos >= len(prefix_ids):
                end = pos + 1
        for pos in range(len(prefix_ids), end):
            labels[pos] = ids[pos]

    if ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("prompt is not a token prefix of prompt+reply; refusing to guess the reply span")
    labels = [IGNORE_INDEX] * len(prefix_ids) + labels[len(prefix_ids) :]
    return ids, labels, sum(1 for x in labels if x != IGNORE_INDEX)


def fit_pair(
    tokenizer: Any,
    prompt_msgs: list[dict[str, Any]],
    reply_msg: dict[str, Any],
    max_length: int,
    reasoning_effort: str = "off",
    chat_encoder: type | None = None,
) -> tuple[list[int], list[int], dict[str, int]] | None:
    """Left-truncate the prompt by dropping the oldest turns so the reply stays complete.

    Returns ``(input_ids, labels, info)`` with ``info = {"dropped_messages", "reply_supervised_tokens"}``,
    or ``None`` when even the last user turn plus the reply does not fit in ``max_length``.
    """
    prompt = [m for m in prompt_msgs if isinstance(m, dict)]
    dropped = 0
    while True:
        while prompt and prompt[0].get("role") == "assistant":
            prompt.pop(0)  # a reply to a user turn that was dropped
            dropped += 1
        ids, labels, sup = encode_pair(tokenizer, prompt, reply_msg, reasoning_effort, chat_encoder)
        if len(ids) <= max_length:
            return ids, labels, {"dropped_messages": dropped, "reply_supervised_tokens": sup}
        first_user = 1 if prompt and prompt[0].get("role") == "system" else 0
        if len(prompt) <= first_user + 1:
            return None
        prompt.pop(first_user)  # the oldest user turn
        dropped += 1


def window_bounds(
    total_len: int, max_length: int, stride: int | None = None
) -> list[tuple[int, int, int]]:
    """Return ``(start, end, sup_start)`` windows covering ``[0, total_len)``.

    * ``total_len <= max_length`` -> one fully supervised window.
    * otherwise windows of ``max_length`` with ``stride`` (default ``max_length // 2``):
      window 0 supervises its whole span, later windows supervise only their second
      half and use the first half as left context. Every position is supervised
      exactly once, and every supervised token after window 0 keeps at least
      ``stride`` tokens of left context.
    """
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    if total_len <= max_length:
        return [(0, total_len, 0)]
    if stride is None:
        stride = max_length // 2
    if stride <= 0 or stride > max_length // 2:
        raise ValueError("stride must be in (0, max_length // 2] to cover every position")

    starts = list(range(0, total_len - max_length + 1, stride))
    if starts[-1] + max_length < total_len:
        starts.append(total_len - max_length)

    windows: list[tuple[int, int, int]] = []
    covered = max_length  # window 0 supervises [0, max_length)
    for start in starts:
        end = start + max_length
        sup_start = 0 if start == 0 else min(max(start + stride, covered), end)
        windows.append((start, end, sup_start))
        covered = max(covered, end)
    return windows


def make_windows(
    input_ids: list[int],
    labels: list[int],
    max_length: int,
    stride: int | None = None,
) -> list[dict[str, Any]]:
    """Split one encoded conversation into training windows (see ``window_bounds``)."""
    if len(input_ids) != len(labels):
        raise ValueError("input_ids and labels must have equal length")
    windows: list[dict[str, Any]] = []
    for index, (start, end, sup_start) in enumerate(window_bounds(len(input_ids), max_length, stride)):
        win_labels = [
            labels[pos] if sup_start <= pos < end else IGNORE_INDEX for pos in range(start, end)
        ]
        windows.append(
            {
                "input_ids": input_ids[start:end],
                "attention_mask": [1] * (end - start),
                "labels": win_labels,
                "sup_tokens": sum(1 for x in win_labels if x != IGNORE_INDEX),
                "window_index": index,
                "raw_len": len(input_ids),
            }
        )
    return windows
