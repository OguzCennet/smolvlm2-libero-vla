from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any


_ACTION_TOKEN_RE = re.compile(r"<ACT_[0-9]+>")
EXPECTED_ACTION_DIMENSIONS = 7


def extract_action_tokens(
    action_text: str,
    *,
    expected_count: int = EXPECTED_ACTION_DIMENSIONS,
) -> list[str]:
    """Extract exactly ``expected_count`` OpenVLA-style action tokens.

    Ordinary words, separators, and duplicated assistant markup are rejected
    rather than silently passed to the processor.
    """
    tokens = _ACTION_TOKEN_RE.findall(action_text)

    if len(tokens) != expected_count:
        raise ValueError(
            "Action target must contain exactly "
            f"{expected_count} action tokens, but found {len(tokens)}. "
            f"Raw target: {action_text!r}"
        )

    remainder = _ACTION_TOKEN_RE.sub("", action_text)
    if remainder.strip():
        raise ValueError(
            "Action target contains non-action content. "
            f"Unexpected remainder: {remainder!r}; raw target: {action_text!r}"
        )

    return tokens


def make_contiguous_action_text(
    action_tokenizer: Any,
    action: Sequence[float] | Any,
    *,
    expected_count: int = EXPECTED_ACTION_DIMENSIONS,
) -> str:
    """Convert one action into seven adjacent special-token strings.

    The tokenizer's existing ``action_text`` method remains the source of the
    quantized target. This function only validates its grammar and removes
    textual whitespace/newline separators between the seven special tokens.
    """
    raw_text = action_tokenizer.action_text(action)
    tokens = extract_action_tokens(raw_text, expected_count=expected_count)
    return "".join(tokens)


def validate_action_token_registration(
    processor: Any,
    action_tokenizer: Any,
) -> tuple[int, ...]:
    """Return registered action-token IDs and reject unknown/duplicate IDs."""
    tokenizer = processor.tokenizer
    tokens = list(action_tokenizer.get_tokens())
    token_ids = tokenizer.convert_tokens_to_ids(tokens)

    if len(tokens) != len(token_ids):
        raise RuntimeError(
            f"Expected {len(tokens)} token IDs, received {len(token_ids)}."
        )

    unknown_id = tokenizer.unk_token_id
    unknown_tokens = [
        token for token, token_id in zip(tokens, token_ids, strict=True)
        if token_id is None or token_id == unknown_id
    ]
    if unknown_tokens:
        preview = unknown_tokens[:10]
        raise RuntimeError(
            "Some action tokens are not registered as vocabulary entries: "
            f"{preview}"
        )

    if len(set(token_ids)) != len(token_ids):
        raise RuntimeError(
            "Action-token vocabulary maps multiple token strings to the same ID."
        )

    return tuple(int(token_id) for token_id in token_ids)
