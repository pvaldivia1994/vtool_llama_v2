from __future__ import annotations

import math
from typing import Callable, Optional

_CHARS_PER_TOKEN = 4.0


def estimate_tokens(text: str) -> int:
    if not text or not text.strip():
        return 0
    return max(1, math.ceil(len(text) / _CHARS_PER_TOKEN))


def count_tokens_exact(text: str, tokenize_fn: Callable[[str], list[int]]) -> int:
    if not text or not text.strip():
        return 0
    try:
        return len(tokenize_fn(text))
    except Exception:
        return estimate_tokens(text)


def is_context_near_limit(
    current_tokens: int,
    max_tokens: int,
    reserve_tokens: int = 800,
    threshold_percent: float = 85.0,
) -> bool:
    effective_limit = max_tokens - reserve_tokens
    if effective_limit <= 0:
        return True
    usage = (current_tokens / effective_limit) * 100.0 if effective_limit > 0 else 100.0
    return usage >= threshold_percent


class TokenCounter:
    def __init__(self, tokenize_fn: Optional[Callable] = None):
        self._tokenize_fn = tokenize_fn

    def bind(self, tokenize_fn: Callable) -> None:
        self._tokenize_fn = tokenize_fn

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._tokenize_fn is not None:
            return count_tokens_exact(text, self._tokenize_fn)
        return estimate_tokens(text)

    def count_messages(self, messages: list[dict]) -> int:
        total = 0
        for m in messages:
            total += self.count(m.get("content") or "")
            total += 4
        return total
