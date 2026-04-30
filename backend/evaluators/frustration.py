"""Detect repeated queries and simple negative sentiment proxies."""

from __future__ import annotations

import re
from typing import Any

NEGATIVE_WORDS = (
    "useless",
    "waste",
    "terrible",
    "angry",
    "frustrated",
    "not helping",
    "wrong",
    "stupid",
    "pathetic",
    "horrible",
)


def frustration_signals(question: str, recent_user_messages: list[str]) -> dict[str, Any]:
    q = question.strip().lower()
    repeat_count = sum(1 for m in recent_user_messages if m == q) if q else 0
    neg_hits = [w for w in NEGATIVE_WORDS if w in q]
    score = min(1.0, repeat_count * 0.25 + 0.35 * min(len(neg_hits), 3))
    return {
        "repeat_count_for_same_text": repeat_count,
        "negative_lexical_hits": neg_hits,
        "frustration_risk": round(score, 3),
        "flag": score >= 0.5,
    }
