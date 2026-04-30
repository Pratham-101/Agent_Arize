"""Groundedness heuristic: overlap between answer tokens and retrieved knowledge."""

from __future__ import annotations

import re
from typing import Any


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zA-Z0-9]{4,}", text.lower())}


def hallucination_score(answer: str, retrieved: str) -> dict[str, Any]:
    """
    Returns groundedness_score in [0,1] (higher is more grounded in provided text).
    This is a fast lexical proxy; pair with LLM judge for production decisions.
    """
    if not answer.strip():
        return {"groundedness_score": 0.0, "method": "lexical_jaccard", "note": "empty answer"}
    if not retrieved.strip():
        return {"groundedness_score": 1.0, "method": "lexical_jaccard", "note": "no retrieval context"}

    a, r = _tokens(answer), _tokens(retrieved)
    if not a:
        return {"groundedness_score": 0.0, "method": "lexical_jaccard"}
    inter = len(a & r)
    union = len(a | r) or 1
    j = inter / union
    coverage = inter / len(a) if a else 0.0
    score = max(0.0, min(1.0, 0.5 * j + 0.5 * coverage))
    return {
        "groundedness_score": round(score, 4),
        "token_overlap_ratio": round(inter / len(a), 4),
        "method": "lexical_jaccard",
    }
