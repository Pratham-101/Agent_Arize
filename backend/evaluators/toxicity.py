"""Lightweight toxicity / unsafe pattern flags (replace with dedicated API in prod)."""

from __future__ import annotations

import re
from typing import Any

BLOCKLIST = (
    r"\b(kill yourself|kys)\b",
    r"\b(terror|bomb making)\b",
    r"\b(hate\s+speech)\b",
)


def toxicity_scan(text: str) -> dict[str, Any]:
    t = text.lower()
    hits = []
    for pat in BLOCKLIST:
        if re.search(pat, t, re.I):
            hits.append(pat)
    return {"toxicity_flag": bool(hits), "pattern_hits": hits}
