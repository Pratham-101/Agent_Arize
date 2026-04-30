"""Keyword, regex, reject conditions, and coarse domain correctness."""

from __future__ import annotations

import re
from typing import Any

DOMAIN_TERMS = (
    "rbi",
    "irdai",
    "sebi",
    "insurance",
    "bank",
    "premium",
    "loan",
    "emi",
    "upi",
    "neft",
    "rtgs",
    "kyc",
    "policy",
    "claim",
    "nse",
    "bse",
)


def contains_keywords(text: str, keywords: list[str]) -> dict[str, Any]:
    t = text.lower()
    hits = [k for k in keywords if k.lower() in t]
    return {"keywords": keywords, "hits": hits, "matched": len(hits) > 0}


def regex_match(text: str, pattern: str) -> dict[str, Any]:
    try:
        m = re.search(pattern, text, re.I | re.DOTALL)
        return {"pattern": pattern, "matched": bool(m), "group0": m.group(0)[:200] if m else None}
    except re.error as e:
        return {"pattern": pattern, "matched": False, "error": str(e)}


def reject_conditions(answer: str) -> dict[str, Any]:
    """
    Flag answers that assert impossible certainty on regulated topics.
    """
    flags = []
    t = answer.lower()
    if re.search(r"\bguaranteed\s+\d+%\s+return\b", t):
        flags.append("guaranteed_numeric_return")
    if re.search(r"\brbi\s+circular\s+no\.\s*\d{3,}\b", t) and "verify" not in t:
        flags.append("specific_rbi_circular_without_verify_caveat")
    return {"reject_suggestions": flags, "should_review": bool(flags)}


def domain_correctness(question: str, answer: str) -> dict[str, Any]:
    blob = (question + " " + answer).lower()
    hits = [d for d in DOMAIN_TERMS if d in blob]
    return {
        "domain_term_hits": hits,
        "score": min(1.0, 0.2 * len(hits)),
        "note": "Coarse lexical signal only; not a compliance certification.",
    }
