"""If the assistant produced a summary-style answer, check coverage of user asks."""

from __future__ import annotations

import re
from typing import Any


def summarization_eval(question: str, answer: str) -> dict[str, Any]:
    """Heuristic: do key content words from the question appear in the answer?"""
    q_words = {w for w in re.findall(r"[a-zA-Z]{4,}", question.lower())}
    a_blob = answer.lower()
    hits = [w for w in q_words if w in a_blob]
    ratio = len(hits) / len(q_words) if q_words else 1.0
    is_summary = len(answer) < 0.6 * len(question) or "summary" in answer.lower()
    return {
        "question_term_coverage": round(ratio, 3),
        "likely_summary_style": is_summary,
        "summary_quality_proxy": round(ratio * (1.2 if is_summary else 1.0), 3),
    }
