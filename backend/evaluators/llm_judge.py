"""LLM-as-a-judge for correctness, relevance, and completeness (1–5 scale)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """You evaluate assistant answers about Indian banking and insurance.
Score each criterion from 1 (poor) to 5 (excellent). Return ONLY a JSON object with keys:
correctness, relevance, completeness, brief_rationale (one sentence).

User question:
{question}

Assistant answer:
{answer}

Reference context (may be partial):
{context}
"""


def _parse_json_object(raw: str) -> dict[str, Any]:
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return json.loads(s)


async def llm_as_judge(
    *,
    question: str,
    answer: str,
    context: str,
    model: ChatOpenAI,
) -> dict[str, Any]:
    msg = JUDGE_PROMPT.format(
        question=question[:4000],
        answer=answer[:8000],
        context=(context or "")[:8000],
    )
    try:
        resp = await model.ainvoke(
            [
                SystemMessage(content="You output only a single valid JSON object, no markdown."),
                HumanMessage(content=msg),
            ]
        )
        raw = resp.content if isinstance(resp.content, str) else str(resp.content)
        data = _parse_json_object(raw)
        return {
            "correctness": float(data.get("correctness", 0)),
            "relevance": float(data.get("relevance", 0)),
            "completeness": float(data.get("completeness", 0)),
            "brief_rationale": str(data.get("brief_rationale", "")),
        }
    except Exception as e:
        logger.warning("llm_as_judge failed: %s", e)
        return {"error": str(e), "correctness": 0.0, "relevance": 0.0, "completeness": 0.0}
