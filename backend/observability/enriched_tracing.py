"""
Helpers for demo-grade Arize / OpenInference traces:

- Session + user context via ``using_attributes`` (propagates to all child spans).
- Safe attribute sizes (OTLP / UI limits).
- Stable logical graph node ids for Agent Graph linking.
"""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from typing import Any, Iterator, Optional

# Logical ids for Agent Graph parent/child linking (Arize uses graph.node.* attributes).
GRAPH_NODE_CHAT_ROOT = "indian_finance.chat_api.root"
GRAPH_NODE_LANGGRAPH = "indian_finance.langgraph.react_agent"
GRAPH_NODE_EVAL_ROOT = "indian_finance.online_evaluation.root"

# OpenTelemetry / OTLP exporters often cap string attributes (~8–16k). Stay conservative.
_MAX_ATTR_LEN = 12000


def clip_attr(value: Any, max_len: int = _MAX_ATTR_LEN) -> str:
    s = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(s) <= max_len:
        return s
    return s[: max_len - 24] + "\n…[truncated for trace UI]"


def infer_topic_tags(user_message: str) -> list[str]:
    """Lightweight tags for Arize filters / dashboards."""
    t = user_message.lower()
    tags = ["domain:india_finance", "product:agent_chat"]
    if any(k in t for k in ("rbi", "reserve bank", "repo", "currency", "kyc")):
        tags.append("topic:banking_reg")
    if any(k in t for k in ("irdai", "insurance", "policy", "premium", "claim", "motor", "health")):
        tags.append("topic:insurance")
    if any(k in t for k in ("neft", "rtgs", "imps", "upi", "emi", "loan")):
        tags.append("topic:payments_lending")
    return tags


@contextmanager
def arize_session_context(
    *,
    session_id: str,
    user_message: str,
    metadata_extra: Optional[dict[str, Any]] = None,
) -> Iterator[None]:
    """
    Attach session.id (and friends) to the OpenTelemetry Context so every nested
    LangChain / OpenAI span inherits them — fixes sparse Sessions in Arize AX.
    """
    try:
        from openinference.instrumentation import using_attributes
    except ImportError:
        yield
        return

    meta = {
        "session_id": session_id,
        "user_message_chars": len(user_message),
        "surface": "rest_api",
    }
    if metadata_extra:
        meta.update(metadata_extra)

    with using_attributes(
        session_id=session_id,
        user_id=session_id,
        tags=infer_topic_tags(user_message),
        metadata=json.dumps(meta, default=str),
    ):
        yield


def redact_pii_hint(text: str) -> str:
    """Best-effort mask for common Indian id patterns in trace payloads (demo hygiene)."""
    s = text
    s = re.sub(r"\b\d{12}\b", "[12-digit]", s)
    s = re.sub(r"\b[A-Z]{5}\d{4}[A-Z]\b", "[PAN-like]", s)
    return s
