"""LangGraph ReAct agent with tools, short-term memory (thread), and rich run metadata."""

from __future__ import annotations

import time
from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from agents.prompts import SYSTEM_PROMPT
from config import Settings, get_settings
from observability.enriched_tracing import GRAPH_NODE_CHAT_ROOT, GRAPH_NODE_LANGGRAPH, clip_attr, redact_pii_hint
from tools import ALL_TOOLS

# Single process-wide checkpointer so thread_id persists across HTTP requests.
_CHECKPOINTER = MemorySaver()
_COMPILED_GRAPH = None

try:
    from openinference.semconv.trace import OpenInferenceMimeTypeValues, OpenInferenceSpanKindValues, SpanAttributes
except ImportError:  # pragma: no cover
    SpanAttributes = None  # type: ignore[misc,assignment]
    OpenInferenceSpanKindValues = None  # type: ignore[misc,assignment]
    OpenInferenceMimeTypeValues = None  # type: ignore[misc,assignment]

_LG_TRACER = trace.get_tracer("indian_finance_agent.langgraph")


def _build_model(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.openai_chat_model,
        api_key=settings.openai_api_key,
        temperature=0.15,
        timeout=120,
    )


def get_agent_graph(settings: Settings | None = None):
    """Return singleton compiled graph (shared memory per thread_id)."""
    global _COMPILED_GRAPH
    settings = settings or get_settings()
    if _COMPILED_GRAPH is None:
        model = _build_model(settings)
        _COMPILED_GRAPH = create_react_agent(
            model,
            ALL_TOOLS,
            checkpointer=_CHECKPOINTER,
            prompt=SystemMessage(content=SYSTEM_PROMPT),
        )
    return _COMPILED_GRAPH


def _extract_metadata(messages: list[BaseMessage]) -> dict[str, Any]:
    tool_calls: list[dict[str, Any]] = []
    retrieved_chunks: list[str] = []
    token_usage: dict[str, int] = {}

    for m in messages:
        if isinstance(m, AIMessage):
            if m.tool_calls:
                for tc in m.tool_calls:
                    tool_calls.append(
                        {
                            "name": tc.get("name"),
                            "args": tc.get("args"),
                            "id": tc.get("id"),
                        }
                    )
            meta = getattr(m, "usage_metadata", None) or {}
            if meta:
                token_usage = {
                    "input_tokens": int(meta.get("input_tokens") or 0),
                    "output_tokens": int(meta.get("output_tokens") or 0),
                    "total_tokens": int(meta.get("total_tokens") or 0),
                }
        if isinstance(m, ToolMessage):
            name = m.name or ""
            content = str(m.content)
            if name == "faq_retrieval" or "doc_id=" in content:
                retrieved_chunks.append(content[:4000])

    return {
        "tool_calls": tool_calls,
        "retrieved_document_excerpts": retrieved_chunks,
        "token_usage": token_usage,
    }


async def run_agent(
    *,
    user_message: str,
    thread_id: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    graph = get_agent_graph(settings)
    t0 = time.perf_counter()

    span_attrs: dict[str, Any] = {}
    if SpanAttributes is not None:
        span_attrs = {
            SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.AGENT.value,
            SpanAttributes.AGENT_NAME: "IndianFinanceReActAgent",
            SpanAttributes.GRAPH_NODE_ID: GRAPH_NODE_LANGGRAPH,
            SpanAttributes.GRAPH_NODE_PARENT_ID: GRAPH_NODE_CHAT_ROOT,
            SpanAttributes.GRAPH_NODE_NAME: "LangGraph ReAct agent",
            SpanAttributes.INPUT_VALUE: clip_attr(redact_pii_hint(user_message)),
            SpanAttributes.INPUT_MIME_TYPE: OpenInferenceMimeTypeValues.TEXT.value,
            "session.id": thread_id,
        }

    with _LG_TRACER.start_as_current_span("langgraph.react_agent.invoke", attributes=span_attrs) as lg_span:
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=user_message)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        messages: list[BaseMessage] = result["messages"]
        final = messages[-1]
        text = final.content if isinstance(final.content, str) else str(final.content)
        meta = _extract_metadata(messages)
        meta["latency_ms"] = latency_ms
        meta["thread_id"] = thread_id

        if SpanAttributes is not None:
            lg_span.set_attribute(
                SpanAttributes.OUTPUT_VALUE,
                clip_attr(redact_pii_hint(text)),
            )
            lg_span.set_attribute(SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.TEXT.value)
            lg_span.set_attribute("langgraph.tool_call_count", len(meta.get("tool_calls") or []))
            lg_span.set_status(Status(StatusCode.OK))

        return {"response": text, "messages": messages, "metadata": meta}


async def stream_agent_events(
    *,
    user_message: str,
    thread_id: str,
    settings: Settings | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Yield LangGraph astream_events payloads for SSE."""
    settings = settings or get_settings()
    graph = get_agent_graph(settings)
    span_attrs: dict[str, Any] = {}
    if SpanAttributes is not None:
        span_attrs = {
            SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.AGENT.value,
            SpanAttributes.AGENT_NAME: "IndianFinanceReActAgent",
            SpanAttributes.GRAPH_NODE_ID: GRAPH_NODE_LANGGRAPH,
            SpanAttributes.GRAPH_NODE_PARENT_ID: GRAPH_NODE_CHAT_ROOT,
            SpanAttributes.GRAPH_NODE_NAME: "LangGraph ReAct agent (stream)",
            "session.id": thread_id,
        }
    with _LG_TRACER.start_as_current_span("langgraph.react_agent.astream_events", attributes=span_attrs):
        async for event in graph.astream_events(
            {"messages": [HumanMessage(content=user_message)]},
            config={"configurable": {"thread_id": thread_id}},
            version="v2",
        ):
            yield event
