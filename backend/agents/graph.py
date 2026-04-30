"""LangGraph ReAct agent with tools, short-term memory (thread), and rich run metadata."""

from __future__ import annotations

import time
from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from agents.prompts import SYSTEM_PROMPT
from config import Settings, get_settings
from tools import ALL_TOOLS

# Single process-wide checkpointer so thread_id persists across HTTP requests.
_CHECKPOINTER = MemorySaver()
_COMPILED_GRAPH = None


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
    async for event in graph.astream_events(
        {"messages": [HumanMessage(content=user_message)]},
        config={"configurable": {"thread_id": thread_id}},
        version="v2",
    ):
        yield event
