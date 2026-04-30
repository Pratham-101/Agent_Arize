"""
FastAPI entrypoint: /chat, /chat/stream, /feedback, health.
"""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, Field

from agents.graph import run_agent, stream_agent_events
from config import Settings, arize_enabled, get_settings
from evaluators.pipeline import run_evaluations
from observability.arize_setup import add_span_attributes, init_arize_tracing
from observability.enriched_tracing import (
    GRAPH_NODE_CHAT_ROOT,
    arize_session_context,
    clip_attr,
    redact_pii_hint,
)
from rag.store import KnowledgeIndex, set_index
from session_store import record_message, recent_messages

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
tracer = trace.get_tracer("indian_finance_agent")

try:
    from openinference.semconv.trace import (
        OpenInferenceMimeTypeValues,
        OpenInferenceSpanKindValues,
        SpanAttributes,
    )
except ImportError:  # pragma: no cover
    SpanAttributes = None  # type: ignore[misc,assignment]
    OpenInferenceSpanKindValues = None  # type: ignore[misc,assignment]
    OpenInferenceMimeTypeValues = None  # type: ignore[misc,assignment]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if not settings.openai_api_key.strip():
        raise RuntimeError("OPENAI_API_KEY is required (set in backend/.env or the environment).")
    if arize_enabled(settings):
        init_arize_tracing(
            space_id=settings.arize_space_id,
            api_key=settings.arize_api_key,
            project_name=settings.arize_project_name,
        )
    else:
        logger.warning("Arize disabled: set ARIZE_API_KEY and ARIZE_SPACE_ID to export traces.")

    idx = KnowledgeIndex(
        persist_dir=settings.chroma_persist_dir,
        openai_api_key=settings.openai_api_key,
        embedding_model=settings.openai_embedding_model,
    )
    set_index(idx)
    logger.info("Knowledge index ready (%s docs)", len(idx.documents_for_eval()))
    yield


app = FastAPI(title="Indian Banking & Insurance Agent", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=12000)
    session_id: Optional[str] = Field(
        default=None,
        description="Stable id for conversation memory; generated if omitted.",
    )


class ChatResponse(BaseModel):
    response: str
    metadata: dict[str, Any]


class FeedbackRequest(BaseModel):
    session_id: str
    vote: str = Field(..., pattern="^(up|down)$")
    comment: Optional[str] = None


def _root_span_attrs(thread_id: str, user_message: str) -> dict[str, Any]:
    """OpenInference attributes so Arize Traces show I/O + Agent Graph root."""
    if SpanAttributes is None:
        return {
            "session.id": thread_id,
            "user.message.length": len(user_message),
        }
    return {
        SpanAttributes.SESSION_ID: thread_id,
        SpanAttributes.USER_ID: thread_id,
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.CHAIN.value,
        SpanAttributes.AGENT_NAME: "IndianFinanceChatAPI",
        SpanAttributes.GRAPH_NODE_ID: GRAPH_NODE_CHAT_ROOT,
        SpanAttributes.GRAPH_NODE_NAME: "Chat API turn (orchestration)",
        SpanAttributes.INPUT_VALUE: clip_attr(redact_pii_hint(user_message)),
        SpanAttributes.INPUT_MIME_TYPE: OpenInferenceMimeTypeValues.TEXT.value,
        "user.message.length": len(user_message),
    }


@app.get("/health")
def health():
    return {"status": "ok", "arize": arize_enabled(get_settings())}


@app.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest):
    settings = get_settings()
    if not settings.openai_api_key.strip():
        raise HTTPException(status_code=503, detail="Server missing OPENAI_API_KEY.")
    thread_id = body.session_id or str(uuid.uuid4())
    record_message(thread_id, body.message)

    try:
        with arize_session_context(
            session_id=thread_id,
            user_message=body.message,
            metadata_extra={"model": settings.openai_chat_model},
        ):
            with tracer.start_as_current_span(
                "indian_finance.chat_turn",
                attributes=_root_span_attrs(thread_id, body.message),
            ) as root_span:
                result = await run_agent(user_message=body.message, thread_id=thread_id, settings=settings)
                meta = result["metadata"]
                add_span_attributes(
                    {
                        "llm.latency_ms": meta.get("latency_ms"),
                        "retrieval.chunks": len(meta.get("retrieved_document_excerpts") or []),
                        "tools.count": len(meta.get("tool_calls") or []),
                        "tools.names": ",".join(
                            str(t.get("name") or "") for t in (meta.get("tool_calls") or [])[:12]
                        ),
                    }
                )

                eval_report = await run_evaluations(
                    question=body.message,
                    answer=result["response"],
                    metadata=meta,
                    recent_user_messages=recent_messages(thread_id),
                    settings=settings,
                )
                meta["evaluation"] = eval_report

                if SpanAttributes is not None:
                    root_span.set_attribute(
                        SpanAttributes.OUTPUT_VALUE,
                        clip_attr(redact_pii_hint(result["response"])),
                    )
                    root_span.set_attribute(
                        SpanAttributes.OUTPUT_MIME_TYPE,
                        OpenInferenceMimeTypeValues.TEXT.value,
                    )
                    root_span.set_attribute("agent.response.length", len(result["response"]))
                    tu = meta.get("token_usage") or {}
                    if tu.get("total_tokens"):
                        root_span.set_attribute(
                            "llm.usage.total_tokens",
                            int(tu["total_tokens"]),
                        )
                    root_span.set_status(Status(StatusCode.OK))
                else:
                    root_span.set_attribute("agent.response.length", len(result["response"]))

                return ChatResponse(response=result["response"], metadata=meta)
    except Exception as e:
        logger.exception("chat failed")
        span = trace.get_current_span()
        if span.is_recording():
            span.set_status(Status(StatusCode.ERROR, str(e)))
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/chat/stream")
async def chat_stream(body: ChatRequest):
    """Server-Sent Events stream of LangGraph events (token/tool deltas)."""
    settings = get_settings()
    if not settings.openai_api_key.strip():
        raise HTTPException(status_code=503, detail="Server missing OPENAI_API_KEY.")
    thread_id = body.session_id or str(uuid.uuid4())
    record_message(thread_id, body.message)

    async def gen() -> AsyncIterator[bytes]:
        try:
            with arize_session_context(
                session_id=thread_id,
                user_message=body.message,
                metadata_extra={"model": settings.openai_chat_model, "surface": "sse_stream"},
            ):
                async for ev in stream_agent_events(
                    user_message=body.message,
                    thread_id=thread_id,
                    settings=settings,
                ):
                    line = json.dumps(ev, default=str) + "\n"
                    yield f"data: {line}\n\n".encode("utf-8")
        except Exception as e:
            err = json.dumps({"error": str(e)})
            yield f"data: {err}\n\n".encode("utf-8")

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/feedback")
async def feedback(body: FeedbackRequest):
    """Analytics hook — extend to warehouse/BI as needed."""
    logger.info("feedback session=%s vote=%s", body.session_id, body.vote)
    add_span_attributes({"feedback.vote": body.vote, "feedback.session": body.session_id})
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
