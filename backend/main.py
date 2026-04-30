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
from pydantic import BaseModel, Field

from agents.graph import run_agent, stream_agent_events
from config import Settings, arize_enabled, get_settings
from evaluators.pipeline import run_evaluations
from observability.arize_setup import add_span_attributes, init_arize_tracing
from rag.store import KnowledgeIndex, set_index
from session_store import record_message, recent_messages

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
tracer = trace.get_tracer("indian_finance_agent")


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
        with tracer.start_as_current_span(
            "chat_turn",
            attributes={
                "session.id": thread_id,
                "user.message.length": len(body.message),
            },
        ):
            result = await run_agent(user_message=body.message, thread_id=thread_id, settings=settings)
            meta = result["metadata"]
            add_span_attributes(
                {
                    "llm.latency_ms": meta.get("latency_ms"),
                    "retrieval.chunks": len(meta.get("retrieved_document_excerpts") or []),
                    "tools.count": len(meta.get("tool_calls") or []),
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

            span = trace.get_current_span()
            if span.is_recording():
                span.set_attribute("agent.response.length", len(result["response"]))

            return ChatResponse(response=result["response"], metadata=meta)
    except Exception as e:
        logger.exception("chat failed")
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
