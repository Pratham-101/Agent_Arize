"""
Arize AX tracing via arize-otel + OpenInference instrumentors.

Exports spans (LLM, tools where supported) to Arize when ARIZE_API_KEY
and ARIZE_SPACE_ID are set. See README for how traces map to the UI.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_tracer_provider: Any = None
_initialized = False


def init_arize_tracing(
    *,
    space_id: str,
    api_key: str,
    project_name: str,
) -> Any:
    """Register OTLP exporter to Arize and instrument OpenAI + LangChain."""
    global _tracer_provider, _initialized
    if _initialized:
        return _tracer_provider

    try:
        from arize.otel import register
        from openinference.instrumentation.langchain import LangChainInstrumentor
        from openinference.instrumentation.openai import OpenAIInstrumentor
    except ImportError as e:
        logger.warning("Arize/OpenInference packages missing: %s", e)
        return None

    _tracer_provider = register(
        space_id=space_id,
        api_key=api_key,
        project_name=project_name,
    )
    OpenAIInstrumentor().instrument(tracer_provider=_tracer_provider)
    try:
        LangChainInstrumentor().instrument(tracer_provider=_tracer_provider)
    except Exception as e:
        logger.warning("LangChain instrumentor failed (OpenAI traces still work): %s", e)

    _initialized = True
    logger.info("Arize tracing initialized for project=%s", project_name)
    return _tracer_provider


def get_tracer(name: str = __name__):
    """Manual spans for agent nodes, evaluators, and custom attributes."""
    try:
        from opentelemetry import trace

        return trace.get_tracer(name)
    except ImportError:
        return None


def add_span_attributes(attributes: dict[str, Any]) -> None:
    """Attach key/value pairs to the current span (latency, tokens, tool names)."""
    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        if span and span.is_recording():
            for k, v in attributes.items():
                if v is None:
                    continue
                span.set_attribute(str(k), str(v) if not isinstance(v, (bool, int, float)) else v)
    except Exception:
        pass
