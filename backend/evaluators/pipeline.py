"""Run the full evaluation suite with structured EVALUATOR spans for Arize AX."""

from __future__ import annotations

import json
import logging
from typing import Any, List, Optional

from langchain_openai import ChatOpenAI
from opentelemetry import trace as otel_trace
from opentelemetry.trace import Status, StatusCode

from config import Settings, get_settings
from evaluators.custom import domain_correctness, reject_conditions
from evaluators.frustration import frustration_signals
from evaluators.hallucination import hallucination_score
from evaluators.llm_judge import llm_as_judge
from evaluators.summarization import summarization_eval
from evaluators.tool_accuracy import tool_calling_accuracy
from evaluators.toxicity import toxicity_scan
from observability.arize_setup import add_span_attributes
from observability.enriched_tracing import GRAPH_NODE_CHAT_ROOT, GRAPH_NODE_EVAL_ROOT, clip_attr

logger = logging.getLogger(__name__)

try:
    from openinference.semconv.trace import OpenInferenceMimeTypeValues, OpenInferenceSpanKindValues, SpanAttributes
except ImportError:  # pragma: no cover
    SpanAttributes = None  # type: ignore[misc,assignment]
    OpenInferenceSpanKindValues = None  # type: ignore[misc,assignment]
    OpenInferenceMimeTypeValues = None  # type: ignore[misc,assignment]

_EVAL_TRACER = otel_trace.get_tracer("indian_finance_agent.evaluation")


def _infer_expected_tools(question: str) -> Optional[List[str]]:
    q = question.lower()
    if any(x in q for x in ("emi", "loan", "principal", "interest", "tenure")):
        return ["calculate_emi"]
    if any(x in q for x in ("neft", "rtgs", "imps", "upi", "transfer")):
        return ["banking_product_advisor", "faq_retrieval"]
    if any(x in q for x in ("insurance", "health", "term", "motor", "premium", "policy")):
        return ["insurance_policy_explainer", "faq_retrieval"]
    if any(x in q for x in ("rbi", "sebi", "irdai", "regulator")):
        return ["regulatory_lookup", "faq_retrieval"]
    return None


def _eval_span_attrs(name: str, node_suffix: str, parent_graph_id: str) -> dict[str, Any]:
    if SpanAttributes is None:
        return {"evaluation.step": name}
    nid = f"{GRAPH_NODE_EVAL_ROOT}.{node_suffix}"
    return {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.EVALUATOR.value,
        SpanAttributes.GRAPH_NODE_ID: nid,
        SpanAttributes.GRAPH_NODE_PARENT_ID: parent_graph_id,
        SpanAttributes.GRAPH_NODE_NAME: name,
        "evaluation.step": name,
    }


async def run_evaluations(
    *,
    question: str,
    answer: str,
    metadata: dict[str, Any],
    recent_user_messages: list[str],
    settings: Settings | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    retrieved = "\n".join(metadata.get("retrieved_document_excerpts") or [])
    tool_calls = metadata.get("tool_calls") or []

    tox_q = toxicity_scan(question)
    tox_a = toxicity_scan(answer)
    hall = hallucination_score(answer, retrieved)
    fr = frustration_signals(question, recent_user_messages)
    summ = summarization_eval(question, answer)
    tools = tool_calling_accuracy(tool_calls, expected_any_of=_infer_expected_tools(question))
    custom_reject = reject_conditions(answer)
    dom = domain_correctness(question, answer)

    judge_model = ChatOpenAI(
        model=settings.openai_chat_model,
        api_key=settings.openai_api_key,
        temperature=0,
    )

    parent_graph = GRAPH_NODE_EVAL_ROOT
    suite_attrs: dict[str, Any] = {}
    if SpanAttributes is not None:
        suite_attrs = {
            SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.EVALUATOR.value,
            SpanAttributes.GRAPH_NODE_ID: parent_graph,
            SpanAttributes.GRAPH_NODE_PARENT_ID: GRAPH_NODE_CHAT_ROOT,
            SpanAttributes.GRAPH_NODE_NAME: "Online evaluation suite",
            SpanAttributes.INPUT_VALUE: clip_attr(json.dumps({"question": question[:2000], "answer_preview": answer[:2000]})),
            SpanAttributes.INPUT_MIME_TYPE: OpenInferenceMimeTypeValues.JSON.value,
        }

    with _EVAL_TRACER.start_as_current_span("evaluation.online_suite", attributes=suite_attrs) as suite_span:
        with _EVAL_TRACER.start_as_current_span(
            "evaluation.llm_judge",
            attributes=_eval_span_attrs("LLM judge (correctness)", "llm_judge", parent_graph),
        ) as jspan:
            judge = await llm_as_judge(question=question, answer=answer, context=retrieved, model=judge_model)
            if SpanAttributes is not None and jspan.is_recording():
                jspan.set_attribute("eval.score.correctness", float(judge.get("correctness") or 0))
                jspan.set_attribute("eval.score.relevance", float(judge.get("relevance") or 0))
                jspan.set_attribute("eval.score.completeness", float(judge.get("completeness") or 0))
                jspan.set_attribute(SpanAttributes.OUTPUT_VALUE, clip_attr(json.dumps(judge, default=str)))
                jspan.set_attribute(SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.JSON.value)
                jspan.set_status(Status(StatusCode.OK))

        with _EVAL_TRACER.start_as_current_span(
            "evaluation.groundedness",
            attributes=_eval_span_attrs("Lexical groundedness vs retrieval", "groundedness", parent_graph),
        ) as hspan:
            if SpanAttributes is not None and hspan.is_recording():
                hspan.set_attribute("eval.groundedness_score", float(hall.get("groundedness_score") or 0))
                hspan.set_attribute(SpanAttributes.OUTPUT_VALUE, clip_attr(json.dumps(hall, default=str)))
                hspan.set_attribute(SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.JSON.value)
                hspan.set_status(Status(StatusCode.OK))

        with _EVAL_TRACER.start_as_current_span(
            "evaluation.safety_and_frustration",
            attributes=_eval_span_attrs("Toxicity + frustration heuristics", "safety", parent_graph),
        ) as sspan:
            if SpanAttributes is not None and sspan.is_recording():
                sspan.set_attribute("eval.frustration_risk", float(fr.get("frustration_risk") or 0))
                sspan.set_attribute("eval.toxicity_assistant", int(bool(tox_a.get("toxicity_flag"))))
                sspan.set_attribute(
                    SpanAttributes.OUTPUT_VALUE,
                    clip_attr(json.dumps({"frustration": fr, "toxicity_user": tox_q, "toxicity_assistant": tox_a})),
                )
                sspan.set_attribute(SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.JSON.value)
                sspan.set_status(Status(StatusCode.OK))

        with _EVAL_TRACER.start_as_current_span(
            "evaluation.tool_routing",
            attributes=_eval_span_attrs("Tool routing check", "tools", parent_graph),
        ) as tspan:
            if SpanAttributes is not None and tspan.is_recording():
                tspan.set_attribute("eval.tool_match", int(bool(tools.get("matched_expected", True))))
                tspan.set_attribute(SpanAttributes.OUTPUT_VALUE, clip_attr(json.dumps(tools, default=str)))
                tspan.set_attribute(SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.JSON.value)
                tspan.set_status(Status(StatusCode.OK))

        report: dict[str, Any] = {
            "llm_judge": judge,
            "hallucination_lexical": hall,
            "frustration": fr,
            "toxicity": {"user": tox_q, "assistant": tox_a},
            "summarization": summ,
            "tool_calling": tools,
            "custom": {"reject_conditions": custom_reject, "domain": dom},
        }

        if SpanAttributes is not None and suite_span.is_recording():
            suite_span.set_attribute(SpanAttributes.OUTPUT_VALUE, clip_attr(json.dumps(report, default=str)))
            suite_span.set_attribute(SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.JSON.value)
            suite_span.set_attribute("eval.aggregate.correctness", float(judge.get("correctness") or 0))
            suite_span.set_attribute("eval.aggregate.groundedness", float(hall.get("groundedness_score") or 0))
            suite_span.set_status(Status(StatusCode.OK))

    add_span_attributes(
        {
            "evaluation.correctness": judge.get("correctness"),
            "evaluation.groundedness": hall.get("groundedness_score"),
            "evaluation.frustration_risk": fr.get("frustration_risk"),
        }
    )
    return report
