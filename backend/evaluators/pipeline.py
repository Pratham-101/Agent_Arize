"""Run the full evaluation suite and attach attributes to the active OTel span."""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from langchain_openai import ChatOpenAI

from config import Settings, get_settings
from evaluators.custom import domain_correctness, reject_conditions
from evaluators.frustration import frustration_signals
from evaluators.hallucination import hallucination_score
from evaluators.llm_judge import llm_as_judge
from evaluators.summarization import summarization_eval
from evaluators.tool_accuracy import tool_calling_accuracy
from evaluators.toxicity import toxicity_scan
from observability.arize_setup import add_span_attributes
from opentelemetry import trace as otel_trace

logger = logging.getLogger(__name__)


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
    judge = await llm_as_judge(question=question, answer=answer, context=retrieved, model=judge_model)

    report: dict[str, Any] = {
        "llm_judge": judge,
        "hallucination_lexical": hall,
        "frustration": fr,
        "toxicity": {"user": tox_q, "assistant": tox_a},
        "summarization": summ,
        "tool_calling": tools,
        "custom": {"reject_conditions": custom_reject, "domain": dom},
    }

    ev_tracer = otel_trace.get_tracer("evaluators.pipeline")
    try:
        with ev_tracer.start_as_current_span("post_response_evaluations") as span:
            span.set_attribute("eval.correctness", float(judge.get("correctness") or 0))
            span.set_attribute("eval.relevance", float(judge.get("relevance") or 0))
            span.set_attribute("eval.completeness", float(judge.get("completeness") or 0))
            span.set_attribute("eval.groundedness", float(hall.get("groundedness_score") or 0))
            span.set_attribute("eval.frustration_risk", float(fr.get("frustration_risk") or 0))
            span.set_attribute("eval.toxicity_flag", int(bool(tox_a.get("toxicity_flag"))))
            span.set_attribute("eval.tool_match", int(bool(tools.get("matched_expected", True))))
    except Exception as e:
        logger.debug("eval span failed: %s", e)

    add_span_attributes(
        {
            "evaluation.correctness": judge.get("correctness"),
            "evaluation.groundedness": hall.get("groundedness_score"),
            "evaluation.frustration_risk": fr.get("frustration_risk"),
        }
    )
    return report
