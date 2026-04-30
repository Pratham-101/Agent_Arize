"""Offline tests for evaluator helpers (no API keys required)."""

from evaluators.custom import contains_keywords, domain_correctness, regex_match, reject_conditions
from evaluators.frustration import frustration_signals
from evaluators.hallucination import hallucination_score
from evaluators.summarization import summarization_eval
from evaluators.tool_accuracy import tool_calling_accuracy


def test_hallucination_score_grounded():
    r = hallucination_score(
        answer="NEFT settles in batches while RTGS is real-time gross settlement.",
        retrieved="NEFT batch settlement; RTGS real-time gross settlement for high value.",
    )
    assert r["groundedness_score"] > 0.2


def test_frustration_repeat():
    q = "what is upi?"
    recent = ["hello", "what is upi?", "what is upi?"]
    out = frustration_signals(q, recent)
    assert out["repeat_count_for_same_text"] >= 1


def test_tool_accuracy():
    out = tool_calling_accuracy(
        [{"name": "faq_retrieval", "args": {"question": "x"}, "id": "1"}],
        expected_any_of=["calculate_emi"],
    )
    assert out["matched_expected"] is False


def test_custom_keyword():
    out = contains_keywords("RBI regulates banks", ["rbi"])
    assert out["matched"] is True


def test_regex():
    out = regex_match("Circular no. 12345", r"circular")
    assert out["matched"] is True


def test_reject_conditions():
    out = reject_conditions("This scheme guaranteed 12% return every year.")
    assert "guaranteed_numeric_return" in out["reject_suggestions"]


def test_summarization_eval():
    out = summarization_eval("Explain NEFT vs RTGS briefly", "NEFT uses batch settlement.")
    assert "question_term_coverage" in out


def test_domain_correctness():
    out = domain_correctness("What is IRDAI?", "IRDAI supervises insurers in India.")
    assert "irdai" in out["domain_term_hits"]
