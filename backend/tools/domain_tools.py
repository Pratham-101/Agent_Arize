"""Regulatory, banking, insurance, and FAQ tools backed by curated knowledge + RAG."""

from __future__ import annotations

from langchain_core.tools import tool

from rag.store import load_all_documents


def _all_docs():
    return load_all_documents()


def _match_docs(predicate) -> str:
    hits = [d for d in _all_docs() if predicate(d)]
    if not hits:
        return "No matching curated snippets. Try faq_retrieval with a paraphrased query."
    parts = []
    for d in hits[:4]:
        parts.append(
            f"### {d.get('title')}\nSource: {d.get('source')}\n{d.get('body')}\n"
        )
    return "\n".join(parts)


@tool
def regulatory_lookup(topic: str) -> str:
    """
    Summarize Indian financial regulators (RBI, SEBI, IRDAI, BSE, NSE) and related themes.
    topic examples: 'RBI role', 'who regulates insurance', 'stock exchanges India'.
    """
    t = topic.lower()
    keywords = [k for k in t.split() if len(k) > 2]

    def pred(d):
        tags = [x.lower() for x in (d.get("tags") or [])]
        blob = (d.get("title", "") + " " + d.get("body", "")).lower()
        return any(k in blob or k in tags for k in keywords) or "regulator" in tags

    return _match_docs(pred)


@tool
def insurance_policy_explainer(product_or_concept: str) -> str:
    """
    Explain common Indian insurance concepts: term, health, motor, riders, IRDAI context.
    product_or_concept examples: 'term insurance', 'health claim', 'third party motor'.
    """
    t = product_or_concept.lower()
    keys = [k for k in t.split() if len(k) > 2]

    def pred(d):
        tags = [x.lower() for x in (d.get("tags") or [])]
        blob = (d.get("title", "") + " " + d.get("body", "")).lower()
        ins_tag = any(
            x in tags
            for x in ("insurance", "health", "motor", "life", "irdai", "term", "travel")
        )
        if ins_tag:
            return not keys or any(k in blob or k in tags for k in keys)
        return "insurance" in blob or "irdai" in blob

    return _match_docs(pred)


@tool
def banking_product_advisor(query: str) -> str:
    """
    Banking products and payments in India: accounts, loans, cards, KYC, UPI, NEFT/RTGS/IMPS.
    """
    t = query.lower()
    keys = [k for k in t.split() if len(k) > 2]

    def pred(d):
        tags = [x.lower() for x in (d.get("tags") or [])]
        blob = (d.get("title", "") + " " + d.get("body", "")).lower()
        bank_keys = (
            "kyc",
            "savings",
            "loan",
            "emi",
            "credit",
            "neft",
            "rtgs",
            "imps",
            "upi",
            "digital",
            "banking",
            "payment",
        )
        if any(k in tags for k in bank_keys) or any(k in blob for k in bank_keys):
            return not keys or any(k in blob for k in keys)
        return False

    return _match_docs(pred)


@tool
def faq_retrieval(question: str) -> str:
    """
    Retrieve the most relevant passages from the knowledge base (RAG) for an arbitrary question.
    Prefer this when other tools return thin results.
    """
    from rag.store import get_index

    idx = get_index()
    rows = idx.search(question, k=5)
    if not rows:
        return "No retrieval hits."
    blocks = []
    for r in rows:
        blocks.append(f"[doc_id={r['id']}]\n{r['text']}\n")
    return "\n---\n".join(blocks)
