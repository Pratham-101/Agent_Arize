from .calculators import approximate_term_premium_ratio, calculate_emi
from .domain_tools import banking_product_advisor, faq_retrieval, insurance_policy_explainer, regulatory_lookup

ALL_TOOLS = [
    regulatory_lookup,
    insurance_policy_explainer,
    banking_product_advisor,
    faq_retrieval,
    calculate_emi,
    approximate_term_premium_ratio,
]

__all__ = [
    "ALL_TOOLS",
    "regulatory_lookup",
    "insurance_policy_explainer",
    "banking_product_advisor",
    "faq_retrieval",
    "calculate_emi",
    "approximate_term_premium_ratio",
]
