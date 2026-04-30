"""Deterministic financial calculators for the agent."""

from __future__ import annotations

import math
from typing import Any

from langchain_core.tools import tool


@tool
def calculate_emi(principal_inr: float, annual_interest_rate_percent: float, tenure_months: int) -> str:
    """
    Calculate Equated Monthly Installment (EMI) for a reducing-balance style loan
    (standard amortization). principal_inr: loan amount in INR;
    annual_interest_rate_percent: yearly rate as a number, e.g. 10.5 means 10.5 percent;
    tenure_months: loan duration in months.
    """
    p = float(principal_inr)
    r = float(annual_interest_rate_percent) / 12.0 / 100.0
    n = int(tenure_months)
    if p <= 0 or n <= 0:
        return "Invalid principal or tenure."
    if r == 0:
        emi = p / n
    else:
        emi = p * r * (1 + r) ** n / ((1 + r) ** n - 1)
    total = emi * n
    interest = total - p
    return (
        f"EMI: ₹{emi:,.2f} per month\n"
        f"Total payable: ₹{total:,.2f}\n"
        f"Total interest (approx): ₹{interest:,.2f}\n"
        f"(Reducing balance formula; bank charges may differ.)"
    )


@tool
def approximate_term_premium_ratio(
    sum_assured_inr: float,
    age: int,
    policy_term_years: int,
) -> str:
    """
    Very rough illustrative annual premium / sum assured ratio for term plans
    (NOT a quote). Use only to explain orders of magnitude; actual premium requires underwriting.
    """
    if sum_assured_inr <= 0 or policy_term_years <= 0 or age < 18 or age > 65:
        return "Invalid inputs for rough illustration."
    base = 0.0015
    age_factor = math.exp((age - 30) * 0.03)
    term_factor = 1 + 0.01 * max(0, policy_term_years - 20)
    ratio = min(0.05, base * age_factor * term_factor)
    prem = sum_assured_inr * ratio
    return (
        f"Illustrative annual premium order of magnitude: ~₹{prem:,.0f} "
        f"(assumed ratio ~{ratio*100:.2f}% of sum assured).\n"
        "This is not an insurer quote; use insurer calculators after shortlisting products."
    )


def tool_specs() -> list[dict[str, Any]]:
    return [
        {"name": "calculate_emi", "description": calculate_emi.description},
        {"name": "approximate_term_premium_ratio", "description": approximate_term_premium_ratio.description},
    ]
