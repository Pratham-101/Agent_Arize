"""Check whether expected tools appear in the executed tool call list."""

from __future__ import annotations

from typing import Any


def tool_calling_accuracy(
    tool_calls: list[dict[str, Any]],
    *,
    expected_any_of: list[str] | None = None,
) -> dict[str, Any]:
    names = [tc.get("name") for tc in tool_calls if tc.get("name")]
    unique = list(dict.fromkeys(names))
    if not expected_any_of:
        return {
            "tools_used": unique,
            "expected_match": None,
            "matched_expected": True,
        }
    matched = any(e in unique for e in expected_any_of)
    return {
        "tools_used": unique,
        "expected_any_of": expected_any_of,
        "matched_expected": matched,
    }
