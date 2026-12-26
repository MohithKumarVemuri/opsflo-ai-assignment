"""Deterministic downtime cost calculator tool."""

from __future__ import annotations

import math
from typing import Any


def _validate_non_negative_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"'{name}' must be a valid non-negative number.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must be a valid number.") from exc
    if not math.isfinite(num):
        raise ValueError(f"'{name}' must be a finite number.")
    if num < 0:
        raise ValueError(f"'{name}' must be non-negative (got {num}).")
    return num


def calculate_downtime(hours: float, cost_per_hour: float) -> dict[str, Any]:
    """Calculate total downtime cost = hours * cost_per_hour."""
    try:
        valid_hours = _validate_non_negative_number(hours, "hours")
        valid_rate = _validate_non_negative_number(cost_per_hour, "cost_per_hour")
    except ValueError as exc:
        return {
            "status": "error",
            "error": str(exc),
            "hours": hours,
            "cost_per_hour": cost_per_hour,
            "total_cost": None,
        }

    total_cost = round(valid_hours * valid_rate, 2)
    return {
        "status": "success",
        "hours": valid_hours,
        "cost_per_hour": valid_rate,
        "currency": "INR",
        "currency_symbol": "₹",
        "unit_context": "hours * INR/hour",
        "total_cost": total_cost,
        "formatted_total": f"₹{total_cost:,.2f}",
    }
