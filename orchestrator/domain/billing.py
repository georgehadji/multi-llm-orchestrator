"""What a provider says one call cost."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


def _number(value: Any) -> float | None:
    """Return *value* as an amount, or None when it is not one (or is a mock)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def billed_cost(usage: Any) -> float | None:
    """Return the USD amount in a response's ``usage``, or None when it names none.

    OpenRouter puts what it charged in ``usage.cost``. With the user's own provider
    key that is only OpenRouter's fee, and the provider's bill is given next to it.
    """
    if isinstance(usage, dict):  # read from JSON, not from the SDK
        usage = SimpleNamespace(**usage)
    cost = _number(getattr(usage, "cost", None))
    if cost is None:
        return None
    if getattr(usage, "is_byok", None) is True:
        details = getattr(usage, "cost_details", None)
        upstream = (
            details.get("upstream_inference_cost")
            if isinstance(details, dict)
            else getattr(details, "upstream_inference_cost", None)
        )
        cost += _number(upstream) or 0.0
    return cost
