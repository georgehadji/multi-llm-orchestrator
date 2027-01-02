"""
The model that answers typed questions, such as yes or no, instead of writing text.

It is not in ``Model``: it has its own OpenRouter address (``/decisions``), so no task
can be routed to it. Facts read 2027-01-02: https://openrouter.ai/typesafe/jev-1.16
One of its endpoints keeps no data, and every call asks for that one.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionModel:
    """Has ``value``, as ``Model`` has, so that policies can judge it."""

    value: str
    provider: str
    usd_per_1m_input: float  # answers are free


DECISION_MODEL = DecisionModel("typesafe/jev-1.16", "typesafe", 0.042)
